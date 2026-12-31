__all__ = ['CWEX_DIR', 'CWEX']

import numpy as np
import pandas as pd
import geopandas as gpd

from netCDF4 import Dataset
from matplotlib import pyplot as plt
from matplotlib import colors as mcolors
from matplotlib import dates as mdates
from matplotlib_scalebar.scalebar import ScaleBar

import os
import pathlib
import warnings
import zipfile
from typing import Literal, Iterator, Tuple, Callable

from eddy.util import smallest_file, var_metadata, average_over_time, standardise_df
from eddy.wind import WindProfile, get_profile, anchored_direction
from eddy.wind.data import get_dataset, wind_at_points, DATASETS, ERA5
from eddy.flux._flux import CovarianceAccumulator, WakeCandidates, in_wake, wake_half_angle
from eddy.flux._flux import block_statistics, ssitc_flag, surface_fluxes, despike as despike_samples
from eddy.flux._fluxmet import (RESOLUTIONS, HH_COLUMNS, resolution_code, aggregate, sw_in_pot, night_flag,
                                era_halfhourly, debias_era, fill_from_era, timestamp_codes)
from eddy.flux.data import FLUX_DIR

NCAR_DIR = FLUX_DIR / 'NCAR'
CWEX_DIR = NCAR_DIR / 'CWEX'

_dirs = [FLUX_DIR, NCAR_DIR, CWEX_DIR]
for _dir in _dirs:
    if not _dir.exists():
        os.makedirs(_dir)


class CWEX:
    '''
    Object to handle and process data from the Crop Wind Energy Experiment (CWEX) 2011.

    Attributes
    ----------
    dir_path : pathlib.Path
        The directory containing the CWEX netCDF files.
    files : tuple of pathlib.Path
        The netCDF files in time order.
    file_start_times : np.ndarray
        The first timestamp covered by each file.
    file_end_times : np.ndarray
        The end of each file's coverage.
    file_duration : np.timedelta64
        The nominal length of one file.
    stations : tuple of str
        The station names.
    n_stations : int
        The number of stations.
    n_samples : int
        Number of samples per record. Note this only applies to variables with multiple samples (those taken by the sonic anemometers).
    variables : tuple of str
        The names of the data variables (excluding dimensions).
    start_time, end_time : np.datetime64
        Time bounds of the data.
    metadata : dict
        Dimensions, shape, dtype and attributes for all variables.
    time : np.ndarray
        The full time axis.
    towers : gpd.GeoDataFrame
        The four tower locations (latitude, longitude, altitude).
    turbines : gpd.GeoDataFrame
        The wind turbine locations.
    locations : gpd.GeoDataFrame
        Towers and turbines together, with a `type` column distinguishing them.
    plotting_crs : pyproj.CRS
        The CRS used for site maps - the site's UTM zone, so distances are true metres.
    sonic_height_m, vane_height_m : float
        Measurement heights of the two wind instruments.
    turbine_hub_height_m, turbine_rotor_diameter_m : float
        Turbine geometry, so the rotor spans the hub height plus or minus half the diameter.
    utc_offset_h : float
        Hours from UTC to local standard time, used for the `fluxmet` timestamps.
    canopy_height_m, displacement_height_m : float
        Maize canopy height and the zero-plane displacement derived from it, used when
        extrapolating wind through the surface layer.

    Methods
    -------
    timeseries(var_name, ...)
        Read a timeseries variable from the files - either the full time series or a window.
    time_axis(...)
        The time values for a window.
    fluxmet(time_resolution, ...)
        Flux and meteorological data in the format of `FLUXNETSite.fluxmet`, one table per station.
    tke(...)
        Estimated turbulent kinetic energy from the sonic anemometer components.
    wind(...)
        Horizontal wind direction and speed for a measurement set.
    turbine_wind(turbine, ...)
        Estimated wind direction and speed at a turbine, from the towers or from reanalysis.
    wake_candidates(turbine, ...)
        Periods in which towers may lie in a turbine wake, as a `WakeCandidates` mask.
    download_reanalysis(dataset, ...)
        Download the reanalysis wind at the turbines and towers for the whole experiment.
    plot_windrose(station, ...)
        Plot a windrose for a given station.
    plot_wake_candidates(station, ...)
        Plot a station's wind as a polar scatter, highlighting the wake candidates and their speeds.
    plot_tke(station, ...)
        Plot the turbulent kinetic energy for a given station.
    plot_site(time, ...)
        Map the towers and turbines, with a downwind arrow from each tower.
    plot_wake_geometry(direction, ...)
        Map the wake wedges assumed by `wake_candidates` for a given wind direction.
    downwind_components(direction, ...)
        Convert a meteorological wind direction into downwind map components.
    speed_colourmap(...)
        The discrete colourmap used for the wind roses.
    '''

    _FILE_GLOB = 'cwex_*.nc'
    _FILENAME_TIME_FORMAT = '%Y%m%d%H'
    _TURBINE_KML = 'cwex_turbines.kml'
    _DEFAULT_FILE_DURATION = np.timedelta64(4, 'h')
    _WIND_INSTRUMENTS = ('sonic-anemometer', 'weather-vane')  # not flute
    _instrument_aliases = {
        'sonic-anemometer': 'sonic-anemometer',
        'sonic': 'sonic-anemometer',
        'weather-vane': 'weather-vane',
        'vane': 'weather-vane',
    }

    turbine_hub_height_m = 80.0 
    turbine_rotor_diameter_m = 74.0 

    sonic_height_m = 4.5
    vane_height_m = 10.0
    utc_offset_h = -6.0  # local standard time (CST)
    canopy_height_m = 2.5  # mature maize; the crop grew from ~1 m in late June to ~2.7 m by August
    displacement_height_m = 1.7  # 0.67 * canopy height

    def __init__(self, dir_path: str|pathlib.Path = CWEX_DIR):
        '''
        Create a CWEX object.

        Parameters
        ----------
        dir_path : str or pathlib.Path, optional
            The directory holding the CWEX netCDF files. Defaults to `CWEX_DIR`.
        '''
        self.dir_path = pathlib.Path(dir_path)
        if not self.dir_path.is_dir():
            raise FileNotFoundError(f"CWEX directory does not exist: {self.dir_path}")

        self.files = tuple(sorted(self.dir_path.glob(self._FILE_GLOB)))
        if not self.files:
            raise FileNotFoundError(f"No files matching '{self._FILE_GLOB}' found in {self.dir_path}.")

        self.file_start_times = np.array(
            [self._filename_start_time(f) for f in self.files], dtype='datetime64[ns]'
        )

        # nominal file length, from the most common spacing between files
        if len(self.file_start_times) > 1:
            gaps = np.diff(self.file_start_times)
            values, counts = np.unique(gaps, return_counts=True)
            self.file_duration = values[np.argmax(counts)]
        else:
            self.file_duration = self._DEFAULT_FILE_DURATION

        # a file runs until the next one starts; the last runs for one nominal duration
        self.file_end_times = np.append(
            self.file_start_times[1:], self.file_start_times[-1] + self.file_duration
        )

        with Dataset(smallest_file(self.dir_path, self._FILE_GLOB)) as ds:
            self.stations = tuple(
                b''.join(row.compressed()).decode().upper() for row in ds['station'][:]
            )
            self.n_stations = ds.dimensions['station'].size
            self.n_samples = ds.dimensions['sample'].size
            self.variables = tuple(v for v in ds.variables if v not in ds.dimensions)
            self.timeseries_vars = tuple(v for v in self.variables if 'time' in ds.variables[v].dimensions)
            self._var_dims = {v: ds.variables[v].dimensions for v in ds.variables}

        self._time = None  # will store cached time values
        self._plotting_crs = None  # will store the cached site CRS

    @classmethod
    def from_dir(cls, dir_path: str|pathlib.Path) -> 'CWEX':
        '''
        Create a CWEX object from a directory of netCDF files.

        Parameters
        ----------
        dir_path : str or pathlib.Path
            The directory holding the CWEX netCDF files.

        Returns
        -------
        CWEX
        '''
        return cls(dir_path)

    def refresh(self) -> 'CWEX':
        '''Re-scan the directory and clear the cached time axis. Returns self.'''
        self.__init__(self.dir_path)
        return self

    def _filename_start_time(self, file_path: pathlib.Path) -> np.datetime64:
        '''The first timestamp covered by a file.'''
        date_str, hr_str = file_path.stem.split('_')[1], file_path.stem.split('_')[2]
        return pd.to_datetime(date_str + hr_str, format=self._FILENAME_TIME_FORMAT).to_datetime64()

    @property
    def n_files(self) -> int:
        '''The number of netCDF files in the directory.'''
        return len(self.files)

    @property
    def start_time(self) -> np.datetime64:
        '''Minimum measurement time in the dataset.'''
        return self.file_start_times[0]

    @property
    def end_time(self) -> np.datetime64:
        '''Maximum measurement time in the dataset.'''
        return self.file_end_times[-1]

    @property
    def metadata(self) -> dict:
        '''Dimensions, shape, dtype and attributes for every variable in the dataset.'''
        with Dataset(smallest_file(self.dir_path, self._FILE_GLOB)) as ds:
            return var_metadata(ds, var_name=None)

    @property
    def time(self) -> np.ndarray:
        '''
        The full time axis. Cached after first call to reduce number of file reads - use `refresh()` to remove from memory.
        '''
        if self._time is None:
            self._time = self.time_axis()
        return self._time

    @property
    def plotting_crs(self):
        '''
        The CRS used for site maps - the local UTM zone, so that distances, arrow lengths and the
        scale bar are all in true metres.

        Neither of the package-wide CRSs is suitable here. `BASE_CRS` (Web Mercator), which every
        `@standardise_df` loader reprojects to, overstates distance by a factor of 1.34 at this
        site's latitude. `PLOTTING_CRS` is geographic, in degrees, and exists for folium.

        Cached after the first call, and cleared by `refresh()`.
        '''
        if self._plotting_crs is None:
            self._plotting_crs = self.locations.estimate_utm_crs()
        return self._plotting_crs

    @plotting_crs.setter
    def plotting_crs(self, crs):
        self._plotting_crs = crs

    # --- station handling -------------------------------------------------------------------

    def _station_index(self, station: int|str) -> int|slice:
        '''
        Resolve a station name, 1-based index or 'all' to an index into the station dimension.

        Parameters
        ----------
        station : int or str
            A station name (e.g. 'NCAR1', case-insensitive), a 1-based index, or 'all'.

        Returns
        -------
        int or slice
        '''
        if isinstance(station, str):
            if station.lower() == 'all':
                return slice(None)
            if station.upper() not in self.stations:
                raise ValueError(f"Invalid station '{station}'. Must be one of {self.stations}, or 'all'.")
            return self.stations.index(station.upper())

        if isinstance(station, (int, np.integer)):
            if not 1 <= station <= self.n_stations:
                raise IndexError(f"Station index {station} is out of bounds - CWEX11 has {self.n_stations} stations (valid range: 1-{self.n_stations}).")
            return int(station) - 1  # station indices are 1-based

        raise TypeError(f"station must be an int or str, got {type(station)}.")

    def _station_label(self, station: int|str) -> str:
        '''The name of a single station, for titles and labels.'''
        index = self._station_index(station)
        if isinstance(index, slice):
            raise ValueError("A single station is required here, not 'all'.")
        return self.stations[index]

    def _sample_axis(
            self, var_name: str, *,
            sample: int|Literal['all'] = 'all',
            station: int|str = 'all'
    ) -> int|None:
        '''
        The position of the sample axis in the array `timeseries` would return, or None if there
        is no sample axis. Selecting a single sample or station drops that axis, so the position
        cannot be inferred from the number of dimensions alone.

        Parameters
        ----------
        var_name : str
            The variable that would be read.
        sample : int or 'all', optional
            The sample selection that would be passed to `timeseries`.
        station : int or str, optional
            The station selection that would be passed to `timeseries`.

        Returns
        -------
        int or None
        '''
        axes = self._kept_axes(var_name, sample=sample, station=station)
        return axes.index('sample') if 'sample' in axes else None

    def _kept_axes(
            self, var_name: str, *,
            sample: int|Literal['all'] = 'all',
            station: int|str = 'all'
    ) -> list[str]:
        '''The dimension names of the array `timeseries` would return, in order.'''
        keeps_sample = isinstance(sample, str) and sample.lower() == 'all'
        keeps_station = isinstance(station, str) and station.lower() == 'all'

        return [
            dim for dim in self._var_dims[var_name]
            if dim == 'time'
            or (dim == 'sample' and keeps_sample)
            or (dim == 'station' and keeps_station)
        ]

    @staticmethod
    def _flatten_samples(values: np.ndarray, sample_axis: int) -> np.ndarray:
        '''
        Fold the sample axis into the time axis, so each sample becomes its own observation.

        Parameters
        ----------
        values : np.ndarray
            An array whose sample axis directly follows its time axis.
        sample_axis : int
            The position of the sample axis.

        Returns
        -------
        np.ndarray
            The array with its time and sample axes merged into one leading axis.
        '''
        if sample_axis != 1:
            raise ValueError(f"Expected the sample axis to follow the time axis, but found it at axis {sample_axis}.")
        return values.reshape(-1, *values.shape[2:])

    # --- reading ----------------------------------------------------------------------------

    def file_timeseries(
            self,
            ds: Dataset,
            var_name: str,
            *,
            sample: int|Literal['all'] = 'all',
            station: int|str = 'all',
            return_type: Literal['masked_array', 'data_with_nan', 'mask'] = 'data_with_nan'
    ) -> np.ndarray:
        '''
        Read a variable from an open netCDF file.

        Parameters
        ----------
        ds : netCDF4.Dataset
            The open dataset to read from.
        var_name : str
            The variable to extract. Must have a 'time' dimension.
        sample : int or 'all', optional
            The sample index to extract, or 'all' (default) for every sample.
        station : int or str, optional
            A station name, a 1-based index, or 'all' (default).
        return_type : {'masked_array', 'data_with_nan', 'mask'}, optional
            Whether to return the masked array, the data with missing values as NaN (default),
            or the missing-value mask itself.

        Returns
        -------
        np.ndarray
        '''
        if var_name in ds.dimensions:
            raise ValueError(f"Variable name '{var_name}' is a dimension in the dataset, not a variable.")
        if var_name not in ds.variables:
            raise ValueError(f"Variable name '{var_name}' not found in dataset variables: {list(ds.variables.keys() - ds.dimensions.keys())}.")
        if 'time' not in ds.variables[var_name].dimensions:
            raise ValueError(f"Cannot make a timeseries for variable '{var_name}' because it does not have a 'time' dimension. Its dimensions are: {ds.variables[var_name].dimensions}.")

        return_type = return_type.lower()
        if return_type not in ['masked_array', 'data_with_nan', 'mask']:
            raise ValueError(f"Invalid return_type '{return_type}'. Must be one of 'masked_array', 'data_with_nan', or 'mask'.")

        station_index = self._station_index(station)

        if isinstance(sample, str):
            if sample.lower() != 'all':
                raise ValueError(f"Invalid sample '{sample}'. Must be an int or 'all'.")
            sample = slice(None)
        elif not 0 <= sample < ds.dimensions['sample'].size:
            raise IndexError(f"Sample index {sample} is out of bounds for dimension 'sample' with size {ds.dimensions['sample'].size}.")

        # build the indexer in the variable's own dimension order
        indexers = []
        for dim in ds.variables[var_name].dimensions:
            if dim == 'time':
                indexers.append(slice(None))
            elif dim == 'station':
                indexers.append(station_index)
            elif dim == 'sample':
                indexers.append(sample)

        values = ds[var_name][tuple(indexers)]

        if return_type == 'masked_array':
            return values
        if return_type == 'mask':
            # getmaskarray, not .mask, which collapses to a scalar False when nothing is masked
            return np.ma.getmaskarray(values)
        return values.filled(np.nan)

    def _relevant_files(
            self, t_min: np.datetime64|None, t_max: np.datetime64|None
    ) -> Iterator[tuple[pathlib.Path, np.datetime64, bool]]:
        '''
        Walk the files overlapping a time window.

        Yields
        ------
        tuple of (pathlib.Path, np.datetime64, bool)
            Each relevant file, its start time, and whether it needs slicing because the window
            cuts through it.
        '''
        for file_path, file_start, file_end in zip(self.files, self.file_start_times, self.file_end_times):
            if t_min is not None and t_min > file_end:
                continue  # window starts after this file ends - not there yet
            if t_max is not None and t_max < file_start:
                break  # window ended before this file starts - done
            whole_file = ((t_min is None or t_min <= file_start)
                          and (t_max is None or file_end <= t_max))
            yield file_path, file_start, not whole_file

    @staticmethod
    def _file_times(ds: Dataset, file_start: np.datetime64) -> np.ndarray:
        '''Reconstruct a file's timestamps from its offsets. [ms] because some are half-seconds.'''
        return file_start + (ds['time'][:] * 1000).astype('timedelta64[ms]')

    @staticmethod
    def _window_mask(times: np.ndarray, t_min: np.datetime64|None, t_max: np.datetime64|None) -> np.ndarray:
        '''A boolean mask selecting the timestamps inside a window.'''
        mask = np.ones(times.shape, dtype=bool)
        if t_min is not None:
            mask &= times >= t_min
        if t_max is not None:
            mask &= times <= t_max
        return mask

    def _iter_chunks(
            self,
            var_name: str|None,
            *,
            sample: int|Literal['all'] = 'all',
            station: int|str = 'all',
            return_type: Literal['masked_array', 'data_with_nan', 'mask'] = 'data_with_nan',
            t_min: np.datetime64|None = None,
            t_max: np.datetime64|None = None,
            need_time: bool = False
    ) -> Iterator[tuple[np.ndarray|None, np.ndarray|None]]:
        '''Walk the relevant files, yielding one (time, values) chunk per file. `var_name=None` gives a time-only pass.'''
        for file_path, file_start, needs_slicing in self._relevant_files(t_min, t_max):
            with Dataset(file_path) as ds:
                times = self._file_times(ds, file_start) if (need_time or needs_slicing) else None
                values = None
                if var_name is not None:
                    values = self.file_timeseries(
                        ds, var_name, sample=sample, station=station, return_type=return_type
                    )

                if needs_slicing:
                    mask = self._window_mask(times, t_min, t_max)
                    times = times[mask]
                    if values is not None:
                        values = values[mask]

                yield (times if need_time else None), values

    @staticmethod
    def _concat(chunks: list, return_type: str) -> np.ndarray:
        '''Join per-file chunks. Masked arrays need np.ma.concatenate to keep the mask.'''
        if not chunks:
            return np.array([], dtype=np.float32)
        concatenate = np.ma.concatenate if return_type == 'masked_array' else np.concatenate
        return concatenate(chunks, axis=0)

    def _resolve_wake(
            self, wake_candidates: bool|WakeCandidates|None, *,
            station: int|str,
            t_min: np.datetime64|None,
            t_max: np.datetime64|None
    ) -> WakeCandidates|None:
        '''
        Turn a `wake_candidates` argument into a mask: None for False, the default detection over
        the given station and window for True, or the object itself after checking it covers `station`.
        '''
        if wake_candidates is None or wake_candidates is False:
            return None
        if wake_candidates is True:
            return self.wake_candidates(station=station, t_min=t_min, t_max=t_max)
        if not isinstance(wake_candidates, WakeCandidates):
            raise TypeError(f"wake_candidates must be a bool or a WakeCandidates object, got {type(wake_candidates)}.")

        index = self._station_index(station)
        if isinstance(index, slice):
            if tuple(wake_candidates.stations) != self.stations:
                raise ValueError(f"station='all' needs wake candidates for every station {self.stations}, but these cover {wake_candidates.stations}.")
        elif self.stations[index] not in wake_candidates.stations:
            raise ValueError(f"Station '{self.stations[index]}' is not covered by these wake candidates, which cover {wake_candidates.stations}.")
        return wake_candidates

    def _apply_wake(
            self, values: np.ndarray, times: np.ndarray, wake: WakeCandidates, *,
            axes: list[str],
            station: int|str
    ) -> np.ndarray:
        '''
        Set values outside the wake candidate periods to NaN (or mask them, for masked arrays).

        Parameters
        ----------
        values : np.ndarray
            Values with a leading time axis matching `times`.
        times : np.ndarray
            The timestamp of each row of `values`.
        wake : WakeCandidates
            The candidate periods.
        axes : list of str
            The dimension names of `values`, e.g. ['time', 'sample', 'station'].
        station : int or str
            The station selection `values` was read with.

        Returns
        -------
        np.ndarray
        '''
        index = self._station_index(station)
        mask = wake.at(times, station='all' if isinstance(index, slice) else self.stations[index])

        if mask.ndim == 2 and 'station' not in axes:
            raise ValueError("Wake candidates for several stations cannot be applied to a variable without a station axis.")
        mask = mask.reshape([
            len(times) if dim == 'time' else (mask.shape[1] if dim == 'station' and mask.ndim == 2 else 1)
            for dim in axes
        ])

        if np.ma.isMaskedArray(values):
            return np.ma.masked_where(~np.broadcast_to(mask, values.shape), values)
        return np.where(mask, values, np.nan)

    def timeseries(
            self,
            var_name: str,
            *,
            sample: int|Literal['all'] = 'all',
            station: int|str = 'all',
            return_type: Literal['masked_array', 'data_with_nan', 'mask'] = 'data_with_nan',
            return_time: bool = False,
            t_min: np.datetime64|None = None,
            t_max: np.datetime64|None = None,
            time_averaging: str|np.timedelta64|None = None,
            wake_candidates: bool|WakeCandidates = False
    ) -> np.ndarray|tuple[np.ndarray, np.ndarray]:
        '''
        Read one a time series from all relevant files. Can be optionally indexed by sample and station, and sliced to a time window.
        Can also average over fixed-length time bins, and be restricted to periods of likely turbine wakes.

        Parameters
        ----------
        var_name : str
            The variable to extract.
        sample : int or 'all', optional
            The sample index to extract, or 'all' (default).
        station : int or str, optional
            A station name, a 1-based index, or 'all' (default).
        return_type : {'masked_array', 'data_with_nan', 'mask'}, optional
            Whether to return the masked array, the data with missing values as NaN (default),
            or the missing-value mask itself.
        return_time : bool, optional
            If True, also return the timestamps. Defaults to False.
        t_min, t_max : np.datetime64 or None, optional
            Bounds on the timestamps to include. If None (default), no bound is applied.
        time_averaging : str or np.timedelta64 or None, optional
            If given, average over fixed-length time bins, e.g. '30m'. Bins are anchored on the
            Unix epoch, so '30m' bins start on the hour and half hour. Only the time axis is
            reduced; sample and station axes are kept. Not supported with return_type='mask'.
        wake_candidates : bool or WakeCandidates, optional
            If True, values outside the periods returned by `wake_candidates()` (with its defaults,
            over the same station and window) become NaN, or masked for return_type='masked_array'.
            A `WakeCandidates` object applies its own periods instead. Applied before
            `time_averaging`. Not supported with return_type='mask'. Defaults to False.

        Returns
        -------
        np.ndarray, or (np.ndarray, np.ndarray)
            The values, preceded by the timestamps if `return_time` is True.
        '''
        if t_min is not None and not isinstance(t_min, np.datetime64):
            raise TypeError(f"t_min must be a numpy.datetime64 object or None, got {type(t_min)}.")
        if t_max is not None and not isinstance(t_max, np.datetime64):
            raise TypeError(f"t_max must be a numpy.datetime64 object or None, got {type(t_max)}.")
        if t_min is not None and t_max is not None and t_min >= t_max:
            raise ValueError(f"t_min ({t_min}) must be less than t_max ({t_max}).")
        if time_averaging is not None and return_type.lower() == 'mask':
            raise ValueError("time_averaging is not supported with return_type='mask'.")
        if wake_candidates is not False and return_type.lower() == 'mask':
            raise ValueError("wake_candidates is not supported with return_type='mask'.")

        wake = self._resolve_wake(wake_candidates, station=station, t_min=t_min, t_max=t_max)

        # times are needed to return them, to slice a partial file, to build averaging bins, or to apply a wake mask
        need_time = return_time or time_averaging is not None or wake is not None

        time_chunks, var_chunks = [], []
        for times, values in self._iter_chunks(
            var_name, sample=sample, station=station, return_type=return_type,
            t_min=t_min, t_max=t_max, need_time=need_time
        ):
            if need_time:
                time_chunks.append(times)
            var_chunks.append(values)

        out_var = self._concat(var_chunks, return_type.lower())
        out_time = np.ma.getdata(np.concatenate(time_chunks, axis=0)) if need_time and time_chunks else None

        if wake is not None and out_var.size:
            out_var = self._apply_wake(
                out_var, out_time, wake,
                axes=self._kept_axes(var_name, sample=sample, station=station), station=station
            )

        if time_averaging is not None and out_var.size:
            out_time, out_var = average_over_time(out_time, out_var, time_averaging)

        if return_time:
            return out_time, out_var
        return out_var

    def time_axis(
            self, *,
            t_min: np.datetime64|None = None,
            t_max: np.datetime64|None = None,
            time_averaging: str|np.timedelta64|None = None
    ) -> np.ndarray:
        '''
        The time axis for a window, without reading a data variable.

        Parameters
        ----------
        t_min, t_max : np.datetime64 or None, optional
            Bounds on the timestamps to include.
        time_averaging : str or np.timedelta64 or None, optional
            If given, return the start of each averaging bin rather than every timestamp.

        Returns
        -------
        np.ndarray
        '''
        chunks = [times for times, _ in self._iter_chunks(None, t_min=t_min, t_max=t_max, need_time=True)]
        if not chunks:
            return np.array([], dtype='datetime64[ns]')

        times = np.ma.getdata(np.concatenate(chunks, axis=0))
        if time_averaging is not None:
            times, _ = average_over_time(times, times.astype('int64').astype(np.float64), time_averaging)
        return times

    def fluxmet(
            self,
            time_resolution: Literal['HH', 'DD', 'WW', 'MM', 'YY'] = 'HH',
            *,
            station: int|str = 'all',
            t_min: np.datetime64|None = None,
            t_max: np.datetime64|None = None,
            extended: bool = False,
            ssitc_filter: bool = True,
            despike: Literal['mad', 'diag']|None = 'mad',
            era_debias: Literal['linear']|Callable|None = 'linear',
            derived_quantities: dict[str, Callable[[pd.DataFrame], pd.Series]]|None = None,
            agg_funcs: dict[str, tuple[str, str|Callable]]|None = None,
            force: bool = False
        ) -> dict[str, pd.DataFrame]:
        '''
        Load the flux and meteorological data of each station in the format of `FLUXNETSite.fluxmet`,
        computed from the sonic anemometer and gas analyser data. 
        Returns dataframes whose columns are a subset of those in the FLUXNET data, plus 
        additional columns from `extended`, `derived_quantities` and `agg_funcs`.

        Parameters
        ----------
        time_resolution : {'HH', 'DD', 'WW', 'MM', 'YY'}, optional
            The resolution, as a FLUXNET code or its pandas frequency (e.g. '30min'). Defaults to 'HH'.
        station : int or str, optional
            The station to return data for, either as a 1-based index or station name. If 'all' (default),
            returns data for every station.
        t_min, t_max : np.datetime64 or None, optional
            Bounds on the half-hours to include in UTC. If None (default), no bounds are applied.
        extended : bool, optional
            If True, add columns that FLUXNET does not provide: TAU, U_SIGMA, V_SIGMA, W_SIGMA, T_SONIC,
            T_SONIC_SIGMA, MO_LENGTH, ZL, the H/LE/FC/TAU_SSITC_TEST flags, TKE, TI (U_SIGMA / WS),
            W_SKEW, W_KURT, U_SKEW, U_KURT, W_ITS (integral time scale of w, s) and WS_SHEAR_ALPHA
            (power-law exponent between the sonic anemometer and the 10 m vane). Defaults to False.
        ssitc_filter : bool, optional
            If True (default), apply the steady-state and integral turbulence filter: 
            H_F_MDS, LE_F_MDS and NEE_VUT_REF are set to NaN where their steady-state and
            integral turbulence flag (Mauder & Foken 2004) is 2.
        despike : {'mad', 'diag'} or None, optional
            How bad high-rate samples are removed before computing statistics: 'diag' removes samples
            flagged by the instrument diagnostics (and meteorological values outside physical limits),
            'mad' (default) also removes samples more than 6 robust standard deviations from the half-hour
            median. None keeps every sample.
        era_debias : 'linear', callable or None, optional
            The `method` passed to `eddy.flux.debias_era` for the *_ERA columns, fitted against each
            station's measurements of TA, VPD, PA and WS (SW_IN, LW_IN and P are passed without
            measurements). Defaults to 'linear'.
        derived_quantities : dict of str to callable, optional
            Extra sample-level columns, as {name: function}. Each function takes one station's samples
            as a DataFrame (the columns of `timeseries_vars` after despiking, with record-rate variables
            repeated to the sample rate, plus 'time' and 'TIMESTAMP') and returns a Series.
        agg_funcs : dict of str to tuple, optional
            Extra half-hourly columns, as {name: (column, function)}, passed to
            `DataFrame.groupby('TIMESTAMP').agg`. The columns may include `derived_quantities`. If None
            and `derived_quantities` is given, each derived quantity is averaged.
        force : bool, optional
            If True, recompute the stored half-hourly statistics. Defaults to False.

        Returns
        -------
        dict of str to pandas.DataFrame
            One table per station, keyed by station name.

        Notes
        -----
        Known differences from the FLUXNET (ONEFlux) files:

        - **Processing**: double rotation and block averaging over each half-hour, with the `despike`
          methods above. Sites use their own processing (often EddyPro, sometimes planar fit, linear
          detrending or the Vickers & Mahrt 1997 despiking).
        - **No spectral corrections**: Sites usually apply spectral corrections (Moncrieff 1997, Massman 2000), which
          typically raises H, LE and NEE by a few to 15 % for open-path systems.
        - **Missing gas analysers**: Only NCAR1 and NCAR3 have a gas analyser. At NCAR2 and NCAR4, LE_F_MDS, CO2_F_MDS and
          NEE_VUT_REF are NaN, and H_F_MDS is the buoyancy flux (no humidity correction).
        - **NEE_VUT_REF**: NEE_VUT_REF is the WPL-corrected CO2 flux, with no storage term and no u* filtering. FLUXNET's
          measured NEE has had low-u* half-hours removed.
        - **_F_MDS Gap-filling**: `_F_MDS` columns are measured values only (QC 0) or NaN. FLUXNET gap-fills them with MDS.
        - **Heights**: TA, RH, VPD and PA come from the 2 m sensors, below the sonic anemometers (4.5 m).
        - **CO2_F_MDS**: CO2_F_MDS is the dry-air mole fraction from the open-path gas analyser's density.
        - **ERA5**: `_ERA` columns come from the nearest ERA5 grid cell, interpolated to half-hours as FLUXNET does
          (checked against DE-RuC, July 2018: correlation 1.000 for TA, VPD, PA, WS, LW_IN and P, 0.996
          for SW_IN). FLUXNET's are one hour later than ERA5's own timing; CWEX keeps ERA5's timing until
          it is known whether the offset is a ONEFlux convention or a summer-time (DST) shift.
        - **Debiasing**: The 'linear' debiasing is fitted on the experiment's two months only; FLUXNET fits each site's
          whole record. SW_IN, LW_IN and P have no measurements to fit against, so `SW_IN_F`, `LW_IN_F`
          and `P_F` are raw ERA5 (QC 2).
        - **Potential incoming shortwave radiation**: SW_IN_POT is within about 3 W m-2 (RMS) of FLUXNET's, and NIGHT agrees for 99.96 % of half-hours.
        - **Partial days**: At coarser resolutions, days cut short by `t_min`, `t_max` or the ends of the experiment use only
          the half-hours present. This affects their means, `_QC` fractions, NIGHT_D and P totals.
        '''
        code = resolution_code(time_resolution)
        for name, bound in (('t_min', t_min), ('t_max', t_max)):
            if bound is not None and not isinstance(bound, np.datetime64):
                raise TypeError(f"{name} must be a numpy.datetime64 object or None, got {type(bound)}.")
        index = self._station_index(station)
        labels = list(self.stations) if isinstance(index, slice) else [self.stations[index]]

        core = self._fluxmet_core(despike=despike, force=force)
        towers = self.towers.to_crs('EPSG:4326')
        window = None if t_min is None and t_max is None else self._fluxmet_window(t_min, t_max)
        extras = None
        if derived_quantities or agg_funcs:
            extras = self._fluxmet_extras(derived_quantities, agg_funcs, despike=despike, labels=labels,
                                          t_min=t_min, t_max=t_max)

        out = {}
        for label in labels:
            df = core[label].copy()
            if ssitc_filter:
                for flux, flag in (('H_F_MDS', 'H_SSITC_TEST'), ('LE_F_MDS', 'LE_SSITC_TEST'), ('NEE_VUT_REF', 'FC_SSITC_TEST')):
                    discard = df[flag] == 2
                    df.loc[discard, [flux, f'{flux}_QC']] = np.nan

            lat, lon = float(towers.loc[label].geometry.y), float(towers.loc[label].geometry.x)
            df = self._fluxmet_add_era(df, lat=lat, lon=lon, method=era_debias)
            start = df['TIMESTAMP'].dt.start_time
            df.insert(df.columns.get_loc('SW_IN_ERA'), 'SW_IN_POT', sw_in_pot(start, lat, lon, self.utc_offset_h))
            df['NIGHT'] = night_flag(df['SW_IN_POT'])

            if window is not None:
                df = df[window(df['TIMESTAMP'])]
            columns = [c for c in HH_COLUMNS if c in df.columns]
            if extended:
                columns += list(self._EXTENDED_COLUMNS)
            df = df[columns]
            if extras is not None:
                df = df.join(extras[label], on='TIMESTAMP')

            out[label] = aggregate(df.reset_index(drop=True), code)
        return out

    _EXTENDED_COLUMNS = (
        'TAU', 'U_SIGMA', 'V_SIGMA', 'W_SIGMA', 'T_SONIC', 'T_SONIC_SIGMA', 'MO_LENGTH', 'ZL',
        'H_SSITC_TEST', 'LE_SSITC_TEST', 'FC_SSITC_TEST', 'TAU_SSITC_TEST',
        'TKE', 'TI', 'W_SKEW', 'W_KURT', 'U_SKEW', 'U_KURT', 'W_ITS', 'WS_SHEAR_ALPHA',
    )
    _BLOCK = np.timedelta64(30, 'm')
    _PLAUSIBLE = {'T_2m': (-40, 50), 'T_10m': (-40, 50), 'RH_2m': (0, 105), 'RH_10m': (0, 105),
                  'P_2m': (800, 1100), 'U_10m': (-50, 50), 'V_10m': (-50, 50)}

    def _fluxmet_window(self, t_min: np.datetime64|None, t_max: np.datetime64|None) -> Callable:
        '''A function selecting the half-hours (a `TIMESTAMP` column in local standard time) whose UTC start lies in a window.'''
        offset = pd.Timedelta(hours=self.utc_offset_h)

        def select(timestamp: pd.Series) -> pd.Series:
            start = timestamp.dt.start_time - offset
            keep = pd.Series(True, index=timestamp.index)
            if t_min is not None:
                keep &= start >= pd.Timestamp(t_min)
            if t_max is not None:
                keep &= start <= pd.Timestamp(t_max)
            return keep
        return select

    def _fluxmet_blocks(self, despike: str|None, *, t_min=None, t_max=None) -> Iterator[tuple[np.ndarray, dict]]:
        '''
        Walk the files, yielding the UTC start of each half-hour in a file and the file's variables
        arranged as (n_blocks, n_records, ...) for record-rate variables or (n_blocks, n_samples, n_stations)
        for sample-rate variables, with bad samples removed as `fluxmet` describes for `despike`.
        '''
        records_per_block = int(self._BLOCK / np.timedelta64(1, 's'))
        records_per_file = int(self.file_duration / np.timedelta64(1, 's'))
        n_blocks = records_per_file // records_per_block
        sample_vars = [v for v in self.timeseries_vars if 'sample' in self._var_dims[v]]
        record_vars = [v for v in self.timeseries_vars if 'sample' not in self._var_dims[v]]

        for file_path, file_start in zip(self.files, self.file_start_times):
            block_starts = file_start + np.arange(n_blocks) * self._BLOCK
            if t_min is not None and block_starts[-1] < t_min or t_max is not None and block_starts[0] > t_max:
                continue
            with Dataset(file_path) as ds:
                slot = ((self._file_times(ds, file_start) - file_start) // np.timedelta64(1, 's')).astype(np.int64)
                inside = (slot >= 0) & (slot < records_per_file)
                arrays = {}
                for name in sample_vars + record_vars:
                    values = self.file_timeseries(ds, name, return_type='data_with_nan').astype(np.float64)
                    dense = np.full((records_per_file,) + values.shape[1:], np.nan)
                    dense[slot[inside]] = values[inside]
                    if name in sample_vars:
                        arrays[name] = dense.reshape(n_blocks, records_per_block * self.n_samples, self.n_stations)
                    else:
                        arrays[name] = dense.reshape(n_blocks, records_per_block, self.n_stations)

            diag, lidiag = arrays['diagbits_4_5m'], arrays['lidiag_4_5m']
            sonic_bad = np.isfinite(diag) & (diag != 0)
            gas_bad = sonic_bad | (np.isfinite(lidiag) & ((np.nan_to_num(lidiag).astype(np.int64) & 0xF0) != 0xF0))
            for name in ('u_4_5m', 'v_4_5m', 'w_4_5m', 'tc_4_5m'):
                arrays[name] = despike_samples(arrays[name], despike, bad=sonic_bad)
            for name in ('h2o_4_5m', 'co2_4_5m'):
                arrays[name] = despike_samples(arrays[name], despike, bad=gas_bad)
            for name, (low, high) in self._PLAUSIBLE.items():
                values = arrays[name]
                arrays[name] = despike_samples(values, despike, bad=(values < low) | (values > high))
            yield block_starts, arrays

    def _fluxmet_core(self, *, despike: str|None, force: bool = False) -> dict[str, pd.DataFrame]:
        '''
        The half-hourly statistics of each station over the whole experiment, before the SSITC filter
        and the reanalysis columns, stored as one CSV per station in `dir_path / 'fluxmet'`.
        '''
        path = self.dir_path / 'fluxmet' / f'cwex_fluxmet_HH_{despike or "none"}.zip'
        if path.exists() and not force:
            with zipfile.ZipFile(path) as zf:
                tables = {label: pd.read_csv(zf.open(f'{label}.csv')) for label in self.stations}
            for df in tables.values():
                df['TIMESTAMP'] = pd.to_datetime(df['TIMESTAMP'].astype(str), format='%Y%m%d%H%M').dt.to_period(RESOLUTIONS['HH'])
            return tables

        lat = float(self.towers.to_crs('EPSG:4326').geometry.y.mean())
        z = self.sonic_height_m - self.displacement_height_m
        log_heights = np.log((self.vane_height_m - self.displacement_height_m) / z)
        rows = {label: [] for label in self.stations}

        for block_starts, a in self._fluxmet_blocks(despike):
            stats = block_statistics(
                a['u_4_5m'], a['v_4_5m'], a['w_4_5m'], a['tc_4_5m'],
                {'h2o': a['h2o_4_5m'], 'co2': a['co2_4_5m']},
                sample_interval_s=1.0 / self.n_samples,
            )
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)  # empty blocks
                ta, rh, pa = (np.nanmean(a[v], axis=1) for v in ('T_2m', 'RH_2m', 'P_2m'))
                ws_10 = np.hypot(np.nanmean(a['U_10m'], axis=1), np.nanmean(a['V_10m'], axis=1))
            pa = pa / 10.0
            es = 6.112 * np.exp(17.62 * ta / (243.12 + ta))
            e = es * rh / 100.0
            fluxes = surface_fluxes(stats, pressure_kpa=pa, vapour_pressure_hpa=e)

            sigma_w = np.sqrt(stats['w_var'])
            zl = z / fluxes['MO_LENGTH']
            flag = dict(sigma_w=sigma_w, u_star=fluxes['USTAR'], zl=zl, latitude=lat)
            with np.errstate(divide='ignore', invalid='ignore'):
                columns = {
                    'TA_F_MDS': ta, 'VPD_F_MDS': es - e, 'PA': pa,
                    'WS': stats['speed'], 'WD': stats['direction'], 'USTAR': fluxes['USTAR'], 'RH': rh,
                    'CO2_F_MDS': fluxes['CO2'], 'LE_F_MDS': fluxes['LE'], 'H_F_MDS': fluxes['H'],
                    'NEE_VUT_REF': fluxes['NEE'],
                    'TAU': fluxes['TAU'],
                    'U_SIGMA': np.sqrt(stats['u_var']), 'V_SIGMA': np.sqrt(stats['v_var']), 'W_SIGMA': sigma_w,
                    'T_SONIC': stats['ts_bar'], 'T_SONIC_SIGMA': np.sqrt(stats['ts_var']),
                    'MO_LENGTH': fluxes['MO_LENGTH'], 'ZL': zl,
                    'H_SSITC_TEST': ssitc_flag(stats['wts'], stats['wts_sub'], **flag),
                    'LE_SSITC_TEST': ssitc_flag(stats['wh2o'], stats['wh2o_sub'], **flag),
                    'FC_SSITC_TEST': ssitc_flag(stats['wco2'], stats['wco2_sub'], **flag),
                    'TAU_SSITC_TEST': ssitc_flag(stats['uw'], stats['uw_sub'], **flag),
                    'TKE': 0.5 * (stats['u_var'] + stats['v_var'] + stats['w_var']),
                    'TI': np.sqrt(stats['u_var']) / stats['speed'],
                    'W_SKEW': stats['w_skew'], 'W_KURT': stats['w_kurt'],
                    'U_SKEW': stats['u_skew'], 'U_KURT': stats['u_kurt'],
                    'W_ITS': stats['w_its'],
                    'WS_SHEAR_ALPHA': np.log(ws_10 / stats['speed']) / log_heights,
                }
            for i, label in enumerate(self.stations):
                block = pd.DataFrame({name: values[:, i] for name, values in columns.items()})
                block.insert(0, 'TIMESTAMP', block_starts)
                rows[label].append(block)

        offset = np.timedelta64(int(self.utc_offset_h * 60), 'm')
        tables = {}
        for label in self.stations:
            df = pd.concat(rows[label], ignore_index=True)
            df['TIMESTAMP'] = pd.DatetimeIndex(df['TIMESTAMP'].values + offset).to_period(RESOLUTIONS['HH'])
            full = pd.period_range(df['TIMESTAMP'].min(), df['TIMESTAMP'].max(), freq=RESOLUTIONS['HH'])
            df = df.set_index('TIMESTAMP').reindex(full).rename_axis('TIMESTAMP').reset_index()
            for name in ('TA_F_MDS', 'VPD_F_MDS', 'CO2_F_MDS', 'LE_F_MDS', 'H_F_MDS', 'NEE_VUT_REF'):
                df.insert(df.columns.get_loc(name) + 1, f'{name}_QC', np.where(df[name].notna(), 0.0, np.nan))
            tables[label] = df

        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            for label, df in tables.items():
                stored = df.assign(TIMESTAMP=timestamp_codes(df['TIMESTAMP']))
                zf.writestr(f'{label}.csv', stored.to_csv(index=False))
        return tables

    def _fluxmet_add_era(self, df: pd.DataFrame, *, lat: float, lon: float, method) -> pd.DataFrame:
        '''Add the *_ERA, *_F and *_F_QC columns to a station's half-hourly table.'''
        hourly = get_dataset('era5').surface_met(
            lat, lon, t_min=self.start_time, t_max=self.end_time
        )
        era = era_halfhourly(hourly, self.utc_offset_h).reindex(df['TIMESTAMP'])
        era.index = df.index
        measured = {'TA': 'TA_F_MDS', 'VPD': 'VPD_F_MDS', 'PA': 'PA', 'WS': 'WS', 'SW_IN': None, 'LW_IN': None, 'P': None}
        df = df.copy()
        for variable, column in measured.items():
            obs = df[column] if column is not None else None
            corrected = debias_era(era[f'{variable}_ERA'], obs, method=method, variable=variable, lat=lat, lon=lon)
            df[f'{variable}_ERA'] = corrected
            df[f'{variable}_F'], df[f'{variable}_F_QC'] = fill_from_era(obs, corrected)
        return df

    def _fluxmet_extras(
            self, derived_quantities: dict|None, agg_funcs: dict|None, *,
            despike: str|None, labels: list[str], t_min=None, t_max=None
    ) -> dict[str, pd.DataFrame]:
        '''The `derived_quantities` and `agg_funcs` columns of `fluxmet`, indexed by `TIMESTAMP`.'''
        derived_quantities = derived_quantities or {}
        if agg_funcs is None:
            agg_funcs = {name: (name, 'mean') for name in derived_quantities}
        offset = np.timedelta64(int(self.utc_offset_h * 60), 'm')
        sample_step = np.timedelta64(int(1000 / self.n_samples), 'ms')
        parts = {label: [] for label in labels}

        for block_starts, a in self._fluxmet_blocks(despike, t_min=t_min, t_max=t_max):
            n_blocks, n_records = a['T_2m'].shape[:2]
            record_times = (block_starts[:, None] + np.arange(n_records) * np.timedelta64(1, 's')).ravel()
            times = (record_times[:, None] + np.arange(self.n_samples) * sample_step).ravel()
            timestamp = pd.DatetimeIndex(np.repeat(block_starts + offset, n_records * self.n_samples)).to_period(RESOLUTIONS['HH'])
            for label in labels:
                i = self.stations.index(label)
                frame = {}
                for name, values in a.items():
                    column = values[..., i].reshape(n_blocks, -1)
                    if column.shape[1] == n_records:
                        column = np.repeat(column, self.n_samples, axis=1)
                    frame[name] = column.ravel()
                frame = pd.DataFrame(frame)
                frame['time'] = times
                frame['TIMESTAMP'] = timestamp
                for name, func in derived_quantities.items():
                    frame[name] = func(frame)
                parts[label].append(frame.groupby('TIMESTAMP').agg(**agg_funcs))

        return {label: pd.concat(frames) for label, frames in parts.items()}

    # --- derived quantities -----------------------------------------------------------------

    def tke(
            self, *,
            station: int|str = 'all',
            t_min: np.datetime64|None = None,
            t_max: np.datetime64|None = None,
            return_time: bool = False,
            wake_candidates: bool|WakeCandidates = False
    ) -> np.ndarray|tuple[np.ndarray, np.ndarray]:
        '''
        Timeseries of turbulent kinetic energy, 0.5 * (var(u) + var(v) + var(w)).
        Variances are taken across the per-second samples, so each record is 1s apart.

        Parameters
        ----------
        station : int or str, optional
            A station name, a 1-based index, or 'all' (default).
        t_min, t_max : np.datetime64 or None, optional
            Bounds on the timestamps to include.
        return_time : bool, optional
            If True, also return the timestamps. Defaults to False.
        wake_candidates : bool or WakeCandidates, optional
            Restrict to periods of likely turbine wakes; other times are NaN. See `timeseries`.
            Defaults to False.

        Returns
        -------
        np.ndarray, or (np.ndarray, np.ndarray)
            TKE in m^2 s^-2, preceded by the timestamps if `return_time` is True.
        '''
        wake = self._resolve_wake(wake_candidates, station=station, t_min=t_min, t_max=t_max)
        axes = ['time', 'station'] if isinstance(self._station_index(station), slice) else ['time']

        time_chunks, tke_chunks = [], []

        for file_path, file_start, needs_slicing in self._relevant_files(t_min, t_max):
            with Dataset(file_path) as ds:
                times = self._file_times(ds, file_start)
                total = None
                for var_name in ('u_4_5m', 'v_4_5m', 'w_4_5m'):
                    component = self.file_timeseries(
                        ds, var_name, sample='all', station=station, return_type='data_with_nan'
                    )
                    variance = np.nanvar(component, axis=1, ddof=1)  # across samples
                    total = variance if total is None else total + variance

                if needs_slicing:
                    mask = self._window_mask(times, t_min, t_max)
                    times, total = times[mask], total[mask]

                if wake is not None and times.size:
                    total = self._apply_wake(total, times, wake, axes=axes, station=station)

                time_chunks.append(times)
                tke_chunks.append(0.5 * total)

        out_tke = np.concatenate(tke_chunks, axis=0) if tke_chunks else np.array([], dtype=np.float32)

        if return_time:
            out_time = np.ma.getdata(np.concatenate(time_chunks, axis=0)) if time_chunks else np.array([], dtype='datetime64[ns]')
            return out_time, out_tke
        return out_tke

    def wind(
            self, *,
            station: int|str = 'all',
            instrument: Literal['sonic-anemometer', 'weather-vane'] = 'sonic',
            samples: Literal['mean', 'all'] = 'mean',
            t_min: np.datetime64|None = None,
            t_max: np.datetime64|None = None,
            time_averaging: str|np.timedelta64|None = '30m',
            units: Literal['deg', 'rad'] = 'deg',
            return_time: bool = False,
            wake_candidates: bool|WakeCandidates = False
    ) -> tuple[np.ndarray, ...]:
        '''
        Wind direction and speed from a pair of velocity components.

        Direction follows the meteorological convention (the direction the wind blows from, 
        clockwise from true north).

        Parameters
        ----------
        station : int or str, optional
            A station name, a 1-based index, or 'all' (default).
        instrument : {'sonic-anemometer', 'weather-vane'}, optional
            Which instrument to use. The sonic anemometers are at 4.5 m, the weather vanes at 10 m. 
            Defaults to 'sonic-anemometer'. Will accept 'sonic' or 'vane' as shorthand.
        samples : {'mean', 'all'}, optional
            How to treat the sample axis of the sonic anemometers. 'mean' (default) vector-averages
            the samples of each record, giving one wind vector per record. 'all' keeps every sample
            as its own observation, flattening them into the time axis, so a record contributes
            `n_samples` observations rather than one. The weather vanes have no sample axis, so
            this has no effect on them.
        t_min, t_max : np.datetime64 or None, optional
            Bounds on the timestamps to include.
        time_averaging : str or np.timedelta64 or None, optional
            Averaging bin length, e.g. '30m' (the default). None disables averaging. 
        units : {'deg', 'rad'}, optional
            Units for the returned direction. Defaults to degrees, on 0-360.
        return_time : bool, optional
            If True, also return the timestamps. Defaults to False.
        wake_candidates : bool or WakeCandidates, optional
            Restrict to periods of likely turbine wakes; other times are NaN. See `timeseries`.
            Defaults to False.

        Returns
        -------
        tuple of np.ndarray
            - (direction, speed) if `return_time` is False
            - (time, direction, speed) if `return_time` is True. 
            
            Note With `samples='all'` timestamps will repeat
        '''
        units = units.lower()
        if units not in ['deg', 'rad']:
            raise ValueError(f"Invalid units '{units}'. Must be one of 'deg' or 'rad'.")

        samples = samples.lower()
        if samples not in ['mean', 'all']:
            raise ValueError(f"Invalid samples '{samples}'. Must be one of 'mean' or 'all'.")

        instrument = instrument.lower().replace('_', '-').replace(' ', '-')
        if instrument == 'sonic-anemometer' or instrument == 'sonic':
            u_var = 'u_4_5m'
            v_var = 'v_4_5m'
        elif instrument == 'weather-vane' or instrument == 'vane':
            u_var = 'U_10m'
            v_var = 'V_10m'
        else:
            raise ValueError(f"Invalid instrument '{instrument}'. Must be one of 'sonic-anemometer', 'weather-vane', 'sonic', or 'vane'.")

        wake = self._resolve_wake(wake_candidates, station=station, t_min=t_min, t_max=t_max)
        read = dict(sample='all', station=station, return_type='data_with_nan',
                    t_min=t_min, t_max=t_max, time_averaging=time_averaging,
                    wake_candidates=False if wake is None else wake)
        time, u = self.timeseries(u_var, return_time=True, **read)
        v = self.timeseries(v_var, **read)

        if not u.size:
            empty = np.array([], dtype=np.float64)
            return (np.array([], dtype='datetime64[ns]'), empty, empty) if return_time else (empty, empty)

        sample_axis = self._sample_axis(u_var, sample='all', station=station)
        if sample_axis is not None:
            if samples == 'mean':
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN records are expected
                    u = np.nanmean(u, axis=sample_axis)
                    v = np.nanmean(v, axis=sample_axis)
            else:
                # flatten the samples into the time axis, so each is its own observation
                u = self._flatten_samples(u, sample_axis)
                v = self._flatten_samples(v, sample_axis)
                time = np.repeat(time, self.n_samples)

        direction = np.arctan2(-u, -v)  # negative to get direction the wind comes from
        speed = np.hypot(u, v)

        if units == 'deg':
            direction = np.degrees(direction) % 360

        if return_time:
            return time, direction, speed
        return direction, speed

    # --- surface layer ----------------------------------------------------------------------

    def _dense_bins(
            self, *, t_min: np.datetime64|None, t_max: np.datetime64|None,
            time_averaging: str|np.timedelta64
    ) -> tuple[np.ndarray, int, int]:
        '''
        The full set of averaging bins between t_min and t_max. Includes bins containing no data.

        Parameters
        ----------
        t_min, t_max : np.datetime64 or None
            The time window. If None, the dataset's start and end times are used.
        time_averaging : str or np.timedelta64
            The bin length.

        Returns
        -------
        np.ndarray, int, int
            Bin start times, first bin index, number of bins.
        '''
        period_ns = pd.Timedelta(time_averaging).as_unit('ns').value
        if period_ns <= 0:
            raise ValueError(f"time_averaging must be a positive duration, got {time_averaging}.")

        start = np.datetime64(self.start_time if t_min is None else t_min, 'ns').astype('int64')
        end = np.datetime64(self.end_time if t_max is None else t_max, 'ns').astype('int64')

        first_bin = start // period_ns
        n_bins = int(end // period_ns - first_bin) + 1
        times = (np.arange(n_bins) + first_bin) * period_ns

        return times.astype('datetime64[ns]'), int(first_bin), n_bins

    def _surface_fluxes(
            self, *,
            station: int|str = 'all',
            t_min: np.datetime64|None = None,
            t_max: np.datetime64|None = None,
            time_averaging: str|np.timedelta64 = '30m',
            return_time: bool = False
    ) -> dict[str, np.ndarray]|tuple[np.ndarray, dict[str, np.ndarray]]:
        '''
        Compute friction velocity, heat flux and Obukhov length per averaging block from the sonic anemometers.

        Parameters
        ----------
        station : int or str, optional
            A station name, a 1-based index, or 'all' (default).
        t_min, t_max : np.datetime64 or None, optional
            Bounds on the timestamps to include. If None (default), no bound is applied.
        time_averaging : str or np.timedelta64, optional
            The block length. Default is '30m'. Must be greater than the record length 
            (1s) to allow covariances to be computed.
        return_time : bool, optional
            If True, also return the block start times. Defaults to False.

        Returns
        -------
        dict of str: np.ndarray, or (np.ndarray, dict)
            The output of `eddy.flux.CovarianceAccumulator.fluxes`, on the dense bin grid.
            If `return_time` is True, returns a tuple of (bin start times, fluxes).
        '''
        if time_averaging is None:
            raise ValueError(
                "time_averaging cannot be None for surface fluxes - covariances need a block of "
                "samples. Use a period such as '30m'."
            )

        times, first_bin, n_bins = self._dense_bins(
            t_min=t_min, t_max=t_max, time_averaging=time_averaging
        )
        period_ns = pd.Timedelta(time_averaging).as_unit('ns').value

        keeps_station = isinstance(station, str) and station.lower() == 'all'
        shape = (n_bins, self.n_stations) if keeps_station else (n_bins,)
        moments = CovarianceAccumulator(shape)

        read = dict(sample='all', station=station, return_type='data_with_nan')
        for file_path, file_start, needs_slicing in self._relevant_files(t_min, t_max):
            with Dataset(file_path) as ds:
                record_times = self._file_times(ds, file_start)
                components = [self.file_timeseries(ds, name, **read)
                              for name in ('u_4_5m', 'v_4_5m', 'w_4_5m', 'tc_4_5m')]

            if needs_slicing:
                mask = self._window_mask(record_times, t_min, t_max)
                record_times = record_times[mask]
                components = [c[mask] for c in components]

            if not record_times.size:
                continue

            # every sample in a record has the same timestamp
            bin_index = (record_times.astype('datetime64[ns]').astype('int64') // period_ns) - first_bin
            bin_index = np.repeat(bin_index[:, None], self.n_samples, axis=1)

            inside = (bin_index >= 0) & (bin_index < n_bins)
            if not inside.all():
                bin_index = np.where(inside, bin_index, 0)
                components = [np.where(inside.reshape(inside.shape + (1,) * (c.ndim - 2)), c, np.nan)
                              for c in components]

            moments.add(bin_index, *components)

        fluxes = moments.fluxes()

        if return_time:
            return times, fluxes
        return fluxes

    def _binned_components(
            self, u_var: str, v_var: str, *,
            station: int|str = 'all',
            t_min: np.datetime64|None = None,
            t_max: np.datetime64|None = None,
            time_averaging: str|np.timedelta64 = '30m'
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        '''
        Mean wind components per averaging bin, on the dense grid from `_dense_bins`.

        Parameters
        ----------
        u_var, v_var : str
            The component variables to read.
        station : int or str, optional
            A station name, a 1-based index, or 'all' (default).
        t_min, t_max : np.datetime64 or None, optional
            Bounds on the timestamps to include. If None (default), no bound is applied.
        time_averaging : str or np.timedelta64, optional
            The bin length. Defaults to '30m'.

        Returns
        -------
        np.ndarray, np.ndarray, np.ndarray
            Bin start times, and the eastward and northward mean components. Empty bins are NaN.
        '''
        times, first_bin, n_bins = self._dense_bins(
            t_min=t_min, t_max=t_max, time_averaging=time_averaging
        )
        period_ns = pd.Timedelta(time_averaging).as_unit('ns').value

        keeps_station = isinstance(station, str) and station.lower() == 'all'
        shape = (n_bins, self.n_stations) if keeps_station else (n_bins,)
        totals = {name: np.zeros(shape) for name in ('u', 'v', 'n')}

        sample_axis = self._sample_axis(u_var, sample='all', station=station)
        read = dict(sample='all', station=station, return_type='data_with_nan')

        for file_path, file_start, needs_slicing in self._relevant_files(t_min, t_max):
            with Dataset(file_path) as ds:
                record_times = self._file_times(ds, file_start)
                u = self.file_timeseries(ds, u_var, **read)
                v = self.file_timeseries(ds, v_var, **read)

            if needs_slicing:
                mask = self._window_mask(record_times, t_min, t_max)
                record_times, u, v = record_times[mask], u[mask], v[mask]

            if not record_times.size:
                continue

            bin_index = (record_times.astype('datetime64[ns]').astype('int64') // period_ns) - first_bin
            if sample_axis is not None:
                bin_index = np.repeat(bin_index[:, None], self.n_samples, axis=1)

            inside = (bin_index >= 0) & (bin_index < n_bins)
            valid = np.isfinite(u) & np.isfinite(v)
            if not inside.all():
                bin_index = np.where(inside, bin_index, 0)
                valid &= inside.reshape(inside.shape + (1,) * (valid.ndim - inside.ndim))

            n_trailing = int(np.prod(shape[1:]))
            flat_index = (bin_index.reshape(-1, 1) * n_trailing + np.arange(n_trailing)).ravel()
            for key, term in (('u', np.where(valid, u, 0.0)), ('v', np.where(valid, v, 0.0)), ('n', valid)):
                totals[key] += np.bincount(
                    flat_index, weights=term.astype(np.float64).ravel(), minlength=totals[key].size
                ).reshape(shape)

        counts = np.where(totals['n'] > 0, totals['n'], np.nan)
        return times, totals['u'] / counts, totals['v'] / counts

    def _tower_offsets(self, turbine: str) -> tuple[np.ndarray, np.ndarray]:
        '''
        The direction and distance from each tower to a turbine in metres.

        Uses `plotting_crs` (the site's UTM zone) rather than `BASE_CRS` to minimise distortion.

        Parameters
        ----------
        turbine : str
            A turbine id from the index of `turbines`.

        Returns
        -------
        np.ndarray, np.ndarray
            Unit vectors from each tower to the turbine with shape (n_stations, 2), and the
            distances in metres with shape (n_stations,).
        '''
        towers = self.towers.to_crs(self.plotting_crs).reindex(list(self.stations))
        target = self.turbines.to_crs(self.plotting_crs).loc[turbine, 'geometry']

        offsets = np.stack([target.x - towers.geometry.x.to_numpy(),
                            target.y - towers.geometry.y.to_numpy()], axis=-1)
        distances = np.hypot(offsets[:, 0], offsets[:, 1])

        return offsets / distances[:, None], distances

    def _tower_weights(
            self, turbine: str, direction: np.ndarray, *,
            scheme: Literal['upwind', 'idw', 'nearest', 'mean'] = 'upwind'
    ) -> tuple[np.ndarray, np.ndarray]:
        '''
        How much each tower contributes to the wind estimated at a turbine. Weights towers 
        by distance and alignment with the wind, allowing only towers upwind of the turbine to be
        considered in wake calculations.

        Parameters
        ----------
        turbine : str
            A turbine id from the index of `turbines`.
        direction : np.ndarray
            Wind direction in degrees at each tower. Must have shape (n_time_steps, n_stations).
        scheme : {'upwind', 'idw', 'nearest', 'mean'}, optional
            - **'upwind'**: (default) weights each tower by (1 + alignment) / 2 over its distance, where
            alignment is the cosine between the tower's downwind direction and the bearing to the
            turbine. Towers directly upwind have weights of 1.0, crosswind towers have weights of 0.5, 
            and any directly downwind have weights of 0.0.
            - **'idw'**: No alingment, only distance weighting.
            - **'nearest'**: Only considers the closest tower. 
            - **'mean'**: Weights every tower equally.

        Returns
        -------
        np.ndarray, np.ndarray, np.ndarray
            weights, n_towers, best_alignment
            - weights: Weights summing to one along the station axis, with the same shape as 
            `direction` (n_time_steps, n_stations). NaN weights indicate no tower was upwind of the turbine at that time step.
            - n_towers: The number of contributing towers per time step, with shape (n_time_steps,).
            - best_alignment: The best alignment achieved at each step. Shape (n_time_steps,).
        '''
        scheme = scheme.lower()
        if scheme not in ('upwind', 'idw', 'nearest', 'mean'):
            raise ValueError(
                f"Invalid towers '{scheme}'. Must be one of 'upwind', 'idw', 'nearest' or 'mean'."
            )

        unit, distances = self._tower_offsets(turbine)

        east, north = self.downwind_components(direction)
        alignment = east * unit[:, 0] + north * unit[:, 1]

        if scheme == 'mean':
            weights = np.ones_like(direction)
        elif scheme == 'nearest':
            weights = np.zeros_like(direction)
            weights[:, int(np.argmin(distances))] = 1.0
        elif scheme == 'idw':
            weights = np.broadcast_to(1 / distances, direction.shape).copy()
        else:
            weights = (1 + alignment) / 2 / distances

        weights = np.where(np.isfinite(direction), weights, 0.0)
        n_towers = np.sum(weights > 0, axis=1)

        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN steps are expected
            best_alignment = np.nanmax(np.where(weights > 0, alignment, np.nan), axis=1)

        totals = weights.sum(axis=1, keepdims=True)
        weights = np.where(totals > 0, weights / np.where(totals > 0, totals, 1.0), np.nan)

        return weights, n_towers, best_alignment

    def turbine_wind(
            self,
            turbine: Literal['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8'] = 'B2',
            *,
            source: Literal['ec-weather-vane', 'ec-sonic-anemometer', 'reanalysis', 'data-assimilation'],
            t_min: np.datetime64|None = None,
            t_max: np.datetime64|None = None,
            time_averaging: str|np.timedelta64|None = '30m',
            units: Literal['deg', 'rad'] = 'deg',
            return_time: bool = False,
            height: float|None = None,
            profile: str|WindProfile = 'log-law',
            towers: Literal['upwind', 'idw', 'nearest', 'mean'] = 'upwind',
            dataset: str = 'wtk',
            return_quality: bool = False
    ) -> tuple[np.ndarray, ...]:
        '''
        Timeseries of estimates of the wind direction and speed at the given wind turbine.
        Estimates are made from either EC wind measurements, reanalysis data, or data assimilation
        of both.

        Wind speed measurements are extrapolated vertically to hub height using `profile`, and horizontally
        by weighting measurements from the towers according to `towers`. Note that vertical extrapolation
        can introduce significant uncertainty, especially at night - see `return_quality` for diagnostics
        and the `WindProfile` documentation for details. 

        Direction is not extrapolated vertically, as the profile is not well-defined. This is another
        source of uncertainty/error, again especially at night. TODO: direction profiles

        Parameters
        ----------
        turbine : {'B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8'}, optional
            The wind turbine for which to retrieve wind data. Defaults to 'B2'. Note towers
            'A1' to 'A5', are ~780 m or more from the nearest tower so quality will be poor.
        source : {'ec-weather-vane', 'ec-sonic-anemometer', 'reanalysis', 'data-assimilation'}
            The source of the wind speed data. Does not affect sources for EC calculations, which
            always use the high frequency 'ec-sonic-anemometer'. Required.
            Note 'data-assimilation' is not yet implemented.
        t_min : np.datetime64 or None, optional
            The minimum time to consider. Defaults to None.
        t_max : np.datetime64 or None, optional
            The maximum time to consider. Defaults to None.
        time_averaging : str or np.timedelta64 or None, optional
            The time averaging interval. Defaults to '30m'. Must be provided for the EC sources,
            which need a block of samples to form a covariance.
        units : {'deg', 'rad'}, optional
            The units for the wind direction. Defaults to 'deg'.
        return_time : bool, optional
            If True, also return the timestamps. Defaults to False.
        height : float or None, optional
            Height above ground in metres. Defaults to `turbine_hub_height_m`.
        profile : str or WindProfile, optional
            The vertical extrapolation, to be passed to `eddy.wind.get_profile`. Accepts names and
            `WindProfile` subclasses/instances. Defaults to 'log-law'.
        towers : {'upwind', 'idw', 'nearest', 'mean'}, optional
            How to weight measurements from each tower. Defaults to 'upwind'. See `_tower_weights`.
        dataset : str, optional
            Which reanalysis product to use when `source='reanalysis'`. See
            `eddy.wind.data.get_dataset`. Defaults to 'wtk' (the NREL WIND Toolkit), which
            covers North America only.
        return_quality : bool, optional
            If True, also return a dict of per-period diagnostics. Defaults to False.

        Returns
        -------
        tuple of np.ndarray
            A tuple containing the times (optional), wind directions, and wind speeds.
        If `return_quality` is True, also returns a dict of per-period diagnostics at the end of the tuple.
        '''
        units = units.lower()
        if units not in ['deg', 'rad']:
            raise ValueError(f"Invalid units '{units}'. Must be one of 'deg' or 'rad'.")

        if turbine not in self.turbines.index:
            raise ValueError(
                f"Invalid turbine '{turbine}'. Must be one of {list(self.turbines.index)}."
            )

        source = source.lower().replace('_', '-').replace(' ', '-')
        height = self.turbine_hub_height_m if height is None else float(height)

        if source == 'data-assimilation':
            raise NotImplementedError(
                "turbine_wind(source='data-assimilation') is not yet implemented."
            )

        if source == 'reanalysis':
            location = self.turbines.to_crs('EPSG:4326').loc[turbine, 'geometry']
            result = get_dataset(dataset).wind(
                location.y, location.x, height=height, t_min=t_min, t_max=t_max,
                time_averaging=time_averaging, units=units, return_time=return_time
            )
            if return_quality:
                quality = {'source': source, 'dataset': dataset, 'height': height}
                return (*result, quality)
            return result

        if source == 'ec-sonic-anemometer' or source == 'sonic':
            reference_height = self.sonic_height_m
        elif source == 'ec-weather-vane' or source == 'vane':
            reference_height = self.vane_height_m
        else:
            raise ValueError(
                f"Invalid source '{source}'. Must be one of 'ec-weather-vane', "
                "'ec-sonic-anemometer', 'reanalysis' or 'data-assimilation'."
            )

        if time_averaging is None:
            raise ValueError(
                "time_averaging cannot be None for an EC source - the stability correction needs "
                "a block of samples to form a covariance. Use a period such as '30m'."
            )

        time, fluxes = self._surface_fluxes(
            station='all', t_min=t_min, t_max=t_max,
            time_averaging=time_averaging, return_time=True
        )

        if reference_height == self.sonic_height_m:
            tower_direction, tower_speed = fluxes['mean_direction'], fluxes['mean_speed']
        else:
            _, east, north = self._binned_components(
                'U_10m', 'V_10m', station='all',
                t_min=t_min, t_max=t_max, time_averaging=time_averaging
            )
            tower_direction = np.degrees(np.arctan2(-east, -north)) % 360
            tower_speed = np.hypot(east, north)

        extrapolation = get_profile(profile, displacement_height=self.displacement_height_m)
        tower_speed_at_height = extrapolation.speed_at(
            height, reference_height=reference_height, reference_speed=tower_speed,
            u_star=fluxes['u_star'], obukhov_length=fluxes['obukhov_length']
        )
        # the profile is monotonic in a physical surface layer - negatives are a failure of the extrapolation, so treat them as missing
        tower_speed_at_height = np.where(tower_speed_at_height >= 0, tower_speed_at_height, np.nan)

        weights, n_towers, best_alignment = self._tower_weights(turbine, tower_direction, scheme=towers)

        east, north = self.downwind_components(tower_direction, tower_speed_at_height)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN blocks are expected
            east = np.nansum(east * weights, axis=1)
            north = np.nansum(north * weights, axis=1)

        empty = n_towers == 0
        east, north = np.where(empty, np.nan, east), np.where(empty, np.nan, north)

        direction = np.arctan2(-east, -north)
        speed = np.hypot(east, north)
        if units == 'deg':
            direction = np.degrees(direction) % 360

        result = (time, direction, speed) if return_time else (direction, speed)

        if return_quality:
            def combine(values):
                '''Weight a per-tower diagnostic the same way the wind itself was weighted.'''
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    return np.where(empty, np.nan, np.nansum(values * weights, axis=1))

            quality = {
                'source': source, 'height': height, 'reference_height': reference_height,
                'n_towers': n_towers,
                'alignment': best_alignment,
                'reference_speed': combine(tower_speed),
                'u_star': combine(fluxes['u_star']),
                'obukhov_length': combine(fluxes['obukhov_length']),
            }
            # judge stability on the blend that was actually returned, rather than letting a
            # barely-weighted tower veto the estimate or a well-weighted one carry it alone
            quality.update({
                key: combine(values) if values.dtype.kind == 'f' else values
                for key, values in extrapolation.validity(
                    height, obukhov_length=fluxes['obukhov_length']
                ).items() if key != 'most_valid'
            })
            if 'zeta' in quality:
                quality['most_valid'] = np.abs(quality['zeta']) <= getattr(extrapolation, 'zeta_max', np.inf)

            return (*result, quality)

        return result

    def wake_candidates(
            self,
            turbine: str|list[str] = 'B2',
            *,
            station: int|str = 'all',
            wake_width_deg: float = 5.0,
            wake_model: Literal['frustum', 'wedge'] = 'frustum',
            max_distance_m: float|None = None,
            direction_source: str = 'tower',
            instrument: Literal['weather-vane', 'sonic-anemometer'] = 'weather-vane',
            anchor_to_tower: bool = False,
            reanalysis_height_m: float|None = None,
            detection_averaging: str|np.timedelta64 = '30m',
            speed_lower_bound: float|None = None,
            speed_upper_bound: float|None = None,
            t_min: np.datetime64|None = None,
            t_max: np.datetime64|None = None
    ) -> WakeCandidates:
        '''
        Periods in which towers may lie in the wake of a turbine. Candidates are determined by the relative locations
        of the turbines and towers, the wind direction, and the wind speed if speed bounds are given. 
        Wind is either observed at each tower, or estimated at each turbine from a reanalysis.
        Bins with no data are ignored.

        Parameters
        ----------
        turbine : str or list of str, optional
            A turbine id, a list of ids, or 'all'. A tower is a candidate if any of them applies.
            Defaults to 'B2', the turbine in line with the towers.
        station : int or str, optional
            A station name, a 1-based index, or 'all' (default).
        wake_width_deg : float, optional
            The full angle at which the wake spreads downwind, in degrees. Defaults to 5.0, as per
            https://journals.ametsoc.org/view/journals/atot/27/8/2010jtecha1398_1.xml.
        wake_model : {'frustum', 'wedge'}, optional
            The wake shape. 'frustum' (default) starts as wide as the rotor (`turbine_rotor_diameter_m`)
            and spreads at `wake_width_deg`. 'wedge' spreads at `wake_width_deg` from a point at the turbine.
        max_distance_m : float or None, optional
            If given, turbines farther than this from a tower are ignored for that tower.
        direction_source : str, optional
            Where the wind comes from. 'tower' (default) uses the wind observed at each tower by
            `instrument`. A reanalysis dataset accepted by `eddy.wind.data.get_dataset` (e.g. 'wtk',
            'era5') uses the wind at each turbine at `reanalysis_height_m`; its files must already be
            downloaded, see `download_reanalysis`.
        instrument : {'weather-vane', 'sonic-anemometer'}, optional
            The tower instrument for the observed wind: 'weather-vane' (default, 10 m) or
            'sonic-anemometer' (4.5 m). Accepts 'vane' and 'sonic' as shorthand.
        anchor_to_tower : bool, optional
            Only with a reanalysis `direction_source`. If True, each turbine's direction is the
            direction observed at the nearest tower with data, shifted by the reanalysis change in
            direction from that tower to the turbine (see `eddy.wind.anchored_direction`), which
            cancels a constant reanalysis bias. Defaults to False.
        reanalysis_height_m : float or None, optional
            Height of the reanalysis wind in metres. Defaults to `turbine_hub_height_m`.
        detection_averaging : str or np.timedelta64, optional
            The averaging bin length for detection. Defaults to '30m'.
        speed_lower_bound, speed_upper_bound : float or None, optional
            Bounds on the mean wind speed in m/s: at the instrument's height for 'tower', or the
            reanalysis speed at each turbine otherwise. Defaults to None.
        t_min, t_max : np.datetime64 or None, optional
            The window to detect over. If None (default), the start or end of the experiment.

        Returns
        -------
        WakeCandidates
            The candidate mask on the averaging bins, with the observed wind at each station and, for a
            reanalysis source, the wind estimated at each turbine.
        '''
        turbines = self._resolve_turbines(turbine)

        source = direction_source.lower().replace('_', '-').replace(' ', '-')
        if source != 'tower':
            try:
                get_dataset(source)
            except ValueError:
                raise ValueError(
                    f"Invalid direction_source '{direction_source}'. Must be 'tower' or a reanalysis "
                    f"dataset, one of {sorted(DATASETS)} or a WIND Toolkit region such as 'wtk-conus'."
                ) from None
        elif anchor_to_tower:
            raise ValueError("anchor_to_tower needs a reanalysis direction_source.")

        instrument_key = instrument.lower().replace('_', '-').replace(' ', '-')
        if instrument_key not in self._instrument_aliases:
            raise ValueError(f"Invalid instrument '{instrument}'. Must be one of {list(self._instrument_aliases)}.")
        instrument = self._instrument_aliases[instrument_key]
        u_var, v_var = ('U_10m', 'V_10m') if instrument == 'weather-vane' else ('u_4_5m', 'v_4_5m')

        if wake_width_deg <= 0:
            raise ValueError(f"wake_width_deg must be positive, got {wake_width_deg}.")
        rotor_diameter_m = self._wake_rotor_diameter(wake_model)
        height = self.turbine_hub_height_m if reanalysis_height_m is None else float(reanalysis_height_m)

        times, east, north = self._binned_components(
            u_var, v_var, station='all', t_min=t_min, t_max=t_max, time_averaging=detection_averaging
        )
        observed_direction = np.degrees(np.arctan2(-east, -north)) % 360
        observed_speed = np.hypot(east, north)

        index = self._station_index(station)
        selected = np.arange(self.n_stations)[index] if isinstance(index, slice) else np.array([index])
        stations = tuple(self.stations[j] for j in selected)
        direction, speed = observed_direction[:, selected], observed_speed[:, selected]

        turbine_direction = turbine_speed = None
        if source != 'tower':
            turbine_direction, turbine_speed = self._turbine_reanalysis_wind(
                source, turbines, times, detection_averaging, height,
                observed_direction=observed_direction if anchor_to_tower else None
            )

        test_speed = speed[..., None] if turbine_speed is None else turbine_speed[:, None, :]
        allowed = np.ones(test_speed.shape, dtype=bool)
        if speed_lower_bound is not None:
            allowed &= test_speed >= speed_lower_bound
        if speed_upper_bound is not None:
            allowed &= test_speed <= speed_upper_bound

        by_turbine = np.zeros(direction.shape + (len(turbines),), dtype=bool)
        for k, name in enumerate(turbines):
            unit, distances = self._tower_offsets(name)
            bearing = (np.degrees(np.arctan2(unit[:, 0], unit[:, 1])) % 360)[selected]
            near = np.ones(len(stations), dtype=bool) if max_distance_m is None else distances[selected] <= max_distance_m
            test_direction = direction if turbine_direction is None else turbine_direction[:, k, None]
            by_turbine[..., k] = in_wake(
                test_direction, bearing, wake_width_deg,
                distance_m=distances[selected], rotor_diameter_m=rotor_diameter_m
            ) & allowed[..., 0 if turbine_speed is None else k] & near

        return WakeCandidates(
            times=times,
            period=pd.Timedelta(detection_averaging).to_timedelta64().astype('timedelta64[ns]'),
            stations=stations,
            turbines=tuple(turbines),
            by_turbine=by_turbine,
            direction=direction,
            speed=speed,
            criteria={
                'wake_width_deg': wake_width_deg, 'wake_model': wake_model.lower(),
                'rotor_diameter_m': rotor_diameter_m, 'max_distance_m': max_distance_m,
                'direction_source': source, 'instrument': instrument,
                'anchor_to_tower': anchor_to_tower,
                'reanalysis_height_m': None if source == 'tower' else height,
                'detection_averaging': detection_averaging,
                'speed_lower_bound': speed_lower_bound, 'speed_upper_bound': speed_upper_bound,
            },
            turbine_direction=turbine_direction,
            turbine_speed=turbine_speed,
        )

    def _turbine_reanalysis_wind(
            self, dataset: str, turbines: list[str], times: np.ndarray,
            period: str|np.timedelta64, height: float, *,
            observed_direction: np.ndarray|None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        '''
        Reanalysis wind direction and speed at each turbine on the detection bins, each of shape
        (n_bins, n_turbines). With `observed_direction` (n_bins, n_stations), each turbine's direction
        is anchored to the nearest tower with an observation and a reanalysis value in that bin.
        '''
        turbine_points = self.turbines.to_crs('EPSG:4326').loc[turbines, 'geometry']
        direction, speed = wind_at_points(
            dataset, turbine_points.y.to_numpy(), turbine_points.x.to_numpy(), times,
            period=period, height=height
        )
        if observed_direction is None:
            return direction, speed

        tower_points = self.towers.to_crs('EPSG:4326').reindex(list(self.stations)).geometry
        tower_direction, _ = wind_at_points(
            dataset, tower_points.y.to_numpy(), tower_points.x.to_numpy(), times,
            period=period, height=height
        )
        usable = np.isfinite(observed_direction) & np.isfinite(tower_direction)

        anchored = np.full_like(direction, np.nan)
        for k, name in enumerate(turbines):
            _, distances = self._tower_offsets(name)
            order = np.argsort(distances)
            first_usable = np.argmax(usable[:, order], axis=1)
            anchor = order[first_usable]
            rows = np.arange(len(times))
            has_anchor = usable[rows, anchor]
            anchored[:, k] = np.where(
                has_anchor,
                anchored_direction(observed_direction[rows, anchor], tower_direction[rows, anchor], direction[:, k]),
                np.nan
            )
        return anchored, speed

    def download_reanalysis(
            self,
            dataset: str,
            *,
            include_towers: bool = True,
            height: float|None = None,
            force: bool = False
    ) -> list[pathlib.Path]:
        '''
        Download the reanalysis data from the specified dataset. Requires the dataset's credentials - 
        see the corresponding dataset class in `eddy.wind.data`. 
        For ERA5, also downloads the surface meteorology used by `fluxmet`.


        Parameters
        ----------
        dataset : str
            A reanalysis dataset accepted by `eddy.wind.data.get_dataset`, e.g. 'wtk' or 'era5'.
        include_towers : bool, optional
            If True (default), also download at the towers, as needed for `anchor_to_tower`.
        height : float or None, optional
            Height in metres. Defaults to `turbine_hub_height_m`. ERA5 always provides 10 m and 100 m.
        force : bool, optional
            Download again even if the data is stored. Defaults to False.

        Returns
        -------
        list of pathlib.Path
            The stored files.
        '''
        product = get_dataset(dataset)
        height = self.turbine_hub_height_m if height is None else float(height)

        points = [self.turbines.to_crs('EPSG:4326').geometry]
        if include_towers:
            points.append(self.towers.to_crs('EPSG:4326').geometry)
        points = pd.concat(points)
        window = dict(t_min=self.start_time, t_max=self.end_time)

        if isinstance(product, ERA5):
            centre = dict(lat=float(points.y.mean()), lon=float(points.x.mean()), force=force, **window)
            return [product.download(**centre)] + product.download(variables='surface_met', **centre)

        paths = []
        for point in points:
            paths.extend(product.download(lat=float(point.y), lon=float(point.x), height=height, force=force, **window))
        return paths

    def _wake_rotor_diameter(self, wake_model: str) -> float|None:
        '''The rotor diameter `in_wake` needs for a wake model: the turbines' for 'frustum', None for 'wedge'.'''
        wake_model = wake_model.lower()
        if wake_model not in ('frustum', 'wedge'):
            raise ValueError(f"Invalid wake_model '{wake_model}'. Must be 'frustum' or 'wedge'.")
        return self.turbine_rotor_diameter_m if wake_model == 'frustum' else None

    def _resolve_turbines(self, turbine: str|list[str]) -> list[str]:
        '''Turn a turbine id, list of ids or 'all' into a validated list of ids.'''
        if isinstance(turbine, str):
            turbines = list(self.turbines.index) if turbine.lower() == 'all' else [turbine.upper()]
        else:
            turbines = [t.upper() for t in turbine]
        invalid = [t for t in turbines if t not in self.turbines.index]
        if invalid:
            raise ValueError(f"Invalid turbine(s) {invalid}. Must be from {list(self.turbines.index)}, or 'all'.")
        return turbines

    @staticmethod
    def downwind_components(
            direction: np.ndarray, speed: np.ndarray|None = None, *,
            units: Literal['deg', 'rad'] = 'deg'
    ) -> tuple[np.ndarray, np.ndarray]:
        '''
        Convert a meteorological wind direction into map components pointing downwind.

        `wind()` reports the direction the wind blows *from*, so the downwind vector is the
        negated pair - which recovers the sign of the original u and v components.

        Parameters
        ----------
        direction : np.ndarray
            Wind direction, as returned by `wind()`.
        speed : np.ndarray or None, optional
            If given, the components are scaled by the speed rather than left as unit vectors.
        units : {'deg', 'rad'}, optional
            The units of `direction`. Defaults to degrees.

        Returns
        -------
        np.ndarray, np.ndarray
            The eastward and northward components of the downwind direction.
        '''
        units = units.lower()
        if units not in ['deg', 'rad']:
            raise ValueError(f"Invalid units '{units}'. Must be one of 'deg' or 'rad'.")

        theta = np.radians(direction) if units == 'deg' else direction
        east, north = -np.sin(theta), -np.cos(theta)

        if speed is not None:
            east, north = east * speed, north * speed
        return east, north

    @staticmethod
    def _vector_mean(
            direction: np.ndarray, speed: np.ndarray, *, axis: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        '''
        Reduce direction and speed along an axis, averaging the wind as a vector.

        Directions are averaged through their components, never as bearings, which would wrap
        incorrectly through north. The speed is a scalar mean - the conventional mean wind speed.

        Parameters
        ----------
        direction : np.ndarray
            Wind direction in degrees.
        speed : np.ndarray
            Wind speed.
        axis : int, optional
            The axis to reduce. Defaults to 0, the time axis.

        Returns
        -------
        np.ndarray, np.ndarray
            The mean direction in degrees, and the mean speed.
        '''
        east, north = CWEX.downwind_components(direction, speed)

        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN slices are expected
            east, north = np.nanmean(east, axis=axis), np.nanmean(north, axis=axis)
            speed = np.nanmean(speed, axis=axis)

        return np.degrees(np.arctan2(-east, -north)) % 360, speed

    def _resolve_window(
            self,
            time: np.datetime64|str|None = None, *,
            t_min: np.datetime64|None = None,
            t_max: np.datetime64|None = None,
            time_averaging: str|np.timedelta64|None = '30m'
    ) -> tuple[np.datetime64, np.datetime64, str]:
        '''
        Work out which time window to read, from either a timestamp or an explicit window.

        Parameters
        ----------
        time : np.datetime64 or str or None, optional
            A timestamp. The window becomes the averaging bin containing it, or the record
            nearest it when `time_averaging` is None.
        t_min, t_max : np.datetime64 or None, optional
            An explicit window. Cannot be combined with `time`; a missing bound falls back to the
            start or end of the experiment.
        time_averaging : str or np.timedelta64 or None, optional
            The averaging period, used to size the bin around `time`.

        Returns
        -------
        np.datetime64, np.datetime64, str
            The window bounds, and a label describing it for a plot title.
        '''
        has_window = t_min is not None or t_max is not None

        if time is not None and has_window:
            raise ValueError("Give either `time` or `t_min`/`t_max`, not both.")
        if time is None and not has_window:
            raise ValueError("Give either `time`, for a single averaging bin, or `t_min`/`t_max`, for a window.")

        if has_window:
            t_min = self.start_time if t_min is None else np.datetime64(t_min)
            t_max = self.end_time if t_max is None else np.datetime64(t_max)
            return t_min, t_max, f'{str(t_min)[:16]} to {str(t_max)[:16]}'

        time = np.datetime64(time, 'ns')
        if time_averaging is None:
            # records sit on half-second offsets, so an exact timestamp matches nothing - widen
            # to the records either side of the instant asked for
            margin = np.timedelta64(1, 's')
            return time - margin, time + margin, str(time)[:19]

        period = pd.Timedelta(time_averaging).to_timedelta64().astype('timedelta64[ns]')
        period_ns = period.astype('int64')
        start = ((time.astype('int64') // period_ns) * period_ns).astype('datetime64[ns]')
        # one ns short of the next bin, as the window mask includes t_max
        return start, start + period - np.timedelta64(1, 'ns'), f'{str(start)[:16]} + {time_averaging}'

    def _station_snapshot(
            self, var_name: str, *,
            t_min: np.datetime64, t_max: np.datetime64,
            time_averaging: str|np.timedelta64|None = '30m',
            wake_candidates: bool|WakeCandidates = False
    ) -> np.ndarray:
        '''
        Reduce a variable to a single value per station over a time window.

        Parameters
        ----------
        var_name : str
            The variable to read.
        t_min, t_max : np.datetime64
            The window to average over.
        time_averaging : str or np.timedelta64 or None, optional
            Passed through to `timeseries`.
        wake_candidates : bool or WakeCandidates, optional
            Passed through to `timeseries`.

        Returns
        -------
        np.ndarray
            One value per station, in `self.stations` order. Stations with no valid data are NaN.
        '''
        values = self.timeseries(
            var_name, sample='all', station='all', return_type='data_with_nan',
            t_min=t_min, t_max=t_max, time_averaging=time_averaging, wake_candidates=wake_candidates
        )

        sample_axis = self._sample_axis(var_name, sample='all', station='all')

        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN slices are expected
            if sample_axis is not None:
                values = np.nanmean(values, axis=sample_axis)
            values = np.nanmean(values, axis=0)  # collapse the time axis

        return np.atleast_1d(values)

    def _variable_label(self, var_name: str) -> str:
        '''
        A display label for a variable, as `long_name / units` where those attributes exist.

        Parameters
        ----------
        var_name : str
            The variable to label.

        Returns
        -------
        str
        '''
        attributes = self.metadata.get(var_name, {}).get('attributes', {})
        label = attributes.get('long_name', var_name)
        units = attributes.get('units')
        return f'{label} / {units}' if units else label

    # --- locations --------------------------------------------------------------------------

    @property
    @standardise_df
    def towers(self) -> gpd.GeoDataFrame:
        '''
        The tower locations, from latitude/longitude/altitude variables stored in the smallest file.

        Returns
        -------
        gpd.GeoDataFrame
            Indexed by station name, with an `altitude` column in metres.
        '''
        with Dataset(smallest_file(self.dir_path, self._FILE_GLOB)) as ds:
            lat = np.ma.getdata(ds['latitude'][:])
            lon = np.ma.getdata(ds['longitude'][:])
            alt = np.ma.getdata(ds['altitude'][:])

        gdf = gpd.GeoDataFrame(
            {'id': [s.lower() for s in self.stations], 'altitude': alt},
            geometry=gpd.points_from_xy(lon, lat, crs='EPSG:4326')
        ).set_index('id')
        gdf['type'] = 'eddy tower'
        gdf.index = gdf.index.str.upper()
        return gdf

    @property
    @standardise_df
    def turbines(self) -> gpd.GeoDataFrame:
        '''
        The wind turbine locations, read from the google earth file `cwex_turbines.kml`.

        Returns
        -------
        gpd.GeoDataFrame
            Indexed by turbine id.
        '''
        kml_path = self.dir_path / self._TURBINE_KML
        if not kml_path.exists():
            raise FileNotFoundError(f"No turbine locations found at {kml_path}.")

        gdf = gpd.read_file(kml_path)[['Name', 'geometry']].rename(columns={'Name': 'id'})
        gdf['id'] = gdf['id'].str.upper()
        gdf = gdf.set_index('id').sort_index()
        gdf['type'] = 'wind turbine'
        return gdf


    @property
    @standardise_df
    def locations(self) -> gpd.GeoDataFrame:
        '''
        Locations of EC towers and turbines as a GeoDataFrame.

        Returns
        -------
        gpd.GeoDataFrame
            Indexed by id, with a `type` category column of 'eddy tower' or 'wind turbine'.
        '''
        gdf = pd.concat([self.towers, self.turbines]).sort_index()
        gdf['type'] = gdf['type'].astype('category')
        return gdf

    # --- plotting ---------------------------------------------------------------------------

    @staticmethod
    def speed_colourmap(
            speed_bins: np.ndarray|None = None, cmap: str = 'turbo'
    ) -> tuple[mcolors.ListedColormap, mcolors.BoundaryNorm]:
        '''
        The discrete colourmap and norm for wind-speed bins.

        Parameters
        ----------
        speed_bins : np.ndarray or None, optional
            The bin edges in m/s. Defaults to 2 m/s bins from 0 to 18.
        cmap : str, optional
            The name of the continuous colourmap to sample. Defaults to 'turbo'.

        Returns
        -------
        matplotlib.colors.ListedColormap, matplotlib.colors.BoundaryNorm
        '''
        if speed_bins is None:
            speed_bins = np.arange(0, 20, 2)

        speed_bins = np.asarray(speed_bins)
        n_bins = len(speed_bins) - 1
        discrete = mcolors.ListedColormap(plt.get_cmap(cmap)(np.linspace(0, 1, n_bins)))
        return discrete, mcolors.BoundaryNorm(speed_bins, discrete.N)

    def plot_windrose(
            self,
            station: int|str,
            *,
            instrument: Literal['sonic-anemometer', 'weather-vane'] = 'sonic-anemometer',
            samples: Literal['mean', 'all'] = 'mean',
            t_min: np.datetime64|None = None,
            t_max: np.datetime64|None = None,
            time_averaging: str|np.timedelta64|None = '30m',
            n_sectors: int = 36,
            speed_bins: np.ndarray|None = None,
            cmap: str = 'turbo',
            r_max: float|None = 8,
            r_ticks: list|None = None,
            title: str|None = None,
            ax: plt.Axes|None = None,
            return_fig: bool = False,
            wake_candidates: bool|WakeCandidates = False
    ) -> plt.Axes|tuple[plt.Figure, plt.Axes]:
        '''
        Draw the wind rose for the given station - a polar histogram of direction, stacked by speed bin.

        Parameters
        ----------
        station : int or str
            The station to plot, as a name or 1-based index. 'all' is not accepted.
        instrument : {'sonic-anemometer', 'weather-vane'}, optional
            Which instrument to use. The sonic anemometers are at 4.5 m, the weather vanes at 10 m. 
            Defaults to 'sonic-anemometer'. Will accept 'sonic' or 'vane' as shorthand.
        samples : {'mean', 'all'}, optional
            How to treat the sonic anemometers' sample axis. 'mean' (default) counts one wind
            vector per record; 'all' counts every sample separately, so each record contributes
            `n_samples` observations to the histogram. Frequencies remain a percentage of the
            observations counted, so the two are directly comparable. No effect on the vanes.
        t_min, t_max : np.datetime64 or None, optional
            Bounds on the timestamps to include.
        time_averaging : str or np.timedelta64 or None, optional
            Averaging bin length, e.g. '30m' (the default).
        n_sectors : int, optional
            The number of direction sectors. Defaults to 36 (10 degrees each).
        speed_bins : np.ndarray or None, optional
            Speed bin edges in m/s. Defaults to 2 m/s bins from 0 to 18. Records outside the
            outermost edge are excluded from the bars.
        cmap : str, optional
            The colourmap sampled for the speed bins. Defaults to 'turbo'.
        r_max : float or None, optional
            The radial limit, as a percentage. Defaults to 8; None lets matplotlib choose.
        r_ticks : list or None, optional
            Radial tick positions, as percentages. Defaults to every 2% up to `r_max`.
        title : str or None, optional
            The axes title. Defaults to the station name.
        ax : matplotlib.axes.Axes or None, optional
            A polar axes to draw into. If None, one is created.
        return_fig : bool, optional
            If True, return the Figure and Axes. Defaults to False.
        wake_candidates : bool or WakeCandidates, optional
            Restrict to periods of likely turbine wakes. See `timeseries`. Defaults to False.

        Returns
        -------
        matplotlib.axes.Axes or matplotlib.figure.Figure
        '''
        label = self._station_label(station)
        if wake_candidates is not False:
            label = f'{label} (wake candidates)'

        if speed_bins is None:
            speed_bins = np.arange(0, 20, 2)
        speed_bins = np.asarray(speed_bins)
        speed_cmap, _ = self.speed_colourmap(speed_bins, cmap)

        if ax is None:
            _, ax = plt.subplots(subplot_kw={'projection': 'polar'})

        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)  # clockwise - meteorological convention

        direction, speed = self.wind(
            station=station, instrument=instrument, samples=samples,
            t_min=t_min, t_max=t_max, time_averaging=time_averaging, units='deg',
            wake_candidates=wake_candidates
        )

        valid = np.isfinite(direction) & np.isfinite(speed)
        direction, speed = direction[valid], speed[valid]

        if direction.size == 0:
            ax.set_title(f'{label} — no data', pad=15)
            return (ax.figure, ax) if return_fig else ax

        sector_width = 360 / n_sectors
        dir_edges = np.linspace(-sector_width / 2, 360 - sector_width / 2, n_sectors + 1)
        dir_centres = np.radians(dir_edges[:-1] + sector_width / 2)

        # wrap the final half-sector back into the first, so north is centred on 0
        direction = np.where(direction >= 360 - sector_width / 2, direction - 360, direction)

        counts, _, _ = np.histogram2d(direction, speed, bins=[dir_edges, speed_bins])
        freq = 100 * counts / direction.size  # % of valid records

        ax.set_rorigin(-0.25)  # small hole in the middle, so the bars read clearly
        bottom = np.zeros(n_sectors)
        for j, colour in enumerate(speed_cmap.colors):
            ax.bar(
                dir_centres, freq[:, j],
                width=np.radians(sector_width) * 0.9,
                bottom=bottom,
                color=colour,
                label=f'{speed_bins[j]}-{speed_bins[j + 1]}'
            )
            bottom += freq[:, j]

        ax.set_xticks(np.radians(np.arange(0, 360, 45)))
        ax.set_xticklabels(['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'])
        ax.set_rlabel_position(280)
        ax.set_title(title if title is not None else label, pad=15)

        if r_max is not None:
            ax.set_ylim(0, r_max)
            if r_ticks is None:
                r_ticks = list(np.arange(0, r_max + 1, 2))
        if r_ticks is not None:
            ax.set_yticks(r_ticks)
            ax.set_yticklabels(
                ['' if t == 0 else f'{t:g}%' for t in r_ticks],
                verticalalignment='bottom', horizontalalignment='right'
            )

        ax.grid(color='black', linewidth=0.5, axis='y')
        ax.xaxis.grid(False)

        return (ax.figure, ax) if return_fig else ax

    def plot_wake_candidates(
            self,
            station: int|str,
            *,
            wake_candidates: WakeCandidates|None = None,
            turbine: str|list[str]|None = None,
            t_min: np.datetime64|None = None,
            t_max: np.datetime64|None = None,
            colour_other: str = 'tab:blue',
            alpha_other: float = 0.3,
            colour_candidate: str = 'tab:red',
            alpha_candidate: float = 1.0,
            colour_by: Literal['time', 'tke']|None = None,
            cmap: str = 'viridis',
            speed_limit: float|None = None,
            legend: bool = True,
            title: str|None = None,
            ax: plt.Axes|None = None,
            return_fig: bool = False
    ) -> plt.Axes|tuple[plt.Figure, plt.Axes]:
        '''
        Draw the wind speed/direction data from a single EC station as a polar scatter 
        (r = speed, theta = direction wind blows from). Angles where the wind would be in a wake
        are highlighted, and any points in these regions are coloured differently. 

        Parameters
        ----------
        station : int or str
            The station to plot, as a name or 1-based index. 'all' is not accepted.
        wake_candidates : WakeCandidates or None, optional
            The candidates to draw. Must cover `station`. If None (default), `wake_candidates()`
            are calculated for this station using default parameters between `t_min`/`t_max`.
        turbine : str or list of str or None, optional
            The turbine(s) to plot, from those in the candidates. If None (default), all of them.
        t_min, t_max : np.datetime64 or None, optional
            The window to detect over when `wake_candidates` is None. Ignored otherwise.
        colour_other : str, optional
            The colour of bins that are not candidates. Defaults to 'darkgrey'.
        alpha_other : float, optional
            The alpha of bins that are not candidates. Defaults to 0.3.
        colour_candidate : str, optional
            The colour of the wake sectors and candidates. Defaults to 'tab:red'.
        alpha_candidate : float, optional
            The alpha of the wake sectors and candidates. Defaults to 1.0.
        colour_by : {'time', 'tke'} or None, optional
            The variable to colour points by instead of candidate/other: the bin's start time, or the
            station's mean TKE in the bin (from `tke`). If None (default), points use `colour_candidate`
            and `colour_other`.
        cmap : str, optional
            The colourmap for `colour_by`. Defaults to 'viridis'. Ignored if `colour_by` is None.
        speed_limit : float or None, optional
            The max speed to plot in m/s. If None (default), all points are plotted.
        legend : bool, optional
            If True (default), label the candidates, other bins and sectors.
        title : str or None, optional
            The axes title. Defaults to the station name, with the turbines when `turbine` is given and
            the wind source for a reanalysis.
        ax : matplotlib.axes.Axes or None, optional
            A polar axes to draw into. If None, one is created.
        return_fig : bool, optional
            If True, return the Figure and Axes. Defaults to False.

        Returns
        -------
        matplotlib.axes.Axes or tuple of (matplotlib.figure.Figure, matplotlib.axes.Axes)
        '''
        label = self._station_label(station)
        wake = self._resolve_wake(
            True if wake_candidates is None else wake_candidates, station=station, t_min=t_min, t_max=t_max
        )

        i = wake.stations.index(label)
        if turbine is None:
            sector_turbines = wake.turbines
        else:
            sector_turbines = tuple(t.upper() for t in ([turbine] if isinstance(turbine, str) else turbine))
            missing = [t for t in sector_turbines if t not in wake.turbines]
            if missing:
                raise ValueError(f"Turbine(s) {missing} are not in these candidates. Valid turbines are: {wake.turbines}.")
        ks = [wake.turbines.index(t) for t in sector_turbines]

        if wake.turbine_direction is None:
            direction, speed = wake.direction[:, i], wake.speed[:, i]
            candidate = wake.by_turbine[:, i, ks].any(axis=1)
            times = wake.times
        else:
            direction = wake.turbine_direction[:, ks].T.ravel()
            speed = wake.turbine_speed[:, ks].T.ravel()
            candidate = wake.by_turbine[:, i, ks].T.ravel()
            times = np.tile(wake.times, len(ks))
        other = np.isfinite(direction) & np.isfinite(speed) & ~candidate
        theta = np.radians(direction)

        counts = wake.counts(turbine=turbine)[label]

        if title is None:
            title = label
            if turbine is not None:
                title = f"{title} — {', '.join(sector_turbines)}"
            if wake.turbine_direction is not None:
                title = f"{title} ({wake.criteria['direction_source']}{', anchored' if wake.criteria.get('anchor_to_tower') else ''})"

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 6), subplot_kw={'projection': 'polar'})

        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)  # clockwise - meteorological convention

        top = speed_limit if speed_limit is not None else (
            1.05 * np.nanmax(speed) if np.isfinite(speed).any() else 1.0
        )
        lower = wake.criteria.get('speed_lower_bound') or 0.0
        upper = top if wake.criteria.get('speed_upper_bound') is None else min(wake.criteria['speed_upper_bound'], top)
        max_distance_m = wake.criteria.get('max_distance_m')

        station_index = self.stations.index(label)
        for name in sector_turbines:
            unit, distances = self._tower_offsets(name)
            if max_distance_m is not None and distances[station_index] > max_distance_m:
                continue
            bearing = np.arctan2(unit[station_index, 0], unit[station_index, 1])
            half_width = np.radians(wake_half_angle(
                wake.criteria['wake_width_deg'], distances[station_index], wake.criteria.get('rotor_diameter_m')
            ))
            ax.axvspan(bearing - half_width, bearing + half_width, ymin=lower/top, ymax=upper/top,
                   color=colour_candidate, alpha=0.2, linewidth=0, zorder=1)
            ax.text(bearing, top, name, ha='center', va='bottom', fontsize=8, color=colour_candidate)

        if colour_by is not None:
            if colour_by == 'time':
                values = mdates.date2num(times.astype('datetime64[ms]').astype(object))
                norm = mcolors.Normalize(values.min(), values.max())
                extend = 'neither'
            elif colour_by == 'tke':
                values = np.tile(self._binned_tke(label, wake), len(times) // len(wake.times))
                norm = mcolors.Normalize(np.nanmin(values), np.nanpercentile(values, 99))
                extend = 'max'
            else:
                raise ValueError(f"Invalid colour_by '{colour_by}'. Must be 'time', 'tke' or None.")

            uncoloured = ~np.isfinite(values)
            ax.scatter(theta[uncoloured], speed[uncoloured], s=1, alpha=alpha_other, color='lightgrey')
            coloured_other, coloured_candidate = other & ~uncoloured, candidate & ~uncoloured
            points = ax.scatter(theta[coloured_other], speed[coloured_other], s=1, alpha=alpha_other,
                                c=values[coloured_other], cmap=cmap, norm=norm)
            ax.scatter(theta[coloured_candidate], speed[coloured_candidate], s=2, zorder=3, alpha=alpha_candidate,
                       c=values[coloured_candidate], cmap=cmap, norm=norm)
            colourbar = ax.figure.colorbar(points, ax=ax, location='bottom', shrink=0.7, pad=0.08, extend=extend)
            colourbar.solids.set(alpha=1)
            if colour_by == 'time':
                locator = mdates.AutoDateLocator()
                colourbar.ax.xaxis.set_major_locator(locator)
                colourbar.ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
            else:
                colourbar.set_label('TKE / m$^2$ s$^{-2}$')
        else:
            ax.scatter(theta[other], speed[other], s=1, alpha=alpha_other, color=colour_other)
            ax.scatter(
                theta[candidate], speed[candidate], color=colour_candidate,
                s=2, zorder=3, alpha=alpha_candidate
            )

        ax.set_ylim(0, top)
        ax.set_xticks(np.radians(np.arange(0, 360, 45)))
        ax.set_xticklabels(['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'])
        ax.set_rlabel_position(280)
        ax.set_title(title if title is not None else label, pad=15)

        if legend:
            ax.legend(
                handles=[
                    plt.Line2D([], [], linestyle='none', marker='o', markersize=2,
                               color='grey' if colour_by is not None else colour_candidate,
                               label=f"Wake candidate (n={counts['candidates']} bins)"),
                    plt.Line2D([], [], linestyle='none', marker='o', markersize=1,
                               color='grey' if colour_by is not None else colour_other,
                               label=f"Other (n={counts['other']} bins)"),
                    plt.Rectangle((0, 0), 1, 1, color=colour_candidate, alpha=0.2,
                                  label=f'Wake sector ({wake.criteria.get("wake_model", "wedge")}, {wake.criteria["wake_width_deg"]:g}°)'),
                ],
                loc='upper left', bbox_to_anchor=(1.02, 1.0), fontsize=8, frameon=False
            )

        return (ax.figure, ax) if return_fig else ax

    def _binned_tke(self, station: str, wake: WakeCandidates) -> np.ndarray:
        '''The station's mean TKE in each bin of `wake`, NaN where there is none.'''
        time, tke = self.tke(station=station, t_min=wake.times[0], t_max=wake.times[-1] + wake.period, return_time=True)
        period_ns = np.timedelta64(wake.period, 'ns').astype('int64')
        bin_index = time.astype('datetime64[ns]').astype('int64') // period_ns - wake.times[0].astype('datetime64[ns]').astype('int64') // period_ns
        valid = (bin_index >= 0) & (bin_index < len(wake.times)) & np.isfinite(tke)
        totals = np.bincount(bin_index[valid], weights=tke[valid], minlength=len(wake.times))
        counts = np.bincount(bin_index[valid], minlength=len(wake.times))
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(counts > 0, totals / counts, np.nan)

    def plot_tke(
            self,
            station: int|str,
            *,
            t_min: np.datetime64|None = None,
            t_max: np.datetime64|None = None,
            colour: str = 'tab:blue',
            colour_candidate: str = 'tab:red',
            gap_shading: bool = True,
            title: str|None = None,
            ax: plt.Axes|None = None,
            return_fig: bool = False,
            wake_candidates: bool|WakeCandidates = False
    ) -> plt.Axes|tuple[plt.Figure, plt.Axes]:
        '''
        Draw one station's TKE timeseries, shading the gaps where data is missing.

        Plots a single station onto a single axes - composing a multi-panel figure is the
        caller's job.

        Parameters
        ----------
        station : int or str
            The station to plot, as a name or 1-based index. 'all' is not accepted.
        t_min, t_max : np.datetime64 or None, optional
            Bounds on the timestamps to include.
        colour : str, optional
            The marker colour. Defaults to 'tab:blue'.
        colour_candidate : str, optional
            The marker colour for wake candidates, when `wake_candidates` is given. Defaults to 'tab:red'.
        gap_shading : bool, optional
            If True (default), shade the periods with no data in grey.
        title : str or None, optional
            The axes title. Defaults to the station name.
        ax : matplotlib.axes.Axes or None, optional
            The axes to draw into. If None, one is created.
        return_fig : bool, optional
            If True, return the Figure and Axes. Defaults to False.
        wake_candidates : bool or WakeCandidates, optional
            Highlight periods when the station was likely within a turbine wake. See `timeseries`.
            Defaults to False.

        Returns
        -------
        matplotlib.axes.Axes or matplotlib.figure.Figure
        '''
        label = self._station_label(station)
        if wake_candidates is not False:
            label = f'{label} (wake candidates)'

        if ax is None:
            _, ax = plt.subplots(figsize=(10, 3))

        time, tke = self.tke(station=station, t_min=t_min, t_max=t_max, return_time=True)

        if time.size:
            ax.set_xlim(time[0], time[-1])

        wake = self._resolve_wake(wake_candidates, station=station, t_min=t_min, t_max=t_max)
        candidate = (np.zeros(time.shape, dtype=bool) if wake is None
                     else wake.at(time, station=self._station_label(station)))
        point_style = dict(marker='.', s=1, alpha=0.5, linewidth=0.25)
        ax.scatter(time[~candidate], tke[~candidate], color=colour, **point_style)
        if candidate.any():
            ax.scatter(time[candidate], tke[candidate], color=colour_candidate, zorder=3, **point_style)
        if gap_shading:
            ax.fill_between(
                time, 0, 1, where=np.isnan(tke),
                color='lightgrey', alpha=0.9, transform=ax.get_xaxis_transform()
            )

        ax.set_ylabel('TKE / m$^2$ s$^{-2}$')
        ax.set_title(title if title is not None else label)
        

        return (ax.figure, ax) if return_fig else ax

    def plot_site(
            self,
            time: np.datetime64|str|None = None,
            *,
            t_min: np.datetime64|None = None,
            t_max: np.datetime64|None = None,
            time_averaging: str|np.timedelta64|None = '30m',
            instrument: Literal['sonic-anemometer', 'weather-vane'] = 'weather-vane',
            colour_by: str|None = None,
            cmap: str = 'viridis',
            colour_limits: tuple[float, float]|None = None,
            colour_towers: str = 'tab:green',
            colour_missing: str = 'lightgrey',
            colour_turbines: str = 'tab:blue',
            speed_colours: bool = True,
            speed_bins: np.ndarray|None = None,
            speed_cmap: str = 'turbo',
            colour_arrows: str = 'black',
            arrow_length: float = 150,
            length_by_speed: bool = False,
            reference_speed: float = 8,
            annotate: bool = False,
            scale_bar: bool = True,
            colourbar: bool = True,
            legend: bool = True,
            crs: str|None = None,
            pad: float = 300,
            figsize: tuple[float, float] = (7, 8),
            title: str|None = None,
            ax: plt.Axes|None = None,
            return_fig: bool = False,
            wake_candidates: bool|WakeCandidates = False
    ) -> plt.Axes|tuple[plt.Figure, plt.Axes]:
        '''
        Map the towers and turbines, with an arrow from each tower showing the wind at a moment.
        Arrows point the direction the air is travelling.

        Parameters
        ----------
        time : np.datetime64 or str or None, optional
            The time at which to plot wind direction. The averaging bin containing it is used, or the records either
            side of it when `time_averaging` is None. Cannot be combined with `t_min`/`t_max`.
        t_min, t_max : np.datetime64 or None, optional
            An explicit window over which to average the wind data. Cannot be combined with `time`.
        time_averaging : str or np.timedelta64 or None, optional
            The averaging period, e.g. '30m' (the default).
        instrument : {'sonic-anemometer', 'weather-vane'}, optional
            Which instrument the wind comes from. Defaults to the 10 m weather vane.
        colour_by : str or None, optional
            A variable to colour the tower markers by, e.g. 'co2_4_5m'. If None (default), the
            markers are a uniform `colour_towers`.
        cmap : str, optional
            The colourmap for `colour_by`. Defaults to 'viridis'.
        colour_limits : tuple of float or None, optional
            (vmin, vmax) for `colour_by`. If None (default), the values' own range is used.
        colour_towers : str, optional
            The tower marker colour when `colour_by` is None.
        colour_missing : str, optional
            The marker colour for towers whose `colour_by` value is missing.
        colour_turbines : str, optional
            The turbine marker colour.
        speed_colours : bool, optional
            If True (default), colour the arrows by wind speed, sharing the wind roses' discrete speed
            scale. If False, the arrows are a uniform `colour_arrows`.
        speed_bins : np.ndarray or None, optional
            Speed bin edges for `speed_colours`. Defaults to 2 m/s bins from 0 to 18.
        speed_cmap : str, optional
            The colourmap sampled for the speed bins. Defaults to 'turbo'.
        colour_arrows : str, optional
            The arrow colour when `speed_colours` is False.
        arrow_length : float, optional
            Arrow length in metres - fixed, or the length drawn at `reference_speed` when
            `length_by_speed` is True. Defaults to 150m.
        length_by_speed : bool, optional
            If True, scale the arrow length with wind speed. Defaults to False.
        reference_speed : float, optional
            The speed drawn at `arrow_length` when `length_by_speed` is True, in m/s.
        annotate : bool, optional
            If True, label each tower with its station name. Defaults to False.
        scale_bar : bool, optional
            If True (default), add a scale bar.
        colourbar : bool, optional
            If True (default), add a colourbar for whichever colour mappings are in use.
        legend : bool, optional
            If True (default), label the tower and turbine markers.
        crs : str or None, optional
            The CRS to draw in. Must be projected in metres, as the arrows and `pad` are metre
            quantities. Defaults to `self.plotting_crs`, the site's UTM zone.
        pad : float, optional
            Metres of margin around the locations. Defaults to 300.
        figsize : tuple of float, optional
            Figure size, used only when `ax` is None.
        title : str or None, optional
            The axes title. Defaults to the instrument and the time window.
        ax : matplotlib.axes.Axes or None, optional
            The axes to draw into. If None, one is created.
        return_fig : bool, optional
            If True, return the Figure and Axes. Defaults to False.
        wake_candidates : bool or WakeCandidates, optional
            Restrict the arrows and `colour_by` values to periods of likely turbine wakes, for
            every station. See `timeseries`. Defaults to False.

        Returns
        -------
        matplotlib.axes.Axes or tuple of (matplotlib.figure.Figure, matplotlib.axes.Axes)
        '''
        t_min, t_max, window_label = self._resolve_window(
            time, t_min=t_min, t_max=t_max, time_averaging=time_averaging
        )
        wake = self._resolve_wake(wake_candidates, station='all', t_min=t_min, t_max=t_max)
        wake_kwarg = False if wake is None else wake

        crs = self.plotting_crs if crs is None else crs
        crs_info = gpd.GeoSeries([], crs=crs).crs
        if not crs_info.is_projected:
            raise ValueError(f"plot_site needs a projected CRS in metres, but got '{crs}', which is geographic.")

        towers = self.towers.reindex(list(self.stations)).to_crs(crs)
        turbines = self.turbines.to_crs(crs)

        if ax is None:
            _, ax = plt.subplots(figsize=figsize)

        turbines.plot(ax=ax, color=colour_turbines, marker='1', markersize=100, linewidth=0.75, zorder=2)

        x, y = towers.geometry.x.to_numpy(), towers.geometry.y.to_numpy()

        direction, speed = self.wind(
            station='all', instrument=instrument, samples='mean',
            t_min=t_min, t_max=t_max, time_averaging=time_averaging, units='deg',
            wake_candidates=wake_kwarg
        )
        direction = np.atleast_2d(direction)
        speed = np.atleast_2d(speed)

        if direction.size:
            direction, speed = self._vector_mean(direction, speed, axis=0)
        else:  # the window falls outside the experiment's coverage
            direction = speed = np.full(self.n_stations, np.nan)

        has_wind = np.isfinite(direction) & np.isfinite(speed)

        # tower markers, optionally carrying a variable
        values = self._station_snapshot(
            colour_by, t_min=t_min, t_max=t_max, time_averaging=time_averaging, wake_candidates=wake_kwarg
        ) if colour_by is not None else None

        marker_mappable = None
        if values is None:
            ax.scatter(x, y, color=colour_towers, marker='^', s=60,
                       edgecolor='black', linewidth=0.5, zorder=4)
        else:
            known = np.isfinite(values)
            limits = colour_limits if colour_limits is not None else (
                (np.nanmin(values), np.nanmax(values)) if known.any() else (0, 1)
            )
            marker_mappable = ax.scatter(
                x[known], y[known], c=values[known], cmap=cmap,
                norm=mcolors.Normalize(*limits), marker='^', s=60,
                edgecolor='black', linewidth=0.5, zorder=4
            )
            if (~known).any():
                ax.scatter(x[~known], y[~known], color=colour_missing, marker='^', s=60,
                           edgecolor='black', linewidth=0.5, zorder=4)

        # downwind arrows, one per tower with valid wind
        arrows = None
        if has_wind.any():
            east, north = self.downwind_components(direction[has_wind])
            lengths = (arrow_length * speed[has_wind] / reference_speed) if length_by_speed else arrow_length
            quiver_kwargs = dict(
                angles='xy', scale_units='xy', scale=1, pivot='tail',
                width=0.004, headwidth=4, headlength=5, headaxislength=4.5, zorder=3
            )
            if speed_colours:
                speed_map, speed_norm = self.speed_colourmap(speed_bins, speed_cmap)
                arrows = ax.quiver(x[has_wind], y[has_wind], east * lengths, north * lengths,
                                   speed[has_wind], cmap=speed_map, norm=speed_norm, **quiver_kwargs)
            else:
                arrows = ax.quiver(x[has_wind], y[has_wind], east * lengths, north * lengths,
                                   color=colour_arrows, **quiver_kwargs)

            if length_by_speed:
                ax.quiverkey(arrows, 0.88, 0.04, arrow_length, f'{reference_speed:g} m s$^{{-1}}$',
                             labelpos='W', coordinates='axes')

        if annotate:
            for station, x_i, y_i in zip(towers.index, x, y):
                # above the marker, clear of the arrow leaving it
                ax.annotate(station, (x_i, y_i), textcoords='offset points', xytext=(0, 8),
                            ha='center', fontsize=8, zorder=5)

        if legend:
            ax.legend(
                handles=[
                    plt.Line2D([], [], linestyle='none', marker='^', markersize=7,
                               markerfacecolor=colour_towers if values is None else 'none',
                               markeredgecolor='black', label='Eddy tower'),
                    plt.Line2D([], [], linestyle='none', marker='1', markersize=10,
                               color=colour_turbines, label='Wind turbine')
                ],
                loc='best', fontsize=9, frameon=True, fancybox=True, framealpha=0.5
            )

        if colourbar and marker_mappable is not None:
            ax.figure.colorbar(marker_mappable, ax=ax, location='right', shrink=0.7,
                               label=self._variable_label(colour_by))
        if colourbar and arrows is not None and speed_colours:
            ax.figure.colorbar(arrows, ax=ax, location='bottom', shrink=0.7,
                               spacing='proportional', label='Wind speed / m s$^{-1}$')

        bounds = pd.concat([towers, turbines]).total_bounds
        ax.set_xlim(bounds[0] - pad, bounds[2] + pad)
        ax.set_ylim(bounds[1] - pad, bounds[3] + pad)
        ax.set_aspect('equal')
        ax.set_axis_off()

        if scale_bar:
            # lower right, to stay clear of the legend; valid because the axes are in true metres
            ax.add_artist(ScaleBar(1, location='lower right'))

        if title is None:
            title = f'{instrument} — {window_label}'
            if wake is not None:
                title = f'{title} (wake candidates)'
            if not has_wind.any():
                title = f'{title} — no wind data'
        ax.set_title(title)

        return (ax.figure, ax) if return_fig else ax

    def plot_wake_geometry(
            self,
            direction: float|None = None,
            turbine: str|list[str] = 'B2',
            *,
            time: np.datetime64|str|None = None,
            wake_candidates: WakeCandidates|None = None,
            wake_width_deg: float = 5.0,
            wake_model: Literal['frustum', 'wedge'] = 'frustum',
            max_distance_m: float|None = None,
            rotor: bool = True,
            colour_wake: str = 'tab:red',
            colour_towers: str = 'tab:green',
            colour_turbines: str = 'tab:blue',
            colour_arrows: str = 'black',
            arrow_length: float = 150,
            annotate: bool = True,
            scale_bar: bool = True,
            legend: bool = True,
            crs: str|None = None,
            pad: float = 300,
            figsize: tuple[float, float] = (7, 8),
            title: str|None = None,
            ax: plt.Axes|None = None,
            return_fig: bool = False
    ) -> plt.Axes|tuple[plt.Figure, plt.Axes]:
        '''
        Map the wakes from `wake_candidates` for a given wind direction or at a given time.

        Each wake starts at a turbine and spreads downwind at a full angle of `wake_width_deg`, from the
        width of the rotor ('frustum') or from a point ('wedge'). Towers identified as wake candidates are
        outlined in `colour_wake`.

        Parameters
        ----------
        direction : float or None, optional
            Meteorological wind direction (the direction the wind blows from) in degrees, applied to every
            turbine and tower. Give either `direction` or `time`.
        turbine : str or list of str, optional
            A turbine id, a list of ids, or 'all'. Defaults to 'B2'. Ignored with `time`, which uses the
            turbines in `wake_candidates`.
        time : np.datetime64 or str or None, optional
            A time within `wake_candidates`, which must have been detected from a reanalysis. Each turbine's
            wake is drawn along its own estimated wind in the bin containing `time`, the arrows show each
            tower's observed wind, and candidates are those flagged in that bin.
        wake_candidates : WakeCandidates or None, optional
            The candidates to take settings from. If provided, wake_width_deg, wake_model and max_distance_m are ignored
            and taken from `wake_candidates.criteria`. Otherwise, those parameters are used. Required with `time`.
        wake_width_deg : float, optional
            The full angle at which each wake spreads, in degrees. Defaults to 5.0. Ignored if `wake_candidates` is given.
        wake_model : {'frustum', 'wedge'}, optional
            The wake shape, as in `wake_candidates`. Defaults to 'frustum'. Ignored if `wake_candidates` is given.
        max_distance_m : float or None, optional
            If given, towers farther than this from a turbine are not counted as in its wake. Ignored if `wake_candidates` is given.
        rotor : bool, optional
            If True (default), draw each turbine's rotor diameter across the wind, for comparison
            with the wedge width.
        colour_wake, colour_towers, colour_turbines, colour_arrows : str, optional
            Colours of the wedges and candidate outlines, the tower markers, the turbine markers
            and the wind arrows.
        arrow_length : float, optional
            Length of the wind arrow drawn at each tower, in metres. Defaults to 150.
        annotate : bool, optional
            If True (default), label each tower, and give the wedge width at each candidate tower.
        scale_bar : bool, optional
            If True (default), add a scale bar.
        legend : bool, optional
            If True (default), label the markers and wedges.
        crs : str or None, optional
            The CRS to draw in. Must be projected in metres. Defaults to `self.plotting_crs`.
        pad : float, optional
            Metres of margin around the locations. Defaults to 300.
        figsize : tuple of float, optional
            Figure size, used only when `ax` is None.
        title : str or None, optional
            The axes title. Defaults to the wind direction, or the time and wind source.
        ax : matplotlib.axes.Axes or None, optional
            The axes to draw into. If None, one is created.
        return_fig : bool, optional
            If True, return the Figure and Axes. Defaults to False.

        Returns
        -------
        matplotlib.axes.Axes or tuple of (matplotlib.figure.Figure, matplotlib.axes.Axes)
        '''
        if (direction is None) == (time is None):
            raise ValueError("Give either `direction` or `time`.")
        if wake_candidates is not None:
            wake_width_deg = wake_candidates.criteria.get('wake_width_deg', wake_width_deg)
            wake_model = wake_candidates.criteria.get('wake_model', wake_model)
            max_distance_m = wake_candidates.criteria.get('max_distance_m', max_distance_m)
        rotor_diameter_m = self._wake_rotor_diameter(wake_model)

        if time is None:
            turbines = self._resolve_turbines(turbine)
            turbine_direction = {name: float(direction) for name in turbines}
            tower_direction = np.full(self.n_stations, float(direction))
            flagged = None
        else:
            wake = wake_candidates
            if wake is None or wake.turbine_direction is None:
                raise ValueError("`time` needs `wake_candidates` detected from a reanalysis; use `direction` otherwise.")
            period_ns = np.timedelta64(wake.period, 'ns').astype('int64')
            first_bin = np.datetime64(wake.times[0], 'ns').astype('int64') // period_ns
            row = int(np.datetime64(time, 'ns').astype('int64') // period_ns - first_bin)
            if not 0 <= row < len(wake.times):
                raise ValueError(f"time {time} is outside these wake candidates ({wake.times[0]} to {wake.times[-1]}).")
            turbines = list(wake.turbines)
            turbine_direction = dict(zip(turbines, wake.turbine_direction[row].astype(float)))
            tower_direction = np.full(self.n_stations, np.nan)
            flagged = set()
            for i, station in enumerate(wake.stations):
                tower_direction[self.stations.index(station)] = wake.direction[row, i]
                flagged |= {(station, name) for name in np.array(turbines)[wake.by_turbine[row, i]]}

        start_half_width = 0.0 if rotor_diameter_m is None else rotor_diameter_m / 2

        crs = self.plotting_crs if crs is None else crs
        if not gpd.GeoSeries([], crs=crs).crs.is_projected:
            raise ValueError(f"plot_wake_geometry needs a projected CRS in metres, but got '{crs}', which is geographic.")

        towers = self.towers.reindex(list(self.stations)).to_crs(crs)
        all_turbines = self.turbines.to_crs(crs)
        x, y = towers.geometry.x.to_numpy(), towers.geometry.y.to_numpy()

        bounds = pd.concat([towers, all_turbines]).total_bounds
        reach = np.hypot(bounds[2] - bounds[0], bounds[3] - bounds[1]) + 2 * pad

        if ax is None:
            _, ax = plt.subplots(figsize=figsize)

        spread = np.tan(np.radians(wake_width_deg / 2))
        wake_width_at = {}  # (station, turbine) -> wake width at the tower, in metres

        for name in turbines:
            if not np.isfinite(turbine_direction[name]):
                continue
            downwind = np.radians(turbine_direction[name] + 180)
            along = np.array([np.sin(downwind), np.cos(downwind)])
            across = np.array([np.cos(downwind), -np.sin(downwind)])
            tx, ty = all_turbines.loc[name, 'geometry'].x, all_turbines.loc[name, 'geometry'].y
            far_half_width = start_half_width + reach * spread
            corners = np.array([
                [tx, ty] - start_half_width * across,
                [tx, ty] + reach * along - far_half_width * across,
                [tx, ty] + reach * along + far_half_width * across,
                [tx, ty] + start_half_width * across,
            ])
            ax.fill(corners[:, 0], corners[:, 1], color=colour_wake, alpha=0.2, linewidth=0, zorder=1)

            if rotor:
                r = self.turbine_rotor_diameter_m / 2
                ax.plot([tx - r * across[0], tx + r * across[0]], [ty - r * across[1], ty + r * across[1]],
                        color=colour_turbines, linewidth=1.5, zorder=2)

            unit, distances = self._tower_offsets(name)
            bearing = np.degrees(np.arctan2(unit[:, 0], unit[:, 1])) % 360
            if flagged is None:
                inside = in_wake(turbine_direction[name], bearing, wake_width_deg, distance_m=distances, rotor_diameter_m=rotor_diameter_m)
                if max_distance_m is not None:
                    inside &= distances <= max_distance_m
            else:
                inside = np.array([(station, name) in flagged for station in self.stations])
            downwind_distance = -distances * (unit @ along)
            for j in np.flatnonzero(inside):
                wake_width_at[(self.stations[j], name)] = 2 * (start_half_width + downwind_distance[j] * spread)

        all_turbines.plot(ax=ax, color=colour_turbines, marker='1', markersize=100, linewidth=0.75, zorder=3)

        candidate = np.array([any(s == station for s, _ in wake_width_at) for station in self.stations])
        ax.scatter(x[~candidate], y[~candidate], color=colour_towers, marker='^', s=60,
                   edgecolor='black', linewidth=0.5, zorder=4)
        ax.scatter(x[candidate], y[candidate], color=colour_towers, marker='^', s=90,
                   edgecolor=colour_wake, linewidth=2, zorder=4)

        has_arrow = np.isfinite(tower_direction)
        east, north = self.downwind_components(tower_direction[has_arrow])
        ax.quiver(x[has_arrow], y[has_arrow], east * arrow_length, north * arrow_length, color=colour_arrows,
                  angles='xy', scale_units='xy', scale=1, pivot='tail',
                  width=0.004, headwidth=4, headlength=5, headaxislength=4.5, zorder=3)

        if annotate:
            for station, x_i, y_i in zip(self.stations, x, y):
                lines = [station] + [f'{name} wake: {width:.0f} m wide' for (s, name), width in wake_width_at.items() if s == station]
                ax.annotate('\n'.join(lines), (x_i, y_i), textcoords='offset points', xytext=(8, 0),
                            ha='left', va='center', fontsize=8, zorder=5)

        if legend:
            handles = [
                plt.Line2D([], [], linestyle='none', marker='^', markersize=7, markerfacecolor=colour_towers,
                           markeredgecolor='black', label='Eddy tower'),
                plt.Line2D([], [], linestyle='none', marker='^', markersize=8, markerfacecolor=colour_towers,
                           markeredgecolor=colour_wake, markeredgewidth=2, label='Wake candidate'),
                plt.Line2D([], [], linestyle='none', marker='1', markersize=10, color=colour_turbines,
                           label='Wind turbine'),
                plt.Rectangle((0, 0), 1, 1, color=colour_wake, alpha=0.2, label=f'Wake ({wake_model.lower()}, {wake_width_deg:g}°)'),
            ]
            if rotor:
                handles.append(plt.Line2D([], [], color=colour_turbines, linewidth=1.5,
                                          label=f'Rotor ({self.turbine_rotor_diameter_m:g} m)'))
            ax.legend(handles=handles, loc='best', fontsize=9, frameon=True, fancybox=True, framealpha=0.5)

        ax.set_xlim(bounds[0] - pad, bounds[2] + pad)
        ax.set_ylim(bounds[1] - pad, bounds[3] + pad)
        ax.set_aspect('equal')
        ax.set_axis_off()

        if scale_bar:
            ax.add_artist(ScaleBar(1, location='lower right'))

        if title is None:
            if time is None:
                title = f'Wind from {direction:g}°'
            else:
                source = wake.criteria['direction_source'] + (', anchored' if wake.criteria.get('anchor_to_tower') else '')
                title = f'{str(wake.times[row])[:16]} + {wake.criteria["detection_averaging"]} — wakes along {source} wind'
        ax.set_title(title)

        return (ax.figure, ax) if return_fig else ax

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        return f"CWEX(dir_path='{self.dir_path}', n_files={self.n_files}, stations={self.stations})"
