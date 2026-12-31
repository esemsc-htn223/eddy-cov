'''The FLUXMET table format shared by `FLUXNETSite.fluxmet` and `CWEX.fluxmet`.'''

__all__ = ['RESOLUTIONS', 'resolution_code', 'format_fluxnet', 'aggregate', 'sw_in_pot', 'night_flag',
           'era_halfhourly', 'debias_era', 'fill_from_era', 'timestamp_codes']

from typing import Callable, Literal

import numpy as np
import pandas as pd

RESOLUTIONS = {'HH': '30min', 'DD': 'D', 'WW': 'W', 'MM': 'M', 'YY': 'Y'}
FILL_VALUE = -9999

_TIMESTAMP_FORMATS = {'HH': '%Y%m%d%H%M', 'DD': '%Y%m%d', 'WW': '%Y%m%d', 'MM': '%Y%m', 'YY': '%Y'}

# FLUXNET column order, restricted to the columns CWEX can produce
HH_COLUMNS = (
    'TIMESTAMP', 'TA_F_MDS', 'TA_F_MDS_QC', 'TA_ERA', 'TA_F', 'TA_F_QC',
    'SW_IN_POT', 'SW_IN_ERA', 'SW_IN_F', 'SW_IN_F_QC', 'LW_IN_ERA', 'LW_IN_F', 'LW_IN_F_QC',
    'VPD_F_MDS', 'VPD_F_MDS_QC', 'VPD_ERA', 'VPD_F', 'VPD_F_QC', 'PA', 'PA_ERA', 'PA_F', 'PA_F_QC',
    'P_ERA', 'P_F', 'P_F_QC', 'WS', 'WS_ERA', 'WS_F', 'WS_F_QC', 'WD', 'USTAR', 'RH',
    'CO2_F_MDS', 'CO2_F_MDS_QC', 'LE_F_MDS', 'LE_F_MDS_QC', 'H_F_MDS', 'H_F_MDS_QC',
    'NIGHT', 'NEE_VUT_REF', 'NEE_VUT_REF_QC',
)
_DAY_NIGHT = ('TA_F_MDS', 'TA_ERA', 'TA_F', 'NEE_VUT_REF')
_NOT_AGGREGATED = ('PA', 'WS', 'WD', 'RH', 'NIGHT')
_SUMMED = ('P_ERA', 'P_F')
_NEE_TO_GC_PER_DAY = 12.011e-6 * 86400  # umol CO2 m-2 s-1 to gC m-2 d-1


def resolution_code(time_resolution: str) -> str:
    '''The FLUXNET resolution code ('HH', 'DD', 'WW', 'MM' or 'YY') for a code or its pandas frequency.'''
    code = time_resolution.upper()
    if code in RESOLUTIONS:
        return code
    for key, freq in RESOLUTIONS.items():
        if time_resolution == freq:
            return key
    raise ValueError(f"Invalid time_resolution '{time_resolution}'. Must be one of {list(RESOLUTIONS)} or {list(RESOLUTIONS.values())}.")


def _parse(codes: pd.Series, resolution: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(codes.astype('int64').astype(str), format=_TIMESTAMP_FORMATS[resolution]))


def format_fluxnet(df: pd.DataFrame, time_resolution: str) -> pd.DataFrame:
    '''
    Convert a FLUXNET CSV table to the shared format.
    - missing values (-9999) become NaN
    - timestamp columns are replaced by a single `TIMESTAMP` column, containing a `pd.Period` (or `pd.Interval` for 'WW').

    Parameters
    ----------
    df : pandas.DataFrame
        The table as read from the CSV.
    time_resolution : str
        The resolution of the table, e.g. 'HH'.

    Returns
    -------
    pandas.DataFrame
    '''
    resolution = resolution_code(time_resolution)
    df = df.replace(FILL_VALUE, np.nan)
    if 'TIMESTAMP_START' in df.columns:
        start = _parse(df['TIMESTAMP_START'], resolution)
        end = _parse(df['TIMESTAMP_END'], resolution)
        df = df.drop(columns=['TIMESTAMP_START', 'TIMESTAMP_END'])
    else:
        start = _parse(df['TIMESTAMP'], resolution)
        end = None
        df = df.drop(columns=['TIMESTAMP'])

    if resolution == 'WW':
        timestamp = pd.arrays.IntervalArray.from_arrays(start, end + pd.Timedelta(days=1), closed='left')
    else:
        timestamp = start.to_period(RESOLUTIONS[resolution])
    df.insert(0, 'TIMESTAMP', timestamp)
    return df


def timestamp_codes(timestamp: pd.Series) -> pd.Series:
    '''Convert the given half-hourly `TIMESTAMP` column to FLUXNET's integer format (YYYYMMDDHHMM).'''
    return timestamp.dt.start_time.dt.strftime(_TIMESTAMP_FORMATS['HH']).astype('int64')


def sw_in_pot(start: pd.DatetimeIndex, lat: float, lon: float, utc_offset: float, *, period_minutes: int = 30) -> np.ndarray:
    '''
    Potential (top of atmosphere) shortwave radiation on a horizontal surface, averaged over each period.

    Parameters
    ----------
    start : pandas.DatetimeIndex
        The start of each period, in local standard time.
    lat, lon : float
        Site coordinates in degrees.
    utc_offset : float
        Hours from UTC to local standard time.
    period_minutes : int, optional
        Period length in minutes. Defaults to 30.

    Returns
    -------
    np.ndarray
        Radiation in W m-2.
    '''
    start = pd.DatetimeIndex(start)
    lat_rad = np.radians(lat)
    total = np.zeros(len(start))
    for minute in np.arange(period_minutes) + 0.5:
        t = start + pd.Timedelta(minutes=float(minute))
        g = 2 * np.pi * (t.dayofyear.values - 1) / 365
        declination = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
                       + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
        equation_of_time = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                                     - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
        eccentricity = (1.00011 + 0.034221 * np.cos(g) + 0.00128 * np.sin(g)
                        + 0.000719 * np.cos(2 * g) + 0.000077 * np.sin(2 * g))
        solar_hour = t.hour.values + t.minute.values / 60 + t.second.values / 3600 + (4 * (lon - 15 * utc_offset) + equation_of_time) / 60
        hour_angle = np.radians(15 * (solar_hour - 12))
        cos_zenith = (np.sin(lat_rad) * np.sin(declination)
                      + np.cos(lat_rad) * np.cos(declination) * np.cos(hour_angle))
        total += np.maximum(1367.0 * eccentricity * cos_zenith, 0.0)
    return total / period_minutes


def night_flag(sw_in_pot: np.ndarray) -> np.ndarray:
    '''FLUXNET's NIGHT flag: 1 where the potential radiation is zero, otherwise 0.'''
    return (np.asarray(sw_in_pot) <= 0).astype(np.int64)


def era_halfhourly(hourly: pd.DataFrame, utc_offset: float) -> pd.DataFrame:
    '''
    Convert hourly ERA5 values to half-hours in local standard time.
    - TA, VPD, PA and WS are interpolated linearly to the start of each half-hour
    - SW_IN and LW_IN keep the hour's mean in both half-hours, and P is split equally between them

    Parameters
    ----------
    hourly : pandas.DataFrame
        Indexed by UTC valid time, with columns TA, VPD, PA, WS (instantaneous), SW_IN, LW_IN (mean over
        the hour ending at the valid time) and P (total over that hour), as returned by `ERA5.surface_met`.
    utc_offset : float
        Hours from UTC to local standard time.

    Returns
    -------
    pandas.DataFrame
        Indexed by the half-hourly `TIMESTAMP` period, with columns TA_ERA, SW_IN_ERA, LW_IN_ERA,
        VPD_ERA, PA_ERA, P_ERA and WS_ERA.
    '''
    hourly = hourly.sort_index()
    hour_start = hourly.index[:-1]
    halves = pd.DataFrame(index=hour_start.append(hour_start + pd.Timedelta(minutes=30)).sort_values())
    seconds = (hourly.index - hourly.index[0]).total_seconds().to_numpy()
    targets = (halves.index - hourly.index[0]).total_seconds().to_numpy()
    for name in ['TA', 'VPD', 'PA', 'WS']:
        halves[name] = np.interp(targets, seconds, hourly[name].to_numpy())
    hour_of = halves.index.floor('h') + pd.Timedelta(hours=1)  # accumulations are labelled by the end of their hour
    for name in ['SW_IN', 'LW_IN', 'P']:
        halves[name] = hourly[name].reindex(hour_of).to_numpy()
    halves['P'] = halves['P'] / 2
    halves.index = (halves.index + pd.Timedelta(hours=utc_offset)).to_period(RESOLUTIONS['HH'])
    halves.index.name = 'TIMESTAMP'
    order = ['TA', 'SW_IN', 'LW_IN', 'VPD', 'PA', 'P', 'WS']
    return halves[order].add_suffix('_ERA')


def debias_era(
        era: pd.Series,
        obs: pd.Series|None = None,
        *,
        method: Literal['linear']|Callable|None = 'linear',
        variable: str|None = None,
        lat: float|None = None,
        lon: float|None = None
) -> pd.Series:
    '''
    Correct a reanalysis series towards a site.

    Parameters
    ----------
    era : pandas.Series
        The reanalysis values.
    obs : pandas.Series or None, optional
        Measurements at the site, aligned with `era`. Required by 'linear'; if None or with fewer than
        two overlapping values, 'linear' returns `era` unchanged.
    method : 'linear', callable or None, optional
        'linear' (default) fits `obs = a * era + b` by least squares over the overlap and applies it to
        all of `era`. A callable is called as `method(era, obs, variable=variable, lat=lat, lon=lon)` and
        must return the corrected series. None returns `era` unchanged.
    variable : str or None, optional
        The FLUXNET variable name to correct, e.g. 'TA'. Passed to a callable `method`.
        Only used if `method` is callable.
    lat, lon : float or None, optional
        Site coordinates. Passed to a callable `method`.

    Returns
    -------
    pandas.Series
    '''
    if method is None:
        return era
    if callable(method):
        return method(era, obs, variable=variable, lat=lat, lon=lon)
    if method != 'linear':
        raise ValueError(f"Invalid method '{method}'. Must be 'linear', a callable or None.")
    if obs is None:
        return era
    both = era.notna() & obs.notna()
    if both.sum() < 2:
        return era
    slope, intercept = np.polyfit(era[both].to_numpy(dtype=float), obs[both].to_numpy(dtype=float), 1)
    return slope * era + intercept


def fill_from_era(measured: pd.Series|None, era: pd.Series) -> tuple[pd.Series, pd.Series]:
    '''
    Gap-fill measurements with reanalysis values, as in FLUXNET's `_F` columns.

    Parameters
    ----------
    measured : pandas.Series or None
        The measurements, or None if the site does not measure the variable.
    era : pandas.Series
        The (debiased) reanalysis values, aligned with `measured`.

    Returns
    -------
    tuple of pandas.Series
        The filled values and their QC flags (0 measured, 2 reanalysis, NaN if neither is available).
    '''
    if measured is None:
        measured = pd.Series(np.nan, index=era.index)
    filled = measured.where(measured.notna(), era)
    qc = pd.Series(np.where(measured.notna(), 0.0, np.where(era.notna(), 2.0, np.nan)), index=era.index)
    return filled, qc


def _week_index(day: pd.DatetimeIndex) -> np.ndarray:
    '''FLUXNET's week of the year (0 to 51): 7-day weeks from 1 January, the last one running to 31 December.'''
    return np.minimum((day.dayofyear.values - 1) // 7, 51)


def aggregate(hh: pd.DataFrame, time_resolution: str) -> pd.DataFrame:
    '''
    Aggregate a half-hourly table in the shared format to a coarser resolution, as FLUXNET does.
    - values are averaged, except precipitation (daily and yearly totals; mm d-1 for 'WW' and 'MM')
    - NEE_VUT_REF is converted to gC m-2 d-1 (gC m-2 y-1 for 'YY'), but its `_NIGHT` and `_DAY` means are not
    - `_QC` columns become the fraction of half-hours with QC 0 or 1
    - TA and NEE_VUT_REF gain `_NIGHT` and `_DAY` columns, split by `NIGHT`
    - PA, WS, WD and RH are dropped

    Parameters
    ----------
    hh : pandas.DataFrame
        A half-hourly table with a `TIMESTAMP` period column and a `NIGHT` column, with one row for
        every half-hour of each day covered.
    time_resolution : str
        'DD', 'WW', 'MM' or 'YY' (or the matching pandas frequency).

    Returns
    -------
    pandas.DataFrame
    '''
    resolution = resolution_code(time_resolution)
    if resolution == 'HH':
        return hh

    day = hh['TIMESTAMP'].dt.start_time.dt.floor('D')
    grouped = hh.groupby(day.values)
    night = hh['NIGHT'] == 1

    def good_fraction(qc: pd.Series, part: pd.Series|None = None) -> pd.Series:
        good = (qc <= 1).astype(float)
        return (good if part is None else good.where(part)).groupby(day.values).mean()

    columns = {}
    for name in hh.columns:
        if name == 'NIGHT':
            columns['NIGHT_D'] = night.groupby(day.values).sum()
        if name in ('TIMESTAMP',) + _NOT_AGGREGATED or name.endswith('_QC'):
            continue
        values = grouped[name]
        if name in _SUMMED:
            columns[name] = values.sum(min_count=1)
        elif name == 'NEE_VUT_REF':
            columns[name] = values.mean() * _NEE_TO_GC_PER_DAY
        else:
            columns[name] = values.mean()
        if f'{name}_QC' in hh.columns:
            columns[f'{name}_QC'] = good_fraction(hh[f'{name}_QC'])
        if name == 'USTAR':
            columns['USTAR_QC'] = hh[name].notna().groupby(day.values).mean()
        if name in _DAY_NIGHT:
            for label, part in (('NIGHT', night), ('DAY', ~night)):
                subset = hh[name].where(part).groupby(day.values)
                columns[f'{name}_{label}'] = subset.mean()
                columns[f'{name}_{label}_SD'] = subset.std()
                if f'{name}_QC' in hh.columns:
                    columns[f'{name}_{label}_QC'] = good_fraction(hh[f'{name}_QC'], part)
    daily = pd.DataFrame(columns)
    daily.index = pd.DatetimeIndex(daily.index)

    if resolution == 'DD':
        out = daily
        timestamp = daily.index.to_period('D')
    elif resolution in ('MM', 'YY'):
        key = daily.index.to_period(RESOLUTIONS[resolution])
        out = daily.groupby(key).mean()
        if resolution == 'YY':
            for name in _SUMMED + ('NEE_VUT_REF',):
                if name in daily.columns:
                    out[name] = daily[name].groupby(key).sum(min_count=1)
            out = out.drop(columns=[c for c in ('SW_IN_POT', 'NIGHT_D') if c in out.columns])
        timestamp = out.index
    else:
        key = daily.index.year * 100 + _week_index(daily.index)
        out = daily.groupby(key).mean()
        years, weeks = out.index.values // 100, out.index.values % 100
        start = pd.to_datetime(years.astype(str), format='%Y') + pd.to_timedelta(weeks * 7, unit='D')
        end = pd.DatetimeIndex(np.where(weeks == 51, pd.to_datetime((years + 1).astype(str), format='%Y'),
                                        start + pd.Timedelta(days=7)))
        timestamp = pd.arrays.IntervalArray.from_arrays(start, end, closed='left')

    out = out.reset_index(drop=True)
    out.insert(0, 'TIMESTAMP', timestamp)
    return out
