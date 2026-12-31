__all__ = [
    'FLUX_DIR', 'FLUXNET_DIR', 'TERN_DIR', 'AMERIFLUX_DIR',
    'latest_fluxnet_snapshot_path', 'load_fluxnet_snapshot', 'get_fluxnet_sites', 'FLUXNETSite'
]

import fluxnet_shuttle as shuttle
import pandas as pd
import geopandas as gpd
import pathlib
from typing import Literal
import zipfile
import warnings

import os
import datetime

from eddy.util import DATA_DIR, logger_data
from eddy.util import standardise_df
from eddy.flux._fluxmet import format_fluxnet

FLUX_DIR = DATA_DIR / 'flux'
FLUXNET_DIR = FLUX_DIR / 'FLUXNET'
TERN_DIR = FLUX_DIR / 'TERN'
AMERIFLUX_DIR = FLUX_DIR / 'AmeriFlux'

_dirs = [FLUX_DIR, FLUXNET_DIR, FLUXNET_DIR / 'sites', TERN_DIR, AMERIFLUX_DIR]
for _dir in _dirs:
    if not _dir.exists():
        os.makedirs(_dir)

def latest_fluxnet_snapshot_path():
    '''Find the latest FLUXNET snapshot file on disk, or raise an error if none are found.'''
    files = [f for f in FLUXNET_DIR.iterdir() if f.is_file() and f.suffix == '.csv' and f.name.startswith('fluxnet_shuttle_snapshot_')]
    if len(files) == 0:
        raise FileNotFoundError(f"No CSV files found in directory {FLUXNET_DIR}.")
    
    # sort by datetime in filename
    latest_file = max(files, key=lambda f: datetime.datetime.strptime(f.name.split('_')[-1].replace('.csv', ''), '%Y%m%dT%H%M%S'))
    return FLUXNET_DIR / latest_file

@standardise_df
async def load_fluxnet_snapshot(*, return_type: Literal['gdf', 'df', 'path'] = 'gdf', force_download:bool=False) -> gpd.GeoDataFrame | pd.DataFrame | pathlib.Path:
    '''
    Loads the latest FLUXNET snapshot from disk, or downloads it if none have been downloaded.
    Must be run in an async context (`async with` or `await load_fluxnet_snapshot()`) due to
    fluxnet_shuttle requirements.

    Parameters
    ----------
    return_type : Literal['gdf', 'df', 'path'], optional
        The type of object to return. If 'gdf', returns a GeoDataFrame. If 'df', returns a regular pandas DataFrame. If 'path', returns the path to the snapshot file. Default is 'gdf'.
    force_download : bool, optional
        If True, forces a download of the latest FLUXNET snapshot even if one is already present on disk. \
        Default is False.
    
    Returns
    -------
    GeoDataFrame or DataFrame
    '''
    return_type = return_type.lower()
    if return_type not in ['gdf', 'df', 'path']:
        raise ValueError(f"Invalid return_type '{return_type}'. Must be one of 'gdf', 'df', or 'path'.")

    if force_download:
        logger_data.info('DOWNLOADING FLUXNET SNAPSHOT - force_download=True')
        snapshot_filepath = await shuttle.listall(output_dir = FLUXNET_DIR)
    else:
        try:
            snapshot_filepath = latest_fluxnet_snapshot_path()
            logger_data.info(f'LOADED FLUXNET SNAPSHOT - loaded latest file with fname="{snapshot_filepath}" from disk')
        except FileNotFoundError as e:
            print(f'No local snapshot file found, downloading from FLUXNET.')
            logger_data.info('DOWNLOADING FLUXNET SNAPSHOT - no local file found')
            snapshot_filepath = await shuttle.listall(output_dir = FLUXNET_DIR)

    snapshot_date = datetime.datetime.strptime(snapshot_filepath.name.split('_')[-1].replace('.csv', ''), '%Y%m%dT%H%M%S')
    print(f'Loaded FLUXNET snapshot from {snapshot_date}')

    if return_type == 'path':
        return snapshot_filepath
    out = standardise_df(pd.read_csv(snapshot_filepath))
    if return_type == 'df':
        return out
    return gpd.GeoDataFrame(out, geometry=gpd.points_from_xy(out['location_long'], out['location_lat'], crs = 'EPSG:4326'))


def _find_local_fluxnet_site_files(sites: list[str], search_dir: pathlib.Path = FLUXNET_DIR / 'sites'):
    '''
    Finds local FLUXNET site .zip files in the specified directory. Returns a dictionary with two keys:
    - 'found_paths': a dict mapping site ids to the .zip file for each found site (the most recently modified, if there are several)
    - 'missing_sites': a list of site names that were not found in the directory
    '''
    if not isinstance(search_dir, pathlib.Path):
        search_dir = pathlib.Path(search_dir)
    if not search_dir.is_dir():
        raise NotADirectoryError(f"Directory {search_dir} does not exist.")

    zips = {}
    for f in search_dir.glob('*.zip'):
        parts = f.stem.split('_')
        if len(parts) > 1 and parts[1] in sites:
            zips.setdefault(parts[1], []).append(f)
    out = {'found_paths': {}, 'missing_sites': [site for site in sites if site not in zips]}
    for site, files in zips.items():
        if len(files) > 1:
            logger_data.warning(f"MULTIPLE FILES FOUND FOR FLUXNET SITE - {site}: {[f.name for f in files]}. Using the most recently modified.")
        out['found_paths'][site] = max(files, key=lambda f: f.stat().st_mtime)
    return out

async def get_fluxnet_sites(
        sites:list[str]|str, *, 
        snapshot_filepath:pathlib.Path | Literal['latest'] = 'latest', 
        force_download:bool=False
    ) -> dict[str, 'FLUXNETSite'|None]:
    '''
    Gets the FLUXNETSite objects for the specified sites as a dict. 
    If the site files are not found locally, they will be downloaded from the FLUXNET snapshot file.
    Can be used to download latest data using `force_download=True`.
    
    Parameters
    ----------
    sites : str or list of str
        The site ids to load, or a single site id.
    snapshot_filepath : pathlib.Path or 'latest', optional
        The path to the FLUXNET snapshot file to use for downloading site files.
        If 'latest', the function will use the latest snapshot file on disk (if available). 
        Default is 'latest'.
    force_download : bool, optional
        If True, forces a download of the specified FLUXNET site files even if they are already present on disk. 
        Default is False.
        
    Returns
    -------
    dict of str: FLUXNETSite or None
        Keys are site IDs, values are FLUXNETSite objects. If a site could not be found or downloaded, the value will be None.
    '''
    if isinstance(sites, str):
        sites = [sites]

    if snapshot_filepath == 'latest':
        snapshot_filepath = latest_fluxnet_snapshot_path()
    else:
        try:
            snapshot_filepath = pathlib.Path(snapshot_filepath)
        except Exception as e:
            logger_data.error(f"Error occurred while converting snapshot_filepath to pathlib.Path: {e}")
            raise e
            

    sites_dir = FLUXNET_DIR / 'sites'
    
    if force_download:
        logger_data.info(f"FORCE DOWNLOADING FLUXNET SITE DATA - {sites}")
        sites_to_download = sites
        out = {}
    else:
        search_results = _find_local_fluxnet_site_files(sites, search_dir = sites_dir)
        if len(search_results['missing_sites']) > 0:
            logger_data.info(f"SITE DATA NOT FOUND LOCALLY - {search_results['missing_sites']}")
        sites_to_download = search_results['missing_sites']
        out = search_results['found_paths']
        
    if sites_to_download:
        logger_data.info(f"DOWNLOADING FLUXNET SITE DATA - {sites_to_download}")
        fnames = await shuttle.download(sites_to_download, snapshot_file=snapshot_filepath, output_dir = sites_dir)
        for site in sites_to_download:
            candidate_files = [fname for fname in fnames if site in fname]
            if len(candidate_files) == 1:
                out[site] = sites_dir / candidate_files[0]
            elif len(candidate_files) == 0:
                logger_data.warning(f"COULD NOT DOWNLOAD FLUXNET SITE DATA - {site} not found in snapshot file")
                out[site] = None
            else:
                logger_data.warning(f"MULTIPLE FILES FOUND FOR FLUXNET SITE - {site} found in snapshot file: {candidate_files}. Using the first one.")
                out[site] = sites_dir / candidate_files[0]

    for site_id, zip_file in out.items():
        if zip_file is not None:
            out[site_id] = FLUXNETSite.from_zip(zip_file)

    return out


class FLUXNETSite:
    '''
    A FLUXNET site object that contains the site id, path to the site's .zip file, and a methods to load the data.
    
    Attributes
    ----------
    site_id : str
        The site id of the FLUXNET site.
    zip_path : pathlib.Path or None
        The path to the .zip file containing the site data. None if not downloaded.
    metadata_file : str
        The name of the metadata (BIF) file inside the .zip file.
    network_code : str
        The network code of the FLUXNET site.
    start_year : int
        The start year of the FLUXNET site data.
    end_year : int
        The end year of the FLUXNET site data.
    oneflux_version : str
        The major version of the OneFlux used to process the site data, e.g. 'v2.2'.
    release_version : str
        The release version of the FLUXNET site data.
    data_available : bool
        Whether the .zip file exists and contains data files.
    metadata : pandas.DataFrame
        The metadata file (BIF) for the site as a pandas DataFrame.
    bif : pandas.DataFrame
        The BIF file for the site as a pandas DataFrame. Alias for `metadata`.
    
    Methods
    -------
    download(snapshot_filepath:pathlib.Path | Literal['latest']='latest', force_download:bool=False)
        Download the site data from the FLUXNET snapshot file.
    from_zip(zip_file:pathlib.Path)
        Create a FLUXNET site object from a .zip file containing the site data.
        Class method, returning a new instance of the class.
    from_download(site_id:str, snapshot_filepath:pathlib.Path|Literal['latest']='latest', force_download:bool=False)
        Create a FLUXNET site object by downloading the site data from the FLUXNET snapshot file.
        Class method, returning a new instance of the class.
    fluxmet(time_resolution: Literal['HH', 'DD', 'WW', 'MM', 'YY'] ='HH', raw:bool=False)
        Load the continuous flux and meteorological data (FLUXMET) for the site at the specified time resolution.
    bifvarinfo(time_resolution: Literal['HH', 'DD', 'WW', 'MM', 'YY'] ='HH')
        Load the variable information (BIFVARINFO) for the site at the specified time resolution.
    era5(time_resolution: Literal['HH', 'DD', 'WW', 'MM', 'YY'] ='HH', raw:bool=False)
        Load the ERA5 reanalysis data for the site at the specified time resolution.
    
    '''

    def __init__(self, site_id:str, *, zip_path:pathlib.Path|None=None):
        '''
        Create a FLUXNET site object.

        Parameters
        ----------
        site_id : str
            The site id of the FLUXNET site to load. Must be a valid site id in the latest 
            FLUXNET snapshot file.
        zip_path : pathlib.Path or None, optional
            The .zip file containing the site data. If None (default), the site's .zip file in
            `FLUXNET_DIR / 'sites'` is used.
        '''

        latest_snapshot = pd.read_csv(latest_fluxnet_snapshot_path())
        if site_id not in latest_snapshot['site_id'].values:
            raise ValueError(f"Could not find site id '{site_id}' in the latest FLUXNET snapshot file - either update the snapshot file, or check the site id.")

        self.site_id = site_id
        self.id = site_id  # alias for self.site_id
        if zip_path is None:
            zip_path = _find_local_fluxnet_site_files([site_id])['found_paths'].get(site_id)
        self.zip_path = None if zip_path is None else pathlib.Path(zip_path)
        if not self.data_available:
            warnings.warn(f"Data for site '{site_id}' not found in {FLUXNET_DIR / 'sites'}. Try downloading with `await site.download()`.")
        else:
            self.__finish_init__()  # initialise metadata if data is available

    def __finish_init__(self):
        '''Initialisation to occur after data has been made available.'''
        self._require_data()
        self.metadata_file = next((n for n in self._members() if '_BIF_' in n), None)  # only one BIF file per site
        if self.metadata_file is None:
            raise FileNotFoundError(f"No metadata file found for site '{self.site_id}' in '{self.zip_path}'.")

        # extract metadata from the filename
        parts = pathlib.PurePosixPath(self.metadata_file).stem.split('_')
        self.network_code = parts[0]

        yrs = parts[4].split('-')
        self.start_year = int(yrs[0])
        self.end_year = int(yrs[1])

        self.oneflux_version = parts[5]
        self.release_version = parts[6]
        return self  # return self to allow for method chaining
    
    async def download(self, snapshot_filepath:pathlib.Path | Literal['latest'] = 'latest', force_download:bool=False):
        '''
        Download the site data from the FLUXNET snapshot file. If the site data is already present on disk, 
        it will not be downloaded again unless `force_download` is set to True.

        Parameters
        ----------
        snapshot_filepath : pathlib.Path or 'latest', optional
            The path to the FLUXNET snapshot file to use for downloading site files.
            If 'latest', the function will use the latest snapshot file on disk (if available). 
            Default is 'latest'.
        force_download : bool, optional
            If True, forces a download of the specified FLUXNET site files even if they are already present on disk. 
            Default is False.
        '''
        out = await get_fluxnet_sites(self.site_id, snapshot_filepath=snapshot_filepath, force_download=force_download)
        if self.site_id not in out or out[self.site_id] is None:
            raise FileNotFoundError(f"Could not download site data for site '{self.site_id}'.")
        self.zip_path = out[self.site_id].zip_path
        self.__finish_init__()
        return self  # return self to allow for method chaining

    @classmethod
    def from_zip(cls, zip_file:pathlib.Path) -> 'FLUXNETSite':
        '''
        Create a FLUXNET site object from a .zip file containing the site data. The .zip file must contain a BIF file.

        Parameters
        ----------
        zip_file : pathlib.Path
            The path to the .zip file containing the site data.
        
        Returns
        -------
        FLUXNETSite
        '''
        if not isinstance(zip_file, pathlib.Path):
            zip_file = pathlib.Path(zip_file)
        if not zip_file.is_file():
            raise FileNotFoundError(f"File {zip_file} does not exist.")
        
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            bif_file = next((f for f in zip_ref.namelist() if '_BIF_' in f), None)
            if bif_file is None:
                raise FileNotFoundError(f"No BIF file found in .zip file {zip_file}.")
            site_id = pathlib.PurePosixPath(bif_file).name.split('_')[1]

        return cls(site_id, zip_path=zip_file)

    @classmethod
    async def from_download(cls, site_id:str, snapshot_filepath:pathlib.Path | Literal['latest'] = 'latest', force_download:bool=False) -> 'FLUXNETSite':
        '''
        Create a FLUXNET site object by downloading the site data from the FLUXNET snapshot file.

        Parameters
        ----------
        site_id : str
            The site id of the FLUXNET site to load. Must be a valid site id in the latest 
            FLUXNET snapshot file.
        snapshot_filepath : pathlib.Path or 'latest', optional
            The path to the FLUXNET snapshot file to use for downloading site files.
            If 'latest', the function will use the latest snapshot file on disk (if available). 
            Default is 'latest'.
        force_download : bool, optional
            If True, forces a download of the specified FLUXNET site files even if they are already present on disk. 
            Default is False.
        
        Returns
        -------
        FLUXNETSite
        '''
        out = await get_fluxnet_sites(site_id, snapshot_filepath=snapshot_filepath, force_download=force_download)
        if site_id not in out or out[site_id] is None:
            raise FileNotFoundError(f"Could not download site data for site '{site_id}'.")
        return out[site_id]

    @classmethod
    def multiple(cls, site_ids:list[str]) -> tuple['FLUXNETSite']:
        '''
        Create multiple FLUXNET site objects from a list of site ids.

        Parameters
        ----------
        site_ids : list of str
            A list of site ids of the FLUXNET sites to load. Must be valid site ids in the latest 
            FLUXNET snapshot file.
        
        Returns
        -------
        tuple of FLUXNETSite
        '''
        return tuple([cls(site_id) for site_id in site_ids])

    # --- reading and checking data -----------------------------------------------------------------
    @property
    def data_available(self) -> bool:
        '''Check if the site's .zip file exists and contains data files.'''
        if self.zip_path is None or not self.zip_path.is_file():
            return False
        return any('_FLUXNET_' in n for n in self._members())

    def _require_data(self):
        if not self.data_available:
            raise FileNotFoundError(f"No data files found for site '{self.site_id}' (zip_path={self.zip_path}). Try downloading with `await site.download()`.")

    def _members(self) -> list[str]:
        '''The names of the files inside the site's .zip file.'''
        with zipfile.ZipFile(self.zip_path) as zf:
            return zf.namelist()

    def _read_csv(self, member:str) -> pd.DataFrame:
        '''Read a CSV file inside the site's .zip file.'''
        self._require_data()
        with zipfile.ZipFile(self.zip_path) as zf:
            try:
                with zf.open(member) as f:
                    return pd.read_csv(f)
            except UnicodeDecodeError:  # BIFVARINFO files coarser than HH are Latin-1
                with zf.open(member) as f:
                    return pd.read_csv(f, encoding='latin-1')

    def _data_file_name(self, 
                        data_type:Literal['FLUXMET', 'BIF', 'BIFVARINFO', 'ERA5'], 
                        time_resolution: Literal['HH', 'DD', 'WW', 'MM', 'YY'] = 'HH'
                        ) -> str:
        '''
        Get the name of the data file inside the site's .zip file for the specified data type and time resolution.

        Parameters
        ----------
        data_type : str
            The type of data to load. Must be one of 'FLUXMET', 'BIF', 'BIFVARINFO', or 'ERA5'.
        time_resolution : Literal['HH', 'DD', 'WW', 'MM', 'YY'], optional
            The time resolution of the data to load. Must be one of 'HH' (half-hourly), 'DD' (daily), 
            'WW' (weekly), 'MM' (monthly) or 'YY' (yearly). Default is 'HH'.

        Returns
        -------
        str
            The name of the data file inside the .zip file.
        '''
        self._require_data()

        data_type = data_type.upper()
        time_resolution = time_resolution.upper()

        # allow passing of literal names - all filenames start with FLUXNET_
        if data_type.startswith('FLUXNET_'):
            data_type = data_type.replace('FLUXNET_', '')

        if data_type not in ['FLUXMET', 'BIFVARINFO', 'ERA5', 'BIF']:
            raise ValueError(f"Invalid data_type '{data_type}'. Must be one of 'FLUXMET', 'BIFVARINFO', 'ERA5', or 'BIF'.")
        if time_resolution not in ['HH', 'DD', 'WW', 'MM', 'YY']:
            raise ValueError(f"Invalid time_resolution '{time_resolution}'. Must be one of 'HH', 'DD', 'WW', 'MM' or 'YY'.")

        if data_type == 'BIF':
            return self.metadata_file
        
        # the year range differs between products (ERA5 covers more years than the site data)
        prefix = f'{self.network_code}_{self.site_id}_FLUXNET_{data_type}_{time_resolution}_'
        suffix = f'_{self.oneflux_version}_{self.release_version}.csv'
        file_name = next((n for n in self._members() if n.startswith(prefix) and n.endswith(suffix)), None)
        if file_name is None:
            raise FileNotFoundError(f"No {data_type} file found for site '{self.site_id}' with time resolution '{time_resolution}' in '{self.zip_path}'.\nExpected a file name matching '{prefix}*{suffix}'")
        return file_name

    # --- Metadata and variable info -----------------------------------------------------------------
    @classmethod
    def fluxnet_vars(cls, drop_section_headers:bool=True) -> pd.DataFrame:
        '''
        Load the FLUXNET variable information file (fluxnet_variables.csv) as a pandas DataFrame.

        Parameters
        ----------
        drop_section_headers : bool, optional
            If True, drops the section header rows from the DataFrame. Default is True.
        
        Returns
        -------
        pandas.DataFrame
            The FLUXNET variable information as a pandas DataFrame.
        '''  # TODO: download fluxnet_variables.csv if not found locally - need to find source
        df = pd.read_csv(FLUXNET_DIR / 'fluxnet_variables.csv', index_col=0)
        if drop_section_headers:
            df.dropna(how='any', inplace=True)
        return df

    @property
    def data_policy_and_license(self) -> str:
        '''The contents of the data policy file (DATA_POLICY_LICENSE_AND_INSTRUCTIONS.txt) for the site as a string.'''
        self._require_data()
        with zipfile.ZipFile(self.zip_path) as zf:
            return zf.read('DATA_POLICY_LICENSE_AND_INSTRUCTIONS.txt').decode()

    @property
    def metadata(self) -> pd.DataFrame:
        '''The metadata file (BIF) for the site as a pandas DataFrame.'''
        df = self._read_csv(self.metadata_file)
        df[['VARIABLE_GROUP', 'VARIABLE']] = df[['VARIABLE_GROUP', 'VARIABLE']].astype('category')
        return df.set_index(['SITE_ID', 'GROUP_ID'])

    @property
    def bif(self) -> pd.DataFrame:
        '''The BIF file for the site as a pandas DataFrame. Wrapper for self.metadata.'''
        return self.metadata

    def bifvarinfo(self, time_resolution: Literal['HH', 'DD', 'WW', 'MM', 'YY'] = 'HH'):
        '''
        Load the variable information (BIFVARINFO) for the site.
        '''
        df = self._read_csv(self._data_file_name('BIFVARINFO', time_resolution))
        df[['VARIABLE_GROUP', 'VARIABLE']] = df[['VARIABLE_GROUP', 'VARIABLE']].astype('category')
        return df

    # --- Data loading methods -----------------------------------------------------------------
    def fluxmet(self, time_resolution: Literal['HH', 'DD', 'WW', 'MM', 'YY'] = 'HH', *, raw: bool = False) -> pd.DataFrame:
        '''
        Load the continuous flux and meteorological data (FLUXMET) for the site at 
        the specified time resolution.

        Parameters
        ----------
        time_resolution : Literal['HH', 'DD', 'WW', 'MM', 'YY'], optional
            The time resolution of the data to load. Must be one of 'HH' (half-hourly), 'DD' (daily), 
            'WW' (weekly), 'MM' (monthly) or 'YY' (yearly). Default is 'HH'.
        raw : bool, optional
            If True, return the CSV as stored. If False (default), missing values (-9999) are NaN and
            the timestamps are one `TIMESTAMP` column: a `pd.Period`, or a `pd.Interval` for 'WW'.
        
        Returns
        -------
        pandas.DataFrame
            The FLUXMET data, formatted according to `raw`.
        '''
        df = self._read_csv(self._data_file_name('FLUXMET', time_resolution))
        return df if raw else format_fluxnet(df, time_resolution)

    def era5(self, time_resolution: Literal['HH', 'DD', 'WW', 'MM', 'YY'] = 'HH', *, raw: bool = False) -> pd.DataFrame:
        '''
        Load the ERA5 reanalysis data for the site at the specified time resolution.

        Parameters
        ----------
        time_resolution : Literal['HH', 'DD', 'WW', 'MM', 'YY'], optional
            The time resolution of the data to load. Default is 'HH'.
        raw : bool, optional
            If True, return the CSV as stored. If False (default), formatted as in `fluxmet`.

        Returns
        -------
        pandas.DataFrame
            The ERA5 data, formatted according to `raw`.
        '''
        df = self._read_csv(self._data_file_name('ERA5', time_resolution))
        return df if raw else format_fluxnet(df, time_resolution)

    def __repr__(self):
        return self.__str__()

    def __str__(self):
        return f"FLUXNETSite(site_id='{self.site_id}', data_available={self.data_available})"


