'''
Test whether wakes change the u* thresholds that ONEFlux's `ustar_mp` program finds for the CWEX towers.

Run with `python -m eddy.flux.oneflux` (`--help` lists the options). Requires `ustar_mp`, built by running
`make -C oneflux_steps` in a clone of https://github.com/fluxnet/ONEFlux.
'''

__all__ = ['despike_nee', 'write_input', 'run_ustar_mp', 'wake_threshold_test']

import argparse
import pathlib
import subprocess
import tempfile

import numpy as np
import pandas as pd

from eddy.util import OUT_DIR
from eddy.flux.cwex import CWEX

USTAR_MP = pathlib.Path.home() / 'bin' / 'oneflux' / 'ustar_mp'
GAS_ANALYSER_STATIONS = ('NCAR1', 'NCAR3')

MISSING = -9999
NIGHT_SW_IN = 10.0  # W m-2, night limit in ustar_mp (SWIN_FOR_NIGHT)
MIN_PER_CLASS = 100  # half-hours per temperature class needed by ustar_mp (TA_CLASS_MIN_SAMPLE)
MAX_TA_CLASSES = 7  # ustar_mp default (TA_CLASSES_COUNT)
ONE_SEASON = ','.join(str(month) for month in range(1, 13))


def despike_nee(nee: pd.Series, night: pd.Series, *, z: float = 4.0, window_days: int = 13) -> pd.Series:
    '''
    Remove NEE spikes with the double-difference method of Papale et al. (2006), for day and night separately.

    Parameters
    ----------
    nee : pd.Series
        Half-hourly NEE. Missing half-hours must be NaN, not absent.
    night : pd.Series
        True for night half-hours, with the same index as `nee`.
    z : float, optional
        The threshold, in robust standard deviations. Defaults to 4.0.
    window_days : int, optional
        The length in days of the blocks over which the standard deviation is taken. Defaults to 13.

    Returns
    -------
    pd.Series
        NEE with spikes set to NaN.
    '''
    out = nee.copy()
    for part in (night, ~night):
        values = nee[part].dropna()
        diff = (values - values.shift(1)) - (values.shift(-1) - values)
        block = pd.Series(np.arange(len(nee)) // (window_days * 48), index=nee.index)[values.index]
        centre = diff.groupby(block).transform('median')
        mad = (diff - centre).abs().groupby(block).transform('median')
        out[values.index[(diff - centre).abs() > z * mad / 0.6745]] = np.nan
    return out


def night_table(cwex: CWEX, station: str, wake) -> pd.DataFrame:
    '''Calculate the half-hourly `ustar_mp` inputs for a given station, with columns flagging valid nights, wake candidates and known wind directions.'''
    df = cwex.fluxmet(station=station)[station]
    out = pd.DataFrame({
        'start': df['TIMESTAMP'].dt.start_time, 'NEE': df['NEE_VUT_REF'], 'TA': df['TA_F_MDS'],
        'USTAR': df['USTAR'], 'SW_IN': df['SW_IN_F'],
    })
    night = out['SW_IN'] < NIGHT_SW_IN
    out['NEE'] = despike_nee(out['NEE'], night)

    utc = (out['start'] - pd.Timedelta(hours=cwex.utc_offset_h)).values
    out['waked'] = wake.at(utc, station=station)
    known = pd.Series(np.isfinite(wake.direction[:, wake.stations.index(station)]), index=pd.DatetimeIndex(wake.times))
    out['direction_known'] = known.reindex(pd.DatetimeIndex(utc), fill_value=False).to_numpy()
    out['valid_night'] = night & out[['NEE', 'TA', 'USTAR', 'SW_IN']].notna().all(axis=1)
    return out


def write_input(table: pd.DataFrame, path: pathlib.Path, *, site: str, lat: float, lon: float,
                utc_offset_h: float, height_m: float, drop: np.ndarray|None = None):
    '''
    Write the input file for `ustar_mp`, containing a tower's half-hourly data. 
    Covers the whole calendar year in which `table` starts.

    Parameters
    ----------
    table : pd.DataFrame
        Half-hourly data with columns 'start' (local standard time), 'NEE' (umol m-2 s-1), 'TA' (degrees C),
        'USTAR' (m s-1) and 'SW_IN' (W m-2). Half-hours of the year that are not in `table` are written as missing.
    path : pathlib.Path
        The file to write. `ustar_mp` expects a name of the form `{site}_qca_ustar_{year}.csv`.
    site : str
        The site code, in the form XX-XXX.
    lat, lon : float
        The tower's coordinates in degrees.
    utc_offset_h : float
        Hours from UTC to local standard time.
    height_m : float
        The measurement height in metres.
    drop : np.ndarray or None, optional
        True for rows of `table` whose NEE is written as missing. If None (default), none are.
    '''
    year = table['start'].iloc[0].year
    start = pd.date_range(f'{year}-01-01', f'{year + 1}-01-01', freq='30min', inclusive='left')
    first = f'{start[0]:%Y%m%d%H%M}'
    header = [
        f'site,{site}', f'year,{year}', f'lat,{lat:.6f}', f'lon,{lon:.6f}',
        f'timezone,{first},{utc_offset_h:g}', f'htower,{first},{height_m:g}', 'timeres,halfhourly',
        'sc_negl,1', 'notes,written by eddy.flux.oneflux',
    ]
    data = table[['USTAR', 'NEE', 'TA', 'SW_IN']].copy()
    if drop is not None:
        data.loc[np.asarray(drop), 'NEE'] = np.nan
    data = data.set_index(pd.DatetimeIndex(table['start'])).reindex(start)
    data.insert(0, 'TIMESTAMP_START', start.strftime('%Y%m%d%H%M'))
    data.insert(1, 'TIMESTAMP_END', (start + pd.Timedelta(minutes=30)).strftime('%Y%m%d%H%M'))
    body = data.to_csv(index=False, na_rep=str(MISSING), float_format='%.6g', lineterminator='\n')
    path.write_text('\n'.join(header) + '\n' + body)


def run_ustar_mp(in_dir: pathlib.Path, out_dir: pathlib.Path, *, exe: pathlib.Path = USTAR_MP, ta_classes: int = 7) -> dict:
    '''
    Estimate a u* threshold with `ustar_mp`, treating the whole record as one season.

    Parameters
    ----------
    in_dir : pathlib.Path
        A directory holding one input file, as written by `write_input`.
    out_dir : pathlib.Path
        The directory for the `ustar_mp` output. Created if needed, and any earlier results in it are cleared.
    exe : pathlib.Path, optional
        The `ustar_mp` program. Defaults to `~/bin/oneflux/ustar_mp`.
    ta_classes : int, optional
        The number of temperature classes. Each needs at least 100 night half-hours. Defaults to 7.

    Returns
    -------
    dict
        Thresholds are in m s-1, and NaN if none was found.
        - `threshold`: the threshold from all the half-hours
        - `p5`, `p50`, `p95`: percentiles of the thresholds from 100 bootstraps
        - `n_bootstrap`: the number of bootstraps that gave a threshold

    Raises
    ------
    RuntimeError
        If `ustar_mp` fails, or does not process exactly one file.
    '''
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob('*_usmp_*.txt'):
        old.write_text('')  # so that a failed run cannot be read as the previous result
    result = subprocess.run(
        [str(exe), f'-input_path={in_dir}/', f'-output_path={out_dir}/', f'-groupby={ONE_SEASON}',
         f'-ta_classes={ta_classes}', '-no_random_seed'],
        capture_output=True, text=True
    )
    files = [f for f in out_dir.glob('*_usmp_*.txt') if f.stat().st_size]
    if result.returncode or ' 1 processed' not in result.stdout or len(files) != 1:
        raise RuntimeError(f'ustar_mp failed on {in_dir}:\n{result.stdout}{result.stderr}')

    lines = files[0].read_text().splitlines()
    find = lambda text: next((i for i, line in enumerate(lines) if text in line), None)
    number = lambda line: float(line.split()[0])
    # 10 is ustar_mp's code for 'no threshold found'
    clean = lambda value: np.nan if value == MISSING or value >= 10 else value

    out = {'threshold': clean(number(lines[find('ustar threshold by season') + 2])),
           'p5': np.nan, 'p50': np.nan, 'p95': np.nan, 'n_bootstrap': 0}
    percentiles = find('-- percentiles')
    sorted_values = next(i for i, line in enumerate(lines) if line.strip() == 'forward mode 2')
    values = [number(line) for line in lines[sorted_values + 1:sorted_values + 101] if line.strip()]
    out['n_bootstrap'] = sum(np.isfinite(clean(v)) for v in values)
    if percentiles is not None and not lines[percentiles + 1].startswith('not enough'):
        levels = [clean(number(line)) for line in lines[percentiles + 1:percentiles + 10]]  # 1, 5, 10, 25, 50, 75, 90, 95, 99
        out.update(p5=levels[1], p50=levels[4], p95=levels[7])
    return out


def wake_threshold_test(cwex: CWEX, station: str, wake, *, out_dir: pathlib.Path, exe: pathlib.Path = USTAR_MP,
                        draws: int = 200, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    '''
    Compare a tower's u* threshold with and without waked night half-hours. The change is judged against
    removing the same number of night half-hours at random.

    Parameters
    ----------
    cwex : CWEX
        The CWEX data.
    station : str
        The name of a tower with a gas analyser ('NCAR1' or 'NCAR3').
    wake : WakeCandidates
        The wake candidates, covering `station`.
    out_dir : pathlib.Path
        The directory for the `ustar_mp` inputs and outputs. Those of the random removals are not kept.
    exe : pathlib.Path, optional
        The `ustar_mp` program. Defaults to `~/bin/oneflux/ustar_mp`.
    draws : int, optional
        The number of random removals, each needing one run of `ustar_mp`. Defaults to 200.
    seed : int, optional
        The seed for choosing the random half-hours. Defaults to 0.

    Returns
    -------
    runs : pandas.DataFrame
        The `run_ustar_mp` results, one row per run. `version` is 'all' (every half-hour), 'unwaked' (without
        the waked half-hours) or 'random' (one random removal).
    summary : dict
        Thresholds are bootstrap medians (`p50`) in m s-1.
        - `station`: the tower
        - `night_half_hours`, `waked`: the number of valid night half-hours, and how many are wake candidates
        - `direction_unknown`: valid night half-hours without a wind direction, which count as unwaked
        - `ta_classes`: the number of temperature classes used in every run
        - `all`, `all_p5`, `all_p95`: the threshold from every half-hour, and its bootstrap percentiles
        - `unwaked`: the threshold without the waked half-hours
        - `random_median`, `random_p2.5`, `random_p97.5`: median and percentiles over the random removals
        - `p_value`: the two-sided probability of a change as large as `unwaked`'s from random removal
        - `removed_by_all`, `removed_by_unwaked`: the fraction of valid night half-hours below each threshold

    Raises
    ------
    ValueError
        If the tower has no waked night half-hours, or too few unwaked ones for one temperature class.

    Notes
    -----
    - Wake candidates come from particular wind directions, so a small `p_value` may reflect the conditions
      in those directions (e.g. temperature, stability, fetch) rather than the wake.
    - The result depends on the wind instrument used for `wake` (see `CWEX.wake_candidates`).
    - NEE has no storage term or spectral correction (see `CWEX.fluxmet`), and nights are identified from ERA5's SW_IN.
    - NEE is despiked with `despike_nee`, not ONEFlux's `qc_auto` step.
    '''
    table = night_table(cwex, station, wake)
    valid, waked = table['valid_night'].to_numpy(), (table['valid_night'] & table['waked']).to_numpy()
    n_valid, n_waked = int(valid.sum()), int(waked.sum())
    if not n_waked:
        raise ValueError(f'{station} has no waked night half-hours with these turbines.')
    # the number of night half-hours in a bootstrap sample varies, so allow for three standard deviations fewer
    n_unwaked = n_valid - n_waked
    ta_classes = min(MAX_TA_CLASSES, int((n_unwaked - 3 * n_unwaked ** 0.5) // MIN_PER_CLASS))
    if ta_classes < 1:
        raise ValueError(f'{station} has too few unwaked night half-hours ({n_unwaked}).')

    point = cwex.towers.to_crs('EPSG:4326').loc[station].geometry
    site = f'CW-NC{station[-1]}'  # ONEFlux needs a code like XX-XXX; US-NC1 is a real AmeriFlux site
    header = dict(site=site, lat=point.y, lon=point.x, utc_offset_h=cwex.utc_offset_h, height_m=cwex.sonic_height_m)
    name = f'{site}_qca_ustar_{table["start"].iloc[0].year}.csv'

    def run(directory: pathlib.Path, drop: np.ndarray|None) -> dict:
        (directory / 'input').mkdir(parents=True, exist_ok=True)
        write_input(table, directory / 'input' / name, drop=drop, **header)
        return run_ustar_mp(directory / 'input', directory / 'output', exe=exe, ta_classes=ta_classes)

    runs = [{'version': 'all', **run(out_dir / station / 'all', None)},
            {'version': 'unwaked', **run(out_dir / station / 'unwaked', waked)}]
    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory() as tmp:
        for _ in range(draws):
            drop = np.zeros(len(table), dtype=bool)
            drop[rng.choice(np.flatnonzero(valid), n_waked, replace=False)] = True
            runs.append({'version': 'random', **run(pathlib.Path(tmp), drop)})
    runs = pd.DataFrame(runs)
    runs.insert(0, 'station', station)

    every, unwaked = runs['p50'].iloc[0], runs['p50'].iloc[1]
    random = runs.loc[runs['version'] == 'random', 'p50'].dropna()
    ustar = table.loc[valid, 'USTAR']
    summary = {
        'station': station, 'night_half_hours': n_valid, 'waked': n_waked,
        'direction_unknown': int((table['valid_night'] & ~table['direction_known']).sum()),
        'ta_classes': ta_classes,
        'all': every, 'all_p5': runs['p5'].iloc[0], 'all_p95': runs['p95'].iloc[0],
        'unwaked': unwaked,
        'random_median': random.median(), 'random_p2.5': random.quantile(0.025), 'random_p97.5': random.quantile(0.975),
        # two-sided, against the median of the random removals; the +1s count the observed result itself
        'p_value': (1 + ((random - random.median()).abs() >= abs(unwaked - random.median())).sum()) / (1 + len(random))
                   if np.isfinite(unwaked) and len(random) else np.nan,
        # the same half-hours filtered with each threshold
        'removed_by_all': (ustar < every).mean() if np.isfinite(every) else np.nan,
        'removed_by_unwaked': (ustar < unwaked).mean() if np.isfinite(unwaked) else np.nan,
    }
    return runs, summary


def main():
    '''Run `wake_threshold_test` from the command line, and save and print the results.'''
    parser = argparse.ArgumentParser(description='u* thresholds at the CWEX towers with and without waked periods.')
    parser.add_argument('--stations', nargs='+', default=list(GAS_ANALYSER_STATIONS), choices=GAS_ANALYSER_STATIONS)
    parser.add_argument('--turbine', nargs='+', default=['B2'], help="turbine ids, or 'all' (default: B2, in line with the towers)")
    parser.add_argument('--draws', type=int, default=200, help='random removals per tower (default: 200)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--ustar-mp', type=pathlib.Path, default=USTAR_MP, help=f'default: {USTAR_MP}')
    parser.add_argument('--out', type=pathlib.Path, default=OUT_DIR / 'oneflux' / 'cwex')
    args = parser.parse_args()
    if not args.ustar_mp.is_file():
        parser.error(f'{args.ustar_mp} not found. Build it with `make -C oneflux_steps` in a clone of ONEFlux, or pass --ustar-mp.')

    cwex = CWEX()
    turbine = 'all' if [t.lower() for t in args.turbine] == ['all'] else args.turbine
    wake = cwex.wake_candidates(turbine=turbine)
    out_dir = args.out / f'turbine_{"-".join(args.turbine)}'

    results = [wake_threshold_test(cwex, station, wake, out_dir=out_dir, exe=args.ustar_mp,
                                   draws=args.draws, seed=args.seed) for station in args.stations]
    pd.concat([runs for runs, _ in results]).to_csv(out_dir / 'runs.csv', index=False)
    summary = pd.DataFrame([s for _, s in results]).set_index('station')
    summary.to_csv(out_dir / 'summary.csv')
    print(summary.T.to_string(float_format=lambda x: f'{x:.3f}'))
    print(f'\nSaved to {out_dir}')


if __name__ == '__main__':
    main()
