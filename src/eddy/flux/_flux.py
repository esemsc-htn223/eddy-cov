__all__ = ['CovarianceAccumulator', 'WakeCandidates', 'in_wake', 'wake_half_angle',
           'rotation_matrices', 'despike', 'block_statistics', 'ssitc_flag', 'surface_fluxes']

from dataclasses import dataclass
import warnings

import numpy as np

from eddy.util import VON_KARMAN, GRAVITY


def rotation_matrices(u_bar: np.ndarray, v_bar: np.ndarray, w_bar: np.ndarray) -> np.ndarray:
    '''
    Compute the double-rotation matrices aligning each bin's axes with its mean wind.

    The first rotation turns towards the mean horizontal wind (yaw), to account for the cross-wind component.
    The second rotation turns upward (pitch) to account for the vertical wind component.

    Parameters
    ----------
    u_bar, v_bar, w_bar : np.ndarray
        The mean wind components in each bin. `u_bar` is eastward, `v_bar` northward and `w_bar` upward.

    Returns
    -------
    np.ndarray
        Rotation matrices with shape (`input_shape`, 3, 3), where `input_shape` 
        is the shape of the input arrays.
    '''
    theta = np.arctan2(v_bar, u_bar)
    horizontal = np.hypot(u_bar, v_bar)
    phi = np.arctan2(w_bar, horizontal)

    ct, st = np.cos(theta), np.sin(theta)
    cp, sp = np.cos(phi), np.sin(phi)
    zero, one = np.zeros_like(ct), np.ones_like(ct)

    yaw = np.stack([np.stack([ct, st, zero], axis=-1),
                    np.stack([-st, ct, zero], axis=-1),
                    np.stack([zero, zero, one], axis=-1)], axis=-2)
    pitch = np.stack([np.stack([cp, zero, sp], axis=-1),
                      np.stack([zero, one, zero], axis=-1),
                      np.stack([-sp, zero, cp], axis=-1)], axis=-2)

    return pitch @ yaw


class CovarianceAccumulator:
    '''
    Running sums of eddy-covariance moments over time bins, from which fluxes can be computed.

    Samples are added in chunks with `add` and reduced to fluxes with `fluxes`. 
    Only stores sums.

    Parameters
    ----------
    shape : tuple of int
        The shape of one accumulator, e.g. (n_bins, n_stations).

    Attributes
    ----------
    sums : dict of str to np.ndarray
        The running sums, keyed by `SUM_KEYS`. Each has the shape given in the `shape` parameter.

    Methods
    -------
    add(bin_index, u, v, w, t)
        Add a chunk of samples to the bins they belong to.
    fluxes(...)
        Reduce the sums to friction velocity, heat flux and Obukhov length.
    '''

    # sums needed to reconstruct the means and covariance matrix of (u, v, w, t)
    SUM_KEYS = ('n', 'u', 'v', 'w', 't',
                'uu', 'uv', 'uw', 'vv', 'vw', 'ww', 'ut', 'vt', 'wt')

    def __init__(self, shape: tuple[int, ...]):
        '''Create a new accumulator with the given shape.'''
        self.shape = tuple(shape)
        self.sums = {key: np.zeros(self.shape, dtype=np.float64) for key in self.SUM_KEYS}

    def add(
            self, bin_index: np.ndarray,
            u: np.ndarray, v: np.ndarray, w: np.ndarray, t: np.ndarray
    ) -> 'CovarianceAccumulator':
        '''
        Add a chunk of high-rate samples, in place.

        Samples with any component missing are excluded from every sum together.

        Parameters
        ----------
        bin_index : np.ndarray
            The index of the bin each sample belongs to. Should have the same shape as the
            leading axes of the components `u`, `v`, `w` and `t`.
        u, v, w : np.ndarray
            The wind components. `u` is eastward, `v` northward and `w` upward.
        t : np.ndarray
            The virtual temperature.

        Returns
        -------
        CovarianceAccumulator
            This accumulator, with the new samples added.
        '''
        valid = np.isfinite(u) & np.isfinite(v) & np.isfinite(w) & np.isfinite(t)
        u = np.where(valid, u, 0.0)
        v = np.where(valid, v, 0.0)
        w = np.where(valid, w, 0.0)
        t = np.where(valid, t, 0.0)

        terms = {
            'n': valid.astype(np.float64),
            'u': u, 'v': v, 'w': w, 't': t,
            'uu': u * u, 'uv': u * v, 'uw': u * w,
            'vv': v * v, 'vw': v * w, 'ww': w * w,
            'ut': u * t, 'vt': v * t, 'wt': w * t,
        }
        n_trailing = int(np.prod(self.shape[1:]))
        flat_index = (np.asarray(bin_index).reshape(-1, 1) * n_trailing + np.arange(n_trailing)).ravel()
        term_shape = np.shape(bin_index) + self.shape[1:]
        for key, term in terms.items():
            self.sums[key] += np.bincount(
                flat_index, weights=np.broadcast_to(term, term_shape).ravel(), minlength=self.sums[key].size
            ).reshape(self.shape)

        return self

    def fluxes(self, *, min_samples: int = 2) -> dict[str, np.ndarray]:
        '''
        Compute friction velocity (u*), kinematic heat flux (w*theta) and Obukhov length (L) in each bin.

        Fluxes follow the eddy-covariance convention of using a double-rotated frame, 
        where the mean wind is aligned with the x-axis and the mean vertical wind is zero.

        Parameters
        ----------
        min_samples : int, optional
            The fewest valid samples a bin may hold. Bins with fewer are returned as NaN.
            Defaults to 2.

        Returns
        -------
        dict of str to np.ndarray
            A dictionary mapping variable names to their corresponding arrays. 
            Each has the same shape as the accumulator. The keys are:
            - `u_star`: friction velocity
            - `w_theta`: kinematic heat flux
            - `obukhov_length`: Obukhov length
            - `mean_speed`: mean wind speed
            - `mean_direction`: mean wind direction (meteorological, in degrees)
            - `uw` and `vw`: rotated covariances
            - `n_samples`: valid sample count
            
        '''
        n = self.sums['n']
        enough = n >= min_samples
        safe_n = np.where(enough, n, np.nan)

        u_bar, v_bar, w_bar, t_bar = (self.sums[k] / safe_n for k in ('u', 'v', 'w', 't'))

        def cov(key, a, b):
            return self.sums[key] / safe_n - a * b

        covariance = np.stack([
            np.stack([cov('uu', u_bar, u_bar), cov('uv', u_bar, v_bar), cov('uw', u_bar, w_bar)], axis=-1),
            np.stack([cov('uv', u_bar, v_bar), cov('vv', v_bar, v_bar), cov('vw', v_bar, w_bar)], axis=-1),
            np.stack([cov('uw', u_bar, w_bar), cov('vw', v_bar, w_bar), cov('ww', w_bar, w_bar)], axis=-1),
        ], axis=-2)
        flux_t = np.stack([cov('ut', u_bar, t_bar), cov('vt', v_bar, t_bar), cov('wt', w_bar, t_bar)], axis=-1)

        rotation = rotation_matrices(u_bar, v_bar, w_bar)
        rotated = rotation @ covariance @ np.swapaxes(rotation, -1, -2)
        rotated_t = np.einsum('...ij,...j->...i', rotation, flux_t)  # matrix-vector product, equivalent to `@` but with broadcasting - required due to the shape of `flux_t` being (..., 3) rather than (..., 3, 1)

        uw, vw = rotated[..., 0, 2], rotated[..., 1, 2]
        w_theta = rotated_t[..., 2]

        u_star = (uw ** 2 + vw ** 2) ** 0.25

        # L is undefined in exactly neutral conditions, where the heat flux vanishes
        with np.errstate(divide='ignore', invalid='ignore'):
            obukhov = -(u_star ** 3) * (t_bar + 273.15) / (VON_KARMAN * GRAVITY * w_theta)
            obukhov = np.where(w_theta == 0, np.inf, obukhov)

        return {
            'u_star': np.where(enough, u_star, np.nan),
            'w_theta': np.where(enough, w_theta, np.nan),
            'obukhov_length': np.where(enough, obukhov, np.nan),
            'mean_speed': np.where(enough, np.hypot(u_bar, v_bar), np.nan),
            'mean_direction': np.where(enough, np.degrees(np.arctan2(-u_bar, -v_bar)) % 360, np.nan),
            'uw': np.where(enough, uw, np.nan),
            'vw': np.where(enough, vw, np.nan),
            'n_samples': n,
        }

    def __repr__(self):
        return f'{type(self).__name__}(shape={self.shape}, samples={self.sums["n"].sum():.0f})'


R_DRY = 287.05  # J kg-1 K-1
R_VAPOUR = 461.5  # J kg-1 K-1
M_DRY = 0.028965  # kg mol-1
M_VAPOUR = 0.018015  # kg mol-1
M_CO2 = 0.04401  # kg mol-1
CP_DRY = 1004.67  # J kg-1 K-1
EARTH_ROTATION = 7.2921e-5  # rad s-1


def despike(
        x: np.ndarray,
        method: str|None = 'mad',
        *,
        bad: np.ndarray|None = None,
        threshold: float = 6.0
) -> np.ndarray:
    '''
    Remove bad samples from blocks of high-rate data, setting them to NaN.

    Parameters
    ----------
    x : np.ndarray
        Samples with shape (n_blocks, n_samples, ...).
    method : {'mad', 'diag'} or None, optional
        - 'mad' (default): removes samples flagged in `bad`, and samples that are more than
        `threshold` robust standard deviations (1.4826 * median absolute deviation) from the block median.
        - 'diag': only removes the samples flagged in `bad`. 
        - None: returns `x` unchanged.
    bad : np.ndarray or None, optional
        Instrument diagnostic flags, True for bad samples. Must have the same shape as `x`.
    threshold : float, optional
        The 'mad' cut-off, in robust standard deviations. Defaults to 6.

    Returns
    -------
    np.ndarray
    '''
    if method is None:
        return x
    if method not in ('mad', 'diag'):
        raise ValueError(f"Invalid despike method '{method}'. Must be 'mad', 'diag' or None.")
    x = np.where(bad, np.nan, x) if bad is not None else x.copy()
    if method == 'mad':
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN blocks
            median = np.nanmedian(x, axis=1, keepdims=True)
            mad = np.nanmedian(np.abs(x - median), axis=1, keepdims=True)
        spike = (np.abs(x - median) > threshold * 1.4826 * mad) & (mad > 0)
        x = np.where(spike, np.nan, x)
    return x


def block_statistics(
        u: np.ndarray, v: np.ndarray, w: np.ndarray, ts: np.ndarray,
        scalars: dict[str, np.ndarray]|None = None,
        *,
        sample_interval_s: float,
        n_subblocks: int = 6,
        min_fraction: float = 0.9
) -> dict[str, np.ndarray]:
    '''
    Eddy-covariance statistics for blocks of high-rate sonic anemometer (and scalar) samples.
    
    Covariances and moments are taken in the double-rotated frame of each block (mean wind along x,
    zero mean vertical wind), with block-mean removal.

    Parameters
    ----------
    u, v, w : np.ndarray
        Wind components (eastward, northward, upward) in m s-1, with shape (n_blocks, n_samples, ...).
    ts : np.ndarray
        Sonic temperature in degrees C, with the same shape.
    scalars : dict of str to np.ndarray, optional
        Further scalars (e.g. {'h2o': ..., 'co2': ...}), each with the same shape.
    sample_interval_s : float
        Time between samples in seconds.
    n_subblocks : int, optional
        Number of sub-blocks for the steady-state test. Defaults to 6 (5 minutes in a 30-minute block).
    min_fraction : float, optional
        The smallest fraction of valid samples a block may have. Blocks with fewer are NaN. Defaults to 0.9.

    Returns
    -------
    dict of str to np.ndarray
        Arrays with shape (n_blocks, ...):
        - `n`: valid sonic anemometer samples
        - `u_bar`, `v_bar`, `w_bar`, `ts_bar`: unrotated means
        - `speed`, `direction`: mean horizontal wind speed and meteorological direction (degrees)
        - `uw`, `vw`, `wts`: rotated covariances, and `uw_sub`, `wts_sub` their sub-block means
        - `u_var`, `v_var`, `w_var`, `ts_var`: variances
        - `u_skew`, `u_kurt`, `w_skew`, `w_kurt`: skewness and (non-excess) kurtosis
        - `w_its`: integral time scale of w in seconds
        - for each scalar `x`: `x_bar`, `x_n`, `wx` and `wx_sub`
    '''
    n_samples = u.shape[1]
    if n_samples % n_subblocks:
        raise ValueError(f"n_samples ({n_samples}) must be divisible by n_subblocks ({n_subblocks}).")

    valid = np.isfinite(u) & np.isfinite(v) & np.isfinite(w) & np.isfinite(ts)
    u, v, w, ts = (np.where(valid, x, np.nan) for x in (u, v, w, ts))
    n = valid.sum(axis=1)
    enough = n >= min_fraction * n_samples

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # empty blocks

        def mean(x):
            return np.nanmean(x, axis=1)

        def sub_mean_cov(a, b):
            shape = (a.shape[0], n_subblocks, n_samples // n_subblocks) + a.shape[2:]
            a, b = a.reshape(shape), b.reshape(shape)
            a = a - np.nanmean(a, axis=2, keepdims=True)
            b = b - np.nanmean(b, axis=2, keepdims=True)
            return np.nanmean(np.nanmean(a * b, axis=2), axis=1)

        u_bar, v_bar, w_bar, ts_bar = mean(u), mean(v), mean(w), mean(ts)
        rotation = rotation_matrices(u_bar, v_bar, w_bar)
        deviations = np.stack([u - u_bar[:, None], v - v_bar[:, None], w - w_bar[:, None]], axis=-1)
        rotated = np.einsum('b...ij,bn...j->bn...i', rotation, deviations)
        ur, vr, wr = rotated[..., 0], rotated[..., 1], rotated[..., 2]
        tsp = ts - ts_bar[:, None]

        u_var, v_var, w_var, ts_var = mean(ur * ur), mean(vr * vr), mean(wr * wr), mean(tsp * tsp)
        out = {
            'n': n,
            'u_bar': u_bar, 'v_bar': v_bar, 'w_bar': w_bar, 'ts_bar': ts_bar,
            'speed': np.hypot(u_bar, v_bar),
            'direction': np.degrees(np.arctan2(-u_bar, -v_bar)) % 360,
            'uw': mean(ur * wr), 'vw': mean(vr * wr), 'wts': mean(wr * tsp),
            'uw_sub': sub_mean_cov(ur, wr), 'wts_sub': sub_mean_cov(wr, tsp),
            'u_var': u_var, 'v_var': v_var, 'w_var': w_var, 'ts_var': ts_var,
            'u_skew': mean(ur ** 3) / u_var ** 1.5, 'u_kurt': mean(ur ** 4) / u_var ** 2,
            'w_skew': mean(wr ** 3) / w_var ** 1.5, 'w_kurt': mean(wr ** 4) / w_var ** 2,
            'w_its': _integral_time_scale(wr, sample_interval_s),
        }
        out = {key: np.where(enough, value, np.nan) if key != 'n' else value for key, value in out.items()}

        for name, x in (scalars or {}).items():
            joint = valid & np.isfinite(x)
            x = np.where(joint, x, np.nan)
            w_joint = np.where(joint, wr, np.nan)
            x_n = joint.sum(axis=1)
            x_bar = mean(x)
            xp = x - x_bar[:, None]
            enough_x = x_n >= min_fraction * n_samples
            out[f'{name}_n'] = x_n
            out[f'{name}_bar'] = np.where(enough_x, x_bar, np.nan)
            out[f'w{name}'] = np.where(enough_x, mean(w_joint * xp), np.nan)
            out[f'w{name}_sub'] = np.where(enough_x, sub_mean_cov(w_joint, xp), np.nan)

    return out


def _integral_time_scale(x: np.ndarray, sample_interval_s: float) -> np.ndarray:
    '''The integral of the autocorrelation of x along axis 1, up to its first zero crossing, in seconds.'''
    n_samples = x.shape[1]
    present = np.isfinite(x)
    filled = np.where(present, x, 0.0)
    n_fft = 1 << int(np.ceil(np.log2(2 * n_samples)))

    def autocovariance_sum(a):
        spectrum = np.fft.rfft(a, n=n_fft, axis=1)
        return np.fft.irfft(spectrum * np.conj(spectrum), n=n_fft, axis=1)[:, :n_samples]

    pairs = np.round(autocovariance_sum(present.astype(float)))
    with np.errstate(divide='ignore', invalid='ignore'):
        acov = autocovariance_sum(filled) / pairs
        acorr = acov / acov[:, :1]
    before_zero = np.cumprod(acorr > 0, axis=1).astype(bool)
    return np.nansum(np.where(before_zero, acorr, 0.0), axis=1) * sample_interval_s


def ssitc_flag(
        cov: np.ndarray, cov_sub: np.ndarray, sigma_w: np.ndarray, u_star: np.ndarray, zl: np.ndarray,
        *, latitude: float
) -> np.ndarray:
    '''
    Calculate the steady-state and integral turbulence characteristics flag from Mauder & Foken (2004).
    - 0 = high quality
    - 1 = usable
    - 2 = discard.

    The steady-state test compares the block covariance with the mean of its sub-block covariances
    (Foken & Wichura 1996). The integral turbulence test compares sigma_w / u* with the model of
    Foken (2004). The SSITC result is given by the relative deviation in percent:
    - both within 30 % = 0,
    - both within 100 % = 1
    - otherwise = 2.

    Parameters
    ----------
    cov, cov_sub : np.ndarray
        The block covariance and the mean of its sub-block covariances.
    sigma_w, u_star : np.ndarray
        Standard deviation of w and friction velocity, in m s-1.
    zl : np.ndarray
        The stability parameter z/L.
    latitude : float
        Site latitude in degrees, for the Coriolis parameter.

    Returns
    -------
    np.ndarray
        The flags as floats, NaN where an input is NaN.
    '''
    coriolis = 2 * EARTH_ROTATION * np.sin(np.radians(abs(latitude)))
    with np.errstate(divide='ignore', invalid='ignore'):
        steady = 100 * np.abs((cov_sub - cov) / cov)
        model = np.where(zl <= -0.2, 1.3 * np.cbrt(1 - 2 * zl),
                         np.where(zl < 0.4, 0.21 * np.log(coriolis / u_star) + 3.1, 1.3))
        itc = 100 * np.abs((model - sigma_w / u_star) / model)
    flag = np.where((steady <= 30) & (itc <= 30), 0.0, np.where((steady <= 100) & (itc <= 100), 1.0, 2.0))
    return np.where(np.isfinite(steady) & np.isfinite(itc), flag, np.nan)


def surface_fluxes(
        stats: dict[str, np.ndarray],
        *,
        pressure_kpa: np.ndarray,
        vapour_pressure_hpa: np.ndarray|None = None
) -> dict[str, np.ndarray]:
    '''
    Surface fluxes from `block_statistics`, with the density (WPL) corrections for an open-path gas analyser.

    Parameters
    ----------
    stats : dict of str to np.ndarray
        The output of `block_statistics`. Scalars named 'h2o' and 'co2' (mass densities in g m-3)
        are used if present.
    pressure_kpa : np.ndarray
        Mean air pressure in kPa for each block.
    vapour_pressure_hpa : np.ndarray or None, optional
        Mean vapour pressure in hPa, used for the air density where 'h2o' is missing. If None, the air
        is taken as dry there.

    Returns
    -------
    dict of str to np.ndarray
        - `USTAR` (m s-1), `TAU` (kg m-1 s-2), `H`, `LE` (W m-2), `NEE` (umol m-2 s-1), `CO2`
          (umol mol-1, dry air), `MO_LENGTH` (m), `TA` (degrees C, from the sonic anemometer) and
          `rho` (kg m-3)
        - `H` is the buoyancy flux, and `LE`, `NEE` and `CO2` are NaN, where 'h2o' is missing
    '''
    pressure = pressure_kpa * 1000.0
    ts_k = stats['ts_bar'] + 273.15
    nan = np.full_like(ts_k, np.nan)

    has_h2o = 'h2o_bar' in stats
    rho_v = stats['h2o_bar'] * 1e-3 if has_h2o else nan
    if vapour_pressure_hpa is not None:
        rho_v_fallback = vapour_pressure_hpa * 100.0 / (R_VAPOUR * ts_k)
    else:
        rho_v_fallback = np.zeros_like(ts_k)
    rho_v_density = np.where(np.isfinite(rho_v), rho_v, rho_v_fallback)

    t_k = ts_k
    for _ in range(2):  # sonic to air temperature, which depends on the density
        e = rho_v_density * R_VAPOUR * t_k
        rho_d = (pressure - e) / (R_DRY * t_k)
        rho = rho_d + rho_v_density
        q = rho_v_density / rho
        t_k = ts_k / (1 + 0.51 * q)

    cp = CP_DRY * (1 + 0.84 * q)
    w_rho_v = stats['wh2o'] * 1e-3 if has_h2o else nan
    w_t = np.where(np.isfinite(w_rho_v), stats['wts'] - 0.51 * t_k * w_rho_v / rho, stats['wts'])

    mu = M_DRY / M_VAPOUR
    sigma = rho_v / rho_d
    evaporation = (1 + mu * sigma) * (w_rho_v + rho_v / t_k * w_t)
    latent_heat = (2.501 - 0.002361 * (t_k - 273.15)) * 1e6

    if 'co2_bar' in stats and has_h2o:
        to_umol = 1e-3 / M_CO2 * 1e6
        c = stats['co2_bar'] * to_umol
        nee = stats['wco2'] * to_umol + mu * c / rho_d * w_rho_v + (1 + mu * sigma) * c / t_k * w_t
        co2 = c / (rho_d / M_DRY)
    else:
        nee, co2 = nan, nan

    u_star = (stats['uw'] ** 2 + stats['vw'] ** 2) ** 0.25
    with np.errstate(divide='ignore', invalid='ignore'):
        obukhov = -(u_star ** 3) * ts_k / (VON_KARMAN * GRAVITY * stats['wts'])

    return {
        'USTAR': u_star,
        'TAU': -rho * u_star ** 2,
        'H': rho * cp * w_t,
        'LE': latent_heat * evaporation,
        'NEE': nee,
        'CO2': co2,
        'MO_LENGTH': obukhov,
        'TA': t_k - 273.15,
        'rho': rho,
    }


def wake_half_angle(
        width_deg: float, distance_m: np.ndarray|float|None = None, rotor_diameter_m: float|None = None
    ) -> np.ndarray|float:
    '''
    The largest angle between the wind direction and a tower's bearing to the turbine for which the tower lies in the wake.

    When `rotor_diameter_m` is None, this is `width_deg / 2` as the wake is a wedge. 
    If `rotor_diameter_m` is given, the wake is a frustum and the half-angle is wider for nearer towers.

    Parameters
    ----------
    width_deg : float
        Full spreading angle of the wake in degrees.
    distance_m : np.ndarray or float or None, optional
        Distance from the turbine to the tower in metres. Required with `rotor_diameter_m`.
    rotor_diameter_m : float or None, optional
        Rotor diameter in metres. If None (default), the wake is a wedge.

    Returns
    -------
    np.ndarray or float
        The half-angle in degrees, at most 90.
    '''
    half = width_deg / 2
    if rotor_diameter_m is None:
        return half
    if distance_m is None:
        raise ValueError("distance_m is required with rotor_diameter_m.")

    ratio = rotor_diameter_m * np.cos(np.radians(half)) / (2 * np.asarray(distance_m, dtype=np.float64))
    return np.minimum(half + np.degrees(np.arcsin(np.minimum(ratio, 1.0))), 90.0)


def in_wake(
        direction: np.ndarray,
        bearing: np.ndarray|float,
        width_deg: float,
        *,
        distance_m: np.ndarray|float|None = None,
        rotor_diameter_m: float|None = None
    ) -> np.ndarray:
    '''
    Determine if a tower is in the wake of a turbine given the wind direction.
    Wakes are either modelled as a wedge from a point (`rotor_diameter_m` is None) or 
    a frustum (otherwise) with a base width equal to the rotor diameter.

    Parameters
    ----------
    direction : np.ndarray
        Meteorological wind direction (the direction the wind blows from) in degrees, either measured at
        the tower or estimated at the turbine.
    bearing : np.ndarray or float
        Bearing from the tower to the turbine in degrees, clockwise from north. Broadcasts against `direction`.
    width_deg : float
        Full spreading angle of the wake in degrees.
    distance_m : np.ndarray or float or None, optional
        Distance from the tower to the turbine in metres, broadcasting like `bearing`. Required with `rotor_diameter_m`.
    rotor_diameter_m : float or None, optional
        Rotor diameter in metres. If None (default), the wake is a wedge.

    Returns
    -------
    np.ndarray
        Boolean array, False where `direction` is NaN.
    '''
    half = wake_half_angle(width_deg, distance_m, rotor_diameter_m)
    with np.errstate(invalid='ignore'):
        offset = (np.asarray(direction) - bearing + 180) % 360 - 180
        return np.abs(offset) <= half


@dataclass(frozen=True)
class WakeCandidates:
    '''
    Periods when towers may be in a turbine wake on a grid of fixed-length time bins.

    Attributes
    ----------
    times : np.ndarray
        The start of each bin, shape (n_bins,).
    period : np.timedelta64
        The bin length.
    stations : tuple of str
        The stations covered, in the order of the station axis.
    turbines : tuple of str
        The turbines considered, in the order of the turbine axis.
    by_turbine : np.ndarray
        Boolean, shape (n_bins, n_stations, n_turbines). True where a station may be in the wake of that turbine.
    direction, speed : np.ndarray
        The wind direction (degrees) and speed observed at each station, shape (n_bins, n_stations).
    criteria : dict
        The settings used for detection.
    turbine_direction, turbine_speed : np.ndarray or None
        The wind direction (degrees) and speed estimated at each turbine, shape (n_bins, n_turbines),
        when detection used them. None when detection used the stations' own observations.

    Methods
    -------
    at(times, station='all')
        The candidate mask at arbitrary timestamps.
    counts(turbine=None)
        The number of candidate, other and missing bins for each station.
    '''
    times: np.ndarray
    period: np.timedelta64
    stations: tuple[str, ...]
    turbines: tuple[str, ...]
    by_turbine: np.ndarray
    direction: np.ndarray
    speed: np.ndarray
    criteria: dict
    turbine_direction: np.ndarray|None = None
    turbine_speed: np.ndarray|None = None

    @property
    def mask(self) -> np.ndarray:
        '''True where a station may be in the wake of any turbine, shape (n_bins, n_stations).'''
        return self.by_turbine.any(axis=-1)

    def at(self, times: np.ndarray, station: str = 'all') -> np.ndarray:
        '''
        The candidate mask at the given times.

        Parameters
        ----------
        times : np.ndarray
            Timestamps, as datetime64.
        station : str, optional
            A station name, or 'all' (default) for every station covered.

        Returns
        -------
        np.ndarray
            Boolean, shape (len(times), n_stations) for 'all' or (len(times),) for a single station.
            Timestamps outside the bins are False.

        Raises
        ------
        ValueError
            If `station` is not covered.
        '''
        if station.lower() == 'all':
            mask = self.mask
        elif station.upper() in self.stations:
            mask = self.mask[:, self.stations.index(station.upper())]
        else:
            raise ValueError(f"Station '{station}' is not covered by these wake candidates, which cover {self.stations}.")

        period_ns = np.timedelta64(self.period, 'ns').astype('int64')
        first_bin = self.times[:1].astype('datetime64[ns]').astype('int64') // period_ns
        bin_index = np.asarray(times).astype('datetime64[ns]').astype('int64') // period_ns - first_bin
        inside = (bin_index >= 0) & (bin_index < len(self.times))

        out = mask[np.where(inside, bin_index, 0)] if len(self.times) else np.zeros((len(bin_index),) + mask.shape[1:], dtype=bool)
        return out & inside.reshape(inside.shape + (1,) * (out.ndim - 1))

    def counts(self, turbine: str|list[str]|None = None) -> dict[str, dict[str, int]]:
        '''
        The number of candidate, other and missing bins for each station.

        Parameters
        ----------
        turbine : str or list of str or None, optional
            The turbine(s) to count candidates for, from `turbines`. If None (default), all of them.

        Returns
        -------
        dict of str to dict of str to int
            Keyed by station, each with 'candidates' (bins flagged for any of the turbines), 'other'
            (bins with wind data that are not candidates) and 'nan' (bins with no wind data). The three
            sum to the number of bins.

        Raises
        ------
        ValueError
            If a turbine is not in `turbines`.
        '''
        if turbine is None:
            names = self.turbines
        else:
            names = tuple(t.upper() for t in ([turbine] if isinstance(turbine, str) else turbine))
            missing = [t for t in names if t not in self.turbines]
            if missing:
                raise ValueError(f"Turbine(s) {missing} are not in these candidates, which cover {self.turbines}.")
        ks = [self.turbines.index(t) for t in names]

        candidate = self.by_turbine[:, :, ks].any(axis=-1)
        if self.turbine_direction is None:
            has_data = np.isfinite(self.direction) & np.isfinite(self.speed)
        else:
            has_data = np.broadcast_to(
                (np.isfinite(self.turbine_direction[:, ks]) & np.isfinite(self.turbine_speed[:, ks])).any(axis=1)[:, None],
                candidate.shape
            )

        return {
            station: {
                'candidates': int(candidate[:, i].sum()),
                'other': int((has_data[:, i] & ~candidate[:, i]).sum()),
                'nan': int((~has_data[:, i] & ~candidate[:, i]).sum()),
            }
            for i, station in enumerate(self.stations)
        }

    def __repr__(self):
        source = self.criteria.get('direction_source', 'tower')
        if self.criteria.get('anchor_to_tower'):
            source = f'{source}, anchored to towers'
        return f'{type(self).__name__}(stations={self.stations}, turbines={self.turbines}, source={source!r}, n_bins={len(self.times)}, n_candidates={self.mask.sum(axis=0).tolist()})'
