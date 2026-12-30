'''Fitting peak models to a 1-D spectrum.

Every fit function has the form fit_<model>(x, y, **options) and returns a
dataclass, so it can be used with klaas.properties.summarise_all.
'''

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit

from klaas import properties

__all__ = ['GaussianFit', 'gaussian', 'rate_uncertainty', 'fit_gaussian']

# FWHM = _FWHM_PER_SIGMA * sigma for a Gaussian
_FWHM_PER_SIGMA = 2 * np.sqrt(2 * np.log(2))


@dataclass
class GaussianFit:
    '''Result of a Gaussian fit.

    Units: x for center, sigma, fwhm; y for amplitude, offset.
    Every value has an *_err with its 1-sigma uncertainty from the covariance matrix.
    reduced_chi2 : chi^2 per degree of freedom. With dwell_time given, ≈ 1 means a
        good fit; without it, only useful to compare sweeps with each other.
    '''
    amplitude: float
    amplitude_err: float
    center: float
    center_err: float
    sigma: float
    sigma_err: float
    offset: float
    offset_err: float
    fwhm: float
    fwhm_err: float
    reduced_chi2: float


def gaussian(x, amplitude, center, sigma, offset):
    '''Gaussian peak on a constant background.

    Parameters
    ----------
    x : array-like
        Positions (e.g. Ekin_set in eV).
    amplitude : float
        Peak height above the offset (units of y).
    center : float
        Peak position (units of x).
    sigma : float
        Standard deviation (units of x).
    offset : float
        Constant background (units of y).
    '''
    return amplitude * np.exp(-(x - center) ** 2 / (2 * sigma ** 2)) + offset


def rate_uncertainty(rate, dwell_time, min_counts=1):
    '''1-sigma Poisson uncertainty of a count rate.

    Parameters
    ----------
    rate : array-like
        Count rate (counts per second).
    dwell_time : float or array-like
        Measuring time per point (s). Must be > 0.
    min_counts : float
        Lower limit on the counts, so points with 0 counts do not get a zero error.

    Returns
    -------
    np.ndarray
        Uncertainty of the rate (counts per second).

    Raises
    ------
    ValueError
        If dwell_time <= 0 (e.g. a rounded measurement_time from old files).
    '''
    if np.any(np.asarray(dwell_time) <= 0):
        raise ValueError('dwell_time must be > 0')
    counts = np.maximum(rate*dwell_time, min_counts)
    rate_error = np.sqrt(counts) / dwell_time
    return rate_error


def _initial_guess(x, y):
    '''Starting values [amplitude, center, sigma, offset] from the data itself.'''
    offset = np.min(y)
    amplitude = np.max(y) - offset
    center = properties.peak_position(x, y)
    sigma = properties.fwhm(x, y, baseline='None') / _FWHM_PER_SIGMA
    return [amplitude, center, sigma, offset]


def fit_gaussian(x, y, dwell_time=None, p0=None):
    '''Fit a Gaussian on a constant background.

    Parameters
    ----------
    x, y : array-like
        Sweep data, x ascending; y in counts per second.
    dwell_time : float or None
        Measuring time per point (s). Given: points weighted by their Poisson
        uncertainty. None: all points weighted equally, errors scaled to the
        scatter of the data.
    p0 : list of 4 floats or None
        Starting values [amplitude, center, sigma, offset]; None: guessed from the data.

    Returns
    -------
    GaussianFit

    Raises
    ------
    RuntimeError
        If the fit does not converge (message includes the starting values).
    '''
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    y_err = None if dwell_time is None else rate_uncertainty(y, dwell_time)
    if p0 is None:
        p0 = _initial_guess(x, y)

    # 1. the fit
    try:
        popt, pcov = curve_fit(gaussian, x, y, p0=p0, sigma=y_err,
                               absolute_sigma=y_err is not None)       # hint: True only if y_err is not None
    except RuntimeError as err:
        raise RuntimeError(f'Gaussian fit did not converge (p0={p0})') from err
    perr = np.sqrt(np.diag(pcov))                         # 1-sigma errors, same order as popt
    amplitude, center, sigma, offset = popt
    sigma = abs(sigma)                                    # the fit may return a negative sigma

    # 2. goodness of fit
    residuals = y - gaussian(x, *popt)
    weights = 1 if y_err is None else y_err
    dof = len(x) - len(popt)                              # degrees of freedom
    reduced_chi2 = float(np.sum((residuals / weights) ** 2) / dof)

    # 3. build the result
    return GaussianFit(
        amplitude=float(amplitude), amplitude_err=float(perr[0]),
        center=float(center), center_err=float(perr[1]),
        sigma=float(sigma), sigma_err=float(perr[2]),
        offset=float(offset), offset_err=float(perr[3]),
        fwhm=float(_FWHM_PER_SIGMA*sigma), fwhm_err=float(_FWHM_PER_SIGMA*perr[2]),                         # hint: both scale with _FWHM_PER_SIGMA
        reduced_chi2=reduced_chi2,
    )