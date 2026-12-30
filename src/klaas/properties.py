'''Model-free properties of a 1-D spectrum (peak height, width, position, area).

All functions take plain arrays x and y, with x ascending
(as returned by klaas.io.load_sweep). Results are in the units of x.
'''
from dataclasses import dataclass, asdict
import numpy as np
from scipy.integrate import trapezoid
import pandas as pd
import warnings

__all__ = ['SweepProperties', 'subtract_baseline', 'area', 'fwhm', 'center',
           'peak_position', 'summarise','summarise_all']
@dataclass
class SweepProperties:
    '''All properties of one sweep.

    Parameters
    ----------
    position : float
        Peak position from the parabola fit (units of x).
    center : float
        Weighted centre of the points above half maximum (units of x).
    fwhm : float
        Full width at half maximum (units of x).
    area : float
        Area under the baseline-subtracted curve (units of x * y).
    '''
    peak_position: float
    weighted_center: float
    fwhm: float
    area: float

def subtract_baseline(y,method='min',n_edge=5):
    y = np.asarray(y,dtype=float)
    if method == 'min':
        return y - np.min(y)
    elif method == 'edges':
        baseline = np.concatenate((y[:n_edge], y[-n_edge:]),axis=None)
        return y-np.mean(baseline)
    elif method == 'None':
        return y
    else:
        raise ValueError('Method not recognized, allowed methods are: min, edges, None')

def area(x,y, baseline='None'):
    y_corr=subtract_baseline(y,baseline)
    return trapezoid(y_corr,x)

def fwhm(x, y, baseline='None'):
    '''Full width at half maximum, by linear interpolation on both flanks.

    Parameters
    ----------
    x : array-like
        Ascending x values (e.g. Ekin_set in eV).
    y : array-like
        Signal (e.g. counts).
    baseline : {'None', 'min', 'edges'}
        Baseline subtraction, see subtract_baseline.

    Returns
    -------
    float
        FWHM in units of x.

    Raises
    ------
    ValueError
        If y does not drop below half maximum on both sides of the peak.
    '''
    x = np.asarray(x, dtype=float)
    y_corr = subtract_baseline(y, baseline)
    i_peak = np.argmax(y_corr)
    half = y_corr.max() / 2

    below_left = np.nonzero(y_corr[:i_peak] < half)[0]
    below_right = np.nonzero(y_corr[i_peak + 1:] < half)[0]
    if len(below_left) == 0 or len(below_right) == 0:
        raise ValueError('FWHM undefined: y does not drop below half maximum '
                         'on both sides of the peak')

    i_left = below_left[-1]                    # last point below half, left of the peak
    i_right = i_peak + 1 + below_right[0]      # first point below half, right of the peak

    # interpolate between the point below half and its neighbour towards the peak
    # (np.interp needs the y-values ascending: lower point first)
    x_left = np.interp(half, [y_corr[i_left], y_corr[i_left + 1]],
                       [x[i_left], x[i_left + 1]])
    x_right = np.interp(half, [y_corr[i_right], y_corr[i_right - 1]],
                        [x[i_right], x[i_right - 1]])
    return float(x_right - x_left)


def center(x, y, threshold=0.5, baseline='None'):
    '''Weighted centre of the points above threshold * max (units of x).'''
    y_corr=subtract_baseline(y,baseline)
    mask = y_corr > threshold * y_corr.max()
    return np.average(x[mask], weights=y_corr[mask])

def peak_position(x, y, baseline='None'):
    '''Peak position from a parabola through the 3 points around the maximum.
    Assumes evenly spaced x around the peak. Returns x[argmax] if the
    maximum is at the edge.
    '''
    y_vals = subtract_baseline(y, baseline)
    x_vals = np.asarray(x, dtype=float)

    idx = np.argmax(y_vals)

    if idx <= 0 or idx >= len(y_vals) - 1:
        return float(x_vals[idx])

    x1, x2, x3 = x_vals[idx - 1], x_vals[idx], x_vals[idx + 1]
    y1, y2, y3 = y_vals[idx - 1], y_vals[idx], y_vals[idx + 1]

    denom = (y1 - 2 * y2 + y3)
    if denom == 0: return float(x2)

    offset = 0.5 * (y1 - y3) / denom
    step = x2 - x1

    return float(x2 + offset * step)


def summarise(x,y,baseline='None'):
    return SweepProperties(peak_position=peak_position(x,y,baseline),weighted_center=float(center(x,y,baseline=baseline)),
                           fwhm=fwhm(x,y,baseline=baseline), area=float(area(x,y,baseline=baseline)))


def summarise_all(sweeps, func=summarise, on_error='nan',**kwargs):
    '''Apply `func` to every sweep and collect the results in a DataFrame.

    Parameters
    ----------
    sweeps : dict of str to Sweep
        As returned by klaas.io.load_sweeps / load_selected_sweeps.
    func : callable
        func(x, y, **kwargs) -> dataclass instance (default: summarise).
        Later e.g. a Gaussian fit that returns its own dataclass.
    on_error : {'raise', 'nan'}
        What to do if func fails for a sweep (ValueError or RuntimeError,
        e.g. no FWHM, or a fit that does not converge).
        'raise' : stop with the error, naming the sweep .
        'nan'   : warn, give that sweep a row of NaN, and put the error
                  message in an 'error' column (default).
    **kwargs
        Passed on to func, e.g. baseline='min'.

    Returns
    -------
    pandas.DataFrame
        One row per sweep: a 'table_name' column plus one column per
        dataclass field, in the order of `sweeps`.
    '''
    if on_error  not in ('raise', 'nan'):
        raise ValueError(f'on_error must be either raise or nan, not {on_error!r} ')
    rows = []
    for name, sweep in sweeps.items():
        try:
            result = func(sweep.x, sweep.y, **kwargs)
        except (ValueError, RuntimeError) as err:
            if on_error == 'raise':
                raise type(err)(f'{func.__name__} failed for {name}. {err}')
            warnings.warn(f'{func.__name__} failed for {name}. {err}')
            rows.append({'table_name': name, 'error': str(err)})
            continue
        rows.append({'table_name': name, **asdict(result)})
    return pd.DataFrame(rows)

