import numpy as np
import pytest
from klaas import properties


def _gaussian(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _x(mu, sigma):
    return np.linspace(mu - 10 * sigma, mu + 10 * sigma, 2001)


# --- baseline -----------------------------------------------------------
def test_edges_baseline_removes_offset():
    y = np.array([2.0, 2.0, 5.0, 2.0, 2.0])
    assert properties.subtract_baseline(y, method='edges', n_edge=2) == pytest.approx([0, 0, 3, 0, 0])


def test_unknown_baseline_raises():
    with pytest.raises(ValueError):
        properties.subtract_baseline([1, 2, 3], method='banana')


# --- Gaussian with known answers ----------------------------------------
@pytest.mark.parametrize('mu, sigma', [(0.0, 1.0), (50.0, 2.0), (3000.0, 0.5)])
def test_area_of_gaussian(mu, sigma):
    x = _x(mu, sigma)
    assert properties.area(x, _gaussian(x, mu, sigma)) == pytest.approx(sigma * np.sqrt(2 * np.pi), rel=1e-4)


@pytest.mark.parametrize('mu, sigma', [(0.0, 1.0), (50.0, 2.0), (3000.0, 0.5)])
def test_fwhm_of_gaussian(mu, sigma):
    x = _x(mu, sigma)
    assert properties.fwhm(x, _gaussian(x, mu, sigma)) == pytest.approx(2.3548 * sigma, rel=1e-3)


@pytest.mark.parametrize('mu, sigma', [(0.0, 1.0), (50.0, 2.0), (3000.0, 0.5)])
def test_center_and_position_of_gaussian(mu, sigma):
    x = _x(mu, sigma)
    y = _gaussian(x, mu, sigma)
    assert properties.center(x, y) == pytest.approx(mu, abs=1e-6)
    assert properties.peak_position(x, y) == pytest.approx(mu, abs=1e-6)


def test_fwhm_raises_if_no_crossing():
    x = np.linspace(0, 10, 11)
    y = x.copy()          # just rising, never drops on the right
    with pytest.raises(ValueError):
        properties.fwhm(x, y)


from klaas.io import Sweep


def test_summarise_all_one_row_per_sweep():
    x = np.linspace(-10, 10, 2001)
    sweeps = {
        'c_002': Sweep(name='c_002', x=x, y=_gaussian(x, 0.0, 1.0)),
        'c_001': Sweep(name='c_001', x=x, y=_gaussian(x, 2.0, 2.0)),
    }
    results = properties.summarise_all(sweeps)
    assert list(results['table_name']) == ['c_002', 'c_001']    # order kept
    assert results['fwhm'].to_numpy() == pytest.approx([2.3548, 4.7096], rel=1e-3)


def _sweeps_with_one_bad():
    x = np.linspace(-10, 10, 2001)
    return {
        'c_good': Sweep(name='c_good', x=x, y=_gaussian(x, 0.0, 1.0)),
        'c_bad': Sweep(name='c_bad', x=x, y=x + 10),          # only rising: no FWHM
    }


def test_summarise_all_raise_names_the_sweep():
    with pytest.raises(ValueError, match='c_bad'):
        properties.summarise_all(_sweeps_with_one_bad(), on_error='raise')


def test_summarise_all_nan_is_default():
    with pytest.warns(UserWarning, match='c_bad'):
        results = properties.summarise_all(_sweeps_with_one_bad())
    results = results.set_index('table_name')
    assert len(results) == 2                                   # one row per sweep, no duplicates
    assert results.loc['c_good', 'fwhm'] == pytest.approx(2.3548, rel=1e-3)
    assert np.isnan(results.loc['c_bad', 'fwhm'])
    assert 'FWHM undefined' in results.loc['c_bad', 'error']


def test_summarise_all_unknown_on_error_raises():
    with pytest.raises(ValueError):
        properties.summarise_all(_sweeps_with_one_bad(), on_error='skip')