import numpy as np
import pytest
from klaas import fitting



@pytest.mark.filterwarnings('ignore:Covariance of the parameters could not be estimated')
@pytest.mark.parametrize('amplitude, center, sigma, offset', [
    (100.0, 0.0, 1.0, 0.0),
    (5000.0, 2998.3, 0.45, 1.0),
])
def test_fit_recovers_exact_gaussian(amplitude, center, sigma, offset):
    x = np.linspace(center - 5 * sigma, center + 5 * sigma, 201)
    y = fitting.gaussian(x, amplitude, center, sigma, offset)
    fit = fitting.fit_gaussian(x, y)
    assert fit.amplitude == pytest.approx(amplitude, rel=1e-6)
    assert fit.center == pytest.approx(center, abs=1e-6)
    assert fit.sigma == pytest.approx(sigma, rel=1e-6)
    assert fit.fwhm == pytest.approx(2.35482 * sigma, rel=1e-4)


def test_fit_with_noise_is_within_errors():
    rng = np.random.default_rng(seed=1)              # fixed seed → same noise every run
    dwell_time = 2.0
    x = np.linspace(-5, 5, 201)
    true_rate = fitting.gaussian(x, 500.0, 0.3, 1.0, 5.0)
    rate = rng.poisson(true_rate * dwell_time) / dwell_time
    fit = fitting.fit_gaussian(x, rate, dwell_time=dwell_time)
    assert abs(fit.center - 0.3) < 3 * fit.center_err
    assert abs(fit.sigma - 1.0) < 3 * fit.sigma_err
    assert fit.reduced_chi2 == pytest.approx(1.0, abs=0.3)


@pytest.mark.parametrize('rate, dwell_time, expected', [
    (100.0, 1.0, 10.0),      # 100 counts → ±10 counts → ±10 cps
    (100.0, 4.0, 5.0),       # 400 counts → ±20 counts → ±5 cps
    (0.0, 1.0, 1.0),         # 0 counts → min_counts=1 → ±1 cps
])
def test_rate_uncertainty(rate, dwell_time, expected):
    assert fitting.rate_uncertainty(rate, dwell_time) == pytest.approx(expected)


def test_rate_uncertainty_zero_dwell_time_raises():
    with pytest.raises(ValueError):
        fitting.rate_uncertainty(10.0, 0)


