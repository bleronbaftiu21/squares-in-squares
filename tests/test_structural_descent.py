import numpy as np
import pytest

from sqpack.construct.basic import grid
from sqpack.polish.structural_descent import _DescentForecast, _energy, structural_descent
from sqpack.search.lp_hopper import dilate
from sqpack.validate.certify import certify


def test_contact_energy_gradient_includes_wall_and_pair_terms():
    z = np.array([[0.49, 0.47, 0.00001], [1.46, 0.53, -0.00002], [1.9, 1.3, 0.2]])
    pairs = np.array([[0, 1], [1, 2]])
    side, smoothing, step = 2.1, 1e-4, 1e-8
    _, gradient = _energy(z, pairs, side, smoothing)
    numeric = []
    for direction in np.eye(z.size):
        shift = direction.reshape(z.shape) * step
        high = _energy(z + shift, pairs, side, smoothing)[0]
        low = _energy(z - shift, pairs, side, smoothing)[0]
        numeric.append((high - low) / (2 * step))
    np.testing.assert_allclose(gradient, numeric, atol=1e-8)


def test_two_stage_recompresses_a_dilated_grid():
    p = dilate(grid(16), 4.0, 4.025)
    accepted = []
    q, side, dropped = structural_descent(
        p, 4.0, radius=0.003, on_accept=lambda current, radius, _: accepted.append((current, radius)),
    )
    assert any(radius == 0 for _, radius in accepted)
    assert any(radius > 0 for _, radius in accepted)
    assert all(b[0] < a[0] for a, b in zip(accepted, accepted[1:]))
    assert not dropped
    result = certify(q)
    assert result.ok
    assert result.side == pytest.approx(side, abs=1e-12, rel=0)
    assert side <= 4.0 + 1e-8


def test_forecast_spares_competitive_and_on_track_trials():
    for endpoint in (4.0, 4.0 + 5e-7):
        forecast = _DescentForecast(4.0)
        assert not any(forecast.update(endpoint + 3e-5 * 0.85**i, 1e-7, i + 1) for i in range(35))
    forecast = _DescentForecast(4.0)
    assert not any(forecast.update(4.003 - i * 1e-5, 1e-7, i + 1) for i in range(20))


def test_forecast_cuts_a_stalled_noncompetitive_trial():
    forecast = _DescentForecast(4.0)
    decisions = [forecast.update(4.0001 + 3e-5 * 0.6**i, 1e-7, i + 1) for i in range(13)]
    assert decisions[:12] == [False] * 12
    assert decisions[-1] is True


def test_forecast_can_cut_slow_noncontracting_progress():
    forecast = _DescentForecast(4.0)
    decisions = [forecast.update(4.00002 - i * 1e-8, 4e-6 * (i % 2 + 1), i + 1) for i in range(13)]
    assert decisions == [False] * 12 + [True]


def test_forecast_waits_for_comparable_radii():
    forecast = _DescentForecast(4.0)
    decisions = [forecast.update(4.0001 + 3e-5 * 0.6**i, 1e-7 * 8**(i % 2), i + 1) for i in range(20)]
    assert not any(decisions)
