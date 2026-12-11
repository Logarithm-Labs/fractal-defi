"""Offline contracts and distribution checks for synthetic price scenarios."""

import numpy as np
import pandas as pd
import pytest

from fractal.loaders import (
    LoaderType,
    MertonJumpDiffusionLoader,
    MonteCarloPriceLoader,
    PriceHistory,
    RegimeSwitchingLoader,
)


def _labelled_prices(labels):
    times = pd.date_range("2025-01-01", freq="h", periods=len(labels), tz="UTC")
    increments = [0.09 if label == "stress" else -0.02 for label in labels[1:]]
    prices = 100.0 * np.exp(np.r_[0.0, np.cumsum(increments)][:len(times)])
    return PriceHistory(prices=prices, time=times), pd.Series(labels, index=times, dtype=object)


def _jump_loader(history, **overrides):
    params = {"sigma": 0.02, "jump_intensity": 0.15, "jump_mean": -0.20, "jump_sigma": 0.05}
    return MertonJumpDiffusionLoader(history, **(params | overrides))


def _prices(paths):
    return np.stack([path["price"].to_numpy() for path in paths])


@pytest.mark.core
def test_jump_loader_reduces_to_gbm_when_intensity_is_zero(monkeypatch, tmp_path):
    """The no-jump limit matches the existing simulator under the same seed."""
    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    history, _ = _labelled_prices(["quiet"] * 10)
    jump = _jump_loader(history, jump_intensity=0, seed=31, trajectories_number=3, mu=0.01)
    gbm = MonteCarloPriceLoader(history, sigma=0.02, seed=31, trajectories_number=3, mu=0.01)
    np.testing.assert_allclose(_prices(jump.read(with_run=True)), _prices(gbm.read(with_run=True)), rtol=1e-14)


@pytest.mark.core
def test_jump_loader_compound_poisson_mean_and_variance(monkeypatch, tmp_path):
    """One-step increments have the compound Poisson variance and compensated price mean."""
    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    history, _ = _labelled_prices(["quiet"] * 2)
    paths = _jump_loader(history, trajectories_number=3500, seed=101).read(with_run=True)
    log_change = np.log(_prices(paths)[:, 1] / 100.0)
    expected_variance = 0.02**2 + 0.15 * (0.20**2 + 0.05**2)
    assert log_change.var() == pytest.approx(expected_variance, rel=0.13)
    assert np.exp(log_change).mean() == pytest.approx(1.0, abs=0.006)
    assert np.quantile(log_change, 0.01) < -0.25


@pytest.mark.core
def test_regime_loader_draws_return_after_transition(monkeypatch, tmp_path):
    """Deterministic alternation reproduces the destination state's log return."""
    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    history, labels = _labelled_prices(["quiet", "stress"] * 4)
    simulated = RegimeSwitchingLoader(history, labels, trajectories_number=4).read(with_run=True)
    expected = np.tile(history["price"].to_numpy(), (4, 1))
    np.testing.assert_allclose(_prices(simulated), expected, rtol=1e-14)


@pytest.mark.core
def test_regime_loader_recovers_state_persistence(monkeypatch, tmp_path):
    """Observed transition rows determine conditional next-state frequencies."""
    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    history, labels = _labelled_prices((["quiet"] * 4 + ["stress"] * 4) * 2)
    simulated = RegimeSwitchingLoader(history, labels, trajectories_number=2000, seed=221).read(with_run=True)
    stress = np.diff(np.log(_prices(simulated)), axis=1) > 0
    assert stress[:, 0].mean() == pytest.approx(2 / 8, abs=0.035)
    assert stress[stress[:, 0], 1].mean() == pytest.approx(6 / 7, abs=0.06)


@pytest.mark.core
@pytest.mark.parametrize("regime", [False, True])
def test_scenario_loader_round_trips_one_window_and_seed(monkeypatch, tmp_path, regime):
    """Warm and cold runs agree, and a fresh loader reads the same cache entry."""
    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    history, labels = _labelled_prices((["quiet"] * 4 + ["stress"] * 4) * 3)

    def make(seed):
        settings = {"seed": seed, "trajectories_number": 4, "start_time": history.index[3],
                    "end_time": history.index[-2]}
        return RegimeSwitchingLoader(history, labels, **settings) if regime else _jump_loader(history, **settings)

    loader = make(19)
    written = loader.read(with_run=True)
    assert all(isinstance(out, PriceHistory) and out.index.equals(history.index[3:-1]) for out in written)
    assert (np.isfinite(_prices(written)) & (_prices(written) > 0)).all()
    np.testing.assert_array_equal(_prices(written), _prices(loader.read(with_run=True)))
    np.testing.assert_array_equal(_prices(written), _prices(make(19).read()))
    with pytest.raises(FileNotFoundError):
        make(20).read()
    assert not np.array_equal(_prices(written), _prices(make(20).read(with_run=True)))
    loader.delete_dump_file()
    with pytest.raises(FileNotFoundError):
        make(19).read()


@pytest.mark.core
def test_regime_cache_includes_aligned_labels_and_respects_window(monkeypatch, tmp_path):
    """Only labels in the fit window contribute to cache identity or calibration."""
    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    history, labels = _labelled_prices((["quiet"] * 4 + ["stress"] * 4) * 2)
    end = history.index[-3]
    written = RegimeSwitchingLoader(history, labels, end_time=end).read(with_run=True)
    modified = labels.copy()
    modified.iloc[-1] = "unknown"
    cached = RegimeSwitchingLoader(history, modified, end_time=end).read()
    np.testing.assert_array_equal(_prices(written), _prices(cached))
    modified.iloc[4] = "quiet"
    with pytest.raises(FileNotFoundError):
        RegimeSwitchingLoader(history, modified, end_time=end).read()


@pytest.mark.core
def test_jump_cache_includes_distribution_parameters(monkeypatch, tmp_path):
    """Different model parameters must not reuse baseline paths."""
    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    history, _ = _labelled_prices(["quiet"] * 8)
    _jump_loader(history, trajectories_number=2).read(with_run=True)
    for changed in ({"mu": 0.01}, {"sigma": 0.04}, {"jump_intensity": 0.2},
                    {"jump_mean": -0.10}, {"jump_sigma": 0.07}):
        with pytest.raises(FileNotFoundError):
            _jump_loader(history, trajectories_number=2, **changed).read()


@pytest.mark.core
@pytest.mark.parametrize("regime", [False, True])
@pytest.mark.parametrize("length", [0, 1])
def test_scenario_loader_handles_empty_or_single_bar(monkeypatch, tmp_path, regime, length):
    """A single bar needs no calibration, and an empty window yields no paths."""
    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    history, labels = _labelled_prices(["quiet"] * length)
    settings = {"trajectories_number": 2}
    loader = RegimeSwitchingLoader(history, labels, **settings) if regime else _jump_loader(history, **settings)
    out = loader.read(with_run=True)
    if length:
        np.testing.assert_array_equal(_prices(out), np.full((2, 1), 100.0))
    else:
        assert out == []


@pytest.mark.core
@pytest.mark.parametrize("overrides", [{"sigma": -0.02}, {"jump_intensity": -1}, {"jump_sigma": np.nan},
                                       {"trajectories_number": 0}, {"seed": -1}, {"loader_type": LoaderType.CSV}])
def test_jump_loader_rejects_invalid_configuration(overrides):
    """Invalid parameters fail before any paths can be produced or cached."""
    history, _ = _labelled_prices(["quiet"] * 3)
    with pytest.raises(ValueError):
        _jump_loader(history, **overrides)


@pytest.mark.core
def test_scenario_loader_rejects_nonpositive_price():
    """Zero or invalid prices must never become plausible simulated paths."""
    history, _ = _labelled_prices(["quiet"] * 3)
    history.iloc[1, 0] = 0
    with pytest.raises(ValueError, match="positive"):
        _jump_loader(history).transform()


@pytest.mark.core
def test_regime_loader_requires_timestamp_alignment_and_samples():
    """Missing states and regimes without sufficient returns fail distinctly."""
    history, labels = _labelled_prices(["quiet", "quiet", "quiet", "stress"])
    with pytest.raises(ValueError, match="every price timestamp"):
        RegimeSwitchingLoader(history, labels.iloc[:-1]).transform()
    with pytest.raises(ValueError, match="incoming returns"):
        RegimeSwitchingLoader(history, labels).transform()
