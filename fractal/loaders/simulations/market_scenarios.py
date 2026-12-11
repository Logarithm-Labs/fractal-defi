"""Synthetic scenarios with price jumps or persistent market regimes."""

import hashlib
import json
from abc import abstractmethod
from datetime import datetime
from math import expm1, isfinite
from operator import index as integer_index
from pathlib import Path

import numpy as np
import pandas as pd

from fractal.loaders._dt import to_utc
from fractal.loaders.base_loader import Loader, LoaderType
from fractal.loaders.structs import PriceHistory, TrajectoryBundle


class _ScenarioPriceLoader(Loader):
    """Share timestamp windowing, typed paths and cache identity across simulators."""

    def __init__(
        self,
        price_history: PriceHistory,
        *,
        trajectories_number: int,
        loader_type: LoaderType,
        seed: int,
        start_time: datetime | None,
        end_time: datetime | None,
    ) -> None:
        super().__init__(loader_type=loader_type)
        if loader_type != LoaderType.PICKLE:
            raise ValueError("Price scenario loaders require LoaderType.PICKLE for a TrajectoryBundle.")
        self.price_history = price_history
        self.trajectories_number = integer_index(trajectories_number)
        self.seed = integer_index(seed)
        self.start_time = to_utc(start_time)
        self.end_time = to_utc(end_time)
        if self.trajectories_number < 1 or self.seed < 0:
            raise ValueError("trajectories_number must be positive and seed must be nonnegative.")
        if self.start_time is not None and self.end_time is not None and self.start_time > self.end_time:
            raise ValueError("start_time must be at or before end_time.")

    def _windowed_history(self) -> pd.DataFrame:
        history = self.price_history
        times = history.index
        if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
            raise ValueError("Price timestamps must be valid, unique and increasing.")
        return history.loc[self.start_time:self.end_time]

    @abstractmethod
    def _cache_parameters(self, times: pd.DatetimeIndex) -> tuple:
        ...

    @abstractmethod
    def _log_increments(self, history: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
        ...

    def _cache_key(self) -> str:
        history = self._windowed_history()
        digest = hashlib.sha256(history.index.as_unit("ns").asi8.astype("<i8", copy=False).tobytes())
        digest.update(history["price"].to_numpy(dtype="<f8").tobytes())
        parameters = (self.trajectories_number, self.seed, self._cache_parameters(history.index))
        digest.update(json.dumps(parameters, separators=(",", ":")).encode())
        return f"v1-{digest.hexdigest()}"

    def extract(self) -> None:
        """Use the caller's price history as the input."""

    def transform(self) -> None:
        """Generate positive price paths on the selected input timestamps."""
        history = self._windowed_history()
        if history.empty:
            self._data = []
            return
        prices = history["price"].to_numpy(dtype=float)
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError("Prices in the simulation window must be finite and positive.")

        paths = np.full((self.trajectories_number, len(history)), prices[0])
        if len(history) > 1:
            increments = self._log_increments(history, np.random.default_rng(self.seed))
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                paths[:, 1:] = np.exp(np.log(prices[0]) + np.cumsum(increments, axis=1))
            if not np.isfinite(paths).all() or (paths <= 0).any():
                raise FloatingPointError("The scenario produced prices outside the finite positive float range.")
        self._data = [PriceHistory(prices=path, time=history.index) for path in paths]

    def read(self, with_run: bool = False) -> TrajectoryBundle:
        """Simulate and cache the paths, or read the matching cached bundle."""
        if with_run:
            self.run()
        else:
            self._read(self._cache_key())
        return self._data

    def delete_dump_file(self) -> None:
        """Remove the matching cache file if it exists."""
        Path(self.file_path(self._cache_key()) + ".pkl").unlink(missing_ok=True)


class MertonJumpDiffusionLoader(_ScenarioPriceLoader):
    """Simulate a diffusion and independent compound Poisson log-price jumps.

    Each observed bar is one time step. ``mu`` is the log of expected gross
    growth per bar, ``sigma`` is the diffusion volatility and ``jump_intensity``
    is the expected jump count per bar. The size of one jump in log-price is
    normal with mean ``jump_mean`` and standard deviation ``jump_sigma``.
    The drift compensates for the arithmetic mean of the jump multiplier.
    Parameters are supplied by the caller for stress testing.
    """

    def __init__(
        self,
        price_history: PriceHistory,
        *,
        sigma: float,
        jump_intensity: float,
        jump_mean: float,
        jump_sigma: float,
        mu: float = 0.0,
        trajectories_number: int = 100,
        loader_type: LoaderType = LoaderType.PICKLE,
        seed: int = 420,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> None:
        super().__init__(
            price_history, trajectories_number=trajectories_number, loader_type=loader_type,
            seed=seed, start_time=start_time, end_time=end_time,
        )
        self.sigma = float(sigma)
        self.jump_intensity = float(jump_intensity)
        self.jump_mean = float(jump_mean)
        self.jump_sigma = float(jump_sigma)
        self.mu = float(mu)
        if not all(map(isfinite, (self.sigma, self.jump_intensity, self.jump_mean, self.jump_sigma, self.mu))):
            raise ValueError("Diffusion and jump parameters must be finite.")
        if min(self.sigma, self.jump_intensity, self.jump_sigma) < 0:
            raise ValueError("Volatilities and jump_intensity must be nonnegative.")

    def _cache_parameters(self, times: pd.DatetimeIndex) -> tuple:
        return self.mu, self.sigma, self.jump_intensity, self.jump_mean, self.jump_sigma

    def _log_increments(self, history: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
        shape = (self.trajectories_number, len(history) - 1)
        drift = self.mu - 0.5 * self.sigma * self.sigma
        diffusion = self.sigma * rng.standard_normal(shape)
        if self.jump_intensity == 0:
            return drift + diffusion

        try:
            compensation = self.jump_intensity * expm1(self.jump_mean + 0.5 * self.jump_sigma * self.jump_sigma)
        except OverflowError as error:
            raise ValueError("Jump parameters produce an unrepresentable drift compensation.") from error
        if not isfinite(compensation):
            raise ValueError("Jump parameters produce an unrepresentable drift compensation.")
        counts = rng.poisson(self.jump_intensity, size=shape)
        jump_total = counts * self.jump_mean + np.sqrt(counts) * self.jump_sigma * rng.standard_normal(shape)
        return drift - compensation + diffusion + jump_total


class RegimeSwitchingLoader(_ScenarioPriceLoader):
    """Fit a labelled Markov chain and simulate regime-dependent log returns.

    ``regime_labels`` maps each price timestamp to its observed state. Log
    returns are assigned to the destination state. Transition probabilities
    are empirical frequencies and emission parameters are the conditional
    mean and population standard deviation of log returns. Each regime needs
    at least two destination returns in a multi-bar calibration window.
    Paths start in the first state's label, then transition before drawing
    the next return. The caller supplies labels constructed for calibration.
    """

    def __init__(
        self,
        price_history: PriceHistory,
        regime_labels: pd.Series,
        *,
        trajectories_number: int = 100,
        loader_type: LoaderType = LoaderType.PICKLE,
        seed: int = 420,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> None:
        super().__init__(
            price_history, trajectories_number=trajectories_number, loader_type=loader_type,
            seed=seed, start_time=start_time, end_time=end_time,
        )
        if not isinstance(regime_labels.index, pd.DatetimeIndex) or regime_labels.index.tz is None:
            raise ValueError("regime_labels requires a timezone-aware DatetimeIndex.")
        if regime_labels.index.hasnans or not regime_labels.index.is_unique:
            raise ValueError("Regime timestamps must be valid and unique.")
        self.regime_labels = regime_labels

    def _aligned_labels(self, times: pd.DatetimeIndex) -> pd.Series:
        labels = self.regime_labels.reindex(times)
        if labels.isna().any():
            raise ValueError("A regime label is required at every price timestamp in the window.")
        return labels

    def _cache_parameters(self, times: pd.DatetimeIndex) -> tuple:
        labels = self._aligned_labels(times)
        label_bytes = pd.util.hash_pandas_object(labels, index=False).to_numpy(dtype="<u8").tobytes()
        codes, _ = pd.factorize(labels, sort=False)
        digest = hashlib.sha256(label_bytes)
        digest.update(codes.astype("<i8", copy=False).tobytes())
        return (digest.hexdigest(),)

    def _log_increments(self, history: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
        labels = self._aligned_labels(history.index)
        states, values = pd.factorize(labels, sort=False)
        state_count = len(values)
        origins, destinations = states[:-1], states[1:]
        transition_counts = np.zeros((state_count, state_count), dtype=np.int64)
        np.add.at(transition_counts, (origins, destinations), 1)
        outgoing = transition_counts.sum(axis=1)
        if (transition_counts.sum(axis=0) < 2).any() or (outgoing == 0).any():
            raise ValueError("Each regime needs two or more incoming returns and at least one outgoing transition.")
        cumulative = (transition_counts / outgoing[:, None]).cumsum(axis=1)
        cumulative[:, -1] = 1.0

        log_returns = np.diff(np.log(history["price"].to_numpy(dtype=float)))
        grouped = [log_returns[destinations == state] for state in range(state_count)]
        means = np.array([group.mean() for group in grouped])
        volatilities = np.array([group.std() for group in grouped])

        increments = np.empty((self.trajectories_number, len(log_returns)))
        current = np.full(self.trajectories_number, states[0])
        for step in range(len(log_returns)):
            current = (rng.random(self.trajectories_number)[:, None] >= cumulative[current]).sum(axis=1)
            increments[:, step] = rng.normal(means[current], volatilities[current])
        return increments
