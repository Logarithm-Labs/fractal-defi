Price scenarios with jumps and regimes
======================================

Both loaders use the ``PriceHistory`` and ``TrajectoryBundle`` contracts.
They simulate on the selected input index and start from its first price.
``start_time`` and ``end_time`` are inclusive. Use a regular grid when a
parameter represents a fixed amount of time, such as one hour. All model
parameters are per observed bar, including the Poisson intensity.

The `Merton jump-diffusion model <https://doi.org/10.1016/0304-405X(76)90022-2>`_
uses caller-supplied stress parameters. If a log
jump is normal with mean ``m`` and standard deviation ``s``, the drift
subtracts ``intensity * expm1(m + s**2 / 2)``. With zero ``mu`` the model
has constant expected price. Setting the intensity to zero recovers GBM
with the supplied diffusion volatility.

The regime model estimates transition probabilities and destination-state
log-return moments from labelled prices in the selected window. Supply
labels built from information available at the time and choose a
calibration window before evaluating a strategy.
The first observed regime initializes every path. An unobserved transition
has probability zero. Single-bar windows return the starting price and
empty windows return an empty bundle.

.. code-block:: python

   import numpy as np
   import pandas as pd

   from fractal.loaders import MertonJumpDiffusionLoader, PriceHistory, RegimeSwitchingLoader

   time = pd.date_range("2025-01-01", periods=8, freq="h", tz="UTC")
   history = PriceHistory(prices=np.array([100, 101, 100, 102, 95, 98, 96, 97]), time=time)
   labels = pd.Series(["calm"] * 4 + ["stress"] * 4, index=time)
   jumps = MertonJumpDiffusionLoader(
       history, sigma=0.01, jump_intensity=0.03, jump_mean=-0.12, jump_sigma=0.06, seed=7,
   ).read(with_run=True)
   regimes = RegimeSwitchingLoader(history, labels, seed=7).read(with_run=True)

Each bundle is saved as a local pickle by ``read(with_run=True)`` and can
be read from a fresh instance with the same window and parameters. The
seed is reset on every simulation, and labels inside the window contribute
to the regime cache key. Use these synthetic models to stress price risk.
Liquidity, funding, liquidation mechanics and their dependence on the
price path are separate inputs to a portfolio backtest.

.. automodule:: fractal.loaders.simulations.market_scenarios
   :members:
   :show-inheritance:
