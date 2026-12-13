fractal.core.entities.protocols.hyperliquid module
==================================================

.. automodule:: fractal.core.entities.protocols.hyperliquid
   :members:
   :show-inheritance:
   :undoc-members:

Funding price
-------------

Set the observation field oracle_price to the spot oracle price at the funding
timestamp and pass the published per-step funding rate unchanged. Hyperliquid
settles on the spot oracle notional. The mark is still used for valuation and
liquidation. With no oracle observation, the simulator uses the mark as a
proxy for funding. The oracle field is recorded when it is supplied.

Venue specification: https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding
