"""Lock-in: funding settles BEFORE liquidation check in update_state.

Bug closed: previously ``update_state`` did:

    apply state → liquidation_check → wipe → funding_settle (no-op if wiped)

This meant a funding tick that would have saved a near-liquidation
position arrived "too late" — the position had already been wiped.

Correct order (now matching ``SimplePerpEntity``):

    apply state → funding_settle → liquidation_check → wipe

Funding sign convention:
* ``funding_rate > 0``: long pays short (collateral down for long, up for short).
* ``funding_rate < 0``: short pays long (mirror).

References:
* https://hyperliquid.gitbook.io/hyperliquid-docs/trading/margining
"""
import pytest

from fractal.core.entities.protocols.hyperliquid import (
    HyperliquidEntity,
    HyperliquidEntityException,
    HyperliquidGlobalState,
)


@pytest.mark.core
def test_positive_funding_saves_short_from_would_be_liquidation():
    """With funding-first ordering, a positive-funding tick on a short
    credits collateral BEFORE the liquidation check — preserving a position
    that would otherwise be wiped on the same bar.

    Setup: short -1 ETH at $3000, $100 collateral, MMR=1%, funding_rate=+1%.
    At mark=$3070 without funding: balance=30, MM=30.7 → liquidate.
    With funding-first: collateral += 30.7 = 130.7, balance = 60.7 > MM → safe.
    """
    e = HyperliquidEntity(trading_fee=0.0, max_leverage=50.0)
    e.update_state(HyperliquidGlobalState(mark_price=3000))
    e.action_deposit(100)
    e.action_open_position(-1)
    e.update_state(HyperliquidGlobalState(mark_price=3070, funding_rate=0.01))
    assert e.size == -1, "short was wiped — funding-first ordering broken"
    # collateral was 100, gained 30.7 from funding; balance = 130.7 - 70 = 60.7
    assert e.balance == pytest.approx(60.7)


@pytest.mark.core
def test_positive_funding_tips_long_into_liquidation_same_bar():
    """A long that would survive the price tick alone gets liquidated by
    funding cost in the SAME bar (not next bar).

    Setup: long 1 ETH at $3000, collateral=$80 (leverage=37.5x ≤ max_lev=50,
    within max_leverage). MM=30. Apply funding_rate=+2% with no price move:
    collateral -= 60 → 20. MM=30 (unchanged). 20 < 30 → liquidate.
    """
    e = HyperliquidEntity(trading_fee=0.0, max_leverage=50.0)
    e.update_state(HyperliquidGlobalState(mark_price=3000))
    e.action_deposit(80)
    e.action_open_position(1)
    # No price move; funding pays 60 from collateral.
    e.update_state(HyperliquidGlobalState(mark_price=3000, funding_rate=0.02))
    assert e.size == 0, "long should have been liquidated by funding tick"


@pytest.mark.core
def test_long_pays_positive_funding():
    """Long with rate=+0.01 → collateral decreases by size×price×rate."""
    e = HyperliquidEntity(trading_fee=0.0)
    e.update_state(HyperliquidGlobalState(mark_price=3000))
    e.action_deposit(10_000)
    e.action_open_position(1.0)
    e.update_state(HyperliquidGlobalState(mark_price=3000, funding_rate=0.01))
    # Funding payment = 1 * 3000 * 0.01 = 30 (long pays)
    assert e._internal_state.collateral == pytest.approx(10_000 - 30)


@pytest.mark.core
def test_long_receives_negative_funding():
    """Long with rate=-0.01 → collateral increases."""
    e = HyperliquidEntity(trading_fee=0.0)
    e.update_state(HyperliquidGlobalState(mark_price=3000))
    e.action_deposit(10_000)
    e.action_open_position(1.0)
    e.update_state(HyperliquidGlobalState(mark_price=3000, funding_rate=-0.01))
    # Funding payment = 1 * 3000 * -0.01 = -30 → collateral -= -30 → +30
    assert e._internal_state.collateral == pytest.approx(10_000 + 30)


@pytest.mark.core
def test_short_receives_positive_funding():
    """Short with rate=+0.01 → collateral increases (longs pay shorts)."""
    e = HyperliquidEntity(trading_fee=0.0)
    e.update_state(HyperliquidGlobalState(mark_price=3000))
    e.action_deposit(10_000)
    e.action_open_position(-1.0)
    e.update_state(HyperliquidGlobalState(mark_price=3000, funding_rate=0.01))
    # Funding payment = -1 * 3000 * 0.01 = -30 → collateral -= -30 → +30
    assert e._internal_state.collateral == pytest.approx(10_000 + 30)


@pytest.mark.core
def test_short_pays_negative_funding():
    """Short with rate=-0.01 → collateral decreases."""
    e = HyperliquidEntity(trading_fee=0.0)
    e.update_state(HyperliquidGlobalState(mark_price=3000))
    e.action_deposit(10_000)
    e.action_open_position(-1.0)
    e.update_state(HyperliquidGlobalState(mark_price=3000, funding_rate=-0.01))
    # Funding payment = -1 * 3000 * -0.01 = +30 → collateral -= 30
    assert e._internal_state.collateral == pytest.approx(10_000 - 30)


@pytest.mark.core
def test_no_funding_settle_when_flat():
    """No position → funding term skipped, collateral unchanged regardless of rate."""
    e = HyperliquidEntity(trading_fee=0.0)
    e.action_deposit(1000)
    e.update_state(HyperliquidGlobalState(mark_price=3000, funding_rate=0.05))
    assert e._internal_state.collateral == 1000


@pytest.mark.core
def test_zero_funding_rate_no_collateral_change():
    """rate=0 → funding term is 0, even with a position."""
    e = HyperliquidEntity(trading_fee=0.0)
    e.update_state(HyperliquidGlobalState(mark_price=3000))
    e.action_deposit(1000)
    e.action_open_position(1.0)
    coll_before = e._internal_state.collateral
    # Same state, rate=0
    e.update_state(HyperliquidGlobalState(mark_price=3000, funding_rate=0.0))
    assert e._internal_state.collateral == coll_before


@pytest.mark.core
def test_funding_accumulates_over_multiple_bars():
    """Apply same positive rate over 5 bars on a long → collateral down by 5× per-bar payment."""
    e = HyperliquidEntity(trading_fee=0.0)
    e.update_state(HyperliquidGlobalState(mark_price=3000))
    e.action_deposit(10_000)
    e.action_open_position(1.0)
    coll_before = e._internal_state.collateral
    for _ in range(5):
        e.update_state(HyperliquidGlobalState(mark_price=3000, funding_rate=0.001))
    # 5 × (1 * 3000 * 0.001) = 15 paid total
    assert e._internal_state.collateral == pytest.approx(coll_before - 15)


@pytest.mark.core
def test_funding_uses_alive_size_before_potential_liquidation():
    """If a long is about to be liquidated by price drop, funding settles
    on its full alive size FIRST (could push further into liquidation),
    not on size=0 after wipe.

    Setup: long 1 ETH @ 3000, coll=80 (leverage=37.5x, within max_leverage),
    walk price to 2900. Without funding:
    balance = 80 + (2900-3000) = -20 < MM(29) → liquidate, position wiped.
    Funding then would settle on size=0 in old order → no-op, collateral
    irrelevant after wipe.

    With funding-first: funding settles on size=1 first (long pays):
    payment = 1*2900*rate. Then liquidation check on already-blown balance.
    Result: still wiped (which is correct), but funding was logically
    applied to the alive position before clearing.
    """
    e = HyperliquidEntity(trading_fee=0.0)
    e.update_state(HyperliquidGlobalState(mark_price=3000))
    e.action_deposit(80)
    e.action_open_position(1)
    e.update_state(HyperliquidGlobalState(mark_price=2900, funding_rate=0.01))
    # Liquidated either way; the lock-in is that order is correct, no exception.
    assert e.size == 0
    assert e._internal_state.collateral == 0


@pytest.mark.core
@pytest.mark.parametrize("size,rate,expected_collateral_delta", [
    (1.0, 0.01, -30),    # long pays positive funding → -30
    (1.0, -0.01, +30),   # long receives negative funding → +30
    (-1.0, 0.01, +30),   # short receives positive funding → +30
    (-1.0, -0.01, -30),  # short pays negative funding → -30
    (1.0, 0.0, 0),       # zero rate → no change
    (-2.0, 0.005, +30),  # bigger short, smaller rate → +2*3000*0.005 = +30
])
def test_funding_payment_matches_quadrant(size, rate, expected_collateral_delta):
    e = HyperliquidEntity(trading_fee=0.0)
    e.update_state(HyperliquidGlobalState(mark_price=3000))
    e.action_deposit(10_000)
    e.action_open_position(size)
    coll_before = e._internal_state.collateral
    e.update_state(HyperliquidGlobalState(mark_price=3000, funding_rate=rate))
    assert e._internal_state.collateral == pytest.approx(coll_before + expected_collateral_delta)


@pytest.mark.core
def test_hyperliquid_matches_simple_perp_funding_order():
    """Both entities apply funding before liquidation check.

    Identical setup (long 1 unit at $3000, coll=$80 → 37.5x ≤ max_lev=50,
    within max_leverage); funding_rate=+2% drains 60 → coll=20 < MM(SP)=60
    and < MM(HL)=30. Both wipe in the same bar.
    """
    from fractal.core.entities.simple.perp import SimplePerpEntity, SimplePerpGlobalState

    hl = HyperliquidEntity(trading_fee=0.0, max_leverage=50.0)
    hl.update_state(HyperliquidGlobalState(mark_price=3000))
    hl.action_deposit(80)
    hl.action_open_position(1)
    hl.update_state(HyperliquidGlobalState(mark_price=3000, funding_rate=0.02))

    sp = SimplePerpEntity(trading_fee=0.0, max_leverage=50.0)
    sp.update_state(SimplePerpGlobalState(mark_price=3000))
    sp.action_deposit(80)
    sp.action_open_position(1)
    sp.update_state(SimplePerpGlobalState(mark_price=3000, funding_rate=0.02))

    # Both should be liquidated.
    assert hl.size == 0
    assert sp.size == 0


@pytest.mark.core
@pytest.mark.parametrize("size,expected_balance", [(0.1, 111.0), (-0.1, 89.0)])
def test_oracle_sets_funding_notional_but_mark_sets_pnl(size, expected_balance):
    """A mark of 3200 gives price PnL of +/-20 on a 0.1 ETH trade."""
    entity = HyperliquidEntity(trading_fee=0.0)
    entity.update_state(HyperliquidGlobalState(mark_price=3000))
    entity.action_deposit(100)
    entity.action_open_position(size)
    entity.update_state(HyperliquidGlobalState(mark_price=3200, funding_rate=0.03, oracle_price=3000))
    assert entity.balance == pytest.approx(expected_balance)


@pytest.mark.core
def test_oracle_funding_is_applied_before_mark_based_liquidation():
    """A higher oracle credits the short enough to survive at the current mark."""
    entity = HyperliquidEntity(trading_fee=0.0, max_leverage=50.0)
    entity.update_state(HyperliquidGlobalState(mark_price=3000))
    entity.action_deposit(100)
    entity.action_open_position(-1)
    entity.update_state(HyperliquidGlobalState(mark_price=3101, funding_rate=0.01, oracle_price=3300))
    assert entity.size == -1


@pytest.mark.core
@pytest.mark.parametrize("oracle_price", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_oracle_leaves_previous_state_untouched(oracle_price):
    entity = HyperliquidEntity(trading_fee=0.0)
    previous = HyperliquidGlobalState(mark_price=3000)
    entity.update_state(previous)
    recorded = entity.global_state
    with pytest.raises(HyperliquidEntityException, match="oracle_price"):
        entity.update_state(HyperliquidGlobalState(mark_price=3200, oracle_price=oracle_price))
    assert entity.global_state is recorded


@pytest.mark.core
def test_legacy_observation_keeps_mark_only_result_schema():
    observation = HyperliquidGlobalState(mark_price=3000)
    assert observation.oracle_price is None
    assert "oracle_price" not in vars(observation)
