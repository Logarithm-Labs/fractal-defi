"""Regression tests for the Hyperliquid funding history input window."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from fractal.loaders import hyperliquid
from fractal.loaders._dt import to_ms
from fractal.loaders.hyperliquid import HyperliquidFundingRatesLoader


@pytest.mark.core
def test_historical_funding_with_implicit_start_reopens_from_cache(monkeypatch, tmp_path):
    """The same explicit end must resolve to the same API window and cache."""
    end = datetime(2024, 2, 1, tzinfo=timezone.utc)
    event = end - timedelta(hours=1)
    calls = []

    def post(_loader, body):
        calls.append(body)
        return [{"time": to_ms(event), "coin": "ETH", "fundingRate": "0.0001"}]

    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    monkeypatch.setattr(hyperliquid, "utcnow", lambda: datetime(2026, 12, 1, tzinfo=timezone.utc))
    monkeypatch.setattr(HyperliquidFundingRatesLoader, "_post", post)
    result = HyperliquidFundingRatesLoader("ETH", end_time=end).read(with_run=True)
    assert calls == [{"type": "fundingHistory", "coin": "ETH",
                      "startTime": to_ms(end - timedelta(days=365)), "endTime": to_ms(end)}]

    monkeypatch.setattr(hyperliquid, "utcnow", lambda: datetime(2026, 12, 2, tzinfo=timezone.utc))
    cached = HyperliquidFundingRatesLoader("ETH", end_time=end).read()
    pd.testing.assert_frame_equal(cached, result, check_exact=True)
    assert list(cached["rate"]) == [0.0001]
