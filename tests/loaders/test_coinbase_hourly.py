"""Offline pagination, bar availability, validation and cache contracts."""
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest

from fractal.loaders.coinbase import CoinbaseHourlyCloseLoader


START = datetime(2025, 1, 1, tzinfo=timezone.utc)


def candle(hour, close):
    return [int(START.timestamp()) + hour*3600, 1, 3, 2, close, 1]


def test_pages_are_bounded_and_closes_available_at_bar_end(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_PATH", str(tmp_path))
    http = Mock()
    http.get.side_effect = [[candle(299, 2), candle(0, 1), candle(-1, 1)],
                            [candle(300, 3), candle(299, 2), candle(298, 1)]]
    loader = CoinbaseHourlyCloseLoader("btc-usd", START, START+timedelta(hours=300), http=http)
    history = loader.read(with_run=True)
    assert list(history.price) == [1, 2]
    assert list(history.index) == [START+timedelta(hours=i) for i in (1, 300)]
    assert loader.read().equals(history)


@pytest.mark.parametrize("bars", [[candle(0, 0)], [candle(0, 1), candle(0, 2)]])
def test_rejects_ambiguous_or_invalid_prices(bars):
    http = Mock()
    http.get.return_value = bars
    loader = CoinbaseHourlyCloseLoader("BTC-USD", START, START+timedelta(hours=1), http=http)
    loader.extract()
    with pytest.raises(ValueError):
        loader.transform()
