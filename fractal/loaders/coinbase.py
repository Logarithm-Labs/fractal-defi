"""Hourly Coinbase Exchange spot closes, indexed by bar end for as-of joins."""
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from fractal.loaders._dt import to_seconds, to_utc
from fractal.loaders._http import HttpClient
from fractal.loaders.base_loader import Loader, LoaderType
from fractal.loaders.structs import PriceHistory


class CoinbaseHourlyCloseLoader(Loader):
    """Fetch candles with starts in [start_time, end_time). Leave gaps explicit."""

    def __init__(self, product: str, start_time: datetime, end_time: datetime,
                 loader_type: LoaderType = LoaderType.CSV, http: HttpClient | None = None):
        super().__init__(loader_type=loader_type)
        self.product = product.upper()
        if not re.fullmatch(r"[A-Z0-9]+-[A-Z0-9]+", self.product):
            raise ValueError("Expected a Coinbase product such as BTC-USD")
        self.start = to_utc(start_time)
        self.end = to_utc(end_time)
        if self.start >= self.end or any(t.minute or t.second or t.microsecond
                                         for t in (self.start, self.end)):
            raise ValueError("Use increasing whole UTC hours")
        self.http = http or HttpClient()

    def _cache_key(self) -> str:
        return f"{self.product}-{to_seconds(self.start)}-{to_seconds(self.end)}"

    def extract(self) -> None:
        rows = []
        first = self.start
        while first < self.end:
            stop = min(first + timedelta(hours=299), self.end)
            payload = self.http.get(
                f"https://api.exchange.coinbase.com/products/{self.product}/candles",
                params={"start": first.isoformat(), "end": stop.isoformat(), "granularity": 3600},
            )
            if not isinstance(payload, list):
                raise ValueError("Invalid Coinbase candle response")
            for candle in payload:
                start, _, _, _, close, _ = candle
                if to_seconds(first) <= start < to_seconds(stop):
                    if start % 3600:
                        raise ValueError("Unaligned hourly candle")
                    rows.append((start + 3600, float(close)))
            first = stop
        self._data = pd.DataFrame(rows, columns=["time", "price"])

    def transform(self) -> None:
        prices = self._data["price"].to_numpy(dtype=float)
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError("Invalid Coinbase close")
        self._data = self._data.drop_duplicates().sort_values("time").reset_index(drop=True)
        if self._data["time"].duplicated().any():
            raise ValueError("Conflicting closes for one Coinbase candle")

    def read(self, with_run: bool = False) -> PriceHistory:
        if with_run:
            self.run()
        else:
            self._read(self._cache_key())
        if self._data.empty:
            return PriceHistory(prices=[], time=[])
        return PriceHistory(prices=self._data["price"].values, time=self._utc_index())
