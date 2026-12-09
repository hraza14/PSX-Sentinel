"""The Market container shared by the live fetch and the analytics."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import pandas as pd


@dataclass
class Market:
    dates: pd.DatetimeIndex
    index: pd.Series            # KSE-100 level
    prices: pd.DataFrame        # close prices
    volume: pd.DataFrame        # shares traded
    meta: pd.DataFrame          # per-ticker fundamentals and ownership
    flow: dict                  # order-flow statistics (empty for public PSX data)
    announcements: pd.DataFrame
    insider: pd.DataFrame
    mode: str = "live"
    info: dict = field(default_factory=dict)

    @cached_property
    def returns(self) -> pd.DataFrame:
        return self.prices.pct_change()

    @cached_property
    def index_returns(self) -> pd.Series:
        return self.index.pct_change()
