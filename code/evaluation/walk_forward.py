"""
Walk-forward evaluation protocol with purging and embargo.

Each fold:
  - 5 years train
  - 1 year validation (gating-network training + hyperparameter selection)
  - 1 year test (held-out performance reporting)

Folds roll forward annually. For the paper's 2010-2025 window, this yields
10 out-of-sample test folds covering 2016-01 through 2025-12.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import pandas as pd


@dataclass
class WalkForwardFold:
    fold_idx: int
    train_start: pd.Timestamp
    train_end:   pd.Timestamp
    val_start:   pd.Timestamp
    val_end:     pd.Timestamp
    test_start:  pd.Timestamp
    test_end:    pd.Timestamp

    def tag(self) -> str:
        return f"fold{self.fold_idx:02d}_{self.test_start.year}"


@dataclass
class WalkForwardSchedule:
    train_years: int = 5
    val_years: int = 1
    test_years: int = 1
    embargo_days: int = 5
    folds: list[WalkForwardFold] = field(default_factory=list)

    def build(self, index: pd.DatetimeIndex,
              first_test_year: int = 2016,
              last_test_year: int = 2025) -> "WalkForwardSchedule":
        self.folds = []
        for i, test_year in enumerate(range(first_test_year, last_test_year + 1)):
            test_start = pd.Timestamp(f"{test_year}-01-01")
            test_end   = pd.Timestamp(f"{test_year}-12-31")
            val_end    = test_start - pd.Timedelta(days=self.embargo_days + 1)
            val_start  = val_end - pd.DateOffset(years=self.val_years) + pd.Timedelta(days=1)
            train_end  = val_start - pd.Timedelta(days=self.embargo_days + 1)
            train_start = train_end - pd.DateOffset(years=self.train_years) + pd.Timedelta(days=1)
            # clip to available data
            if train_start < index.min() or test_end > index.max():
                continue
            self.folds.append(WalkForwardFold(
                fold_idx=i, train_start=train_start, train_end=train_end,
                val_start=val_start, val_end=val_end,
                test_start=test_start, test_end=test_end,
            ))
        return self

    def __iter__(self) -> Iterator[WalkForwardFold]:
        return iter(self.folds)
