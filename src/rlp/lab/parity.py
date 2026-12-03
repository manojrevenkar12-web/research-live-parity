"""How far a live path is from the backtest: identical bits, largest difference, decisions that differ, and the PnL
the difference costs or adds against the backtest's own PnL on the same ticks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Parity:
    predictions: int
    exact: int
    max_abs: float
    flips: int
    trades_ref: int
    pnl_ref: float
    pnl_live: float

    @property
    def exact_share(self) -> float:
        return self.exact / max(1, self.predictions)

    def add(self, other: Parity) -> Parity:
        return Parity(
            self.predictions + other.predictions,
            self.exact + other.exact,
            max(self.max_abs, other.max_abs),
            self.flips + other.flips,
            self.trades_ref + other.trades_ref,
            self.pnl_ref + other.pnl_ref,
            self.pnl_live + other.pnl_live,
        )


def decisions(p: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(p) * (np.abs(p) > threshold)


def compare(live: np.ndarray, ref: np.ndarray, future: np.ndarray, threshold: float, cost: float) -> Parity:
    ok = ~np.isnan(ref) & ~np.isnan(live)
    assert ok.sum() == (~np.isnan(ref)).sum(), "the live path must predict every tick the backtest predicts"
    a, b, y = live[ok].astype(np.float64), ref[ok].astype(np.float64), future[ok]
    da, db = decisions(a, threshold), decisions(b, threshold)
    pnl = lambda d: float((d * y).sum() - cost * np.abs(d).sum())  # noqa: E731
    return Parity(int(ok.sum()), int((live[ok] == ref[ok]).sum()), float(np.max(np.abs(a - b))), int((da != db).sum()), int(np.abs(db).sum()), pnl(db), pnl(da))


def empty() -> Parity:
    return Parity(0, 0, 0.0, 0, 0, 0.0, 0.0)
