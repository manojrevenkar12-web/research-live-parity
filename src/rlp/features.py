"""Features from the last `window` ticks of raw observables. One function for the backtest and for live trading.

The backtest computes every tick's window at once; the live path computes one window per tick. Both call
`window_features` on contiguous (n, window, 7) arrays, so every sum runs in the same order and the features are
bit-identical. `IncrementalFeatures` is what a hand-written live path often does instead (running sums updated tick
by tick, in float32); it is kept to measure the skew it causes."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

N_FEATURES = 16
IMB1, IMB2, IMB3, SPREAD, TRADE, DM, TOD = range(7)


def window_features(win: np.ndarray) -> np.ndarray:
    """win: contiguous float64 (n, W, 7), oldest tick first. Returns float32 (n, 16)."""
    assert win.ndim == 3 and win.flags["C_CONTIGUOUS"]
    last = win[:, -1, :]
    trade, dm, imb1 = win[:, :, TRADE], win[:, :, DM], win[:, :, IMB1]

    def tail_sum(x: np.ndarray, k: int) -> np.ndarray:
        return np.ascontiguousarray(x[:, -k:]).sum(axis=1)

    out = np.stack(
        [
            last[:, IMB1],
            last[:, IMB2],
            last[:, IMB3],
            last[:, SPREAD],
            tail_sum(trade, 5),
            tail_sum(trade, 20),
            tail_sum(trade, 50),
            tail_sum(dm, 5),
            tail_sum(dm, 20),
            tail_sum(dm, 50),
            np.sqrt(tail_sum(dm * dm, 20) / 20.0),
            np.sqrt(tail_sum(dm * dm, 50) / 50.0),
            tail_sum(imb1, 20) / 20.0,
            last[:, IMB1] * (last[:, SPREAD] == 1.0),
            np.sin(2 * np.pi * last[:, TOD]),
            np.cos(2 * np.pi * last[:, TOD]),
        ],
        axis=1,
    )
    return out.astype(np.float32)


def day_features(raw: np.ndarray, window: int) -> np.ndarray:
    """Every tick from `window - 1` on, as the backtest computes them. Row i is tick i + window - 1."""
    wins = np.ascontiguousarray(sliding_window_view(raw, window, axis=0).transpose(0, 2, 1))
    return window_features(wins)


class LiveFeatures:
    """One instrument's ring buffer; each tick computes its window exactly as the backtest does."""

    def __init__(self, window: int) -> None:
        self.window = window
        self.buf = np.zeros((window, 7))
        self.n = 0

    def push(self, row: np.ndarray) -> np.ndarray | None:
        self.buf[:-1] = self.buf[1:]
        self.buf[-1] = row
        self.n += 1
        if self.n < self.window:
            return None
        return window_features(np.ascontiguousarray(self.buf[None, :, :]))[0]


class IncrementalFeatures:
    """Running sums updated per tick in float32: cheap, and not what the backtest computed."""

    def __init__(self, window: int) -> None:
        self.window = window
        self.buf = np.zeros((window, 7), dtype=np.float32)
        self.n = 0
        self.sums = {k: np.float32(0.0) for k in ("t5", "t20", "t50", "d5", "d20", "d50", "q20", "q50", "i20")}

    def push(self, row: np.ndarray) -> np.ndarray | None:
        r = row.astype(np.float32)
        old = {k: self.buf[-k].copy() for k in (5, 20, 50)}
        self.buf[:-1] = self.buf[1:]
        self.buf[-1] = r
        self.n += 1
        s = self.sums
        for k in (5, 20, 50):
            gone = old[k] if self.n > k else np.zeros(7, dtype=np.float32)
            s[f"t{k}"] += r[TRADE] - gone[TRADE]
            s[f"d{k}"] += r[DM] - gone[DM]
        for k in (20, 50):
            gone = old[k] if self.n > k else np.zeros(7, dtype=np.float32)
            s[f"q{k}"] += r[DM] * r[DM] - gone[DM] * gone[DM]
        gone20 = old[20] if self.n > 20 else np.zeros(7, dtype=np.float32)
        s["i20"] += r[IMB1] - gone20[IMB1]
        if self.n < self.window:
            return None
        tod = float(r[TOD])
        return np.array(
            [
                r[IMB1],
                r[IMB2],
                r[IMB3],
                r[SPREAD],
                s["t5"],
                s["t20"],
                s["t50"],
                s["d5"],
                s["d20"],
                s["d50"],
                np.sqrt(max(float(s["q20"]), 0.0) / 20.0),
                np.sqrt(max(float(s["q50"]), 0.0) / 50.0),
                s["i20"] / 20.0,
                r[IMB1] * (r[SPREAD] == 1.0),
                np.sin(2 * np.pi * tod),
                np.cos(2 * np.pi * tod),
            ],
            dtype=np.float32,
        )
