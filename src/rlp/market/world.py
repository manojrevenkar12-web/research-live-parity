"""Tick streams per instrument and day. A hidden alpha drives order-book imbalance, trade flow and the next moves of
the mid; the model sees only the book and the trades. The future return is the truth a backtest scores against."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from .. import config

RAW = ["imb1", "imb2", "imb3", "spread", "trade", "dm", "tod"]


def rng(seed: int, *key: object) -> np.random.Generator:
    digest = hashlib.blake2b(repr((seed, *key)).encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


@dataclass(frozen=True)
class Day:
    """One instrument for one day. raw: (T, 7) observables in RAW order; future: forward return over the horizon."""

    instrument: int
    index: int
    raw: np.ndarray
    future: np.ndarray
    alpha: np.ndarray


def simulate_day(seed: int, split: str, instrument: int, index: int) -> Day:
    w = config.world()
    reg = w["regimes"][w["splits"][split]["regime"]]
    g = rng(seed, split, instrument, index)
    t_n, h = int(w["ticks_per_day"]), int(w["horizon"])
    s, b = w["signal"], w["book"]
    alpha = np.zeros(t_n + h)
    eps = g.standard_normal(t_n + h)
    for t in range(1, t_n + h):
        alpha[t] = s["persistence"] * alpha[t - 1] + s["noise"] * eps[t]
    spread = g.choice([1.0, 2.0, 3.0], size=t_n + h, p=reg["spread_probs"])
    boost = 1.0 + s["tight_spread_boost"] * (spread == 1.0)
    dm = np.empty(t_n + h)
    dm[0] = reg["vol"] * g.standard_normal()
    dm[1:] = s["impact"] * alpha[:-1] * boost[:-1] + reg["vol"] * g.standard_normal(t_n + h - 1)
    imb = [np.tanh(0.8 * alpha + n * g.standard_normal(t_n + h)) for n in b["imbalance_noise"]]
    trades = (g.random(t_n + h) < b["trade_rate"]) * np.sign(alpha + b["trade_sign_noise"] * g.standard_normal(t_n + h))
    tod = np.arange(t_n + h) / t_n
    raw = np.stack([imb[0], imb[1], imb[2], spread, trades, dm, tod], axis=1)[:t_n]
    csum = np.concatenate([[0.0], np.cumsum(dm)])
    future = csum[np.arange(t_n) + 1 + h] - csum[np.arange(t_n) + 1]
    return Day(instrument, index, raw.astype(np.float64), future.astype(np.float64), alpha[:t_n])


@dataclass(frozen=True)
class Season:
    seed: int
    split: str
    train: list[Day]
    valid: list[Day]
    test: list[Day]


def build_season(seed: int, split: str) -> Season:
    w = config.world()
    sp = w["splits"][split]
    n = int(w["instruments"])

    def days(start: int, count: int) -> list[Day]:
        return [simulate_day(seed, split, i, d) for d in range(start, start + count) for i in range(n)]

    tr, va, te = int(sp["train_days"]), int(sp["valid_days"]), int(sp["test_days"])
    return Season(seed, split, days(0, tr), days(tr, va), days(tr + va, te))
