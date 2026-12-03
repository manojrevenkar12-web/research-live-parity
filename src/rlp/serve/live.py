"""The live path, tick by tick, in every design; and the backtest's predictions to compare it with.

At each tick of a test day every instrument has a new row, but the rows reach the server in groups (a coalescing
window), so a micro-batching server sees batches of varying size. Each design turns those rows into predictions;
only model compute is timed."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from ..features import IncrementalFeatures, LiveFeatures, day_features
from ..market.world import Day, rng
from ..models.nets import TickAttention, int8_weights

Predict = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class LiveRun:
    preds: dict[int, np.ndarray]  # instrument -> (T,) with NaN before the first prediction
    call_us: list[float] = field(default_factory=list)  # one entry per model call
    rows_per_call: list[int] = field(default_factory=list)


def groups(seed: int, day: int, t: int, n: int, max_group: int) -> list[list[int]]:
    """Which instruments' ticks arrive together at step t (the same for every design)."""
    g = rng(seed, "arrival", day, t)
    order = [int(i) for i in g.permutation(n)]
    out: list[list[int]] = []
    while order:
        k = int(g.integers(1, max_group + 1))
        out.append(order[:k])
        order = order[k:]
    return out


# ---- the backtest ----


def _batched(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, batch: int, pad_multiple: int | None) -> np.ndarray:
    """The backtest runs in batches. With pad_multiple, every batch is padded to a multiple of the kernel block, so the
    rows at the tail of the day run through the same kernel as every other row."""
    outs = []
    with torch.no_grad():
        for c in torch.split(x, batch):
            n = c.shape[0]
            if pad_multiple and n % pad_multiple:
                c = _pad(c, n + pad_multiple - n % pad_multiple)
            outs.append(fn(c)[:n])
    return torch.cat(outs).numpy()


def research_mlp(model: nn.Module, day: Day, window: int, batch: int = 512, pad_multiple: int | None = None) -> np.ndarray:
    x = torch.from_numpy(day_features(day.raw, window))
    p = _batched(model, x, batch, pad_multiple)
    out = np.full(day.raw.shape[0], np.nan, dtype=np.float32)
    out[window - 1 :] = p
    return out


def research_attention(model: TickAttention, day: Day, window: int, batch: int = 512, pad_multiple: int | None = None) -> np.ndarray:
    f = day_features(day.raw, window)
    c = model.context
    wins = torch.from_numpy(np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(f, c, axis=0).transpose(0, 2, 1)))
    p = _batched(model, wins, batch, pad_multiple)
    out = np.full(day.raw.shape[0], np.nan, dtype=np.float32)
    out[window - 1 + c - 1 :] = p
    return out


# ---- live designs ----


def _timed(fn: Predict, x: torch.Tensor, run: LiveRun, timing: bool) -> torch.Tensor:
    if not timing:
        return fn(x)
    t0 = time.perf_counter_ns()
    y = fn(x)
    run.call_us.append((time.perf_counter_ns() - t0) / 1000.0)
    run.rows_per_call.append(int(x.shape[0]))
    return y


def _pad(x: torch.Tensor, rows: int) -> torch.Tensor:
    if x.shape[0] >= rows:
        return x
    return torch.cat([x, torch.zeros((rows - x.shape[0], *x.shape[1:]), dtype=x.dtype)])


def mlp_predictor(model: nn.Module, kind: str, pad_to: int) -> tuple[Predict, str]:
    """Returns the predict function and how it batches (one | group | fixed)."""
    if kind in ("batch1", "incremental"):
        return model, "one"
    if kind == "microbatch":
        return model, "group"
    if kind == "fixed_shape":
        return (lambda x: model(_pad(x, pad_to))[: x.shape[0]]), "fixed"
    if kind == "compiled":
        compiled = torch.compile(model, dynamic=False, fullgraph=True)
        return compiled, "one"
    if kind == "bf16":

        def bf16(x: torch.Tensor) -> torch.Tensor:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                return model(x).float()

        return bf16, "one"
    if kind == "int8":
        return int8_weights(model), "one"
    raise ValueError(kind)


def live_mlp(model: nn.Module, kind: str, days: list[Day], seed: int, window: int, pad_to: int, max_group: int, time_steps: int, warmup: int) -> LiveRun:
    fn, mode = mlp_predictor(model, kind, pad_to)
    run = LiveRun({d.instrument: np.full(d.raw.shape[0], np.nan, dtype=np.float32) for d in days})
    feats = {d.instrument: (IncrementalFeatures(window) if kind == "incremental" else LiveFeatures(window)) for d in days}
    by_inst = {d.instrument: d for d in days}
    n_t = days[0].raw.shape[0]
    day_index = days[0].index
    with torch.no_grad():
        for t in range(n_t):
            ready: dict[int, np.ndarray] = {}
            for i, d in by_inst.items():
                f = feats[i].push(d.raw[t])
                if f is not None:
                    ready[i] = f
            if not ready:
                continue
            timing = warmup <= t - (window - 1) < warmup + time_steps
            for grp in groups(seed, day_index, t, len(days), max_group):
                members = [i for i in grp if i in ready]
                if not members:
                    continue
                if mode == "one":
                    for i in members:
                        y = _timed(fn, torch.from_numpy(ready[i][None, :]), run, timing)
                        run.preds[i][t] = float(y[0])
                else:
                    x = torch.from_numpy(np.stack([ready[i] for i in members]))
                    y = _timed(fn, x, run, timing)
                    for k, i in enumerate(members):
                        run.preds[i][t] = float(y[k])
    return run


def live_attention(model: TickAttention, kind: str, days: list[Day], seed: int, window: int, pad_to: int, max_group: int, time_steps: int, warmup: int) -> LiveRun:
    """recompute: the whole window per tick, one instrument at a time.
    kv_cache: keys and values cached per instrument; each new tick computes only its own, one row at a time.
    kv_cache_fixed: as kv_cache, but the new tick's keys and the attention run at a fixed shape across instruments."""
    c, d_model = model.context, model.d_model
    run = LiveRun({d.instrument: np.full(d.raw.shape[0], np.nan, dtype=np.float32) for d in days})
    feats = {d.instrument: LiveFeatures(window) for d in days}
    hist = {d.instrument: np.zeros((c, 16), dtype=np.float32) for d in days}
    keys = {d.instrument: torch.zeros(c, d_model) for d in days}
    vals = {d.instrument: torch.zeros(c, d_model) for d in days}
    seen = {d.instrument: 0 for d in days}
    by_inst = {d.instrument: d for d in days}
    day_index = days[0].index
    with torch.no_grad():
        for t in range(days[0].raw.shape[0]):
            ready: dict[int, np.ndarray] = {}
            for i, d in by_inst.items():
                f = feats[i].push(d.raw[t])
                if f is not None:
                    hist[i][:-1] = hist[i][1:]
                    hist[i][-1] = f
                    seen[i] += 1
                    ready[i] = f
            if not ready:
                continue
            timing = warmup <= t - (window - 1) - (c - 1) < warmup + time_steps
            for grp in groups(seed, day_index, t, len(days), max_group):
                members = [i for i in grp if i in ready]
                if not members:
                    continue
                if kind == "recompute":
                    for i in members:
                        if seen[i] < c:
                            continue
                        x = torch.from_numpy(hist[i][None, :, :].copy())
                        y = _timed(model, x, run, timing)
                        run.preds[i][t] = float(y[0])
                    continue
                rows = torch.from_numpy(np.stack([ready[i] for i in members]))

                def step(rows: torch.Tensor = rows, members: list[int] = members) -> torch.Tensor:
                    if kind == "kv_cache":
                        outs = []
                        for k, i in enumerate(members):
                            h, kk, vv = model.token(rows[k : k + 1])
                            keys[i][:-1] = keys[i][1:].clone()
                            keys[i][-1] = kk[0]
                            vals[i][:-1] = vals[i][1:].clone()
                            vals[i][-1] = vv[0]
                            outs.append(model.attend(h, keys[i][None], vals[i][None]))
                        return torch.cat(outs)
                    h, kk, vv = model.token(_pad(rows, pad_to))
                    for k, i in enumerate(members):
                        keys[i][:-1] = keys[i][1:].clone()
                        keys[i][-1] = kk[k]
                        vals[i][:-1] = vals[i][1:].clone()
                        vals[i][-1] = vv[k]
                    kb = _pad(torch.stack([keys[i] for i in members]), pad_to)
                    vb = _pad(torch.stack([vals[i] for i in members]), pad_to)
                    return model.attend(h[: max(len(members), pad_to)], kb, vb)[: len(members)]

                y = _timed(lambda _x: step(), rows, run, timing)
                for k, i in enumerate(members):
                    if seen[i] >= c:
                        run.preds[i][t] = float(y[k])
    return run
