"""Deterministic training with exact resume, data-parallel training over gloo, and a successive-halving sweep.

Determinism is by construction: each epoch's order comes from its own generator seeded by (seed, epoch), so a run
stopped after any step and resumed from its checkpoint reaches the same weights bit for bit."""

from __future__ import annotations

import os
import socket
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ..features import day_features
from ..market.world import Day
from ..models.nets import TickAttention, TickMLP


@dataclass
class Data:
    x: torch.Tensor
    y: torch.Tensor


def tabular(days: list[Day], window: int) -> Data:
    xs, ys = [], []
    for d in days:
        xs.append(day_features(d.raw, window))
        ys.append(d.future[window - 1 :].astype(np.float32))
    return Data(torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys)))


def sequences(days: list[Day], window: int, context: int, stride: int = 1) -> Data:
    xs, ys = [], []
    for d in days:
        f = day_features(d.raw, window)
        wins = np.lib.stride_tricks.sliding_window_view(f, context, axis=0).transpose(0, 2, 1)[::stride]
        xs.append(np.ascontiguousarray(wins))
        ys.append(d.future[window - 1 + context - 1 :][::stride].astype(np.float32))
    return Data(torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys)))


def make_model(kind: str, cfg: dict[str, Any], hidden: int | None = None) -> nn.Module:
    torch.manual_seed(0)
    if kind == "mlp":
        return TickMLP(16, hidden or int(cfg["hidden"]))
    a = cfg["attention"]
    return TickAttention(16, int(a["d_model"]), int(a["heads"]), int(a["context"]))


def _fit_norm(model: nn.Module, data: Data) -> None:
    x = data.x if data.x.ndim == 2 else data.x[:, -1, :]
    model.norm.fit(x)  # type: ignore[operator, union-attr]


def checkpoint(model: nn.Module, opt: torch.optim.Optimizer, epoch: int, step: int) -> dict[str, Any]:
    return {"model": {k: v.clone() for k, v in model.state_dict().items()}, "opt": opt.state_dict(), "epoch": epoch, "step": step}


def train(
    model: nn.Module,
    data: Data,
    seed: int,
    epochs: int,
    batch: int,
    lr: float,
    resume: dict[str, Any] | None = None,
    stop_after: int | None = None,
    shard: tuple[int, int] = (0, 1),
    on_step: Callable[[], None] | None = None,
    fit_norm: bool = True,
) -> dict[str, Any]:
    """Train and return the final checkpoint. With stop_after, stop after that many steps (for the resume test).
    shard=(rank, world) trains on this rank's half of every global batch (data parallel)."""
    torch.use_deterministic_algorithms(True)
    if resume is None and fit_norm:
        _fit_norm(model, data)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    start_epoch, start_step, steps = 0, 0, 0
    if resume is not None:
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["opt"])
        start_epoch, start_step = int(resume["epoch"]), int(resume["step"])
    n = data.x.shape[0]
    rank, world = shard
    for epoch in range(start_epoch, epochs):
        order = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 1000 + epoch))
        n_steps = n // batch
        for step in range(start_step if epoch == start_epoch else 0, n_steps):
            idx = order[step * batch : (step + 1) * batch]
            if world > 1:
                part = batch // world
                idx = idx[rank * part : (rank + 1) * part]
            pred = model(data.x[idx])
            loss = torch.mean((pred - data.y[idx]) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if on_step:
                on_step()
            opt.step()
            steps += 1
            if stop_after is not None and steps >= stop_after:
                nxt = (epoch, step + 1) if step + 1 < n_steps else (epoch + 1, 0)
                return checkpoint(model, opt, *nxt)
    return checkpoint(model, opt, epochs, 0)


# ---- data parallel over gloo (CPU) ----


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _ddp_worker(rank: int, world: int, port: int, path: str, args: dict[str, Any]) -> None:
    import torch.distributed as dist

    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    torch.set_num_threads(1)
    data = torch.load(args["data"], weights_only=False)
    model = make_model(args["kind"], args["cfg"])
    _fit_norm(model, data)
    ddp = nn.parallel.DistributedDataParallel(model)
    final = train(ddp, data, args["seed"], args["epochs"], args["batch"], args["lr"], shard=(rank, world), fit_norm=False)
    if rank == 0:
        torch.save({k.removeprefix("module."): v for k, v in final["model"].items()}, path)
    dist.barrier()
    dist.destroy_process_group()


def train_ddp(kind: str, cfg: dict[str, Any], data: Data, seed: int, epochs: int, world: int = 2) -> dict[str, torch.Tensor]:
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as tmp:
        dpath, out = str(Path(tmp) / "data.pt"), str(Path(tmp) / "model.pt")
        torch.save(data, dpath)
        args = {"data": dpath, "kind": kind, "cfg": cfg, "seed": seed, "epochs": epochs, "batch": int(cfg["batch"]), "lr": float(cfg["lr"])}
        mp.spawn(_ddp_worker, args=(world, _free_port(), out, args), nprocs=world, join=True)
        state: dict[str, torch.Tensor] = torch.load(out, weights_only=True)
        return state


# ---- successive halving ----


@dataclass
class SweepResult:
    chosen: tuple[float, int]
    grid_best: tuple[float, int]
    epochs_halving: int
    epochs_grid: int
    scores: dict[str, float]


def sweep(train_data: Data, score: Callable[[nn.Module], float], cfg: dict[str, Any], seed: int) -> SweepResult:
    """Successive halving against the full grid, both trained for real. Promoted trials resume from checkpoints."""
    sw = cfg["sweep"]
    configs = [(float(lr), int(h)) for lr in sw["lrs"] for h in sw["hiddens"]]
    rungs = [int(r) for r in sw["rungs"]]
    batch = int(cfg["batch"])

    state: dict[tuple[float, int], tuple[nn.Module, dict[str, Any] | None]] = {c: (make_model("mlp", cfg, c[1]), None) for c in configs}
    alive = list(configs)
    scores: dict[str, float] = {}
    for r in rungs:
        results = {}
        for c in alive:
            model, ck = state[c]
            ck = train(model, train_data, seed, r, batch, c[0], resume=ck)
            state[c] = (model, ck)
            results[c] = score(model)
            scores[f"lr={c[0]} hidden={c[1]} epochs={r}"] = results[c]
        keep = max(1, int(round(len(alive) * float(sw["keep"])))) if r != rungs[-1] else 1
        alive = sorted(alive, key=lambda c: (-results[c], c))[:keep]
    # used counts epochs per trial; scale by trials
    used_epochs = 0
    prev = 0
    alive_n = len(configs)
    for r in rungs:
        used_epochs += alive_n * (r - prev)
        prev = r
        alive_n = max(1, int(round(alive_n * float(sw["keep"])))) if r != rungs[-1] else 1
    grid = {}
    for c in configs:
        m = make_model("mlp", cfg, c[1])
        train(m, train_data, seed, rungs[-1], batch, c[0])
        grid[c] = score(m)
    best = sorted(configs, key=lambda c: (-grid[c], c))[0]
    return SweepResult(alive[0], best, used_epochs, len(configs) * rungs[-1], scores)
