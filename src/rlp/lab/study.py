"""The study: per seed, train both models, check training determinism, run the sweep, serve every test day through
every live design, and compare each with the backtest. Parity is exact arithmetic on this machine; latency is measured
on it too, and the report says which machine.

The held-out split (a busier market, two test days) runs once; reports/heldout.lock records when."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import torch

from .. import config
from ..market.world import build_season
from ..models.nets import TickAttention
from ..serve.live import LiveRun, live_attention, live_mlp, research_attention, research_mlp
from ..train.trainer import Data, make_model, sequences, sweep, tabular, train, train_ddp
from .parity import Parity, compare, decisions, empty

LOCK = "heldout.lock"


class HeldOutLocked(RuntimeError):
    pass


def machine() -> dict[str, Any]:
    cpu = platform.processor() or platform.machine()
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu": cpu, "torch": torch.__version__, "threads": torch.get_num_threads(), "python": platform.python_version()}


def _bits(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def training_checks(train_data: Data, test: Data, cfg: dict[str, Any], seed: int, w: dict[str, Any]) -> dict[str, Any]:
    """Resume after an interruption gives the same bits; data parallel over two processes against one process."""
    batch, lr = int(cfg["batch"]), float(cfg["lr"])
    full = train(make_model("mlp", cfg), train_data, seed, 1, batch, lr)
    m = make_model("mlp", cfg)
    half = train(m, train_data, seed, 1, batch, lr, stop_after=97)
    resumed = train(make_model("mlp", cfg), train_data, seed, 1, batch, lr, resume=half)
    ddp_state = train_ddp("mlp", cfg, train_data, seed, epochs=1, world=2)
    single = full["model"]
    max_param = max(float((ddp_state[k] - single[k]).abs().max()) for k in single)
    m1, m2 = make_model("mlp", cfg), make_model("mlp", cfg)
    m1.load_state_dict(single)
    m2.load_state_dict(ddp_state)
    with torch.no_grad():
        p1, p2 = m1(test.x).numpy(), m2(test.x).numpy()
    th = float(w["threshold"])
    return {
        "resume_bit_exact": _bits(full["model"]) == _bits(resumed["model"]),
        "resume_hash": _bits(resumed["model"]),
        "ddp_max_param_diff": max_param,
        "ddp_decision_agreement": float((decisions(p1, th) == decisions(p2, th)).mean()),
        "ddp_bit_exact": _bits(ddp_state) == _bits(single),
    }


def _latency(run: LiveRun) -> dict[str, float]:
    us = np.array(run.call_us)
    rows = np.array(run.rows_per_call)
    if len(us) == 0:
        return {"p50_us": 0.0, "p99_us": 0.0, "us_per_prediction": 0.0, "calls": 0}
    return {"p50_us": float(np.percentile(us, 50)), "p99_us": float(np.percentile(us, 99)), "us_per_prediction": float(us.sum() / rows.sum()), "calls": int(len(us))}


def context_sweep(contexts: list[int], instruments: int = 4, calls: int = 1000, rounds_n: int = 5) -> list[dict[str, float]]:
    """Latency only: recomputing the window against a KV cache, as the context grows (untrained weights)."""
    out = []
    torch.manual_seed(0)
    for c in contexts:
        model = TickAttention(16, 48, 4, c).eval()
        x = torch.randn(instruments, c, 16)
        keys, vals = torch.randn(instruments, c, 48), torch.randn(instruments, c, 48)
        new = torch.randn(8, 16)

        def recompute(model: TickAttention = model, x: torch.Tensor = x) -> None:
            model(x)

        def cached(model: TickAttention = model, new: torch.Tensor = new, keys: torch.Tensor = keys, vals: torch.Tensor = vals) -> None:
            h, _, _ = model.token(new)
            model.attend(h[:instruments], keys, vals)

        row: dict[str, float] = {"context": c}
        rounds: dict[str, list[float]] = {"recompute_us": [], "kv_cache_us": []}
        with torch.no_grad():
            for _ in range(rounds_n):  # alternate the two paths so noise on a shared machine hits both
                for name, fn in (("recompute_us", recompute), ("kv_cache_us", cached)):
                    for _ in range(20):
                        fn()
                    ts = []
                    for _ in range(calls // rounds_n):
                        t0 = time.perf_counter_ns()
                        fn()
                        ts.append((time.perf_counter_ns() - t0) / 1000)
                    rounds[name].append(float(np.percentile(ts, 50)))
        for name, meds in rounds.items():
            row[name] = float(np.median(meds))
        out.append(row)
    return out


def _first_mismatch(live: np.ndarray, ref: np.ndarray, day: Any) -> dict[str, Any] | None:
    """The first tick where the live prediction's bits differ from the backtest's, for the console's bit view."""
    ok = ~np.isnan(ref)
    idx = np.flatnonzero(ok & (live != ref))
    if not len(idx):
        return None
    t = int(idx[0])
    return {"instrument": int(day.instrument), "day": int(day.index), "tick": t, "ref": float(ref[t]), "live": float(live[t])}


def run_seed(seed: int, split: str) -> dict[str, Any]:
    torch.set_num_threads(int(config.lab()["serve"]["threads"]))
    w, lab = config.world(), config.lab()
    cfg, sv = lab["train"], lab["serve"]
    window, th, cost = int(w["window"]), float(w["threshold"]), float(w["cost"])
    season = build_season(seed, split)
    tr, va, te = tabular(season.train, window), tabular(season.valid, window), tabular(season.test, window)
    t0 = time.time()
    mlp = make_model("mlp", cfg)
    train(mlp, tr, seed, int(cfg["epochs"]), int(cfg["batch"]), float(cfg["lr"]))
    att = make_model("attention", cfg)
    assert isinstance(att, TickAttention)
    train(att, sequences(season.train, window, att.context, stride=2), seed, int(cfg["epochs"]), int(cfg["batch"]), float(cfg["lr"]))
    mlp.eval()
    att.eval()
    train_s = time.time() - t0

    def val_score(model: torch.nn.Module) -> float:
        with torch.no_grad():
            p = model(va.x).numpy()
        d = decisions(p, th)
        return float((d * va.y.numpy()).sum() - cost * np.abs(d).sum())

    sw = sweep(tr, val_score, cfg, seed)
    checks = training_checks(tr, te, cfg, seed, w)

    out: dict[str, Any] = {"seed": seed, "train_seconds": train_s, "training": checks}
    out["sweep"] = {"chosen": list(sw.chosen), "grid_best": list(sw.grid_best), "epochs_halving": sw.epochs_halving, "epochs_grid": sw.epochs_grid}
    pad = int(sv["pad_to"])
    test_days: dict[int, list] = {}
    for d in season.test:
        test_days.setdefault(d.index, []).append(d)

    designs: dict[str, dict[str, Any]] = {}
    unpadded = empty()
    for model_name, model in (("mlp", mlp), ("attention", att)):
        for spec in lab["designs"][model_name]:
            if spec["kind"] == "reference":
                continue
            par, runs = empty(), []
            example: dict[str, Any] | None = None
            for days in test_days.values():
                if model_name == "mlp":
                    ref = {d.instrument: research_mlp(model, d, window, pad_multiple=pad) for d in days}
                    run = live_mlp(model, spec["kind"], days, seed, window, pad, int(sv["microbatch_max"]), int(sv["latency_ticks"]), int(sv["warmup"]))
                else:
                    assert isinstance(model, TickAttention)
                    ref = {d.instrument: research_attention(model, d, window, pad_multiple=pad) for d in days}
                    run = live_attention(model, spec["kind"], days, seed, window, pad, int(sv["microbatch_max"]), int(sv["latency_ticks"]), int(sv["warmup"]))
                runs.append(run)
                for d in days:
                    par = par.add(compare(run.preds[d.instrument], ref[d.instrument], d.future, th, cost))
                    if example is None:
                        example = _first_mismatch(run.preds[d.instrument], ref[d.instrument], d)
            merged = LiveRun({}, [u for r in runs for u in r.call_us], [k for r in runs for k in r.rows_per_call])
            designs[f"{model_name}/{spec['name']}"] = {"parity": par.__dict__, "latency": _latency(merged), "example": example}
    # the backtest as researchers run it today (tail batch unpadded) against the padded backtest
    for days in test_days.values():
        for d in days:
            unpadded = unpadded.add(compare(research_mlp(mlp, d, window), research_mlp(mlp, d, window, pad_multiple=pad), d.future, th, cost))
    out["designs"] = designs
    out["backtest_unpadded_vs_padded"] = unpadded.__dict__
    with torch.no_grad():
        p = mlp(te.x).numpy()
    out["model"] = {"corr_test": float(np.corrcoef(p, te.y.numpy())[0, 1]), "trade_share": float(np.abs(decisions(p, th)).mean())}
    return out


def _pool(seeds: list[dict[str, Any]]) -> dict[str, Any]:
    names = list(seeds[0]["designs"])
    pooled: dict[str, Any] = {}
    for n in names:
        par = empty()
        for s in seeds:
            par = par.add(Parity(**s["designs"][n]["parity"]))
        lat = [s["designs"][n]["latency"] for s in seeds]
        pooled[n] = {
            "predictions": par.predictions,
            "exact_share": par.exact_share,
            "max_abs": par.max_abs,
            "flips": par.flips,
            "flips_per_10k": 1e4 * par.flips / max(1, par.predictions),
            "pnl_ref": par.pnl_ref,
            "pnl_gap": par.pnl_live - par.pnl_ref,
            "pnl_gap_share": (par.pnl_live - par.pnl_ref) / abs(par.pnl_ref) if par.pnl_ref else 0.0,
            "p50_us": float(np.median([x["p50_us"] for x in lat])),
            "p99_us": float(np.median([x["p99_us"] for x in lat])),
            "us_per_prediction": float(np.median([x["us_per_prediction"] for x in lat])),
            "example": next((s["designs"][n].get("example") for s in seeds if s["designs"][n].get("example")), None),
        }
    return pooled


def gate(pooled: dict[str, Any]) -> dict[str, Any]:
    g = config.lab()["gate"]
    labels = {f"{m}/{d['name']}": d["label"] for m, ds in config.lab()["designs"].items() for d in ds}
    rows = []
    for name, p in pooled.items():
        reasons = []
        if p["flips"] > int(g["max_decision_flips"]):
            reasons.append(f"{p['flips']} decisions differ from the backtest")
        if g["exact"] and p["exact_share"] < 1.0:
            reasons.append(f"{100 * (1 - p['exact_share']):.2f}% of predictions not bit-identical")
        if p["p99_us"] > float(g["p99_budget_us"]):
            reasons.append(f"p99 {p['p99_us']:.0f} µs over the {g['p99_budget_us']} µs budget")
        rows.append({"design": name, "label": labels.get(name, name), "ships": not reasons, "reasons": reasons, "us_per_prediction": p["us_per_prediction"], "p99_us": p["p99_us"]})
    chosen = {}
    fastest = {}
    for m in ("mlp", "attention"):
        mine = [r for r in rows if r["design"].startswith(m + "/")]
        ok = sorted([r for r in mine if r["ships"]], key=lambda r: r["us_per_prediction"])
        chosen[m] = ok[0]["design"] if ok else None
        fastest[m] = sorted(mine, key=lambda r: r["us_per_prediction"])[0]["design"]
    return {"rows": rows, "chosen": chosen, "fastest": fastest}


def run_split(split: str) -> dict[str, Any]:
    seeds = [run_seed(s, split) for s in config.seeds()[split]]
    pooled = _pool(seeds)
    return {
        "split": split,
        "seeds": config.seeds()[split],
        "machine": machine(),
        "per_seed": seeds,
        "designs": pooled,
        "gate": gate(pooled),
        "context_sweep": context_sweep([16, 32, 64, 128, 256, 512]) if split == "dev" else None,
    }


def write(split: str, res: dict[str, Any]) -> None:
    config.REPORTS.mkdir(exist_ok=True)
    (config.REPORTS / f"{split}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


def run_heldout_once() -> dict[str, Any]:
    lock = config.REPORTS / LOCK
    if lock.exists():
        raise HeldOutLocked(f"the held-out split already ran ({lock.read_text(encoding='utf-8').strip()}); use new seeds for a new held-out run")
    res = run_split("heldout")
    write("heldout", res)
    lock.write_text(json.dumps({"ran": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "seeds": res["seeds"]}) + "\n", encoding="utf-8")
    return res
