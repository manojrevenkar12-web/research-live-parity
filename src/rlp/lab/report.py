"""Turn reports/*.json into REPORT.md, the README results block and the console's data file. Never hand-edit the outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .. import config

START, END = "<!-- results:start -->", "<!-- results:end -->"


def _load(split: str) -> dict[str, Any] | None:
    p = config.REPORTS / f"{split}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def _design_table(res: dict[str, Any]) -> list[str]:
    g = {r["design"]: r for r in res["gate"]["rows"]}
    out = [
        "| Design | Bit-identical | Max abs diff | Decisions that differ | PnL vs backtest | p50 µs/call | p99 µs/call | µs per prediction | Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, p in res["designs"].items():
        row = g[name]
        verdict = "ships" if row["ships"] else "blocked: " + "; ".join(row["reasons"])
        if name in res["gate"]["chosen"].values():
            verdict = "**chosen**"
        out.append(
            f"| {row['label']} | {_pct(p['exact_share'])} | {p['max_abs']:.1e} | {p['flips']} ({p['flips_per_10k']:.1f} per 10k) | "
            f"{100 * p['pnl_gap_share']:+.2f}% | {p['p50_us']:.0f} | {p['p99_us']:.0f} | {p['us_per_prediction']:.1f} | {verdict} |"
        )
    return out


def _training(res: dict[str, Any]) -> list[str]:
    seeds = res["per_seed"]
    resume = all(s["training"]["resume_bit_exact"] for s in seeds)
    ddp_exact = all(s["training"]["ddp_bit_exact"] for s in seeds)
    ddp_diff = max(s["training"]["ddp_max_param_diff"] for s in seeds)
    ddp_agree = min(s["training"]["ddp_decision_agreement"] for s in seeds)
    same = sum(s["sweep"]["chosen"] == s["sweep"]["grid_best"] for s in seeds)
    eh = sum(s["sweep"]["epochs_halving"] for s in seeds)
    eg = sum(s["sweep"]["epochs_grid"] for s in seeds)
    up = res["per_seed"]
    ddp = "bit-identical" if ddp_exact else f"not bit-identical: max weight diff {ddp_diff:.1e}, decisions agree {_pct(ddp_agree, 2)}"
    up_rows = sum(s["backtest_unpadded_vs_padded"]["predictions"] - s["backtest_unpadded_vs_padded"]["exact"] for s in up)
    up_total = sum(s["backtest_unpadded_vs_padded"]["predictions"] for s in up)
    up_flips = sum(s["backtest_unpadded_vs_padded"]["flips"] for s in up)
    return [
        "| Check | Result |",
        "|---|---|",
        f"| Stop mid-epoch (step 97), save, resume, finish: weights bit-identical to an uninterrupted run | {'yes' if resume else 'no'} ({len(seeds)} seeds) |",
        f"| Two-rank DDP (gloo) against one process on the same data | {ddp} |",
        f"| Successive halving picks the same (lr, hidden) as the full grid | {same} of {len(seeds)} seeds, {eh} epochs against {eg} ({_pct(1 - eh / eg, 0)} fewer) |",
        f"| Backtest as usually run (tail batch not padded) against the padded backtest | {up_rows} of {up_total:,} predictions differ in the last bits, {up_flips} decisions |",
    ]


def _context(res: dict[str, Any]) -> list[str]:
    cs = res.get("context_sweep")
    if not cs:
        return []
    out = ["| Context (ticks) | Recompute µs/call | KV cache µs/call | KV cache speed-up |", "|---:|---:|---:|---:|"]
    for r in cs:
        out.append(f"| {int(r['context'])} | {r['recompute_us']:.0f} | {r['kv_cache_us']:.0f} | {r['recompute_us'] / r['kv_cache_us']:.1f}× |")
    return out


def headline(res: dict[str, Any]) -> list[str]:
    ch = res["gate"]["chosen"]
    fa = res["gate"]["fastest"]
    d = res["designs"]
    labels = {r["design"]: r["label"] for r in res["gate"]["rows"]}
    lines = []
    for m in ("mlp", "attention"):
        c, f = ch[m], fa[m]
        if c is None:
            lines.append(f"- **{m.upper()}**: no live design passes the gate; the fastest, {labels[f]}, changes {d[f]['flips']} decisions.")
            continue
        extra = ""
        if c != f:
            speed = d[c]["us_per_prediction"] / d[f]["us_per_prediction"]
            cost = f"changes {d[f]['flips']} decisions" if d[f]["flips"] else f"is bit-identical on only {_pct(d[f]['exact_share'])}"
            extra = f" The fastest design, {labels[f]}, is {speed:.1f}× quicker per prediction but {cost}."
        lines.append(f"- **{m.upper()}**: ships *{labels[c]}*: bit-identical to the backtest on {d[c]['predictions']:,} predictions, p99 {d[c]['p99_us']:.0f} µs per call.{extra}")
    return lines


def _section(res: dict[str, Any], title: str) -> list[str]:
    m = res["machine"]
    return [
        f"### {title}",
        "",
        f"Seeds {', '.join(map(str, res['seeds']))}. Measured on {m['cpu']}, torch {m['torch']}, {m['threads']} thread, Python {m['python']}. "
        f"Model test correlation {sum(s['model']['corr_test'] for s in res['per_seed']) / len(res['per_seed']):.2f}.",
        "",
        *headline(res),
        "",
        *_design_table(res),
        "",
    ]


def markdown() -> str:
    dev, ho = _load("dev"), _load("heldout")
    if dev is None:
        return "No results yet: run `rlp run dev`.\n"
    lines = ["## Results (generated by `rlp report`)", ""]
    if ho is not None:
        lines += _section(ho, "Held-out split: busier market, run once")
    else:
        lines += ["The held-out split has not run yet.", ""]
    lines += _section(dev, "Development split")
    lines += ["### Training: can a run be reproduced?", "", *_training(dev), ""]
    ctx = _context(dev)
    if ctx:
        lines += ["### Attention: recompute against KV cache as the context grows (median of 5 alternating rounds of 200 calls, 4 instruments, untrained weights)", "", *ctx, ""]
    return "\n".join(lines)


def write_all() -> list[Path]:
    md = markdown()
    rep = config.ROOT / "REPORT.md"
    rep.write_text("# Research-to-live parity report\n\nGenerated by `rlp report` from `reports/*.json`. Do not edit by hand.\n\n" + md, encoding="utf-8")
    readme = config.ROOT / "README.md"
    written = [rep]
    if readme.exists():
        s = readme.read_text(encoding="utf-8")
        if START in s and END in s:
            s = s[: s.index(START) + len(START)] + "\n" + md + "\n" + s[s.index(END) :]
            readme.write_text(s, encoding="utf-8")
            written.append(readme)
    web = config.ROOT / "web" / "public" / "data"
    if (config.ROOT / "web").exists():
        web.mkdir(parents=True, exist_ok=True)
        data = {"dev": _load("dev"), "heldout": _load("heldout"), "gate": config.lab()["gate"]}
        (web / "report.json").write_text(json.dumps(data) + "\n", encoding="utf-8")
        written.append(web / "report.json")
    return written
