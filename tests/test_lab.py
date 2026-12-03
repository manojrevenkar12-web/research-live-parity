import json

import numpy as np
import pytest

from rlp import config
from rlp.lab import report, study
from rlp.lab.parity import compare, decisions


def test_decisions_respect_the_threshold() -> None:
    assert decisions(np.array([0.2, -0.2, 0.1, -0.1, 0.0]), 0.15).tolist() == [1, -1, 0, 0, 0]


def test_compare_counts_bits_flips_and_pnl() -> None:
    ref = np.array([0.2, 0.1, -0.3, np.nan], dtype=np.float32)
    live = np.array([0.2, 0.16, -0.3, np.nan], dtype=np.float32)
    fut = np.array([1.0, -1.0, -1.0, 0.0])
    p = compare(live, ref, fut, 0.15, 0.05)
    assert (p.predictions, p.exact, p.flips, p.trades_ref) == (3, 2, 1, 2)
    assert p.pnl_ref == pytest.approx(1.9) and p.pnl_live == pytest.approx(0.85)


def _pooled(**over: dict) -> dict:
    base = {"exact_share": 1.0, "flips": 0, "p99_us": 100.0, "us_per_prediction": 10.0}
    names = [f"{m}/{d['name']}" for m, ds in config.lab()["designs"].items() for d in ds if d["kind"] != "reference"]
    return {n: {**base, **over.get(n, {})} for n in names}


def test_gate_ships_the_fastest_design_that_passes() -> None:
    p = _pooled(**{"mlp/eager_b1": {"us_per_prediction": 1.0, "exact_share": 0.5}, "mlp/microbatch": {"us_per_prediction": 2.0}})
    g = study.gate(p)
    assert g["fastest"]["mlp"] == "mlp/eager_b1"
    assert g["chosen"]["mlp"] == "mlp/microbatch"


def test_gate_blocks_flips_and_slow_designs() -> None:
    budget = float(config.lab()["gate"]["p99_budget_us"])
    p = _pooled()
    for n in p:
        if n.startswith("attention/"):
            p[n]["p99_us"] = budget + 1
    p["mlp/int8"]["flips"] = 3
    g = study.gate(p)
    assert g["chosen"]["attention"] is None
    int8 = next(r for r in g["rows"] if r["design"] == "mlp/int8")
    assert not int8["ships"] and "3 decisions differ" in int8["reasons"][0]


def test_heldout_refuses_to_run_twice(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "REPORTS", tmp_path)
    (tmp_path / study.LOCK).write_text(json.dumps({"ran": "2026-12-03"}))
    with pytest.raises(study.HeldOutLocked):
        study.run_heldout_once()


def test_report_without_results_says_how_to_get_them(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "REPORTS", tmp_path)
    assert "rlp run dev" in report.markdown()
