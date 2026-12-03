---
name: add-design
description: Add a live serving design and measure it against the backtest.
---

1. Add a `kind` branch in `serve/live.py::mlp_predictor` (MLP) or `live_attention` (attention). It must predict every tick the backtest predicts.
2. Add a row under `designs:` in `config/lab.yml` with `name`, `label` and `kind`.
3. Add a test in `tests/test_serving.py` that states what the design should do: bit-identical, or close with a bound.
4. Run the `run-study` skill. The gate decides whether it ships.
