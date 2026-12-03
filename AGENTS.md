# AGENTS.md

Research-live parity lab: a trading model is trained once, then served by several live designs. Each design is compared with the backtest on the same ticks, bit for bit, and a release gate picks the fastest design that changes nothing.

## Invariants

1. **The backtest is the reference.** `serve/live.py::research_mlp` and `research_attention` define what the model predicted in research. A live design is judged only against them, on the same simulated ticks.
2. **Same luck for every design.** The market (`market/world.py`) and the arrival of ticks (`serve/live.py::groups`) are keyed by `(seed, name, ...)` through `rng`. No design draws its own randomness.
3. **The gate decides, in code.** `lab/study.py::gate` reads `config/lab.yml: gate`. Never change a threshold after looking at held-out numbers.
4. **Held-out runs once.** `rlp run heldout` writes `reports/heldout.lock`. A second run refuses. New held-out runs need new seeds in `config/seeds.yml` and a new lock in git history; CI checks the lock was committed once.
5. **Reports are generated.** `REPORT.md`, the README block between `<!-- results:start -->` and `<!-- results:end -->`, and `web/public/data/report.json` come from `rlp report`. Never edit them by hand.
6. **Training is reproducible.** `train/trainer.py::train` uses deterministic algorithms and a per-epoch generator seeded from `seed*1000+epoch`, so stopping and resuming gives the same bits.
7. **Package ownership.** `market` owns `world.yml`; `train` and `serve` read `lab.yml: train, serve`; only `lab` reads `lab.yml: gate, designs` and `seeds.yml`.
8. **Honest limits.** Measured on CPU only. Latency numbers belong to the machine named in the report.

## Commands

```bash
pip install -e ".[dev]"
pytest -q                 # about 10 s
ruff check src tests && ruff format --check src tests && mypy src
rlp run dev               # 3 seeds, about 4 min on 2 vCPUs
rlp run heldout           # once, after the gate settings are committed
rlp report                # regenerate REPORT.md, the README block and web data
cd web && npm ci && npm run dev
```

## Conventions

- Settings in `config/*.yml`, not in code.
- Python 3.12, type hints, ruff line length 200.
- Tests run on small worlds and must stay under a minute.
- Commits authored by Manoj Kumar Prakash.
