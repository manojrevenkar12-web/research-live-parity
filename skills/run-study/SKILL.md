---
name: run-study
description: Run the dev study, read the gate, regenerate reports.
---

1. `pytest -q` must pass first.
2. `rlp run dev`. It trains both models on each dev seed, serves every design and writes `reports/dev.json`.
3. `rlp report`. Read `REPORT.md`: which design ships, and why each other design is blocked.
4. If a gate setting must change, change `config/lab.yml`, commit it with the reason, and only then run held-out.
5. Never run `rlp run heldout` to check a change. It runs once.
