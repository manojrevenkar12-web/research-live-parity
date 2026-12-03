# 1. Bit-identical parity is the release gate, not "close enough"

## Context
A live path that is close to the backtest still changes some trades near the threshold. The PnL those trades make was never researched. Tolerances also hide drift: a 1e-6 difference today and 1e-3 next month pass the same check.

## Decision
A live design ships only if every prediction on the test ticks is bit-identical to the backtest and no decision differs, and its p99 per-call latency is within budget. Among designs that pass, the fastest per prediction ships.

## Consequences
Faster designs (BF16, INT8, torch.compile, incremental features) are measured and reported but blocked. To ship one, the research side must re-run its backtest through the same numerics, which makes it the new reference.
