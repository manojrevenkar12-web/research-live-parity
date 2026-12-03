# 3. The held-out split runs once

## Context
Latency budgets and gate thresholds are easy to tune until the result looks good.

## Decision
The held-out split is a busier market regime with different seeds. `rlp run heldout` writes `reports/heldout.lock` and refuses to run again. CI fails if the lock file was changed in more than one commit.

## Consequences
The gate budget was set from development numbers and committed before the held-out run. If the held-out result is bad, it stays in the report.
