# 2. Pad batches to a fixed shape on both sides

## Context
On this CPU, MKL's matrix multiply gives row results that depend on the batch shape. Rows in a batch whose size is not a multiple of 8 can go through a tail kernel and differ in the last bits. The backtest's final batch of each day had this problem too.

## Decision
The live server pads each micro-batch to 8 rows. The backtest pads its tail batch to a multiple of 8. Keys in the attention KV cache are computed at the same fixed shape.

## Consequences
Padding wastes compute on small batches. The report shows the backtest as usually run (no tail padding) against the padded backtest, so the cost of not fixing the reference is visible.
