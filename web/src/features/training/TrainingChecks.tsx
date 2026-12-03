import { int, pct } from "../../shared/format";
import type { Study } from "../../shared/data/report";
import s from "./TrainingChecks.module.css";

export function TrainingChecks({ study }: { study: Study }) {
  const seeds = study.per_seed;
  const n = seeds.length;
  const resumed = seeds.filter((x) => x.training.resume_bit_exact).length;
  const ddpExact = seeds.filter((x) => x.training.ddp_bit_exact).length;
  const ddpDiff = Math.max(...seeds.map((x) => x.training.ddp_max_param_diff));
  const ddpAgree = Math.min(...seeds.map((x) => x.training.ddp_decision_agreement));
  const same = seeds.filter((x) => x.sweep.chosen.join() === x.sweep.grid_best.join()).length;
  const eh = seeds.reduce((a, x) => a + x.sweep.epochs_halving, 0);
  const eg = seeds.reduce((a, x) => a + x.sweep.epochs_grid, 0);
  const up = seeds.reduce((a, x) => a + x.backtest_unpadded_vs_padded.predictions - x.backtest_unpadded_vs_padded.exact, 0);
  const upTotal = seeds.reduce((a, x) => a + x.backtest_unpadded_vs_padded.predictions, 0);
  return (
    <dl className={s.list}>
      <div className={s.item}>
        <dt>Stop mid-epoch, save, resume</dt>
        <dd>
          <span className={resumed === n ? s.yes : s.no}>{resumed === n ? "Same bits" : "Bits differ"}</span> as an uninterrupted run on {resumed} of {n} seeds.
        </dd>
      </div>
      <div className={s.item}>
        <dt>Two DDP ranks against one process</dt>
        <dd>
          <span className={ddpExact === n ? s.yes : s.no}>{ddpExact === n ? "Same bits" : "Bits differ"}</span>: largest weight difference {ddpDiff.toExponential(1)}, decisions agree on{" "}
          {pct(ddpAgree, 2)} of test ticks. The all-reduce sums gradients in a different order.
        </dd>
      </div>
      <div className={s.item}>
        <dt>Successive halving against the full grid</dt>
        <dd>
          Same choice on {same} of {n} seeds, using {eh} epochs instead of {eg}.
        </dd>
      </div>
      <div className={s.item}>
        <dt>The backtest itself</dt>
        <dd>
          Run without padding its last batch, {int(up)} of {int(upTotal)} predictions change in the last bits. The reference is padded too.
        </dd>
      </div>
    </dl>
  );
}
