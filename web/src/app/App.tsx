import { AnimatePresence, motion } from "framer-motion";
import { useState } from "react";
import { BitStrip } from "../features/bits/BitStrip";
import { ContextChart } from "../features/context/ContextChart";
import { DesignLadder } from "../features/designs/DesignLadder";
import { TrainingChecks } from "../features/training/TrainingChecks";
import { type ModelName, type Report, type Study, useReport } from "../shared/data/report";
import { int, us } from "../shared/format";
import { dur, ease } from "../shared/theme/motion";
import { Empty, ErrorState, Loading } from "../shared/ui/states";
import s from "./App.module.css";

type Split = "dev" | "heldout";

function defaultSelection(study: Study, model: ModelName): string | null {
  const rows = study.gate.rows.filter((r) => r.design.startsWith(`${model}/`)).sort((a, b) => a.us_per_prediction - b.us_per_prediction);
  return rows.find((r) => study.designs[r.design]?.example)?.design ?? rows[0]?.design ?? null;
}

function Toggle<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: { id: T; name: string; disabled?: boolean }[]; onChange: (v: T) => void }) {
  return (
    <div className={s.toggle} role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.id} type="button" aria-pressed={value === o.id} disabled={o.disabled} onClick={() => onChange(o.id)}>
          {o.name}
        </button>
      ))}
    </div>
  );
}

function Hero({ study, model, selected }: { study: Study; model: ModelName; selected: string | null }) {
  const chosen = study.gate.chosen[model];
  const row = (d: string | null) => study.gate.rows.find((r) => r.design === d);
  const c = chosen ? study.designs[chosen] : undefined;
  const sel = selected ? study.designs[selected] : undefined;
  const selRow = row(selected);
  return (
    <section className={s.hero} aria-labelledby="claim">
      {chosen && c ? (
        <>
          <h2 id="claim" className={s.claim}>
            {row(chosen)?.label} ships.
          </h2>
          <p className={s.lede}>
            Bit-identical to the backtest on {int(c.predictions)} predictions, {us(c.us_per_prediction)} per prediction, p99 {us(c.p99_us)} per call. The other
            designs change the bits of the prediction, and some change the trade.
          </p>
        </>
      ) : (
        <h2 id="claim" className={s.claim}>
          No live design passes the gate.
        </h2>
      )}
      <AnimatePresence mode="wait">
        <motion.div
          key={selected ?? "none"}
          className={s.panel}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: dur.quick, ease }}
        >
          {sel?.example && selRow ? (
            <>
              <h3 className={s.panelTitle}>
                {selRow.label}: the first tick where it differs (instrument {sel.example.instrument}, day {sel.example.day}, tick {int(sel.example.tick)})
              </h3>
              <BitStrip refValue={sel.example.ref} liveValue={sel.example.live} liveLabel="Live" />
            </>
          ) : (
            <h3 className={s.panelTitle}>{selRow ? `${selRow.label}: every bit matches the backtest on ${int(sel?.predictions ?? 0)} predictions.` : "Pick a design below."}</h3>
          )}
        </motion.div>
      </AnimatePresence>
    </section>
  );
}

function Console({ report }: { report: Report }) {
  const [split, setSplit] = useState<Split>(report.heldout ? "heldout" : "dev");
  const [model, setModel] = useState<ModelName>("mlp");
  const study = report[split];
  const [picked, setPicked] = useState<Record<string, string | null>>({});
  const key = `${split}/${model}`;
  const selected = study ? (picked[key] ?? defaultSelection(study, model)) : null;
  const m = (study ?? report.dev)?.machine;
  return (
    <main className={s.page}>
      <header className={s.top}>
        <div>
          <h1 className={s.title}>Research-live parity</h1>
          {m && (
            <p className={s.machine}>
              {m.cpu}, torch {m.torch}, {m.threads} thread. Gate: 0 changed decisions, every bit identical, p99 within {us(report.gate.p99_budget_us)} per call.
            </p>
          )}
        </div>
        <div className={s.controls}>
          <Toggle
            label="Split"
            value={split}
            onChange={setSplit}
            options={[
              { id: "heldout", name: "Held-out", disabled: !report.heldout },
              { id: "dev", name: "Development", disabled: !report.dev },
            ]}
          />
          <Toggle
            label="Model"
            value={model}
            onChange={setModel}
            options={[
              { id: "mlp", name: "MLP" },
              { id: "attention", name: "Attention" },
            ]}
          />
        </div>
      </header>
      {!study ? (
        <Empty title="This split has not run yet">
          Run <code>rlp run {split}</code>, then <code>rlp report</code>.
        </Empty>
      ) : (
        <>
          <Hero study={study} model={model} selected={selected} />
          <section className={s.section} aria-labelledby="designs">
            <h2 id="designs">Every live design against the backtest</h2>
            <p className={s.note}>Fastest first. Select a design to see its first differing prediction, bit by bit.</p>
            <DesignLadder study={study} model={model} selected={selected} onSelect={(d) => setPicked((p) => ({ ...p, [key]: d }))} />
          </section>
          <div className={`${s.section} ${s.split}`}>
            <section aria-labelledby="training">
              <h2 id="training">Can a training run be reproduced?</h2>
              <p className={s.note}>Seeds {study.seeds.join(", ")}.</p>
              <TrainingChecks study={study} />
            </section>
            {report.dev?.context_sweep && (
              <section aria-labelledby="context">
                <h2 id="context">KV cache as the context grows</h2>
                <p className={s.note}>Median µs per call, 4 instruments, attention model.</p>
                <ContextChart sweep={report.dev.context_sweep} />
              </section>
            )}
          </div>
        </>
      )}
      <p className={s.limits}>
        Simulated order book, CPU only: no GPU was measured. Latencies come from Python on the machine named above and will differ elsewhere. Bit-identical results hold
        for this CPU and math library; a different BLAS needs its own check.
      </p>
    </main>
  );
}

export function App() {
  const load = useReport();
  if (load.state === "loading")
    return (
      <main className={s.page}>
        <Loading />
      </main>
    );
  if (load.state === "error")
    return (
      <main className={s.page}>
        <ErrorState message={load.message} />
      </main>
    );
  return <Console report={load.report} />;
}
