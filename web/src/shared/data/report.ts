import { useEffect, useState } from "react";

export interface Example {
  instrument: number;
  day: number;
  tick: number;
  ref: number;
  live: number;
}

export interface DesignResult {
  predictions: number;
  exact_share: number;
  max_abs: number;
  flips: number;
  flips_per_10k: number;
  pnl_ref: number;
  pnl_gap: number;
  pnl_gap_share: number;
  p50_us: number;
  p99_us: number;
  us_per_prediction: number;
  example: Example | null;
}

export interface GateRow {
  design: string;
  label: string;
  ships: boolean;
  reasons: string[];
  us_per_prediction: number;
  p99_us: number;
}

export type ModelName = "mlp" | "attention";

export interface SeedResult {
  seed: number;
  training: { resume_bit_exact: boolean; ddp_max_param_diff: number; ddp_decision_agreement: number; ddp_bit_exact: boolean };
  sweep: { chosen: [number, number]; grid_best: [number, number]; epochs_halving: number; epochs_grid: number };
  backtest_unpadded_vs_padded: { predictions: number; exact: number; flips: number };
  model: { corr_test: number; trade_share: number };
}

export interface Study {
  split: "dev" | "heldout";
  seeds: number[];
  machine: { cpu: string; torch: string; threads: number; python: string };
  per_seed: SeedResult[];
  designs: Record<string, DesignResult>;
  gate: { rows: GateRow[]; chosen: Record<ModelName, string | null>; fastest: Record<ModelName, string> };
  context_sweep: { context: number; recompute_us: number; kv_cache_us: number }[] | null;
}

export interface Report {
  dev: Study | null;
  heldout: Study | null;
  gate: { max_decision_flips: number; exact: boolean; p99_budget_us: number };
}

export type Load = { state: "loading" } | { state: "error"; message: string } | { state: "ready"; report: Report };

export function useReport(url = "./data/report.json"): Load {
  const [load, setLoad] = useState<Load>({ state: "loading" });
  useEffect(() => {
    let live = true;
    fetch(url)
      .then((r) => {
        if (!r.ok) throw new Error(`${url} answered ${r.status}`);
        return r.json() as Promise<Report>;
      })
      .then((report) => live && setLoad({ state: "ready", report }))
      .catch((e: unknown) => live && setLoad({ state: "error", message: e instanceof Error ? e.message : String(e) }));
    return () => {
      live = false;
    };
  }, [url]);
  return load;
}
