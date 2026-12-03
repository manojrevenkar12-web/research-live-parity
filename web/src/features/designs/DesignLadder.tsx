import { motion } from "framer-motion";
import { int, pct, us } from "../../shared/format";
import type { ModelName, Study } from "../../shared/data/report";
import { dur, ease } from "../../shared/theme/motion";
import s from "./DesignLadder.module.css";

interface Props {
  study: Study;
  model: ModelName;
  selected: string | null;
  onSelect: (design: string) => void;
}

function Verdict({ ships, chosen }: { ships: boolean; chosen: boolean }) {
  return (
    <span className={`${s.verdict} ${ships ? s.ships : s.blocked}`}>
      <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
        {ships ? (
          <path d="M2 7.5l3 3 7-7" fill="none" stroke="currentColor" strokeWidth="2" />
        ) : (
          <path d="M3 3l8 8M11 3l-8 8" fill="none" stroke="currentColor" strokeWidth="2" />
        )}
      </svg>
      {chosen ? "Ships" : ships ? "Passes" : "Blocked"}
    </span>
  );
}

export function DesignLadder({ study, model, selected, onSelect }: Props) {
  const rows = study.gate.rows.filter((r) => r.design.startsWith(`${model}/`)).sort((a, b) => a.us_per_prediction - b.us_per_prediction);
  const max = Math.max(...rows.map((r) => r.us_per_prediction));
  const chosen = study.gate.chosen[model];
  return (
    <div className={s.scroll}>
    <table className={s.table}>
      <caption className="sr-only">Live designs for the {model} model, fastest first</caption>
      <thead>
        <tr>
          <th scope="col">Live design</th>
          <th scope="col">µs per prediction</th>
          <th scope="col" className={s.num}>
            Bit-identical
          </th>
          <th scope="col" className={`${s.num} ${s.hideSmall}`}>
            Decisions changed
          </th>
          <th scope="col" className={`${s.num} ${s.hideSmall}`}>
            p99 per call
          </th>
          <th scope="col">Gate</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => {
          const d = study.designs[r.design];
          if (!d) return null;
          const isChosen = r.design === chosen;
          return (
            <tr
              key={r.design}
              className={`${s.row} ${isChosen ? s.chosen : ""} ${selected === r.design ? s.selected : ""}`}
              onClick={() => onSelect(r.design)}
              aria-selected={selected === r.design}
            >
              <td>
                <button type="button" className={`${s.label} ${s.labelButton}`} onClick={() => onSelect(r.design)}>
                  {r.label}
                </button>
                {!r.ships && <div className={s.reasons}>{r.reasons.join("; ")}</div>}
              </td>
              <td className={s.barCell}>
                <div className={s.track} title={`${us(r.us_per_prediction)} per prediction`}>
                  <motion.div
                    className={s.bar}
                    initial={false}
                    animate={{ width: `${(78 * r.us_per_prediction) / max}%` }}
                    transition={{ duration: dur.standard, ease }}
                  />
                  <span>{us(r.us_per_prediction)}</span>
                </div>
              </td>
              <td className={s.num}>{pct(d.exact_share, 2)}</td>
              <td className={`${s.num} ${s.hideSmall}`}>{int(d.flips)}</td>
              <td className={`${s.num} ${s.hideSmall}`}>{us(d.p99_us)}</td>
              <td>
                <Verdict ships={r.ships} chosen={isChosen} />
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
    </div>
  );
}
