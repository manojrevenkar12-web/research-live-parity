import type { ReactNode } from "react";
import s from "./states.module.css";

export function Loading() {
  return (
    <div className={s.skeleton} role="status" aria-label="Loading the report">
      {[70, 100, 85, 60].map((w) => (
        <div key={w} className={s.bar} style={{ width: `${w}%` }} />
      ))}
    </div>
  );
}

export function ErrorState({ message }: { message: string }) {
  return (
    <div className={s.state} role="alert">
      <h2>The report did not load</h2>
      <p>
        {message}. Run <code>rlp run dev</code> and then <code>rlp report</code>; the console reads <code>web/public/data/report.json</code>.
      </p>
    </div>
  );
}

export function Empty({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className={s.state}>
      <h2>{title}</h2>
      <p>{children}</p>
    </div>
  );
}
