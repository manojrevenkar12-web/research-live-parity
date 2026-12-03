import { motion, useReducedMotion } from "framer-motion";
import { ease } from "../../shared/theme/motion";
import { FIELDS, float32Bits, ulpDistance } from "./bits";
import s from "./BitStrip.module.css";

interface Props {
  refValue: number;
  liveValue: number;
  liveLabel: string;
}

function Bits({ bits, other, animate }: { bits: number[]; other: number[]; animate: boolean }) {
  return (
    <div className={s.bits} aria-hidden="true">
      {FIELDS.map((f) => (
        <div key={f.name} className={s.field}>
          {bits.slice(f.from, f.to).map((b, k) => {
            const i = f.from + k;
            const diff = b !== other[i];
            return (
              <motion.span
                key={i}
                className={`${s.bit} ${diff ? s.diff : ""}`}
                initial={animate ? { opacity: 0, y: -6 } : false}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.18, ease, delay: animate ? i * 0.011 : 0 }}
              >
                {b}
              </motion.span>
            );
          })}
        </div>
      ))}
    </div>
  );
}

export function BitStrip({ refValue, liveValue, liveLabel }: Props) {
  const reduce = useReducedMotion();
  const a = float32Bits(refValue);
  const b = float32Bits(liveValue);
  const differing = a.filter((x, i) => x !== b[i]).length;
  const ulps = ulpDistance(refValue, liveValue);
  return (
    <figure className={s.strip} aria-label={`Backtest ${refValue} and live ${liveValue}: ${differing} of 32 bits differ`}>
      <div className={s.fields} aria-hidden="true">
        <span />
        <div className={s.fieldNames}>
          <span style={{ width: 16 + 10 }} title="sign">±</span>
          <span style={{ width: 8 * 18 + 8 }}>exponent</span>
          <span>mantissa</span>
        </div>
        <span />
      </div>
      <div className={s.row}>
        <span className={s.who}>Backtest</span>
        <Bits bits={a} other={b} animate={!reduce} />
        <span className={s.value}>{refValue.toPrecision(9)}</span>
      </div>
      <div className={s.row}>
        <span className={s.who}>{liveLabel}</span>
        <Bits bits={b} other={a} animate={!reduce} />
        <span className={s.value}>{liveValue.toPrecision(9)}</span>
      </div>
      <figcaption className={s.caption}>
        {differing} of 32 bits differ, {ulps} {ulps === 1 ? "unit" : "units"} in the last place apart.
      </figcaption>
    </figure>
  );
}
