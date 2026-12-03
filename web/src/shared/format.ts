export const pct = (x: number, d = 1) => `${(100 * x).toFixed(d)}%`;
export const us = (x: number) => `${x < 10 ? x.toFixed(1) : Math.round(x).toLocaleString("en")} µs`;
export const int = (x: number) => x.toLocaleString("en");
