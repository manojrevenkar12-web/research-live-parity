/** The 32 bits of a float32, sign first, as 0/1. */
export function float32Bits(x: number): number[] {
  const view = new DataView(new ArrayBuffer(4));
  view.setFloat32(0, x);
  const u = view.getUint32(0);
  return Array.from({ length: 32 }, (_, i) => (u >>> (31 - i)) & 1);
}

/** Units in the last place between two float32 values of the same sign. */
export function ulpDistance(a: number, b: number): number {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat32(0, a);
  view.setFloat32(4, b);
  const ia = view.getInt32(0);
  const ib = view.getInt32(4);
  return Math.abs(ia - ib);
}

export const FIELDS = [
  { name: "sign", from: 0, to: 1 },
  { name: "exponent", from: 1, to: 9 },
  { name: "mantissa", from: 9, to: 32 },
] as const;
