import { float32Bits, ulpDistance } from "./bits";

test("float32 bits of 1.0 and -2.0", () => {
  expect(float32Bits(1).join("")).toBe("00111111100000000000000000000000");
  expect(float32Bits(-2).join("")).toBe("11000000000000000000000000000000");
});

test("adjacent float32 values are one unit in the last place apart", () => {
  const next = new Float32Array([1 + 2 ** -23])[0] ?? 0;
  expect(ulpDistance(1, next)).toBe(1);
  expect(ulpDistance(0.25, 0.25)).toBe(0);
});
