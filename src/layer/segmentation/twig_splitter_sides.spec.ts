import { describe, expect, it } from "vitest";
import {
  MAX_LABELS,
  siteBounds,
  wholeSides,
} from "#src/layer/segmentation/twig_splitter_sides.js";

function edges(rows: readonly (readonly [number, number, number])[]) {
  return {
    from: BigUint64Array.from(rows.map((r) => BigInt(r[0]))),
    to: BigUint64Array.from(rows.map((r) => BigInt(r[1]))),
    affinity: Float64Array.from(rows.map((r) => r[2])),
    area: new Float64Array(rows.length),
  };
}

describe("wholeSides", () => {
  it("puts each supervoxel with the side it is tied to most strongly", () => {
    // 1 2 | 3 4 5, with 5 tied to 4 and weakly to 1.
    const e = edges([
      [1, 2, 0.9],
      [2, 3, 0.2],
      [3, 4, 0.8],
      [4, 5, 0.7],
      [5, 1, 0.1],
    ]);
    const s = wholeSides(e, [1n], [3n])!;
    expect(s.a.sort()).toEqual([1n, 2n]);
    expect(s.b.sort()).toEqual([3n, 4n, 5n]);
  });

  it("counts parallel edges of a pair together", () => {
    const e = edges([
      [1, 9, 0.3],
      [9, 1, 0.3],
      [2, 9, 0.5],
      [1, 2, 0.01],
    ]);
    expect(wholeSides(e, [1n], [2n])!.a.sort()).toEqual([1n, 9n]);
  });

  it("never joins two seeds, also across an edge that must not be cut", () => {
    const e = edges([
      [1, 3, Infinity],
      [3, 2, Infinity],
    ]);
    const s = wholeSides(e, [1n], [2n])!;
    expect(s.a.length + s.b.length).toBe(3);
    expect(s.a).toContain(1n);
    expect(s.b).toContain(2n);
  });

  it("leaves alone what it cannot answer", () => {
    const e = edges([[1, 2, 1]]);
    expect(wholeSides(e, [1n], [7n])).toBeUndefined(); // a side is not there
    expect(wholeSides(e, [1n], [1n, 2n])).toBeUndefined(); // both sides at once
    const many = edges(
      Array.from({ length: MAX_LABELS + 1 }, (_, i) => [i, i + 1, 1] as const),
    );
    expect(wholeSides(many, [0n], [5n])).toBeUndefined();
  });

  it("keeps 64-bit ids exact", () => {
    const a = 75721717477661267n;
    const b = 75721717477653424n;
    const e = {
      from: BigUint64Array.of(a),
      to: BigUint64Array.of(b),
      affinity: Float64Array.of(0.3),
      area: Float64Array.of(1),
    };
    expect(wholeSides(e, [a], [b])).toEqual({ a: [a], b: [b] });
  });
});

describe("siteBounds", () => {
  it("is in the graph's voxels and never negative", () => {
    expect(siteBounds([16000, 1600, 45000], [16, 16, 45])).toBe(
      "837-1163_0-263_966-1034",
    );
  });
});
