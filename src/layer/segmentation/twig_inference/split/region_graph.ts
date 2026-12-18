/**
 * @license
 * Copyright 2026 Google Inc.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * Region adjacency of the object's supervoxels in a window, and what the
 * chunkedgraph says about each adjacent pair (twigcapture scripts/splitter:
 * cuts.py voxel_rag, window.py _assemble).
 */

export type Vec3 = readonly [number, number, number];

/** A supervoxel cutout, x fastest, as labels; ids[label] is the id. */
export interface LabelVolume {
  lab: Uint32Array;
  shape: Vec3;
  /** Origin, voxels of the supervoxel scale. */
  lo: Vec3;
  ids: readonly bigint[];
}

export interface RegionGraph {
  /** The object's supervoxels here, ascending. */
  ids: bigint[];
  vol: Float64Array;
  /** 0: not the object, else 1 + index into ids. x fastest. */
  L: Int32Array;
  shape: Vec3;
  /** Adjacent pairs, 0-based, ascending, first < second. */
  a: Int32Array;
  b: Int32Array;
  /** Contact, nm^2, the part of it on a chunk face, and its centroid. */
  area: Float64Array;
  flat: Float64Array;
  ctr: [Float64Array, Float64Array, Float64Array];
}

export interface ChunkGrid {
  /** Chunk size and grid origin, voxels of the supervoxel scale. */
  size: Vec3;
  offset: Vec3;
}

/** A box of a larger cutout. */
export function crop(v: LabelVolume, lo: Vec3, shape: Vec3): LabelVolume {
  const out = new Uint32Array(shape[0] * shape[1] * shape[2]);
  const o = lo.map((x, d) => x - v.lo[d]);
  for (let d = 0; d < 3; ++d)
    if (o[d] < 0 || o[d] + shape[d] > v.shape[d])
      throw new Error("window outside its box");
  for (let z = 0; z < shape[2]; ++z)
    for (let y = 0; y < shape[1]; ++y) {
      const src = o[0] + v.shape[0] * (o[1] + y + v.shape[1] * (o[2] + z));
      out.set(
        v.lab.subarray(src, src + shape[0]),
        shape[0] * (y + shape[1] * z),
      );
    }
  return { lab: out, shape, lo, ids: v.ids };
}

const mod = (a: number, n: number) => a - Math.floor(a / n) * n;

export function regionGraph(
  v: LabelVolume,
  object: ReadonlySet<bigint>,
  res: Vec3,
  grid: ChunkGrid,
): RegionGraph {
  const { lab, shape } = v;
  const [X, Y, Z] = shape;
  const present = new Set<number>();
  for (let i = 0; i < lab.length; ++i) present.add(lab[i]);
  const mine = [...present].filter((l) => object.has(v.ids[l]));
  mine.sort((p, q) => (v.ids[p] < v.ids[q] ? -1 : v.ids[p] > v.ids[q] ? 1 : 0));
  const ids = mine.map((l) => v.ids[l]);
  const index = new Map(mine.map((l, k) => [l, k + 1]));
  const n = ids.length;
  const L = new Int32Array(lab.length);
  const vol = new Float64Array(n);
  for (let i = 0; i < lab.length; ++i) {
    const k = index.get(lab[i]);
    if (k === undefined) continue;
    L[i] = k;
    vol[k - 1]++;
  }
  // Contacts, axis by axis in x, y, z order: sums accumulate in the same
  // order as numpy's, so they agree to the last bit.
  interface Pair {
    area: number;
    flat: number;
    s: [number, number, number];
  }
  const pairs = new Map<number, Pair>();
  const face = [res[1] * res[2], res[0] * res[2], res[0] * res[1]];
  const step = [1, X, X * Y];
  for (let ax = 0; ax < 3; ++ax) {
    const end = [X, Y, Z];
    end[ax]--;
    const f = face[ax];
    for (let x = 0; x < end[0]; ++x)
      for (let y = 0; y < end[1]; ++y)
        for (let z = 0; z < end[2]; ++z) {
          const i = x + X * (y + Y * z);
          const p = L[i];
          const q = L[i + step[ax]];
          if (p === 0 || q === 0 || p === q) continue;
          const key = Math.min(p, q) * (n + 1) + Math.max(p, q);
          let e = pairs.get(key);
          if (e === undefined)
            pairs.set(key, (e = { area: 0, flat: 0, s: [0, 0, 0] }));
          const c = [x, y, z];
          // The face lies between this voxel and the next along the axis.
          const g = v.lo[ax] + c[ax] + 1;
          e.area += f;
          if (mod(g - grid.offset[ax], grid.size[ax]) === 0) e.flat += f;
          c[ax] += 0.5;
          e.s[0] += c[0] * f;
          e.s[1] += c[1] * f;
          e.s[2] += c[2] * f;
        }
  }
  const keys = [...pairs.keys()].sort((p, q) => p - q);
  const m = keys.length;
  const out: RegionGraph = {
    ids,
    vol,
    L,
    shape,
    a: new Int32Array(m),
    b: new Int32Array(m),
    area: new Float64Array(m),
    flat: new Float64Array(m),
    ctr: [new Float64Array(m), new Float64Array(m), new Float64Array(m)],
  };
  keys.forEach((key, i) => {
    const e = pairs.get(key)!;
    out.a[i] = Math.floor(key / (n + 1)) - 1;
    out.b[i] = (key % (n + 1)) - 1;
    out.area[i] = e.area;
    out.flat[i] = e.flat;
    for (let d = 0; d < 3; ++d) out.ctr[d][i] = e.s[d] / e.area;
  });
  return out;
}

/** The chunkedgraph's edges between supervoxels in a box. */
export interface GraphEdges {
  from: BigUint64Array;
  to: BigUint64Array;
  affinity: Float64Array;
  area: Float64Array;
}

export interface PairStrengths {
  /** Summed affinity; NaN: no edge; Infinity: never cut. */
  strength: Float64Array;
  graphArea: Float64Array;
}

export function pairStrengths(rag: RegionGraph, e: GraphEdges): PairStrengths {
  const n = rag.ids.length;
  const m = rag.a.length;
  const at = new Map(rag.ids.map((id, i) => [id, i]));
  const pairAt = new Map<number, number>();
  for (let i = 0; i < m; ++i) pairAt.set(rag.a[i] * n + rag.b[i], i);
  const s = new Float64Array(m);
  const c = new Float64Array(m);
  const ga = new Float64Array(m);
  const inf = new Uint8Array(m);
  for (let k = 0; k < e.from.length; ++k) {
    const i = at.get(e.from[k]);
    if (i === undefined) continue;
    const j = at.get(e.to[k]);
    if (j === undefined || i === j) continue;
    const p = pairAt.get(Math.min(i, j) * n + Math.max(i, j));
    if (p === undefined) continue;
    const aff = e.affinity[k];
    if (Number.isFinite(aff)) {
      s[p] += aff;
      c[p]++;
    } else if (Math.abs(aff) === Infinity) inf[p] = 1;
    ga[p] += e.area[k];
  }
  const strength = new Float64Array(m);
  const graphArea = new Float64Array(m);
  for (let p = 0; p < m; ++p) {
    strength[p] = inf[p] ? Infinity : c[p] > 0 ? s[p] : NaN;
    graphArea[p] = c[p] > 0 ? ga[p] : NaN;
  }
  return { strength, graphArea };
}
