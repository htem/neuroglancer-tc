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
 * From a cut to a model patch and a site of the result (twigcapture
 * scripts/splitter/window.py: patch, _inside_point, site_sides; suggest.py
 * site_key).
 */

import type {
  Cut,
  TreeCuts,
} from "#src/layer/segmentation/twig_inference/split/cuts.js";
import {
  cutCentre,
  sideLabels,
} from "#src/layer/segmentation/twig_inference/split/cuts.js";
import {
  roundHalfEven,
  roundTo,
  stableArgsort,
} from "#src/layer/segmentation/twig_inference/split/numeric.js";
import type {
  RegionGraph,
  Vec3,
} from "#src/layer/segmentation/twig_inference/split/region_graph.js";
import type {
  SplitPoint,
  SplitSide,
} from "#src/layer/segmentation/twig_splitter_result.js";
import { MAX_EXTRA_POINTS } from "#src/layer/segmentation/twig_splitter_result.js";

/** The patch's mask, voxels of the supervoxel scale. */
export const MASK_XY = 32;
export const MASK_Z = 18;

/** "<lower sv>-<higher sv>" of the removed tree edge. */
export function siteKey(rag: RegionGraph, cut: Cut): string {
  const a = rag.ids[cut.node];
  const b = rag.ids[cut.parent];
  return a < b ? `${a}-${b}` : `${b}-${a}`;
}

export interface MaskPatch {
  /** +1 the larger side, -1 the other; x fastest, 32 x 32 x 18. */
  mask: Int8Array;
  /** Its centre: window voxels. */
  centre: Vec3;
  nTarget: number;
  nOther: number;
}

/** The two-sided mask at a cut, or why there is none. */
export function maskPatch(
  rag: RegionGraph,
  S: readonly number[],
  R: readonly number[],
): MaskPatch | string {
  const at = cutCentre(rag, S);
  if (at === undefined) return "no contact";
  const c = at.map(roundHalfEven) as unknown as Vec3;
  const half = [MASK_XY / 2, MASK_XY / 2, MASK_Z / 2];
  const lo = c.map((v, d) => v - half[d]);
  if (lo.some((v) => v < 0) || c.some((v, d) => v + half[d] > rag.shape[d]))
    return "cut too close to the window edge";
  const lut = new Int8Array(rag.ids.length + 1);
  const volume = (side: readonly number[]) =>
    side.reduce((s, i) => s + rag.vol[i], 0);
  const sLarger = volume(S) >= volume(R);
  for (const i of S) lut[i + 1] = sLarger ? 1 : -1;
  for (const i of R) lut[i + 1] = sLarger ? -1 : 1;
  const mask = new Int8Array(MASK_XY * MASK_XY * MASK_Z);
  const [X, Y] = rag.shape;
  let nTarget = 0;
  let nOther = 0;
  for (let z = 0, j = 0; z < MASK_Z; ++z)
    for (let y = 0; y < MASK_XY; ++y) {
      const src = lo[0] + X * (lo[1] + y + Y * (lo[2] + z));
      for (let x = 0; x < MASK_XY; ++x, ++j) {
        const v = lut[rag.L[src + x]];
        mask[j] = v;
        if (v === 1) nTarget++;
        else if (v === -1) nOther++;
      }
    }
  if (!nTarget || !nOther) return "a side is empty in the patch";
  return { mask, centre: c, nTarget, nOther };
}

/**
 * Centre (nm) of a voxel of supervoxel `label` near c, interior in-plane
 * where there is one. CAVE binds a point to whatever supervoxel is under it,
 * so a centroid or an edge voxel is not safe.
 */
export function insidePoint(
  rag: RegionGraph,
  label: number,
  c: Vec3,
  lo: Vec3,
  res: Vec3,
): [number, number, number] | undefined {
  const [X, Y, Z] = rag.shape;
  const is = (x: number, y: number, z: number) =>
    rag.L[x + X * (y + Y * z)] === label;
  const search = (a0: number[], a1: number[]) => {
    let best: Vec3 | undefined;
    let bestD = Infinity;
    let inside = false;
    for (let x = a0[0]; x < a1[0]; ++x)
      for (let y = a0[1]; y < a1[1]; ++y)
        for (let z = a0[2]; z < a1[2]; ++z) {
          if (!is(x, y, z)) continue;
          const inner =
            x > a0[0] &&
            x < a1[0] - 1 &&
            y > a0[1] &&
            y < a1[1] - 1 &&
            is(x - 1, y, z) &&
            is(x + 1, y, z) &&
            is(x, y - 1, z) &&
            is(x, y + 1, z);
          // Any interior voxel beats every edge voxel.
          if (inside && !inner) continue;
          const d = (x - c[0]) ** 2 + (y - c[1]) ** 2 + 2 * (z - c[2]) ** 2;
          if ((inner && !inside) || d < bestD) {
            inside = inner;
            best = [x, y, z];
            bestD = d;
          }
        }
    return best;
  };
  const reach = [24, 24, 12];
  const v =
    search(
      c.map((p, d) => Math.max(p - reach[d], 0)),
      c.map((p, d) => Math.min(p + reach[d] + 1, rag.shape[d])),
    ) ?? search([0, 0, 0], [X, Y, Z]);
  return v?.map((p, d) => (lo[d] + p + 0.5) * res[d]) as
    | [number, number, number]
    | undefined;
}

/** The two sides of a site (result contract v1), or undefined. */
export function siteSides(
  rag: RegionGraph,
  C: TreeCuts,
  cut: Cut,
  lo: Vec3,
  res: Vec3,
): { side_a: SplitSide; side_b: SplitSide } | undefined {
  const c = cut.ctr.map(roundHalfEven) as unknown as Vec3;
  const { S, R } = sideLabels(C, cut);
  const voxUm3 = (res[0] * res[1] * res[2]) / 1e9;
  const [X, Y] = rag.shape;
  const near = new Float64Array(rag.ids.length);
  const a0 = c.map((p) => Math.max(p - 16, 0));
  const a1 = c.map((p, d) => Math.min(p + 17, rag.shape[d]));
  for (let z = a0[2]; z < a1[2]; ++z)
    for (let y = a0[1]; y < a1[1]; ++y)
      for (let x = a0[0]; x < a1[0]; ++x) {
        const l = rag.L[x + X * (y + Y * z)];
        if (l) near[l - 1]++;
      }
  const point = (i: number): SplitPoint | undefined => {
    const coordinate_nm = insidePoint(rag, i + 1, c, lo, res);
    return (
      coordinate_nm && { supervoxel_id: String(rag.ids[i]), coordinate_nm }
    );
  };
  const side = (labs: number[], rep: number): SplitSide | undefined => {
    const own = point(rep);
    if (own === undefined) return undefined;
    const extra = [...stableArgsort(labs.map((i) => -near[i]))]
      .map((k) => labs[k])
      .filter((i) => i !== rep && near[i] > 0)
      .slice(0, MAX_EXTRA_POINTS)
      .map(point)
      .filter((p): p is SplitPoint => p !== undefined);
    const big = [...stableArgsort(labs.map((i) => -rag.vol[i]))].slice(0, 64);
    return {
      point: own,
      extra_points: extra,
      n_l2: null,
      n_supervoxels: labs.length,
      volume_um3: roundTo(labs.reduce((s, i) => s + rag.vol[i], 0) * voxUm3, 4),
      volume_scope: "window",
      supervoxel_ids: big.map((k) => String(rag.ids[labs[k]])),
      supervoxel_ids_truncated: labs.length > 64,
    };
  };
  const side_a = side(S, cut.node);
  const side_b = side_a && side(R, cut.parent);
  return side_a && side_b && { side_a, side_b };
}

const PATCH_XY = 128;
const UP = PATCH_XY / MASK_XY;

/**
 * A packed patch (EM byte, then the two masks, 0 or 1; z, y, x order) for
 * one mask order. The masks are repeated 4x in xy, as in training; the merge
 * model's masks are resampled by another rule (writeMasks), so this is not
 * shared. `swapped` gives the other order.
 */
export function packedPatch(
  em: Uint8Array,
  mask: Int8Array,
  swapped: boolean,
): Uint8Array {
  const v = PATCH_XY * PATCH_XY * MASK_Z;
  const out = new Uint8Array(3 * v);
  out.set(em, 0);
  const first = swapped ? -1 : 1;
  for (let z = 0, j = v; z < MASK_Z; ++z)
    for (let y = 0; y < PATCH_XY; ++y) {
      const row = MASK_XY * (Math.floor(y / UP) + MASK_XY * z);
      for (let x = 0; x < PATCH_XY; ++x, ++j) {
        const m = mask[row + Math.floor(x / UP)];
        if (m === 0) continue;
        out[m === first ? j : j + v] = 1;
      }
    }
  return out;
}
