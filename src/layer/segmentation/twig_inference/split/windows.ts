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
 * Where the windows of a scanned node go (twigcapture scripts/splitter:
 * window.py, suggest.py tile_box and tile_windows).
 */

import type {
  ChunkGrid,
  LabelVolume,
  Vec3,
} from "#src/layer/segmentation/twig_inference/split/region_graph.js";

/** A window, voxels of the supervoxel scale: 4.1 x 4.1 x 2.2 um. */
export const WINDOW: Vec3 = [128, 128, 48];
/** Tiles overlap by a quarter. */
export const TILE_STRIDE: Vec3 = [96, 96, 36];
/** A tile holds at least this many voxels of the node. */
export const MIN_TILE_VOXELS = 30;
/** Cut centroids must fall here for the 32 x 32 x 18 mask patch to fit. */
export const INNER: readonly [Vec3, Vec3] = [
  [17, 17, 10],
  [WINDOW[0] - 17, WINDOW[1] - 17, WINDOW[2] - 10],
];

export const centredWindow = (c: Vec3): Vec3 =>
  [0, 1, 2].map((d) => c[d] - WINDOW[d] / 2) as unknown as Vec3;

/** Lowest voxel of the chunk that holds voxel c. */
export const chunkOrigin = (c: Vec3, g: ChunkGrid): Vec3 =>
  [0, 1, 2].map(
    (d) =>
      g.offset[d] + Math.floor((c[d] - g.offset[d]) / g.size[d]) * g.size[d],
  ) as unknown as Vec3;

/**
 * Origins of up to `tiles` windows over a node's chunk: those that hold most
 * of the node's own voxels. A centred window alone misses cuts elsewhere in
 * the chunk.
 */
export function tileOrigins(
  box: LabelVolume,
  node: ReadonlySet<bigint>,
  tiles: number,
): Vec3[] {
  const [X, Y, Z] = box.shape;
  const mine = new Map<number, number>();
  const isNode = (l: number) => {
    let v = mine.get(l);
    if (v === undefined) mine.set(l, (v = node.has(box.ids[l]) ? 1 : 0));
    return v;
  };
  // Integral volume of the node's voxels, so a tile is eight lookups.
  const sx = X + 1;
  const sy = Y + 1;
  const I = new Int32Array(sx * sy * (Z + 1));
  for (let z = 0; z < Z; ++z)
    for (let y = 0; y < Y; ++y) {
      let row = 0;
      for (let x = 0; x < X; ++x) {
        row += isNode(box.lab[x + X * (y + Y * z)]);
        const k = x + 1 + sx * (y + 1 + sy * (z + 1));
        I[k] = row + I[k - sx] + I[k - sx * sy] - I[k - sx - sx * sy];
      }
    }
  const at = (x: number, y: number, z: number) => I[x + sx * (y + sy * z)];
  const count = (p: Vec3) => {
    const q = p.map((v, d) => Math.min(v + WINDOW[d], box.shape[d]));
    return (
      at(q[0], q[1], q[2]) -
      at(p[0], q[1], q[2]) -
      at(q[0], p[1], q[2]) -
      at(q[0], q[1], p[2]) +
      at(p[0], p[1], q[2]) +
      at(p[0], q[1], p[2]) +
      at(q[0], p[1], p[2]) -
      at(p[0], p[1], p[2])
    );
  };
  const pos = [0, 1, 2].map((d) => {
    const last = Math.max(box.shape[d] - WINDOW[d], 0);
    const p = new Set<number>([last]);
    for (let v = 0; v <= last; v += TILE_STRIDE[d]) p.add(v);
    return [...p].sort((a, b) => a - b);
  });
  const cand: { n: number; p: Vec3 }[] = [];
  for (const x of pos[0])
    for (const y of pos[1])
      for (const z of pos[2]) {
        const n = count([x, y, z]);
        if (n >= MIN_TILE_VOXELS) cand.push({ n, p: [x, y, z] });
      }
  cand.sort(
    (a, b) =>
      b.n - a.n || b.p[0] - a.p[0] || b.p[1] - a.p[1] || b.p[2] - a.p[2],
  );
  return cand
    .slice(0, tiles)
    .map(({ p }) => p.map((v, d) => v + box.lo[d]) as unknown as Vec3);
}
