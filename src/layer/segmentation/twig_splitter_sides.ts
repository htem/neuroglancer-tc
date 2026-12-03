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
 * The two sides of a suggested cut in full, as supervoxels of the cell today.
 *
 * A result file lists at most 64 supervoxels a side. The server refuses a cut
 * whose piece is labelled supervoxels only and touches an unlabelled one, so
 * a cut of a small object needs every supervoxel on one side or the other.
 * The chunkedgraph's own edges say which: each supervoxel goes with the side
 * it is tied to most strongly.
 */

import type { GraphEdges } from "#src/layer/segmentation/twig_inference/split/region_graph.js";

/** The generator's window around a site (window.py BIG), with a margin. */
const HALF_BOX_NM = [2600, 2600, 1500];

/** More labels than this are not sent to the server. */
export const MAX_LABELS = 3000;

/** "x0-x1_y0-y1_z0-z1" around a site, in the graph's voxels. */
export function siteBounds(
  centerNm: readonly number[],
  voxelNm: ArrayLike<number>,
): string {
  return [0, 1, 2]
    .map((d) => {
      const lo = Math.floor((centerNm[d] - HALF_BOX_NM[d]) / voxelNm[d]);
      const hi = Math.ceil((centerNm[d] + HALF_BOX_NM[d]) / voxelNm[d]);
      return `${Math.max(0, lo)}-${hi}`;
    })
    .join("_");
}

/**
 * Every supervoxel of the edges on side "a" or "b", or undefined when the
 * seeds of both sides are not all there or there are too many.
 *
 * Kruskal's algorithm on the affinities, strongest first, where two groups
 * holding seeds of different sides are never joined: the maximum spanning
 * forest of the generator's tree cuts, cut between the seeds. Parallel edges
 * of a pair count together, as in the generator.
 */
export function wholeSides(
  edges: GraphEdges,
  seedsA: Iterable<bigint>,
  seedsB: Iterable<bigint>,
): { a: bigint[]; b: bigint[] } | undefined {
  const pairs = new Map<string, { i: number; j: number; w: number }>();
  const index = new Map<bigint, number>();
  const ids: bigint[] = [];
  const at = (id: bigint) => {
    let i = index.get(id);
    if (i === undefined) {
      i = ids.length;
      ids.push(id);
      index.set(id, i);
    }
    return i;
  };
  for (let k = 0; k < edges.from.length; ++k) {
    const i = at(edges.from[k]);
    const j = at(edges.to[k]);
    const key = i < j ? `${i},${j}` : `${j},${i}`;
    const w = Number.isNaN(edges.affinity[k]) ? 0 : edges.affinity[k];
    const pair = pairs.get(key);
    if (pair === undefined) pairs.set(key, { i, j, w });
    else pair.w += w;
  }
  if (ids.length > MAX_LABELS) return undefined;
  const side = new Uint8Array(ids.length);
  for (const [seeds, mark] of [
    [seedsA, 1],
    [seedsB, 2],
  ] as const) {
    for (const id of seeds) {
      const i = index.get(id);
      if (i === undefined) continue;
      if (side[i] !== 0 && side[i] !== mark) return undefined;
      side[i] = mark;
    }
  }
  if (!side.includes(1) || !side.includes(2)) return undefined;
  const parent = ids.map((_, i) => i);
  const find = (i: number): number => {
    while (parent[i] !== i) i = parent[i] = parent[parent[i]];
    return i;
  };
  for (const { i, j } of [...pairs.values()].sort((p, q) =>
    p.w === q.w ? 0 : q.w - p.w,
  )) {
    const p = find(i);
    const q = find(j);
    if (p === q || (side[p] && side[q] && side[p] !== side[q])) continue;
    parent[p] = q;
    side[q] ||= side[p];
  }
  const out = { a: [] as bigint[], b: [] as bigint[] };
  ids.forEach((id, i) => {
    const s = side[find(i)];
    if (s === 1) out.a.push(id);
    else if (s === 2) out.b.push(id);
  });
  return out;
}
