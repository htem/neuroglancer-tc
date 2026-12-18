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
 * End points of a neuron's L2 skeleton, and the order regions are searched in.
 *
 * A missing piece of a neuron most often attaches where a twig ends, so the
 * merge search takes the regions at end points first. The L2 graph is
 * reduced to its minimum spanning tree (edge length = distance between rep
 * coords), and side branches shorter than the prune length are cut off
 * repeatedly: L2 nodes are chunk-sized, and chunk borders leave short stubs
 * that are not twigs. What remains has degree 1 at real twig ends; each end
 * point carries the length of its branch back to the nearest junction.
 */

type Vec3 = [number, number, number];

/** Side branches shorter than this are not twigs (nm). */
export const ENDPOINT_PRUNE_NM = 2000;

/**
 * End points of the L2 skeleton: L2 id -> branch length in nm, plus 1 so an
 * end point is always > 0 (a root of one L2 node is an end point of length 1).
 */
export function l2EndPoints(
  coords: Map<string, Vec3>,
  edges: [string, string][],
  pruneNm = ENDPOINT_PRUNE_NM,
): Map<string, number> {
  const dist = (a: string, b: string) => {
    const p = coords.get(a)!;
    const q = coords.get(b)!;
    return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
  };
  // Minimum spanning tree (Kruskal), over nodes with a coordinate.
  const parent = new Map<string, string>();
  const find = (x: string): string => {
    let r = x;
    while (parent.get(r) !== r) r = parent.get(r)!;
    while (x !== r) {
      const n = parent.get(x)!;
      parent.set(x, r);
      x = n;
    }
    return r;
  };
  for (const id of coords.keys()) parent.set(id, id);
  const adj = new Map<string, Map<string, number>>();
  for (const id of coords.keys()) adj.set(id, new Map());
  const weighted = edges
    .filter(([a, b]) => a !== b && coords.has(a) && coords.has(b))
    .map(([a, b]) => ({ a, b, w: dist(a, b) }))
    .sort((x, y) => x.w - y.w || (x.a < y.a ? -1 : x.a > y.a ? 1 : 0));
  for (const { a, b, w } of weighted) {
    const ra = find(a);
    const rb = find(b);
    if (ra === rb) continue;
    parent.set(ra, rb);
    adj.get(a)!.set(b, w);
    adj.get(b)!.set(a, w);
  }
  // From an end point along degree-2 nodes to the first node that is not.
  const walk = (tip: string) => {
    const path = [tip];
    let len = 0;
    let prev: string | undefined;
    let cur = tip;
    for (;;) {
      let next: string | undefined;
      for (const n of adj.get(cur)!.keys()) if (n !== prev) next = n;
      if (next === undefined) break;
      len += adj.get(cur)!.get(next)!;
      prev = cur;
      cur = next;
      if (adj.get(cur)!.size !== 2) break;
      path.push(cur);
    }
    return { path, end: cur, len };
  };
  // Cut short side branches until none is left.
  for (let changed = true; changed; ) {
    changed = false;
    for (const id of [...adj.keys()]) {
      const nb = adj.get(id);
      if (nb === undefined || nb.size !== 1) continue;
      const { path, end, len } = walk(id);
      if (len >= pruneNm || adj.get(end)!.size < 3) continue;
      for (const p of path) {
        for (const n of adj.get(p)!.keys()) adj.get(n)?.delete(p);
        adj.delete(p);
      }
      changed = true;
    }
  }
  const out = new Map<string, number>();
  for (const [id, nb] of adj) {
    if (nb.size === 0) out.set(id, 1);
    else if (nb.size === 1) out.set(id, walk(id).len + 1);
  }
  return out;
}

/**
 * Up to `max` regions, end points first. `tip[i]` is the longest branch
 * ending in region i (0: no end point there).
 *
 * End-point regions come first, longest branch first, spread over the
 * neuron by farthest-point sampling when there are more than `max`. Leftover
 * budget goes to the other regions, spread the same way away from those
 * already picked. With `endPointsOnly`, only end-point regions are returned.
 * Deterministic; returns indices into `all` in search order.
 */
export function selectRegions(
  all: Vec3[],
  tip: number[],
  max: number,
  endPointsOnly = false,
): number[] {
  const tips = all
    .map((_, i) => i)
    .filter((i) => tip[i] > 0)
    .sort((a, b) => tip[b] - tip[a] || a - b);
  const rest = all.map((_, i) => i).filter((i) => !(tip[i] > 0));
  if (max <= 0) return [];
  const pts = all.map((c) => [c[0] / 70, c[1] / 70, c[2] / 28]);
  const dist = new Float64Array(all.length).fill(Infinity);
  const update = (j: number) => {
    const q = pts[j];
    for (let i = 0; i < pts.length; ++i) {
      const d =
        (pts[i][0] - q[0]) ** 2 +
        (pts[i][1] - q[1]) ** 2 +
        (pts[i][2] - q[2]) ** 2;
      if (d < dist[i]) dist[i] = d;
    }
  };
  const picked: number[] = [];
  const take = (i: number) => {
    picked.push(i);
    update(i);
  };
  // Farthest-point sampling over `pool` until `max` are picked. Ties go to
  // the earlier index in `pool`, so end points keep their branch order.
  const spread = (pool: number[]) => {
    const left = new Set(pool);
    for (const i of picked) left.delete(i);
    while (picked.length < max && left.size) {
      let best = -1;
      let bestD = -1;
      for (const i of pool) {
        if (!left.has(i)) continue;
        if (dist[i] > bestD) {
          bestD = dist[i];
          best = i;
        }
      }
      left.delete(best);
      take(best);
    }
  };
  if (tips.length <= max) tips.forEach(take);
  else {
    take(tips[0]);
    spread(tips);
  }
  if (!endPointsOnly) {
    if (picked.length === 0 && rest.length) take(rest[0]);
    spread(rest);
  }
  return picked;
}
