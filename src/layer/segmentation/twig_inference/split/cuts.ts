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
 * Candidate two-sided cuts of the object inside a window (twigcapture
 * scripts/splitter/cuts.py tree_cuts): remove one edge of a maximum spanning
 * forest of the supervoxel graph. Every removal is scored with the weight of
 * ALL graph edges crossing it, so n supervoxels give n - 1 exact cuts at the
 * cost of one tree.
 *
 * Sums run in the same order as numpy's, so the numbers agree to the bit
 * (except the final power in the score, which may differ in the last one).
 */

import {
  nanMedian,
  pairwiseSum,
  stableArgsort,
} from "#src/layer/segmentation/twig_inference/split/numeric.js";
import type {
  PairStrengths,
  RegionGraph,
  Vec3,
} from "#src/layer/segmentation/twig_inference/split/region_graph.js";

export interface Cut {
  /** The supervoxel whose subtree is side S (index into rag.ids). */
  node: number;
  /** The supervoxel across the removed tree edge, in the rest. */
  parent: number;
  volS: number;
  volR: number;
  area: number;
  strength: number;
  /** Mean affinity across the cut; NaN without a chunkedgraph edge. */
  meanAff: number;
  flatFrac: number;
  ctr: [number, number, number];
  /** Low = weak for its size. */
  score: number;
}

export interface TreeCuts {
  /** Best first. */
  cuts: Cut[];
  tin: Int32Array;
  tout: Int32Array;
  comp: Int32Array;
}

export interface CutOptions {
  minVox: number;
  maxFlat?: number;
  /** Keep cuts whose contact centroid lies in [lo, hi). */
  inner: readonly [Vec3, Vec3];
}

/**
 * scipy's minimum_spanning_tree: Kruskal over a STABLE sort of the weights.
 * Pairs without a chunkedgraph edge all weigh the same, so the order of ties
 * decides the tree.
 */
function spanningForest(n: number, rag: RegionGraph, w: Float64Array) {
  const parent = Int32Array.from({ length: n }, (_, i) => i);
  const find = (x: number) => {
    while (parent[x] !== x) x = parent[x] = parent[parent[x]];
    return x;
  };
  const adj: number[][] = Array.from({ length: n }, () => []);
  for (const i of stableArgsort(w)) {
    const a = find(rag.a[i]);
    const b = find(rag.b[i]);
    if (a === b) continue;
    parent[a] = b;
    adj[rag.a[i]].push(rag.b[i]);
    adj[rag.b[i]].push(rag.a[i]);
  }
  for (const l of adj) l.sort((x, y) => x - y);
  return adj;
}

export function treeCuts(
  rag: RegionGraph,
  { strength, graphArea }: PairStrengths,
  { minVox, maxFlat = 0.5, inner }: CutOptions,
): TreeCuts {
  const n = rag.ids.length;
  const m = rag.a.length;
  const none = new Int32Array(0);
  if (n < 2 || m === 0) return { cuts: [], tin: none, tout: none, comp: none };
  // Infinity = "never cut": stronger than anything finite, yet finite, so
  // sums stay defined. No edge = the median strength.
  const st = Float64Array.from(strength);
  let max = -Infinity;
  for (const v of st) if (Number.isFinite(v) && v > max) max = v;
  const pinf = Uint8Array.from(st, (v) => (v === Infinity ? 1 : 0));
  const big = max > -Infinity ? 10 * max : 1;
  for (let i = 0; i < m; ++i) if (pinf[i]) st[i] = big;
  const bad = Uint8Array.from(st, (v) => (Number.isFinite(v) ? 0 : 1));
  if (bad.includes(1)) {
    const med = nanMedian(st);
    for (let i = 0; i < m; ++i) if (bad[i]) st[i] = Number.isNaN(med) ? 1 : med;
  }
  let top = 0;
  for (let i = 0; i < m; ++i) {
    st[i] = Math.max(st[i], 1e-9);
    top = Math.max(top, st[i]);
  }
  const most = top * 1.001 + 1e-9;
  const adj = spanningForest(
    n,
    rag,
    st.map((v) => most - v),
  );
  // Breadth first from each piece's lowest supervoxel.
  const comp = new Int32Array(n).fill(-1);
  const parent = new Int32Array(n).fill(-1);
  const depth = new Int32Array(n);
  const order = new Int32Array(n);
  let filled = 0;
  let ncomp = 0;
  for (let s = 0; s < n; ++s) {
    if (comp[s] >= 0) continue;
    comp[s] = ncomp;
    order[filled] = s;
    let head = filled++;
    while (head < filled) {
      const u = order[head++];
      for (const v of adj[u]) {
        if (comp[v] >= 0) continue;
        comp[v] = ncomp;
        parent[v] = u;
        depth[v] = depth[u] + 1;
        order[filled++] = v;
      }
    }
    ncomp++;
  }
  // Lowest common ancestor of each pair.
  const lca = new Int32Array(m);
  let deepest = 0;
  for (const d of depth) if (d > deepest) deepest = d;
  const K = Math.max(1, Math.ceil(Math.log2(Math.max(deepest, 1) + 1)));
  const up: Int32Array[] = [parent.map((p, i) => (p >= 0 ? p : i))];
  for (let k = 1; k < K; ++k) up.push(up[k - 1].map((p) => up[k - 1][p]));
  for (let i = 0; i < m; ++i) {
    let u = rag.a[i];
    let v = rag.b[i];
    if (depth[u] < depth[v]) [u, v] = [v, u];
    const d = depth[u] - depth[v];
    for (let k = 0; k < K; ++k) if ((d >> k) & 1) u = up[k][u];
    if (u !== v) {
      for (let k = K - 1; k >= 0; --k)
        if (up[k][u] !== up[k][v]) {
          u = up[k][u];
          v = up[k][v];
        }
      u = up[0][u];
    }
    lca[i] = u;
  }
  const subsum = (x: Float64Array) => {
    for (let i = n - 1; i >= 0; --i) {
      const v = order[i];
      if (parent[v] >= 0) x[parent[v]] += x[v];
    }
    return x;
  };
  /** Per subtree, the total weight of the pairs with one end inside. */
  const cutOf = (w: Float64Array) => {
    const d0 = new Float64Array(n);
    const d1 = new Float64Array(n);
    const common = new Float64Array(n);
    for (let i = 0; i < m; ++i) {
      d0[rag.a[i]] += w[i];
      d1[rag.b[i]] += w[i];
      common[lca[i]] += w[i];
    }
    for (let i = 0; i < n; ++i) d0[i] += d1[i];
    subsum(d0);
    subsum(common);
    for (let i = 0; i < n; ++i) d0[i] -= 2 * common[i];
    return d0;
  };
  const times = (x: Float64Array, y: Float64Array) => x.map((v, i) => v * y[i]);
  const volS = subsum(Float64Array.from(rag.vol));
  const compVol = new Float64Array(ncomp);
  for (let i = 0; i < n; ++i) compVol[comp[i]] += rag.vol[i];
  const cutArea = cutOf(rag.area);
  const cutSt = cutOf(st);
  const cutFlat = cutOf(rag.flat);
  const cc = rag.ctr.map((c) => cutOf(times(rag.area, c)));
  const known = Uint8Array.from(graphArea, (v, i) =>
    Number.isFinite(v) && !bad[i] && !pinf[i] ? 1 : 0,
  );
  const cga = cutOf(graphArea.map((v, i) => (known[i] ? v : 0)));
  const ckst = cutOf(st.map((v, i) => (known[i] ? v : 0)));
  // Intervals for the membership test in sideLabels.
  const size = new Int32Array(n).fill(1);
  for (let i = n - 1; i >= 0; --i) {
    const v = order[i];
    if (parent[v] >= 0) size[parent[v]] += size[v];
  }
  const tin = new Int32Array(n);
  const tout = new Int32Array(n);
  const used = new Int32Array(n);
  for (const v of order) {
    const p = parent[v];
    if (p >= 0) {
      tin[v] = tin[p] + 1 + used[p];
      used[p] += size[v];
    }
    tout[v] = tin[v] + size[v];
  }
  const found: Cut[] = [];
  for (let v = 0; v < n; ++v) {
    if (parent[v] < 0) continue;
    const area = cutArea[v];
    const denom = Math.max(area, 1e-9);
    const vr = compVol[comp[v]] - volS[v];
    const flatFrac = cutFlat[v] / denom;
    const ctr = cc.map((c) => c[v] / denom) as [number, number, number];
    if (Math.min(volS[v], vr) < minVox || flatFrac > maxFlat || !(area > 0))
      continue;
    if (ctr.some((c, d) => !(c >= inner[0][d] && c < inner[1][d]))) continue;
    found.push({
      node: v,
      parent: parent[v],
      volS: volS[v],
      volR: vr,
      area,
      strength: cutSt[v],
      meanAff: cga[v] > 0 ? ckst[v] / Math.max(cga[v], 1e-9) : NaN,
      flatFrac,
      ctr,
      score: cutSt[v] / Math.min(volS[v], vr) ** (2 / 3),
    });
  }
  const best = stableArgsort(found.map((c) => c.score));
  return { cuts: [...best].map((i) => found[i]), tin, tout, comp };
}

/** Supervoxel indices on each side: [the subtree, the rest of its piece]. */
export function sideLabels(
  C: TreeCuts,
  cut: Cut,
): { S: number[]; R: number[] } {
  const S: number[] = [];
  const R: number[] = [];
  const x = cut.node;
  for (let i = 0; i < C.comp.length; ++i) {
    if (C.comp[i] !== C.comp[x]) continue;
    (C.tin[i] >= C.tin[x] && C.tin[i] < C.tout[x] ? S : R).push(i);
  }
  return { S, R };
}

/** Area-weighted centroid (window voxels) of the contact between S and the rest. */
export function cutCentre(
  rag: RegionGraph,
  S: readonly number[],
): [number, number, number] | undefined {
  const inS = new Uint8Array(rag.ids.length);
  for (const i of S) inS[i] = 1;
  const w: number[] = [];
  const s = [0, 0, 0];
  for (let i = 0; i < rag.a.length; ++i) {
    if (inS[rag.a[i]] === inS[rag.b[i]]) continue;
    w.push(rag.area[i]);
    for (let d = 0; d < 3; ++d) s[d] += rag.ctr[d][i] * rag.area[i];
  }
  if (!w.length) return undefined;
  const total = pairwiseSum(w);
  return s.map((v) => v / total) as [number, number, number];
}
