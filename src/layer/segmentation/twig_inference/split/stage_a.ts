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
 * Stage A: which L2 nodes to look at, from the L2 graph and the L2 cache
 * alone (twigcapture scripts/splitter/where_to_look.py `features` with
 * fill=False, and stage_a.py).
 *
 * A node the L2 cache has nothing for is not ranked, and adds nothing to
 * its neighbours' averages. Filling such gaps leaked the label in training
 * (twigcapture docs/splitter/audit.md).
 */

import {
  nanMedian,
  stableArgsort,
} from "#src/layer/segmentation/twig_inference/split/numeric.js";
import type { TreeModelJson } from "#src/layer/segmentation/twig_inference/split/tree_model.js";
import {
  sigmoid,
  treeScore,
} from "#src/layer/segmentation/twig_inference/split/tree_model.js";

/** L2 cache attributes the features need, as the cache names them. */
export const L2_ATTRIBUTES = [
  "size_nm3",
  "area_nm2",
  "max_dt_nm",
  "mean_dt_nm",
  "pca",
  "pca_val",
  "rep_coord_nm",
  "chunk_intersect_count",
];

/** Columns per node: 4 sizes, 3 position, 3 pca_val, 9 pca, 6 face counts. */
export const L2_COLUMNS = 25;
export const STAGE_A_FEATURES = 18;

/**
 * The L2 cache's answer -> one row per node, NaN where it has nothing.
 * Values pass through float32, as in the rows the ranker was trained on.
 */
export function l2Table(
  nodes: readonly string[],
  attrs: Record<string, any>,
): Float64Array {
  const F = new Float64Array(nodes.length * L2_COLUMNS).fill(NaN);
  nodes.forEach((id, k) => {
    const d = attrs[id];
    if (!d || d.size_nm3 === undefined || d.size_nm3 === null) return;
    const need = [d.area_nm2, d.max_dt_nm, d.mean_dt_nm];
    const rep = d.rep_coord_nm;
    if (need.some((v) => v === undefined || v === null)) return;
    if (!Array.isArray(rep) || rep.length !== 3) return;
    const pca = (d.pca ?? [[], [], []]).flat();
    const pv = d.pca_val ?? [];
    const cic = (d.chunk_intersect_count ?? [0, 0, 0, 0, 0, 0]).flat();
    if (cic.length !== 6) return;
    const at = (a: any[], i: number) =>
      a[i] === undefined || a[i] === null ? NaN : Number(a[i]);
    const row = [Number(d.size_nm3), ...need.map(Number), ...rep.map(Number)];
    for (let i = 0; i < 3; ++i) row.push(at(pv, i));
    for (let i = 0; i < 9; ++i) row.push(at(pca, i));
    for (let i = 0; i < 6; ++i) row.push(at(cic, i));
    row.forEach((v, i) => (F[k * L2_COLUMNS + i] = Math.fround(v)));
  });
  return F;
}

/** Nodes the ranker may rank: cached, with a position. */
export function rankable(F: Float64Array, n: number): Uint8Array {
  const ok = new Uint8Array(n);
  for (let k = 0; k < n; ++k)
    ok[k] = [0, 4, 5, 6].every((c) => Number.isFinite(F[k * L2_COLUMNS + c]))
      ? 1
      : 0;
  return ok;
}

/**
 * For each edge of a graph, the node count of the smaller piece its removal
 * leaves (0 unless it is a bridge). Parallel edges count as one.
 */
export function bridgeSizes(n: number, edges: Int32Array): Float64Array {
  const m = edges.length / 2;
  const adj: number[][] = Array.from({ length: n }, () => []);
  for (let i = 0; i < m; ++i) {
    adj[edges[2 * i]].push(edges[2 * i + 1]);
    adj[edges[2 * i + 1]].push(edges[2 * i]);
  }
  // Depth-first search with low links, without recursion.
  const tin = new Int32Array(n).fill(-1);
  const low = new Int32Array(n);
  const parent = new Int32Array(n).fill(-1);
  const sub = new Int32Array(n).fill(1);
  const comp = new Int32Array(n);
  const compSize: number[] = [];
  const next = new Int32Array(n);
  let clock = 0;
  for (let s = 0; s < n; ++s) {
    if (tin[s] >= 0) continue;
    const c = compSize.length;
    compSize.push(0);
    const stack = [s];
    tin[s] = low[s] = clock++;
    comp[s] = c;
    while (stack.length) {
      const u = stack[stack.length - 1];
      if (next[u] < adj[u].length) {
        const v = adj[u][next[u]++];
        if (tin[v] < 0) {
          parent[v] = u;
          comp[v] = c;
          tin[v] = low[v] = clock++;
          stack.push(v);
        } else if (v !== parent[u]) {
          low[u] = Math.min(low[u], tin[v]);
        }
      } else {
        stack.pop();
        compSize[c]++;
        const p = parent[u];
        if (p >= 0) {
          low[p] = Math.min(low[p], low[u]);
          sub[p] += sub[u];
        }
      }
    }
  }
  const out = new Float64Array(m);
  for (let i = 0; i < m; ++i) {
    const u = edges[2 * i];
    const v = edges[2 * i + 1];
    const child = parent[v] === u ? v : parent[u] === v ? u : -1;
    if (child >= 0 && low[child] > tin[child === v ? u : v])
      out[i] = Math.min(sub[child], compSize[comp[u]] - sub[child]);
  }
  return out;
}

/** Edges as index pairs into `nodes`, self edges left out, order kept. */
export function edgeIndices(
  nodes: readonly string[],
  edges: readonly (readonly [string, string])[],
): Int32Array {
  const at = new Map(nodes.map((id, i) => [id, i]));
  const out: number[] = [];
  for (const [a, b] of edges) {
    const i = at.get(a);
    const j = at.get(b);
    if (i === undefined || j === undefined)
      throw new Error(
        `L2 graph edge to ${i === undefined ? a : b}, not a node`,
      );
    if (i !== j) out.push(i, j);
  }
  return Int32Array.from(out);
}

/** The ranker's feature rows, n x STAGE_A_FEATURES. */
export function stageAFeatures(F: Float64Array, e: Int32Array): Float64Array {
  const C = L2_COLUMNS;
  const n = F.length / C;
  const m = e.length / 2;
  const col = (c: number) =>
    Float64Array.from({ length: n }, (_, k) => F[k * C + c]);
  const med = (c: number) => {
    const v = nanMedian(col(c));
    return Number.isFinite(v) ? v : 0;
  };
  const [size, area, cal, mdt] = [0, 1, 2, 3].map(col);
  const [medSize, medArea, medCal] = [med(0), med(1), med(2)];
  const deg = new Float64Array(n);
  for (let i = 0; i < e.length; ++i) deg[e[i]]++;
  const neighbourMean = (x: Float64Array) => {
    const s = new Float64Array(n);
    const c = new Float64Array(n);
    for (const d of [0, 1])
      for (let i = 0; i < m; ++i) {
        const b = x[e[2 * i + 1 - d]];
        if (!Number.isFinite(b)) continue;
        s[e[2 * i + d]] += b;
        c[e[2 * i + d]]++;
      }
    return s.map((v, k) => (c[k] > 0 ? v / c[k] : NaN));
  };
  const nbCal = neighbourMean(cal);
  const nbSize = neighbourMean(size);
  // How differently the neighbours' main axes point: high at a crossing.
  const osum = new Float64Array(n);
  const ocnt = new Float64Array(n);
  const oc = new Float64Array(m);
  for (let i = 0; i < m; ++i) {
    const u = e[2 * i] * C + 10;
    const v = e[2 * i + 1] * C + 10;
    const dot = F[u] * F[v] + F[u + 1] * F[v + 1] + F[u + 2] * F[v + 2];
    oc[i] = 1 - Math.abs(dot);
  }
  for (const d of [0, 1])
    for (let i = 0; i < m; ++i)
      if (Number.isFinite(oc[i])) {
        osum[e[2 * i + d]] += oc[i];
        ocnt[e[2 * i + d]]++;
      }
  // The most balanced bridge at each node.
  const small = bridgeSizes(n, e);
  const bal = new Float64Array(n);
  for (let i = 0; i < e.length; ++i)
    bal[e[i]] = Math.max(bal[e[i]], small[i >> 1]);
  const X = new Float64Array(n * STAGE_A_FEATURES);
  // np.maximum passes a NaN on, as Math.max does.
  for (let k = 0; k < n; ++k) {
    const pv = [0, 1, 2].map((i) => F[k * C + 7 + i]);
    const cic = [0, 1, 2, 3, 4, 5].map((i) => F[k * C + 19 + i]);
    const sum = (v: number[]) => v.reduce((a, b) => a + b);
    X.set(
      [
        size[k],
        area[k],
        cal[k],
        mdt[k],
        pv[0] / Math.max(sum(pv), 1e-9),
        deg[k],
        sum(cic),
        Math.max(...cic),
        size[k] / Math.max(medSize, 1),
        cal[k] / Math.max(medCal, 1),
        area[k] / Math.max(medArea, 1),
        cal[k] / Math.max(nbCal[k], 1),
        size[k] / Math.max(nbSize[k], 1),
        ocnt[k] > 0 ? osum[k] / ocnt[k] : NaN,
        bal[k],
        bal[k] / Math.max(n, 1),
        n,
        area[k] / Math.max(size[k], 1) ** (2 / 3),
      ],
      k * STAGE_A_FEATURES,
    );
  }
  return X;
}

export interface StageA {
  /** Node indices, most suspicious first, rankable ones only. */
  ranked: number[];
  /** Probability per node, -1 where it is not ranked. */
  p: Float64Array;
}

export function rankNodes(
  F: Float64Array,
  edges: Int32Array,
  model: TreeModelJson,
): StageA {
  const n = F.length / L2_COLUMNS;
  const X = stageAFeatures(F, edges);
  const ok = rankable(F, n);
  const p = new Float64Array(n).fill(-1);
  for (let k = 0; k < n; ++k)
    if (ok[k]) p[k] = sigmoid(treeScore(model, X, k * STAGE_A_FEATURES));
  const order = stableArgsort(p.map((v) => -v));
  return { ranked: [...order].filter((k) => ok[k] === 1), p };
}
