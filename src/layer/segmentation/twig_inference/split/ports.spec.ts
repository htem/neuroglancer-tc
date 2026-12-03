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

// The TypeScript ports against the Python that trained and evaluated the
// split model: split_fixture.json is made by
// twig_capture_inference/scripts/gen_split_fixture.py from cached windows of
// the fixed evaluation. Integers, ids, orders and masks must be identical;
// floats that go through the same sums in the same order too, except where a
// tolerance is stated.

import { describe, expect, it } from "vitest";
import { PhaseTimer } from "#src/layer/segmentation/twig_inference/pipeline.js";
import { treeCuts } from "#src/layer/segmentation/twig_inference/split/cuts.js";
import {
  checkFusion,
  fusedKeep,
  fusionFeatures,
  headLogits,
} from "#src/layer/segmentation/twig_inference/split/fusion.js";
import {
  numpyArgsort,
  pairwiseSum,
  roundHalfEven,
} from "#src/layer/segmentation/twig_inference/split/numeric.js";
import type {
  GraphEdges,
  LabelVolume,
  Vec3,
} from "#src/layer/segmentation/twig_inference/split/region_graph.js";
import {
  pairStrengths,
  regionGraph,
} from "#src/layer/segmentation/twig_inference/split/region_graph.js";
import { windowCuts } from "#src/layer/segmentation/twig_inference/split/scan.js";
import { packedPatch } from "#src/layer/segmentation/twig_inference/split/sites.js";
import {
  L2_ATTRIBUTES,
  L2_COLUMNS,
  STAGE_A_FEATURES,
  edgeIndices,
  l2Table,
  rankNodes,
  stageAFeatures,
} from "#src/layer/segmentation/twig_inference/split/stage_a.js";
import { INNER } from "#src/layer/segmentation/twig_inference/split/windows.js";
import fixtureJson from "#src/layer/segmentation/twig_inference/split/split_fixture.json" with { type: "json" };

const fixture = fixtureJson as any;

/** null is NaN and "inf" infinity, as the generator writes them. */
const num = (v: number | string | null): number =>
  v === null ? NaN : v === "inf" ? Infinity : (v as number);

async function unpack(b64: string): Promise<Uint8Array> {
  const raw = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const stream = new Response(raw).body!.pipeThrough(
    new DecompressionStream("gzip"),
  );
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

describe("numpy's rounding and orders", () => {
  it("rounds halves to even", () => {
    expect([0.5, 1.5, 2.5, -0.5, -1.5, 2.4, 2.6].map(roundHalfEven)).toEqual([
      0, 2, 2, 0, -2, 2, 3,
    ]);
  });
  it("orders ties as np.argsort does", () => {
    for (const { v, order } of fixture.argsort)
      expect([...numpyArgsort(v)]).toEqual(order);
  });
  it("still sorts where it must fall back to heapsort", () => {
    // Median-of-three quicksort's bad case: an organ pipe.
    const n = 2000;
    const v = Array.from({ length: n }, (_, i) => Math.min(i, n - i));
    const o = numpyArgsort(v);
    expect(new Set(o).size).toBe(n);
    for (let i = 1; i < n; ++i) expect(v[o[i - 1]] <= v[o[i]]).toBe(true);
  });
  it("sums every value", () => {
    const v = Array.from({ length: 1000 }, (_, i) => i);
    expect(pairwiseSum(v)).toBe(499500);
  });
});

describe("stage A", () => {
  const f = fixture.stage_a;
  const table = () => Float64Array.from(f.table.flat().map(num));
  const edges = () => edgeIndices(f.nodes, f.edges);

  it("makes the same feature rows", () => {
    const X = stageAFeatures(table(), edges());
    const want = f.X.flat().map(num);
    expect(X.length).toBe(want.length);
    for (let i = 0; i < X.length; ++i) {
      // The last feature goes through a power: one part in 1e15.
      if (i % STAGE_A_FEATURES === STAGE_A_FEATURES - 1 && want[i])
        expect(Math.abs(X[i] / want[i] - 1)).toBeLessThan(1e-14);
      else expect(X[i]).toBe(want[i]);
    }
  });

  it("ranks the nodes the same, the uncached ones left out", () => {
    const { p, ranked } = rankNodes(table(), edges(), f.model);
    f.p.forEach((want: number, i: number) =>
      expect(Math.abs(p[i] - want)).toBeLessThan(1e-12),
    );
    expect(ranked).toEqual(f.ranked);
    expect(f.ranked.length).toBeLessThan(f.nodes.length);
  });

  it("reads the L2 cache's answer into the table", () => {
    const T = f.table.map((r: any[]) => r.map(num));
    const k = T.findIndex((r: number[]) => r.every(Number.isFinite));
    const r = T[k];
    const attrs = {
      [f.nodes[k]]: {
        // With int64_as_str the size comes as a string.
        size_nm3: String(r[0]),
        area_nm2: r[1],
        max_dt_nm: r[2],
        mean_dt_nm: r[3],
        rep_coord_nm: r.slice(4, 7),
        pca_val: r.slice(7, 10),
        pca: [r.slice(10, 13), r.slice(13, 16), r.slice(16, 19)],
        chunk_intersect_count: [r.slice(19, 22), r.slice(22, 25)],
      },
    };
    expect(Object.keys(attrs[f.nodes[k]]).sort()).toEqual(
      [...L2_ATTRIBUTES].sort(),
    );
    const F = l2Table([f.nodes[k], "1"], attrs);
    expect([...F.slice(0, L2_COLUMNS)]).toEqual(r);
    expect([...F.slice(L2_COLUMNS)].every(Number.isNaN)).toBe(true);
  });
});

describe("the geometry head", () => {
  const { fusion, cuts, feats, logits } = fixture.fusion;
  it("gives the same features and logits", () => {
    checkFusion(fusion);
    cuts.forEach((c: any, i: number) => {
      const x = fusionFeatures(fusion, {
        volS: c.vol_s,
        volR: c.vol_r,
        area: c.cut_area,
        flatFrac: c.flat_frac,
        meanAff: num(c.mean_aff),
        strength: c.cut_strength,
        genRank: c.gen_rank,
        nCand: c.n_cand,
        nTarget: c.n_target,
        nOther: c.n_cand_vox,
      });
      x.forEach((v, j) => expect(Math.abs(v - feats[i][j])).toBeLessThan(1e-6));
      headLogits(fusion, x).forEach((v, j) =>
        expect(Math.abs(v - logits[i][j])).toBeLessThan(1e-5),
      );
    });
  });
  it("adds the head to the network before the softmax", () => {
    const p = fusedKeep([0, 0, 1, 3], 2, [0.5, -0.25]);
    expect(p).toBeCloseTo(
      Math.exp(2.75) / (Math.exp(2.75) + Math.exp(1.5)),
      12,
    );
  });
  it("refuses a head of another shape", () => {
    expect(() => checkFusion({ ...fusion, feats: ["x"] })).toThrow();
    expect(() =>
      checkFusion({ ...fusion, layers: fusion.layers.slice(0, 1) }),
    ).toThrow();
  });
});

describe("candidate cuts of real windows", () => {
  for (const w of fixture.windows as any[]) {
    const load = async () => {
      const bytes = await unpack(w.labels);
      const vol: LabelVolume = {
        lab: Uint32Array.from(new Uint16Array(bytes.buffer)),
        shape: w.shape as Vec3,
        lo: w.lo as Vec3,
        ids: [0n, ...w.ids.map(BigInt)],
      };
      const n = w.edges.length;
      const edges: GraphEdges = {
        from: BigUint64Array.from(w.edges, (e: any) => BigInt(e[0])),
        to: BigUint64Array.from(w.edges, (e: any) => BigInt(e[1])),
        affinity: Float64Array.from({ length: n }, (_, i) =>
          num(w.edges[i][2]),
        ),
        area: Float64Array.from({ length: n }, (_, i) => w.edges[i][3]),
      };
      return { vol, edges, object: new Set<bigint>(w.ids.map(BigInt)) };
    };
    const svRes = w.sv_res as Vec3;
    const grid = { size: w.chunk as Vec3, offset: w.chunk_off as Vec3 };

    it(`${w.unit}: region adjacency and strengths`, async () => {
      const { vol, edges, object } = await load();
      const rag = regionGraph(vol, object, svRes, grid);
      expect(rag.ids.map(String)).toEqual(w.ids);
      expect(rag.a.length).toBe(w.n_pairs);
      const { strength, graphArea } = pairStrengths(rag, edges);
      w.pairs.forEach(([a, b]: number[], i: number) => {
        expect([rag.a[i], rag.b[i]]).toEqual([a, b]);
        expect(rag.area[i]).toBe(w.area[i]);
        expect(rag.flat[i]).toBe(w.flat[i]);
        expect(rag.ctr.map((c) => c[i])).toEqual(w.ctr[i]);
        expect(strength[i]).toBe(num(w.strength[i]));
        expect(graphArea[i]).toBe(num(w.graph_area[i]));
      });
    });

    it(`${w.unit}: the same cuts in the same order`, async () => {
      const { vol, edges, object } = await load();
      const rag = regionGraph(vol, object, svRes, grid);
      const C = treeCuts(rag, pairStrengths(rag, edges), {
        minVox: 50,
        inner: INNER,
      });
      expect(C.cuts.length).toBe(w.n_cand);
      expect(C.cuts.map((c) => [c.node, c.parent])).toEqual(w.order);
      w.cuts.forEach((want: any, i: number) => {
        const c = C.cuts[i];
        expect(c.volS).toBe(want.vol_s);
        expect(c.volR).toBe(want.vol_r);
        expect(c.area).toBe(want.area);
        expect(c.strength).toBe(want.strength);
        expect(c.meanAff).toBe(num(want.mean_aff));
        expect(c.flatFrac).toBe(want.flat_frac);
        expect(c.ctr).toEqual(want.ctr);
        // The score divides by a power: one part in 1e15.
        expect(Math.abs(c.score / want.score - 1)).toBeLessThan(1e-14);
      });
    });

    it(`${w.unit}: the same patches and sites`, async () => {
      const { vol, edges, object } = await load();
      const got = windowCuts(
        { svRes, grid, emInside: () => true, timer: new PhaseTimer() },
        vol,
        object,
        edges,
        w.cuts.length,
        new Set(),
      );
      const want = w.cuts.filter((c: any) => c.site);
      expect(got.cuts.map((c) => c.id)).toEqual(want.map((c: any) => c.id));
      expect(got.nCand).toBe(w.n_cand);
      for (let i = 0; i < want.length; ++i) {
        const c = got.cuts[i];
        expect(c.centreNm).toEqual(want[i].centre_nm);
        expect(c.side_a).toEqual(want[i].site.side_a);
        expect(c.side_b).toEqual(want[i].site.side_b);
        if (!want[i].mask) continue;
        const mask = new Int8Array((await unpack(want[i].mask)).buffer);
        expect([...c.patch.mask]).toEqual([...mask]);
        expect(c.patch.nTarget).toBe(mask.filter((v) => v === 1).length);
        expect(c.patch.nOther).toBe(mask.filter((v) => v === -1).length);
      }
      // A cut the node's other window proposed is not proposed again.
      const seen = new Set<string>([got.cuts[0].id]);
      const again = windowCuts(
        { svRes, grid, emInside: () => true, timer: new PhaseTimer() },
        vol,
        object,
        edges,
        w.cuts.length,
        seen,
      );
      expect(again.cuts.map((c) => c.id)).toEqual(
        got.cuts.slice(1).map((c) => c.id),
      );
    });
  }
});

describe("packed patches", () => {
  it("repeats the masks 4x and swaps the order", () => {
    const em = new Uint8Array(18 * 128 * 128).fill(7);
    const mask = new Int8Array(32 * 32 * 18);
    mask[3 + 32 * (5 + 32 * 2)] = 1;
    mask[31 + 32 * (31 + 32 * 17)] = -1;
    const v = em.length;
    const a = packedPatch(em, mask, false);
    const b = packedPatch(em, mask, true);
    expect(a[0]).toBe(7);
    const at = (x: number, y: number, z: number) => x + 128 * (y + 128 * z);
    for (const [dx, dy] of [
      [0, 0],
      [3, 3],
    ]) {
      expect(a[v + at(12 + dx, 20 + dy, 2)]).toBe(1);
      expect(b[2 * v + at(12 + dx, 20 + dy, 2)]).toBe(1);
    }
    expect(a[v + at(16, 20, 2)]).toBe(0);
    expect(a[2 * v + at(127, 127, 17)]).toBe(1);
    expect(a.slice(v).reduce((s, x) => s + x)).toBe(32);
    expect([...a.slice(v, 2 * v)]).toEqual([...b.slice(2 * v)]);
  });
});
