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

import { describe, expect, it } from "vitest";
import {
  Slots,
  boundsParam,
  chunkOfL2,
  chunksOfBox,
  parseGraphJson,
  parseSubgraph,
  splitGraph,
} from "#src/layer/segmentation/twig_inference/split/graph_requests.js";
import {
  SPLIT_CPU,
  SPLIT_DEFAULTS,
  splitPlan,
  splitSatisfies,
} from "#src/layer/segmentation/twig_inference/split/plan.js";
import type { LabelVolume } from "#src/layer/segmentation/twig_inference/split/region_graph.js";
import {
  chunkOrigin,
  tileOrigins,
} from "#src/layer/segmentation/twig_inference/split/windows.js";

describe("the chunkedgraph's answers", () => {
  it("keeps 64-bit ids exact, as strings or bare numbers, and Infinity", () => {
    const a = "76145923411429443";
    const b = "76075554667263005";
    for (const pair of [`[${a}, ${b}]`, `["${a}", "${b}"]`]) {
      const e = parseSubgraph(
        `{ "affinities": [ 1.25, Infinity, NaN ], "areas": [3, 4, 5],
           "nodes": [ ${pair}, [\n${a},\n${b}\n], ${pair} ] }`,
      );
      expect([...e.from].map(String)).toEqual([a, a, a]);
      expect([...e.to].map(String)).toEqual([b, b, b]);
      expect([...e.affinity]).toEqual([1.25, Infinity, NaN]);
      expect([...e.area]).toEqual([3, 4, 5]);
    }
  });
  it("leaves long decimals alone", () => {
    expect(parseGraphJson("[0.0019550323486328125, -0.94970703125]")).toEqual([
      0.0019550323486328125, -0.94970703125,
    ]);
  });
  it("refuses arrays that do not match", () => {
    expect(() =>
      parseSubgraph('{"nodes": [["1","2"]], "affinities": [], "areas": [1]}'),
    ).toThrow();
  });
  it("asks for bounds in the graph's voxels", () => {
    expect(boundsParam([10, 20, 30], [128, 128, 48], [2, 2, 1])).toBe(
      "20-276_40-296_30-78",
    );
  });
  it("decodes the chunk of an L2 id", () => {
    const code = { bits: [10, 10, 10] as const, layerBits: 8 };
    const id = (2n << 56n) | (27n << 46n) | (4n << 36n) | (513n << 26n) | 77n;
    expect(chunkOfL2(String(id), code)).toBe("27,4,513");
  });
  it("lists the chunks a box overlaps", () => {
    const g = { size: [256, 256, 128], offset: [1024, 1536, 0] } as const;
    expect(chunksOfBox([1024, 1536, 0], [256, 256, 128], g)).toEqual(["0,0,0"]);
    expect(chunksOfBox([1270, 1540, 100], [128, 128, 48], g)).toEqual([
      "0,0,0",
      "0,0,1",
      "1,0,0",
      "1,0,1",
    ]);
    expect(chunkOrigin([1300, 1540, 130], g)).toEqual([1280, 1536, 128]);
  });
  it("only ever reads", async () => {
    const asked: [string, RequestInit | undefined][] = [];
    const g = splitGraph(
      {
        info: {},
        fetchGraph: async (path, init) => {
          asked.push([path, init]);
          return new Response(
            '{"edge_graph": [["1","2"]], "leaf_ids": ["3"], "nodes": [], "affinities": [], "areas": []}',
          );
        },
      },
      new AbortController().signal,
    );
    expect(await g.l2Edges("9")).toEqual([["1", "2"]]);
    expect(await g.supervoxels("8")).toEqual([3n]);
    await g.subgraph("9", "0-1_0-1_0-1");
    expect(asked.map(([p]) => p)).toEqual([
      "/node/9/lvl2_graph?int64_as_str=1",
      "/node/8/leaves?int64_as_str=1",
      "/node/9/subgraph?int64_as_str=1&bounds=0-1_0-1_0-1",
    ]);
    for (const [, init] of asked) expect(init?.method ?? "GET").toBe("GET");
  });
  it("holds no more requests open than it has slots", async () => {
    const slots = new Slots(2);
    let open = 0;
    let most = 0;
    await Promise.all(
      Array.from({ length: 9 }, (_, i) =>
        slots
          .run(async () => {
            most = Math.max(most, ++open);
            await new Promise((r) => setTimeout(r, 1));
            open--;
            if (i === 3) throw new Error("one fails");
          })
          .catch(() => {}),
      ),
    );
    expect(most).toBe(2);
    expect(open).toBe(0);
  });
});

describe("tiles", () => {
  it("takes the windows holding most of the node, later ones on a tie", () => {
    const shape = [256, 256, 128] as const;
    const lab = new Uint32Array(shape[0] * shape[1] * shape[2]);
    const at = (x: number, y: number, z: number) =>
      x + shape[0] * (y + shape[1] * z);
    // 40 voxels in one corner, 35 in the opposite one, 29 (too few) between.
    for (let i = 0; i < 40; ++i) lab[at(i, 0, 0)] = 1;
    for (let i = 0; i < 35; ++i) lab[at(255, 255, 127 - i)] = 2;
    for (let i = 0; i < 29; ++i) lab[at(150, 20, 60 + (i % 10))] = 3;
    const box: LabelVolume = {
      lab,
      shape,
      lo: [1000, 2000, 300],
      ids: [0n, 5n, 6n, 7n],
    };
    const got = tileOrigins(box, new Set([5n, 6n, 7n]), 6);
    expect(got).toEqual([
      [1000, 2000, 300],
      [1128, 2128, 380],
    ]);
    expect(tileOrigins(box, new Set([5n]), 6)).toEqual([[1000, 2000, 300]]);
    expect(tileOrigins(box, new Set([5n, 6n]), 1)).toHaveLength(1);
    // A voxel every tile of the middle holds: ties go to the larger origin.
    lab.fill(0);
    for (let i = 0; i < 40; ++i) lab[at(110, 110, 40 + (i % 5))] = 1;
    expect(tileOrigins(box, new Set([5n]), 6)).toEqual([]);
    for (let i = 0; i < 40; ++i) lab[at(100 + (i % 8), 110 + (i >> 3), 41)] = 1;
    expect(tileOrigins(box, new Set([5n]), 3)).toEqual([
      [1096, 2096, 336],
      [1096, 2096, 300],
      [1096, 2000, 336],
    ]);
  });
});

describe("the plan", () => {
  it("cuts a CPU run down only when it may", () => {
    expect(splitPlan(SPLIT_DEFAULTS, 400, true, true).nodes).toBe(30);
    expect(splitPlan(SPLIT_DEFAULTS, 12, true, true)).toMatchObject({
      nodes: 12,
      tiledNodes: 10,
    });
    expect(splitPlan(SPLIT_DEFAULTS, 400, false, true)).toMatchObject({
      nodes: SPLIT_CPU.nodes,
      tiles: 0,
    });
    expect(splitPlan(SPLIT_DEFAULTS, 400, false, false).nodes).toBe(30);
  });
  it("reuses a result only when it covers the plan with the same model", () => {
    const r: any = {
      params: {
        model_url: "u",
        model_precision: "f32",
        top_k: 30,
        cuts_per_window: 20,
        tiles_per_node: 6,
        tiled_nodes: 10,
        sites: 10,
      },
      counts: { nodes_scanned: 30, nodes_ranked: 400 },
      benchmark: { device: "webgpu" },
    };
    const ok = (change: object, url = "u", precision: "f32" | "f16" = "f32") =>
      splitSatisfies(r, { ...SPLIT_DEFAULTS, ...change }, url, precision);
    expect(ok({})).toBe(true);
    expect(ok({ nodes: 10 })).toBe(true);
    expect(ok({ nodes: 31 })).toBe(false);
    expect(ok({ tiles: 7 })).toBe(false);
    expect(ok({ cutsPerWindow: 21 })).toBe(false);
    expect(ok({}, "other")).toBe(false);
    expect(ok({}, "u", "f16")).toBe(false);
    r.counts.nodes_ranked = 30;
    expect(ok({ nodes: 60 })).toBe(true);
  });
});
