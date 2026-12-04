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

// A whole split run over a small made-up neuron, with the model, the EM and
// the chunkedgraph replaced: what is asked for, what happens to a window
// that fails, to a cut two windows propose, and to a stopped run.

import { describe, expect, it, vi } from "vitest";
import { TWIG_DATASETS } from "#src/layer/segmentation/twig_inference/datasets.js";
import { runTwigSplitter } from "#src/layer/segmentation/twig_inference/split/run.js";
import { parseSplitResultObject } from "#src/layer/segmentation/twig_splitter_result.js";

const dataset = TWIG_DATASETS.find((d) => d.key === "aedes")!;
const OFFSET = [1024, 1536, 0];
const BIG = 1n << 60n;
/** Two blocks side by side along x, each of two supervoxels along z. */
const SVS = [0n, BIG + 1n, BIG + 2n, BIG + 3n, BIG + 4n];
const C = [1152, 1664, 64];

function labelAt(x: number, y: number, z: number) {
  const [dx, dy, dz] = [x - C[0], y - C[1], z - C[2]];
  if (Math.abs(dx) > 20 || Math.abs(dy) > 20 || Math.abs(dz) > 10) return 0;
  return (dx < 0 ? 1 : 2) + (dz < 0 ? 0 : 2);
}

function l2Id(n: bigint) {
  // Layer 2, chunk (0, 0, 0): 256 x 256 x 128 from the offset.
  return String((2n << 56n) | n);
}
const NODES = [l2Id(1n), l2Id(2n), l2Id(3n)];

function world(options: { failSubgraphs?: boolean } = {}) {
  const paths: string[] = [];
  const access = {
    info: { app: { l2CacheUrl: "https://l2", table: "t" } },
    fetchGraph: async (path: string, init?: RequestInit) => {
      paths.push(path);
      expect(path).not.toMatch(/split|merge|undo|redo/);
      if (path.includes("/subgraph")) {
        if (options.failSubgraphs) throw new Error("HTTP 500");
        const e = (a: number, b: number) => [String(SVS[a]), String(SVS[b])];
        return new Response(
          JSON.stringify({
            nodes: [e(1, 2), e(1, 3), e(2, 4), e(3, 4)],
            affinities: [1, 50, 60, 2],
            areas: [100, 100, 100, 100],
          }),
        );
      }
      if (path.includes("/lvl2_graph"))
        return new Response(
          JSON.stringify({
            edge_graph: [
              [NODES[0], NODES[1]],
              [NODES[1], NODES[2]],
            ],
          }),
        );
      if (path.startsWith("https://l2")) {
        expect(init?.method).toBe("POST");
        const at = C.map((v, d) => v * dataset.supervoxelResolution[d]);
        const row = (dx: number) => ({
          size_nm3: "1000000",
          area_nm2: 50000,
          max_dt_nm: 100 + dx,
          mean_dt_nm: 40,
          rep_coord_nm: [at[0] + dx * 32, at[1], at[2]],
          pca_val: [3, 2, 1],
          pca: [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
          ],
          chunk_intersect_count: [
            [0, 0, 0],
            [0, 0, 0],
          ],
        });
        // The third node is not in the cache: it is never scanned.
        return new Response(
          JSON.stringify({ [NODES[0]]: row(0), [NODES[1]]: row(4) }),
        );
      }
      if (path.includes("stop_layer=2"))
        return new Response(JSON.stringify({ leaf_ids: NODES }));
      const node = /\/node\/(\d+)\/leaves/.exec(path)![1];
      return new Response(
        JSON.stringify({
          leaf_ids: node === NODES[0] ? SVS.slice(1).map(String) : [],
        }),
      );
    },
  };
  const cutout = async (lo: readonly number[], s: readonly number[]) => {
    const out = new Uint32Array(s[0] * s[1] * s[2]);
    for (let z = 0, i = 0; z < s[2]; ++z)
      for (let y = 0; y < s[1]; ++y)
        for (let x = 0; x < s[0]; ++x, ++i)
          out[i] = labelAt(lo[0] + x, lo[1] + y, lo[2] + z);
    return out;
  };
  const ctx: any = {
    dataset,
    sv: {
      init: async () => {},
      resetIds: vi.fn(),
      scale: { voxel_offset: OFFSET },
      idTable: { ids: SVS },
      cutout,
    },
    em: {
      init: async () => {},
      scale: { voxel_offset: [0, 0, 0], size: [1e6, 1e6, 1e6] },
      cutout: async () => new Uint8Array(128 * 128 * 18).fill(128),
      prefetch: vi.fn(),
    },
  };
  let scored = 0;
  const model: any = {
    backend: "webgpu",
    precision: "f32",
    runtime: "test",
    logitsPacked: async (p: Uint8Array[]) => {
      scored += p.length;
      // The cut between the two blocks is the split: p(keep) low.
      return Float32Array.from(p.flatMap(() => [1, 0]));
    },
  };
  const tree = { kind: "hgb" as const, baseline: 0, trees: [] };
  const files: any = {
    stageA: { ...tree, n_features: 18, name: "a", sha256: "s" },
    fusion: {
      name: "m",
      checkpoint_sha256: "c",
      head_sha256: "h",
      feats: new Array(10).fill("x"),
      mean: new Array(10).fill(0),
      std: new Array(10).fill(1),
      mean_aff_fill: 0,
      boost: [],
      layers: [
        { w: [new Array(10).fill(0), new Array(10).fill(0)], b: [0, 0] },
      ],
    },
  };
  return { access, ctx, model, files, paths, scored: () => scored };
}

const OPTS = {
  nodes: 30,
  cutsPerWindow: 20,
  tiles: 2,
  tiledNodes: 1,
  sites: 10,
  modelUrl: "https://x/split.onnx",
};
const ROOT = "648518347598210451";

describe("runTwigSplitter", () => {
  it("makes a result the Twig Splitter tab reads", async () => {
    const w = world();
    const progress: string[] = [];
    const r = await runTwigSplitter(
      ROOT,
      w.access as any,
      w.ctx,
      w.model,
      w.files,
      { ...OPTS, requestedRoot: "648518347598210000" },
      (p) => progress.push(p.phase),
      new AbortController().signal,
    );
    const parsed = parseSplitResultObject(r.name, r);
    expect(parsed.dropped).toEqual({ count: 0, reasons: [] });
    expect(parsed.dataset).toBe("wclee_aedes_brain");
    expect(parsed.root_id).toBe(ROOT);
    expect(parsed.root_was_resolved).toBe(true);
    expect(r.partial).toBeUndefined();
    // A tree of 4 supervoxels: 3 cuts, proposed by every window, kept once.
    expect(parsed.sites.length).toBe(3);
    expect(new Set(parsed.sites.map((s) => s.id)).size).toBe(3);
    expect(parsed.counts).toMatchObject({
      l2_nodes: 3,
      nodes_ranked: 2,
      nodes_scanned: 2,
      windows: 4,
      windows_failed: 0,
      cuts_scored: 3,
      sites: 3,
    });
    const split = 1 / (1 + Math.exp(-1));
    for (const s of parsed.sites) {
      expect(s.score).toBeCloseTo(split, 3);
      expect(s.p_merge_orders).toHaveLength(2);
      expect(s.l2_id === NODES[0] || s.l2_id === NODES[1]).toBe(true);
    }
    // The weakest interface is the one between the blocks (x = C).
    const best = parsed.sites.find((s) => s.gen_rank === 1)!;
    expect(best.center_nm[0]).toBe(C[0] * 32);
    const sides = [best.side_a, best.side_b].map((s) => [
      s.point,
      ...s.extra_points,
    ]);
    expect(sides.map((s) => s.length)).toEqual([2, 2]);
    expect(progress.at(-1)).toBe("split: scanning nodes");
    // Leaves of each of the neuron's L2 nodes in the chunk, asked for once.
    const leaves = w.paths.filter(
      (p) => p.includes("/leaves") && !p.includes("stop_layer"),
    );
    expect(new Set(leaves).size).toBe(leaves.length);
  });

  it("counts windows that fail, and still finishes", async () => {
    vi.useFakeTimers();
    try {
      const w = world({ failSubgraphs: true });
      const run = runTwigSplitter(
        ROOT,
        w.access as any,
        w.ctx,
        w.model,
        w.files,
        OPTS,
        () => {},
        new AbortController().signal,
      );
      await vi.advanceTimersByTimeAsync(60000);
      const r = await run;
      expect(r.sites).toEqual([]);
      expect(r.counts).toMatchObject({ windows: 3, windows_failed: 3 });
      expect((r.benchmark as any).failures).toEqual({ "HTTP 500": 3 });
    } finally {
      vi.useRealTimers();
    }
  });

  it("stops when asked, and a model failure fails the run", async () => {
    const abort = new AbortController();
    const w = world();
    const score = w.model.logitsPacked;
    w.model.logitsPacked = async (p: Uint8Array[]) => {
      abort.abort();
      return score(p);
    };
    await expect(
      runTwigSplitter(
        ROOT,
        w.access as any,
        w.ctx,
        w.model,
        w.files,
        OPTS,
        () => {},
        abort.signal,
      ),
    ).rejects.toMatchObject({ name: "AbortError" });
    const v = world();
    v.model.logitsPacked = async () => {
      throw new Error("device lost");
    };
    await expect(
      runTwigSplitter(
        ROOT,
        v.access as any,
        v.ctx,
        v.model,
        v.files,
        OPTS,
        () => {},
        new AbortController().signal,
      ),
    ).rejects.toThrow("device lost");
  });

  it("fails, and does not hang, when the scan is waiting on a scorer that died", async () => {
    const w = world();
    w.ctx.em.cutout = async () => {
      throw new Error("connection dropped");
    };
    await expect(
      runTwigSplitter(
        ROOT,
        w.access as any,
        w.ctx,
        w.model,
        w.files,
        { ...OPTS, maxWaiting: 0 },
        () => {},
        new AbortController().signal,
      ),
    ).rejects.toThrow("connection dropped");
  }, 4000);

  it("refuses a dataset whose chunk grid does not fit its ids", async () => {
    const w = world();
    w.ctx.dataset = { ...dataset, graphChunk: [128, 128, 32] };
    await expect(
      runTwigSplitter(
        ROOT,
        w.access as any,
        w.ctx,
        w.model,
        w.files,
        OPTS,
        () => {},
        new AbortController().signal,
      ),
    ).rejects.toThrow(/graphChunk/);
  });
});
