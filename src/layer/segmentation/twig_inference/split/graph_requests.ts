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
 * What the split run asks the chunkedgraph, with the layer's own login
 * (GraphAccess.fetchGraph), and nothing but reads.
 *
 * CAVE is easily overloaded, so at most CAVE_SLOTS requests are open at one
 * time. fetchGraph itself waits out 429 / 503 / 504.
 */

import type { GraphAccess } from "#src/layer/segmentation/twig_inference/pipeline.js";
import type {
  ChunkGrid,
  GraphEdges,
  Vec3,
} from "#src/layer/segmentation/twig_inference/split/region_graph.js";

export const CAVE_SLOTS = 3;

export class Slots {
  private free: number;
  private waiting: (() => void)[] = [];
  constructor(n: number) {
    this.free = n;
  }
  async run<T>(f: () => Promise<T>): Promise<T> {
    if (this.free > 0) this.free--;
    else await new Promise<void>((resolve) => this.waiting.push(resolve));
    try {
      return await f();
    } finally {
      const next = this.waiting.shift();
      if (next) next();
      else this.free++;
    }
  }
}

/**
 * JSON as the chunkedgraph writes it: 64-bit ids that may be bare numbers
 * (they become strings; a JS number would round them) and the bare words
 * Infinity and NaN (affinity of an edge that must never be cut).
 */
export function parseGraphJson(text: string): any {
  return JSON.parse(
    text
      .replace(/(^|[[,:\s])(\d{16,20})(?=[\],}\s]|$)/g, '$1"$2"')
      .replace(/-Infinity\b/g, "-1e999")
      .replace(/\bInfinity\b/g, "1e999")
      .replace(/\bNaN\b/g, "null"),
  );
}

/** A subgraph answer -> edge arrays. */
export function parseSubgraph(text: string): GraphEdges {
  const j = parseGraphJson(text);
  const nodes: unknown[] = j.nodes ?? [];
  const n = nodes.length;
  if ((j.affinities ?? []).length !== n || (j.areas ?? []).length !== n)
    throw new Error("subgraph: arrays of different lengths");
  const out: GraphEdges = {
    from: new BigUint64Array(n),
    to: new BigUint64Array(n),
    affinity: new Float64Array(n),
    area: new Float64Array(n),
  };
  const id = (v: unknown) => {
    // A number below 2^53 is exact; anything longer came as a string.
    if (typeof v === "string" || Number.isSafeInteger(v))
      return BigInt(v as string | number);
    throw new Error("subgraph: an id that is not exact");
  };
  nodes.forEach((pair, i) => {
    const [a, b] = pair as [unknown, unknown];
    out.from[i] = id(a);
    out.to[i] = id(b);
    const aff = j.affinities[i];
    out.affinity[i] = aff === null ? NaN : Number(aff);
    out.area[i] = Number(j.areas[i]);
  });
  return out;
}

/** "x0-x1_y0-y1_z0-z1" in the graph's own voxels, as caveclient sends it. */
export function boundsParam(lo: Vec3, shape: Vec3, factor: Vec3): string {
  return [0, 1, 2]
    .map(
      (d) =>
        `${Math.trunc(lo[d] * factor[d])}-${Math.trunc((lo[d] + shape[d]) * factor[d])}`,
    )
    .join("_");
}

/** Bits of a chunk coordinate in a layer 2 id, per axis. */
export interface ChunkCode {
  bits: Vec3;
  /** Graph layer bits at the top of an id. */
  layerBits: number;
}

/** The chunk of an L2 id, "x,y,z". */
export function chunkOfL2(id: string, code: ChunkCode): string {
  let v = BigInt(id);
  let shift = 64n - BigInt(code.layerBits);
  v &= (1n << shift) - 1n;
  const c: bigint[] = [];
  for (const b of code.bits) {
    shift -= BigInt(b);
    c.push((v >> shift) & ((1n << BigInt(b)) - 1n));
  }
  return c.join(",");
}

/** Chunks a box overlaps, as "x,y,z". */
export function chunksOfBox(lo: Vec3, shape: Vec3, g: ChunkGrid): string[] {
  const a = [0, 1, 2].map((d) => Math.floor((lo[d] - g.offset[d]) / g.size[d]));
  const b = [0, 1, 2].map((d) =>
    Math.floor((lo[d] + shape[d] - 1 - g.offset[d]) / g.size[d]),
  );
  const out: string[] = [];
  for (let x = a[0]; x <= b[0]; ++x)
    for (let y = a[1]; y <= b[1]; ++y)
      for (let z = a[2]; z <= b[2]; ++z) out.push(`${x},${y},${z}`);
  return out;
}

export interface SplitGraph {
  l2Edges(root: string): Promise<[string, string][]>;
  /** The supervoxels of one L2 node. */
  supervoxels(l2: string): Promise<bigint[]>;
  subgraph(root: string, bounds: string): Promise<GraphEdges>;
}

/** The chunkedgraph's answers, with the slots and an abort signal. */
export function splitGraph(g: GraphAccess, signal: AbortSignal): SplitGraph {
  const slots = new Slots(CAVE_SLOTS);
  const text = (path: string) =>
    slots.run(async () => {
      for (let attempt = 0; ; ++attempt) {
        signal.throwIfAborted();
        try {
          return await (await g.fetchGraph(path, { signal })).text();
        } catch (e) {
          if (signal.aborted || attempt >= 2) throw e;
          await new Promise((r) => setTimeout(r, 2000 * 2 ** attempt));
        }
      }
    });
  return {
    l2Edges: async (root) =>
      parseGraphJson(
        await text(`/node/${root}/lvl2_graph?int64_as_str=1`),
      ).edge_graph.map((e: unknown[]) => [String(e[0]), String(e[1])]),
    supervoxels: async (l2) =>
      (
        parseGraphJson(await text(`/node/${l2}/leaves?int64_as_str=1`))
          .leaf_ids ?? []
      ).map((v: string) => BigInt(v)),
    subgraph: async (root, bounds) =>
      parseSubgraph(
        await text(`/node/${root}/subgraph?int64_as_str=1&bounds=${bounds}`),
      ),
  };
}
