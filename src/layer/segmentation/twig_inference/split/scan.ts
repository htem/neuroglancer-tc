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
 * The scan of one ranked L2 node: its centred window and the tiles of its
 * chunk, each giving its best cuts as patches (twigcapture
 * scripts/splitter/suggest.py scan / one_window).
 */

import type { PhaseTimer } from "#src/layer/segmentation/twig_inference/pipeline.js";
import type { Cut } from "#src/layer/segmentation/twig_inference/split/cuts.js";
import {
  sideLabels,
  treeCuts,
} from "#src/layer/segmentation/twig_inference/split/cuts.js";
import type { SplitGraph } from "#src/layer/segmentation/twig_inference/split/graph_requests.js";
import {
  boundsParam,
  chunksOfBox,
} from "#src/layer/segmentation/twig_inference/split/graph_requests.js";
import type {
  ChunkGrid,
  GraphEdges,
  LabelVolume,
  Vec3,
} from "#src/layer/segmentation/twig_inference/split/region_graph.js";
import {
  crop,
  pairStrengths,
  regionGraph,
} from "#src/layer/segmentation/twig_inference/split/region_graph.js";
import type { MaskPatch } from "#src/layer/segmentation/twig_inference/split/sites.js";
import {
  maskPatch,
  siteKey,
  siteSides,
} from "#src/layer/segmentation/twig_inference/split/sites.js";
import {
  INNER,
  WINDOW,
  centredWindow,
  chunkOrigin,
  tileOrigins,
} from "#src/layer/segmentation/twig_inference/split/windows.js";
import type { SplitSide } from "#src/layer/segmentation/twig_splitter_result.js";

/** Smallest side of a cut, in voxels inside the window. */
export const MIN_VOX = 50;

/** A cut with everything its score and its result entry need but the EM. */
export interface CutPatch {
  id: string;
  cut: Cut;
  /** Rank in its window, 0 the best, and how many cuts the window had. */
  genRank: number;
  nCand: number;
  patch: MaskPatch;
  centreNm: [number, number, number];
  side_a: SplitSide;
  side_b: SplitSide;
}

export interface WindowOutcome {
  cuts: CutPatch[];
  nCand: number;
  failed?: string;
}

export interface ScanContext {
  root: string;
  graph: SplitGraph;
  grid: ChunkGrid;
  svRes: Vec3;
  /** Supervoxel voxels per graph voxel is 1 / this, per axis. */
  graphFactor: Vec3;
  /** The neuron's L2 nodes by chunk, "x,y,z". */
  l2ByChunk: ReadonlyMap<string, readonly string[]>;
  cutout(lo: Vec3, shape: Vec3): Promise<LabelVolume>;
  /** Can the EM patch centred at this window voxel be read whole? */
  emInside(centreNm: readonly number[]): boolean;
  timer: PhaseTimer;
  check(): void;
}

interface Box {
  vol: LabelVolume;
  object: Set<bigint>;
  edges: GraphEdges;
}

async function fetchBox(c: ScanContext, lo: Vec3, shape: Vec3): Promise<Box> {
  const nodes = chunksOfBox(lo, shape, c.grid).flatMap(
    (k) => c.l2ByChunk.get(k) ?? [],
  );
  const [vol, leaves, edges] = await Promise.all([
    c.timer.time("seg_fetch", () => c.cutout(lo, shape)),
    c.timer.time("leaves_lookup", () =>
      Promise.all(nodes.map((n) => c.graph.supervoxels(n))),
    ),
    c.timer.time("graph_fetch", () =>
      c.graph.subgraph(c.root, boundsParam(lo, shape, c.graphFactor)),
    ),
  ]);
  c.check();
  return { vol, object: new Set(leaves.flat()), edges };
}

/** The best cuts of one window; `seen` are the node's cuts so far. */
export function windowCuts(
  c: Pick<ScanContext, "svRes" | "grid" | "emInside" | "timer">,
  win: LabelVolume,
  object: ReadonlySet<bigint>,
  edges: GraphEdges,
  perWindow: number,
  seen: Set<string>,
): WindowOutcome {
  const rag = c.timer.sync("rag", () =>
    regionGraph(win, object, c.svRes, c.grid),
  );
  if (rag.ids.length < 2) return { cuts: [], nCand: 0 };
  return c.timer.sync("candidates", () => {
    const C = treeCuts(rag, pairStrengths(rag, edges), {
      minVox: MIN_VOX,
      inner: INNER,
    });
    const out: CutPatch[] = [];
    for (let i = 0; i < Math.min(perWindow, C.cuts.length); ++i) {
      const cut = C.cuts[i];
      const id = siteKey(rag, cut);
      if (seen.has(id)) continue;
      const { S, R } = sideLabels(C, cut);
      const patch = maskPatch(rag, S, R);
      if (typeof patch === "string") continue;
      const centreNm = patch.centre.map(
        (v, d) => (win.lo[d] + v) * c.svRes[d],
      ) as [number, number, number];
      if (!c.emInside(centreNm)) continue;
      const sides = siteSides(rag, C, cut, win.lo, c.svRes);
      if (sides === undefined) continue;
      seen.add(id);
      out.push({
        id,
        cut,
        genRank: i,
        nCand: C.cuts.length,
        patch,
        centreNm,
        ...sides,
      });
    }
    return { cuts: out, nCand: C.cuts.length };
  });
}

/**
 * One node: a centred window always, then up to `tiles` windows over its
 * chunk. A window that fails is reported as failed, never as one without
 * cuts; an abort is passed on.
 */
export async function scanNode(
  c: ScanContext,
  l2: string,
  centre: Vec3,
  perWindow: number,
  tiles: number,
): Promise<WindowOutcome[]> {
  const seen = new Set<string>();
  const out: WindowOutcome[] = [];
  const unit = async (f: () => Promise<LabelVolume[]>, box: () => Box) => {
    try {
      for (const win of await f()) {
        // One window at a time, the page drawing in between.
        await new Promise((r) => setTimeout(r, 0));
        c.check();
        const b = box();
        out.push(windowCuts(c, win, b.object, b.edges, perWindow, seen));
      }
    } catch (e) {
      if ((e as any)?.name === "AbortError") throw e;
      c.check();
      out.push({
        cuts: [],
        nCand: 0,
        failed: String((e as any)?.message ?? e).slice(0, 160),
      });
    }
  };
  let box: Box | undefined;
  await unit(
    async () => {
      box = await fetchBox(c, centredWindow(centre), WINDOW);
      return [box.vol];
    },
    () => box!,
  );
  if (tiles > 0)
    await unit(
      async () => {
        const lo = chunkOrigin(centre, c.grid);
        const b = await fetchBox(c, lo, c.grid.size);
        box = b;
        const node = new Set(await c.graph.supervoxels(l2));
        const at = c.timer.sync("tiling", () =>
          tileOrigins(b.vol, node, tiles),
        );
        return at.map((o) => crop(b.vol, o, WINDOW));
      },
      () => box!,
    );
  return out;
}
