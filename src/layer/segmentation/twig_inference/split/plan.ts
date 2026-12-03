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
 * How much of a neuron a split run looks at, what that costs, and whether a
 * result already made covers it.
 */

import type { LocalSplitJson } from "#src/layer/segmentation/twig_local_results.js";

export interface SplitScan {
  /** L2 nodes scanned, best first. */
  nodes: number;
  /** Cuts scored per window. */
  cutsPerWindow: number;
  /** Windows tiled over a node's chunk, for the first `tiledNodes` nodes. */
  tiles: number;
  tiledNodes: number;
  /** Sites kept in the result. */
  sites: number;
}

/**
 * The scan the model was evaluated with (twigcapture docs/splitter/phase3.md:
 * 240 held-out objects at 30 nodes, 20 cuts, 6 tiles at 10 nodes).
 */
export const SPLIT_DEFAULTS: SplitScan = {
  nodes: 30,
  cutsPerWindow: 20,
  tiles: 6,
  tiledNodes: 10,
  sites: 10,
};

/** Two patches a cut at about 3 s each: at most 25 cuts, a few minutes. */
export const SPLIT_CPU: SplitScan = {
  nodes: 5,
  cutsPerWindow: 5,
  tiles: 0,
  tiledNodes: 0,
  sites: 10,
};

/** Shown in the pane. The figure is phase3.md's fixed evaluation. */
export const SPLIT_EXPERIMENTAL =
  "The split model is EXPERIMENTAL. On held-out test objects the true cut " +
  "was in its top 5 for 18% of objects: 43 of 240.";

/** Estimates (SPLITTER_BROWSER.md, Cost); no browser run is timed yet. */
const SECONDS_PER_NODE_GPU = 6;
const SECONDS_PER_CUT_CPU = 6;
const SECONDS_TO_START = 15;

export function splitPlan(
  wanted: SplitScan,
  l2: number | undefined,
  gpu: boolean,
  auto: boolean,
): SplitScan & { minutes: number } {
  const scan = auto && !gpu ? SPLIT_CPU : wanted;
  const nodes = Math.min(scan.nodes, l2 ?? scan.nodes);
  const tiledNodes = Math.min(scan.tiledNodes, nodes);
  const seconds = gpu
    ? nodes * SECONDS_PER_NODE_GPU
    : (nodes + tiledNodes * scan.tiles) *
      scan.cutsPerWindow *
      SECONDS_PER_CUT_CPU;
  return {
    ...scan,
    nodes,
    tiledNodes,
    minutes: (SECONDS_TO_START + seconds) / 60,
  };
}

/** Did this result look at least as far, with the same model? */
export function splitSatisfies(
  r: LocalSplitJson,
  plan: SplitScan,
  modelUrl: string,
  precision: "f32" | "f16",
): boolean {
  const p = r.params;
  const nodes = (r.counts as any)?.nodes_scanned ?? 0;
  const ranked = (r.counts as any)?.nodes_ranked ?? Infinity;
  return (
    p.model_url === modelUrl &&
    ((r.benchmark as any)?.device !== "webgpu" ||
      (p.model_precision ?? "f32") === precision) &&
    (p.top_k >= plan.nodes || nodes >= ranked) &&
    p.cuts_per_window >= plan.cutsPerWindow &&
    (plan.tiles === 0 ||
      plan.tiledNodes === 0 ||
      (p.tiles_per_node >= plan.tiles &&
        (p.tiled_nodes >= plan.tiledNodes || p.tiled_nodes >= ranked))) &&
    p.sites >= plan.sites
  );
}
