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
 * What the Twig panes ask of the segmentation layer they sit in: its data
 * source URLs, its CAVE server, and moving the view. Shared by the Twig
 * Capture and Twig Splitter tabs so there is one copy of each.
 */

import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";

/** Every data source URL on this layer. */
/**
 * A graph edit made from one of the Twig panes. The panes are tabs of one
 * layer, and an edit in one changes the roots the other shows: a split in the
 * Twig Splitter can move a Twig Capture row's contact onto a cut-off piece,
 * and a merge in Twig Capture retires the roots the Twig Splitter looked up.
 * Each pane dispatches its own edits on SegmentationUserLayer.twigEdits and
 * re-reads the graph on the other's.
 */
export interface TwigEdit {
  by: "capture" | "splitter";
  /** Roots the edit retired or made, when known. */
  roots: bigint[];
}

export function sourceUrls(layer: SegmentationUserLayer): string[] {
  return layer.dataSources.map((ds) => ds.spec?.url ?? "");
}

/**
 * The CAVE server this layer's graphene source talks to.
 *
 * A graphene source looks like
 *   graphene://middleauth+https://cave.fanc-fly.com/segmentation/...
 * so the first http(s) origin in any source is the CAVE deployment. Derived
 * rather than hardcoded because Aedes and BANC are different datastacks,
 * and a wrong server would write decisions into someone else's project.
 */
export function caveServer(layer: SegmentationUserLayer): string | undefined {
  for (const url of sourceUrls(layer)) {
    const m = /https?:\/\/[^/\s]+/.exec(url);
    if (m !== null) return m[0];
  }
  return undefined;
}

/**
 * nm -> voxels of a global coordinate space, starting from a copy of
 * `current` so dimensions past the third (time, channel) keep their value.
 * Undefined when the space is not a valid spatial one in metres.
 */
export function nmToGlobalPosition(
  space: {
    valid: boolean;
    rank: number;
    scales: ArrayLike<number>;
    units: ArrayLike<string>;
  },
  current: ArrayLike<number>,
  nm: readonly number[],
): Float32Array | undefined {
  const { rank, scales, units } = space;
  if (!space.valid || rank < 3) return undefined;
  const position = Float32Array.from(current);
  for (let i = 0; i < 3 && i < rank; ++i) {
    // scales are in canonical units (metres for space); the files are in nm.
    if (units[i] !== "m") return undefined;
    position[i] = (nm[i] * 1e-9) / scales[i];
  }
  return position;
}

/** nm -> voxels of the viewer's global coordinate space. */
export function nmToPosition(
  layer: SegmentationUserLayer,
  nm: readonly number[],
): Float32Array | undefined {
  const { root } = layer.manager;
  return nmToGlobalPosition(
    root.coordinateSpace.value,
    root.globalPosition.value,
    nm,
  );
}

/**
 * Move the view to a point given in nm. False when the viewer's coordinate
 * space is not in metres, so the caller can say why nothing moved.
 */
export function flyToNm(
  layer: SegmentationUserLayer,
  nm: readonly number[],
): boolean {
  const position = nmToPosition(layer, nm);
  if (position === undefined) return false;
  // The setter is a no-op if the rank disagrees, so write through
  // globalPosition and dispatch, as setLayerPosition does.
  const { globalPosition } = layer.manager.root;
  globalPosition.value.set(position);
  globalPosition.changed.dispatch();
  return true;
}

/**
 * Show exactly these roots, replacing whatever was displayed.
 *
 * Both sets are cleared, not just the visible one: selectedSegments is what
 * keeps a segment in the visible set. Each root is selected before it is
 * made visible, the order the segment list itself uses.
 *
 * The ids must be roots as of NOW; nothing is looked up here. A caller with
 * ids from a result file resolves them through a supervoxel first.
 */
export function showOnly(layer: SegmentationUserLayer, roots: bigint[]) {
  const group = layer.displayState.segmentationGroupState.value;
  group.visibleSegments.clear();
  group.selectedSegments.clear();
  for (const root of roots) {
    group.selectedSegments.add(root);
    group.visibleSegments.set(root, true);
  }
}
