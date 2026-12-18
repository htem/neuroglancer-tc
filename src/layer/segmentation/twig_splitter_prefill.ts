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
 * Twig Splitter: what goes into the multicut tool for a site, and what a
 * finished multicut means for the site that was armed. Pure functions, so
 * both rules are tested without a chunkedgraph.
 *
 * Also the structural view of graphene's multicut state that the splitter
 * uses. Structural, not imported: datasource/graphene/frontend.ts imports
 * the segmentation layer, so importing it from here would be circular, and
 * a non-graphene layer simply will not have these members.
 *
 * SIDE A IS RED AND GOES TO `sinks`; SIDE B IS BLUE AND GOES TO `sources`.
 * Fixed here. The server's own naming is the other way round (the tool
 * sends its sinks under the key "sources") and does not matter, because a
 * cut is symmetric.
 */

import type { SplitSite } from "#src/layer/segmentation/twig_splitter_result.js";

/** A multicut point: graphene's SegmentSelection. */
export interface MulticutPoint {
  /** The SUPERVOXEL. A point whose segmentId is its root is not coloured. */
  segmentId: bigint;
  rootId: bigint;
  /** In the graph layer's coordinates, NOT nm; scaled to nm at submit. */
  position: Float32Array;
}

interface MulticutPointSet {
  readonly size: number;
  add(point: MulticutPoint): unknown;
  [Symbol.iterator](): Iterator<MulticutPoint>;
}

/** graphene's MulticutState, as far as the splitter touches it. */
export interface MulticutStateLike {
  focusSegment: { value: bigint | undefined };
  sinks: MulticutPointSet;
  sources: MulticutPointSet;
  reset(): void;
  /** Fires on every change to the focus or the points. */
  changed?: { add(handler: () => void): () => unknown };
}

/** The payload of GrapheneState.multicutCompleted. */
export interface MulticutCompletionLike {
  oldRoot: bigint;
  newRoots: bigint[];
  operationId: string | undefined;
  /** The points that were submitted, copied before the state was cleared. */
  sinks?: readonly { segmentId: bigint }[];
  sources?: readonly { segmentId: bigint }[];
}

export interface GrapheneStateLike {
  multicutState?: MulticutStateLike;
  multicutCompleted?: {
    add(handler: (completion: MulticutCompletionLike) => void): () => unknown;
  };
  /**
   * True while a submitted multicut waits for the server. The points in the
   * state are then the ones its completion will be about, so nothing may
   * replace or clear them.
   */
  multicutSubmitting?: {
    value: boolean;
    changed: { add(handler: () => void): () => unknown };
  };
}

/** graphene's GrapheneGraphSource, as far as the splitter touches it. */
export interface SplitterGraph {
  getRoot?(id: bigint): Promise<bigint>;
  /** getRoot without its status messages: see GrapheneGraphSource. */
  getRootQuiet?(id: bigint): Promise<bigint>;
  /** Authenticated chunkedgraph request (GrapheneGraphSource.fetchGraph). */
  fetchGraph?(path: string, init?: RequestInit): Promise<Response>;
  graphServer?: {
    undoOperation(
      operationId: string,
      signal?: AbortSignal,
    ): Promise<{ newRoots: bigint[]; operationId: string | undefined }>;
  };
  state?: GrapheneStateLike;
}

/** graphene's GraphConnection, as far as the splitter touches it. */
export interface SplitterConnection {
  state?: GrapheneStateLike;
  segmentsState?: { timestamp?: { value: number | undefined } };
  annotationToNanometers?(): ArrayLike<number> | undefined;
  /** Submits the points in the multicut tool; true when a cut was made. */
  submitMulticut?(
    annotationToNanometers: ArrayLike<number>,
    signal?: AbortSignal,
    silent?: boolean,
  ): Promise<boolean>;
}

/** The site whose points this session put into the multicut tool. */
export interface ArmedSite {
  /** Result file stem. */
  src: string;
  /** Site id within that file. */
  site: string;
  /** The root both sides were on when the points were placed. */
  root: bigint;
  /** The representative supervoxel of side A, and of side B. */
  svA: bigint;
  svB: bigint;
}

export interface PlannedPoint {
  sv: bigint;
  position: Float32Array;
}

export type PrefillPlan =
  | {
      kind: "prefill";
      /** Today's root of both sides: the multicut's focus segment. */
      root: bigint;
      /** Side A, red. */
      sinks: PlannedPoint[];
      /** Side B, blue. */
      sources: PlannedPoint[];
      /** Extra points left out: on another root, repeated, or unresolved. */
      dropped: number;
    }
  /** The two sides are already on different roots: nothing to cut. */
  | { kind: "separated"; rootA: bigint; rootB: bigint }
  /** A representative supervoxel's root could not be looked up. */
  | { kind: "unresolved" }
  /** The graph layer's scale is unusable, so points cannot be placed. */
  | { kind: "no-scale" };

/**
 * The supervoxels whose root a site needs: the two representative points
 * first, then every extra point. At most 2 + 2 * 8.
 */
export function siteSupervoxels(site: SplitSite): string[] {
  return [
    site.side_a.point.supervoxel_id,
    site.side_b.point.supervoxel_id,
    ...site.side_a.extra_points.map((p) => p.supervoxel_id),
    ...site.side_b.extra_points.map((p) => p.supervoxel_id),
  ];
}

/**
 * Build the multicut points for a site.
 *
 * @param roots today's root of each supervoxel, by id; a supervoxel whose
 *   lookup failed is absent.
 * @param annotationToNanometers the graph layer's scale, per axis. Each
 *   position is DIVIDED by it: the multicut state holds layer coordinates
 *   and multiplies by this scale at submit, so nm placed here directly
 *   would be scaled twice.
 *
 * The two representative points decide: on different roots the site is
 * already separated, and nothing is planned. Otherwise an extra point is
 * kept only if it is on that same root and its supervoxel is not already
 * used on either side (the tool's own check for both is bypassed when
 * points are added directly, so it is applied here).
 */
export function planPrefill(
  site: SplitSite,
  roots: ReadonlyMap<string, bigint>,
  annotationToNanometers: ArrayLike<number> | undefined,
): PrefillPlan {
  const rootA = roots.get(site.side_a.point.supervoxel_id);
  const rootB = roots.get(site.side_b.point.supervoxel_id);
  if (rootA === undefined || rootB === undefined) return { kind: "unresolved" };
  if (rootA !== rootB) return { kind: "separated", rootA, rootB };
  const scale = annotationToNanometers;
  if (scale === undefined || scale.length < 3) return { kind: "no-scale" };
  for (let i = 0; i < 3; ++i) {
    if (!Number.isFinite(scale[i]) || scale[i] <= 0)
      return { kind: "no-scale" };
  }
  const used = new Set<string>();
  let dropped = 0;
  const points = (side: SplitSite["side_a"]): PlannedPoint[] => {
    const out: PlannedPoint[] = [];
    for (const p of [side.point, ...side.extra_points]) {
      if (roots.get(p.supervoxel_id) !== rootA || used.has(p.supervoxel_id)) {
        dropped++;
        continue;
      }
      used.add(p.supervoxel_id);
      out.push({
        sv: BigInt(p.supervoxel_id),
        position: Float32Array.of(
          p.coordinate_nm[0] / scale[0],
          p.coordinate_nm[1] / scale[1],
          p.coordinate_nm[2] / scale[2],
        ),
      });
    }
    return out;
  };
  const sinks = points(site.side_a);
  const sources = points(site.side_b);
  // The representative points are distinct and on rootA, so both lists
  // start with theirs; this guards the invariant rather than a real case.
  if (sinks.length === 0 || sources.length === 0) return { kind: "unresolved" };
  return { kind: "prefill", root: rootA, sinks, sources, dropped };
}

/** Every supervoxel the file lists for a side, the points' own included. */
export function listedSupervoxels(side: SplitSite["side_a"]): string[] {
  return [
    ...new Set([
      side.point.supervoxel_id,
      ...side.extra_points.map((p) => p.supervoxel_id),
      ...side.supervoxel_ids,
    ]),
  ];
}

/**
 * The plan with every supervoxel of both sides labelled (wholeSides).
 *
 * The server refuses a cut whose piece holds labelled supervoxels only, unless
 * all their neighbours are labelled too (PyChunkedGraph, IsolatingCutException).
 * With a few points a side that is what a small fragment comes to, although
 * the cut is the one suggested. These supervoxels have no position here; their
 * side's point stands in, which the server uses for the bounding box only.
 */
export function widenPlan(
  plan: Extract<PrefillPlan, { kind: "prefill" }>,
  sides: { a: readonly bigint[]; b: readonly bigint[] },
): Extract<PrefillPlan, { kind: "prefill" }> {
  const taken = new Set([...plan.sinks, ...plan.sources].map((p) => p.sv));
  const widen = (svs: readonly bigint[], points: PlannedPoint[]) => {
    const out = [...points];
    for (const sv of svs) {
      if (taken.has(sv)) continue;
      taken.add(sv);
      out.push({ sv, position: Float32Array.from(points[0].position) });
    }
    return out;
  };
  return {
    ...plan,
    sinks: widen(sides.a, plan.sinks),
    sources: widen(sides.b, plan.sources),
  };
}

/**
 * Put a plan into the multicut state. The order matters:
 *
 *   reset() empties both point sets, which makes the state drop its focus
 *   segment, so the focus is set AFTER it and BEFORE the first point (an
 *   empty state with a focus is cleared again on the next change).
 *
 * The caller has already made the root the only visible segment, between
 * its own reset() and this call, so graphene's "can't hide the active
 * multicut segment" guard never fires.
 *
 * Returns the point objects placed, which is how the session later tells
 * its own pre-fill from points a reviewer placed by hand (holdsPrefill).
 */
export function applyPrefill(
  state: MulticutStateLike,
  plan: Extract<PrefillPlan, { kind: "prefill" }>,
): Set<MulticutPoint> {
  const placed = new Set<MulticutPoint>();
  const point = (p: PlannedPoint): MulticutPoint => {
    const made = { segmentId: p.sv, rootId: plan.root, position: p.position };
    placed.add(made);
    return made;
  };
  state.reset();
  state.focusSegment.value = plan.root;
  for (const p of plan.sinks) state.sinks.add(point(p));
  for (const p of plan.sources) state.sources.add(point(p));
  return placed;
}

/**
 * Is everything in the multicut state this session's own pre-fill?
 *
 * By IDENTITY of the point objects that were placed, not by root: graphene
 * retargets placed points to a new root in place when an edit elsewhere
 * replaces the focus root, and those are still ours. A point the reviewer
 * added by hand is not in `placed`, so a state holding one is theirs and is
 * never wiped. An empty state holds nothing of ours.
 */
export function holdsPrefill(
  state: MulticutStateLike | undefined,
  placed: ReadonlySet<MulticutPoint> | undefined,
): boolean {
  if (state === undefined || placed === undefined) return false;
  let n = 0;
  for (const set of [state.sinks, state.sources]) {
    for (const point of set) {
      if (!placed.has(point)) return false;
      n++;
    }
  }
  return n > 0;
}

/**
 * Does the multicut state hold any point? A focus segment without points is
 * not a cut in progress: one can be left over, or restored from a link, and
 * shows nothing in the tool.
 */
export function multicutInUse(state: MulticutStateLike): boolean {
  return state.sinks.size > 0 || state.sources.size > 0;
}

/**
 * Is every point in the state on a supervoxel of one suggested site? Then they
 * are a pre-fill placed before a reload: points are saved in the link, and the
 * session that placed them is gone. A point placed by hand elsewhere makes
 * this false.
 */
export function isLeftoverPrefill(
  state: MulticutStateLike,
  sites: readonly SplitSite[],
): boolean {
  const points = [...state.sinks, ...state.sources];
  return (
    points.length > 0 &&
    sites.some((site) => {
      const svs = new Set(siteSupervoxels(site));
      return points.every((p) => svs.has(String(p.segmentId)));
    })
  );
}

export type SplitOutcome =
  /** Not about the armed site: none armed, or another cell was cut. */
  | { kind: "ignore" }
  /** THIS cut put the armed site's two sides on different roots. */
  | { kind: "executed"; cell: bigint; operationId: string | undefined }
  /** The armed cell was cut, but its two sides are still together. */
  | { kind: "elsewhere" }
  /**
   * The two sides are on different roots, but not both on roots this cut
   * made: they were apart before it, by an edit this tab had not seen.
   */
  | { kind: "apart-before" }
  /** The armed cell was cut and a side's root could not be read. */
  | { kind: "unknown" };

/**
 * Is a finished multicut about the armed site?
 *
 * Yes when it cut the root the site was armed on. Also yes when the root
 * has changed since (an edit elsewhere on the cell makes graphene retarget
 * the placed points to the new root) but the submitted points still include
 * both of the site's representative supervoxels: that is this session's
 * pre-fill, under the cell's newer root.
 */
export function completionConcerns(
  armed: ArmedSite | undefined,
  completion: Pick<MulticutCompletionLike, "oldRoot" | "sinks" | "sources">,
): armed is ArmedSite {
  if (armed === undefined) return false;
  if (completion.oldRoot === armed.root) return true;
  const submitted = new Set<bigint>();
  for (const p of completion.sinks ?? []) submitted.add(p.segmentId);
  for (const p of completion.sources ?? []) submitted.add(p.segmentId);
  return submitted.has(armed.svA) && submitted.has(armed.svB);
}

/**
 * What a finished multicut means for the armed site.
 *
 * `rootA` / `rootB` are today's roots of the armed site's two
 * representative supervoxels, looked up AFTER the cut; undefined when a
 * lookup failed. Recording follows from this alone: split_executed is
 * written only for "executed", with the cell as it was BEFORE the cut.
 *
 * "Executed" needs more than two different roots: BOTH must be among the
 * roots this operation created. That is exactly the statement that this
 * operation separated the two sides, and it is what entitles the row to the
 * operation's id. Sides that were already apart (cut in another tab, or by
 * another proofreader, while this tab still showed the old root) end on at
 * most one of the new roots, and nothing is recorded for them.
 */
export function splitOutcome(
  armed: ArmedSite | undefined,
  completion: Pick<
    MulticutCompletionLike,
    "oldRoot" | "newRoots" | "operationId" | "sinks" | "sources"
  >,
  rootA: bigint | undefined,
  rootB: bigint | undefined,
): SplitOutcome {
  if (!completionConcerns(armed, completion)) return { kind: "ignore" };
  if (rootA === undefined || rootB === undefined) return { kind: "unknown" };
  if (rootA === rootB) return { kind: "elsewhere" };
  if (
    !completion.newRoots.includes(rootA) ||
    !completion.newRoots.includes(rootB)
  ) {
    return { kind: "apart-before" };
  }
  return {
    kind: "executed",
    cell: completion.oldRoot,
    operationId: completion.operationId,
  };
}
