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
 * Swap verdicts: the third family of rows in twig_capture_decisions.
 *
 *   pt    join point 1 (object 1), in NANOMETRES
 *   pt2   join point 2 (object 2)
 *   tag   swap_correct | swap_wrong_cut | swap_wrong | swap_unsure
 *   tag2  src=<file stem>;site=<id>;kind=swap;cut=<1|2>;keep=<sv>;off=<sv>
 *         ;obj1=<root>;obj2=<root>[;file1=<root>;file2=<root>]
 *
 * What the reviewer saw: obj1 and obj2 are the roots of the two join
 * supervoxels looked up at the press, the ones on screen. file1 and file2
 * are the file's roots, written when they differ from those. keep and off
 * are the supervoxels of the cut's points, comma-separated when the site
 * has more than one cut. NO cand=, so the merge pane
 * skips these rows; the splitter skips them by their tag. A swap list reads
 * rows with a swap tag and kind=swap. Per src + site the LATEST WINS, by
 * `created`, ties broken by `id`.
 */

import type { DecisionStore } from "#src/layer/segmentation/twig_capture_decisions.js";
import {
  DECISIONS_TABLE,
  candOf,
} from "#src/layer/segmentation/twig_capture_decisions.js";
import {
  createdMs,
  splitKey,
} from "#src/layer/segmentation/twig_splitter_decisions.js";
import type { SwapSite } from "#src/layer/segmentation/twig_swap_result.js";

/** In the order of the buttons. */
export const SWAP_TAGS = [
  "swap_correct",
  "swap_wrong_cut",
  "swap_wrong",
  "swap_unsure",
] as const;

export type SwapVerdict = (typeof SWAP_TAGS)[number];

export const SWAP_VERDICT_LABELS: Record<SwapVerdict, string> = {
  swap_correct: "Swap",
  swap_wrong_cut: "Join, wrong cut",
  swap_wrong: "Not a swap",
  swap_unsure: "Unsure",
};

export function isSwapTag(tag: unknown): tag is SwapVerdict {
  return (SWAP_TAGS as readonly unknown[]).includes(tag);
}

export interface SwapDecision {
  id: number;
  tag: SwapVerdict;
  src: string;
  site: string;
  tag2: string;
  created: number;
}

/** src + site; the same key as a split verdict's, in a map of its own. */
export const swapKey = splitKey;

/** The roots on screen at the press, as text. */
export interface ShownRoots {
  obj1: string;
  obj2: string;
}

export function buildSwapTag2(
  src: string,
  site: SwapSite,
  shown: ShownRoots,
): string {
  for (const value of [src, site.id]) {
    if (value === "" || /[;=]/.test(value)) {
      throw new Error(`swap decision: "${value}" is empty or contains ; or =`);
    }
  }
  const roots = [site.object_1, site.object_2, shown.obj1, shown.obj2];
  for (const root of roots) {
    if (typeof root !== "string" || !/^\d+$/.test(root)) {
      throw new Error(`swap decision: "${root}" is not a root id`);
    }
  }
  const svs = (side: "keep" | "off") =>
    site.cuts.map((c) => c[side].supervoxel_id).join(",");
  const parts = [
    `src=${src}`,
    `site=${site.id}`,
    "kind=swap",
    `cut=${site.cutObject}`,
    `keep=${svs("keep")}`,
    `off=${svs("off")}`,
    `obj1=${shown.obj1}`,
    `obj2=${shown.obj2}`,
  ];
  if (shown.obj1 !== site.object_1 || shown.obj2 !== site.object_2) {
    parts.push(`file1=${site.object_1}`, `file2=${site.object_2}`);
  }
  return parts.join(";");
}

/** One raw table row as a swap decision, or undefined if it is not one. */
export function swapDecisionOf(row: {
  [k: string]: unknown;
}): SwapDecision | undefined {
  if (!isSwapTag(row.tag)) return undefined;
  const tag2 = String(row.tag2 ?? "");
  const fields = new Map<string, string>();
  for (const part of tag2.split(";")) {
    const i = part.indexOf("=");
    if (i > 0) fields.set(part.slice(0, i), part.slice(i + 1));
  }
  const src = fields.get("src");
  const site = fields.get("site");
  if (!src || !site || fields.get("kind") !== "swap" || fields.has("cand")) {
    return undefined;
  }
  return {
    id: Number(row.id ?? 0),
    tag: row.tag,
    src,
    site,
    tag2,
    created: createdMs(row.created),
  };
}

/** Add a row to the verdict that stands for its site. */
export function foldSwapDecision(
  into: Map<string, SwapDecision>,
  row: SwapDecision,
) {
  const key = swapKey(row.src, row.site);
  const prev = into.get(key);
  if (
    prev === undefined ||
    row.created > prev.created ||
    (row.created === prev.created && row.id > prev.id)
  ) {
    into.set(key, row);
  }
}

export function foldSwapRows(
  rows: readonly unknown[],
): Map<string, SwapDecision> {
  const out = new Map<string, SwapDecision>();
  for (const raw of rows) {
    if (raw === null || typeof raw !== "object") continue;
    const row = swapDecisionOf(raw as { [k: string]: unknown });
    if (row !== undefined) foldSwapDecision(out, row);
  }
  return out;
}

/** On the tag, as the splitter's: a retired root can never make it fail. */
export const SWAP_QUERY_FRAGMENT =
  `,"filter_in_dict":{"${DECISIONS_TABLE}":{"tag":` +
  `[${SWAP_TAGS.map((t) => `"${t}"`).join(",")}]}}`;

/** Every swap verdict of the datastack, latest per site: one request. */
export async function fetchSwapDecisions(
  store: Pick<DecisionStore, "liveQuery">,
): Promise<Map<string, SwapDecision>> {
  try {
    const rows: unknown = await store.liveQuery(
      DECISIONS_TABLE,
      new Date().toISOString(),
      SWAP_QUERY_FRAGMENT,
    );
    return foldSwapRows(Array.isArray(rows) ? rows : []);
  } catch (e) {
    // A table nobody has written to yet: see fetchSplitRows.
    if (/does not exist/i.test(String(e))) return new Map();
    throw e;
  }
}

/** Write one swap verdict. Returns the row as it will read back. */
export async function postSwapDecision(
  store: Pick<DecisionStore, "postRow">,
  src: string,
  site: SwapSite,
  verdict: SwapVerdict,
  shown: ShownRoots,
): Promise<SwapDecision> {
  if (!isSwapTag(verdict)) {
    throw new Error(`swap decision: "${verdict}" is not a swap verdict`);
  }
  const tag2 = buildSwapTag2(src, site, shown);
  if (candOf(tag2) !== "") {
    throw new Error("swap decision: tag2 must not carry cand=");
  }
  const id = await store.postRow({
    pt: site.point_1.nm,
    pt2: site.point_2.nm,
    tag: verdict,
    tag2,
  });
  return { id, tag: verdict, src, site: site.id, tag2, created: Date.now() };
}
