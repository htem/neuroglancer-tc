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
 * Swap verdicts: the third family of rows in twig_capture_decisions. One
 * verdict per site: the option the reviewer picked, or none of them.
 *
 *   pt    a point on object 1, in NANOMETRES (the site's centre if none)
 *   pt2   a point on object 2
 *   tag   swap_choice | swap_leave | swap_other | swap_unsure
 *   tag2  src=<file stem>;site=<id>;kind=swap
 *         [;opt=<option id>;opt_kind=<kind>[;cut=<1|2|1,2>;keep=<sv>;off=<sv>]]
 *         ;obj1=<root>;obj2=<root>[;file1=<root>;file2=<root>]
 *
 * opt= and opt_kind= name the option of a swap_choice; cut, keep and off
 * are its cuts' objects and the supervoxels of their points, comma-separated
 * in the file's order. What the reviewer saw: obj1 and obj2 are the roots of
 * a supervoxel on each object looked up at the press, the ones on screen.
 * file1 and file2 are the file's roots, written when they differ from those.
 * NO cand=, so the merge pane skips these rows; the splitter skips them by
 * their tag. A swap list reads rows with a swap tag and kind=swap. Per src +
 * site the LATEST WINS, by `created`, ties broken by `id`.
 *
 * Rows of the one-swap review (swap_correct, swap_wrong_cut, swap_wrong;
 * cut=, keep= and off= without opt=) are still read.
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
import type {
  SwapOption,
  SwapSite,
} from "#src/layer/segmentation/twig_swap_result.js";

/** The verdicts on a site that pick no option, in the order of the buttons. */
export const SWAP_SITE_TAGS = [
  "swap_leave",
  "swap_other",
  "swap_unsure",
] as const;

/** Every tag written now. */
export const SWAP_WRITTEN_TAGS = ["swap_choice", ...SWAP_SITE_TAGS] as const;

/** Every tag read: those written now and the one-swap review's. */
export const SWAP_TAGS = [
  ...SWAP_WRITTEN_TAGS,
  "swap_correct",
  "swap_wrong_cut",
  "swap_wrong",
] as const;

export type SwapTag = (typeof SWAP_TAGS)[number];
export type SwapSiteVerdict = (typeof SWAP_SITE_TAGS)[number];

export const SWAP_VERDICT_LABELS: Record<SwapTag, string> = {
  swap_choice: "Correct",
  swap_leave: "Leave as is",
  swap_other: "Something else",
  swap_unsure: "Unsure",
  swap_correct: "Swap",
  swap_wrong_cut: "Join, wrong cut",
  swap_wrong: "Not a swap",
};

export function isSwapTag(tag: unknown): tag is SwapTag {
  return (SWAP_TAGS as readonly unknown[]).includes(tag);
}

/** What a press records: an option, or a verdict that picks none. */
export type SwapChoice =
  | { tag: "swap_choice"; option: SwapOption }
  | { tag: SwapSiteVerdict };

export interface SwapDecision {
  id: number;
  tag: SwapTag;
  src: string;
  site: string;
  /** The option picked, for swap_choice. */
  option?: string;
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
  choice: SwapChoice,
  shown: ShownRoots,
): string {
  const option = choice.tag === "swap_choice" ? choice.option : undefined;
  for (const value of [src, site.id, ...(option ? [option.id] : [])]) {
    if (value === "" || /[;=,]/.test(value)) {
      throw new Error(
        `swap decision: "${value}" is empty or contains ; = or ,`,
      );
    }
  }
  const roots = [site.object_1, site.object_2, shown.obj1, shown.obj2];
  for (const root of roots) {
    if (typeof root !== "string" || !/^\d+$/.test(root)) {
      throw new Error(`swap decision: "${root}" is not a root id`);
    }
  }
  const parts = [`src=${src}`, `site=${site.id}`, "kind=swap"];
  if (option !== undefined) {
    parts.push(`opt=${option.id}`, `opt_kind=${option.kind}`);
    if (option.cuts.length > 0) {
      const svs = (side: "keep" | "off") =>
        option.cuts.map((c) => c[side].supervoxel_id).join(",");
      parts.push(
        `cut=${[...new Set(option.cuts.map((c) => c.object))].join(",")}`,
        `keep=${svs("keep")}`,
        `off=${svs("off")}`,
      );
    }
  }
  parts.push(`obj1=${shown.obj1}`, `obj2=${shown.obj2}`);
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
    option: fields.get("opt") || undefined,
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
  choice: SwapChoice,
  shown: ShownRoots,
): Promise<SwapDecision> {
  if (!(SWAP_WRITTEN_TAGS as readonly string[]).includes(choice.tag)) {
    throw new Error(`swap decision: "${choice.tag}" is not a swap verdict`);
  }
  const tag2 = buildSwapTag2(src, site, choice, shown);
  if (candOf(tag2) !== "") {
    throw new Error("swap decision: tag2 must not carry cand=");
  }
  const id = await store.postRow({
    pt: site.anchor_1?.nm ?? site.center_nm,
    pt2: site.anchor_2?.nm ?? site.center_nm,
    tag: choice.tag,
    tag2,
  });
  return {
    id,
    tag: choice.tag,
    src,
    site: site.id,
    option: choice.tag === "swap_choice" ? choice.option.id : undefined,
    tag2,
    created: Date.now(),
  };
}
