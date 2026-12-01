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
 * Twig Splitter verdicts: the split family of rows in twig_capture_decisions.
 *
 * Same table and schema as the merge verdicts (bound_2tag; see
 * twig_capture_decisions.ts), a different family of tags:
 *
 *   pt    a point on side A of the suggested cut, in NANOMETRES
 *   pt2   a point on side B
 *   tag   split_executed | split_rejected | split_unsure
 *   tag2  src=<result file stem>;site=<site id>;ctr=<x,y,z>;cell=<root>
 *         [;op=<operation id>] [;found=separated]
 *
 *   src   the split result file, without ".json"
 *   site  the site's id within that file
 *   ctr   the cut centre on the datastack's decision grid (ctrVoxels)
 *   cell  the root of the reviewed cell at review time; for split_executed
 *         the root BEFORE the cut, except on a found=separated row, where
 *         that root is not known and cell is side A's root at the click
 *   op    the chunkedgraph operation id; only on split_executed, and only
 *         when the server returned one
 *   found "separated": only on split_executed, and never with op=. The
 *         reviewer found the two sides already on different roots and
 *         recorded that; the cut was NOT made from this pane, so who made
 *         it, when, and by which operation are unknown. A split_executed
 *         row without found= is a cut this pane saw succeed.
 *
 * NO cand=, ON PURPOSE. The merge pane keys every row it reads on cand= and
 * skips a row without it, so these rows are invisible to it, including in
 * viewers deployed before the splitter existed. For the same reason this
 * file never uses DecisionStore.fetchForNeuron / fetchAll (they drop every
 * split row) and never uses DecisionStore.post (it always writes cand=).
 *
 * A site id is unique only within its file, so a verdict is keyed on
 * src + site. LATEST WINS, by `created`, ties broken by `id`: the same rule
 * as merge verdicts, and whoever builds a training set from these rows must
 * apply it too.
 */

import type { DecisionStore } from "#src/layer/segmentation/twig_capture_decisions.js";
import {
  DECISIONS_TABLE,
  candOf,
  ctrVoxels,
  decisionsAllowed,
} from "#src/layer/segmentation/twig_capture_decisions.js";

export const SPLIT_TAGS = [
  "split_executed",
  "split_rejected",
  "split_unsure",
] as const;

export type SplitVerdict = (typeof SPLIT_TAGS)[number];

export function isSplitTag(tag: unknown): tag is SplitVerdict {
  return (SPLIT_TAGS as readonly unknown[]).includes(tag);
}

/** What a reviewer reads for each verdict. */
export const SPLIT_VERDICT_LABELS: Record<SplitVerdict, string> = {
  split_executed: "split",
  split_rejected: "not a split",
  split_unsure: "unsure",
};

/**
 * The value of found= on a split_executed row recorded for a site that was
 * found already separated, as opposed to one cut from this pane.
 */
export const FOUND_SEPARATED = "separated";

export type SplitFound = typeof FOUND_SEPARATED;

export interface SplitTag2 {
  src: string;
  site: string;
  /** "x,y,z" on the decision grid; "" when the row has none. */
  ctr: string;
  /** Root of the cell at review; "" when the row has none. */
  cell: string;
  op?: string;
  /** Recorded for a site found already separated: see FOUND_SEPARATED. */
  found?: SplitFound;
}

function field(tag2: string, name: string): string | undefined {
  const m = new RegExp(`(?:^|;)${name}=([^;]*)`).exec(tag2);
  return m === null ? undefined : m[1];
}

/**
 * The tag2 of a split row.
 *
 * Refuses anything that would not read back as written: `;` or `=` in src
 * or site would split into extra fields, and a cell or op that is not a
 * plain number is not an id. found= and op= never go together: a site
 * found already separated has no operation this pane can vouch for.
 */
export function buildSplitTag2(args: {
  src: string;
  site: string;
  centerNm: readonly number[];
  datastack?: string;
  cell: string;
  op?: string;
  found?: SplitFound;
}): string {
  const { src, site, centerNm, datastack, cell, op, found } = args;
  for (const [name, value] of [
    ["src", src],
    ["site", site],
  ]) {
    if (value === "" || /[;=]/.test(value)) {
      throw new Error(
        `split decision: ${name} "${value}" is empty or contains ; or =`,
      );
    }
  }
  if (!/^\d+$/.test(cell)) {
    throw new Error(`split decision: cell "${cell}" is not a root id`);
  }
  if (centerNm.length < 3 || !centerNm.slice(0, 3).every(Number.isFinite)) {
    throw new Error("split decision: the site has no centre");
  }
  const parts = [
    `src=${src}`,
    `site=${site}`,
    `ctr=${ctrVoxels(centerNm.slice(0, 3), datastack)}`,
    `cell=${cell}`,
  ];
  if (op !== undefined && op !== "") {
    if (!/^\d+$/.test(op)) {
      throw new Error(`split decision: op "${op}" is not an operation id`);
    }
    parts.push(`op=${op}`);
  }
  if (found !== undefined) {
    if (found !== FOUND_SEPARATED) {
      throw new Error(`split decision: found "${found}" is not a known marker`);
    }
    if (op !== undefined && op !== "") {
      throw new Error(
        "split decision: a site found already separated has no operation id",
      );
    }
    parts.push(`found=${found}`);
  }
  return parts.join(";");
}

/**
 * Read a split tag2. Undefined for anything that is not a split row: one
 * with cand= (a merge row), or one without src= or site=.
 */
export function parseSplitTag2(tag2: string): SplitTag2 | undefined {
  if (field(tag2, "cand") !== undefined) return undefined;
  const src = field(tag2, "src");
  const site = field(tag2, "site");
  if (!src || !site) return undefined;
  const op = field(tag2, "op");
  // Any other value of found= is not one this reader knows: left out, and
  // the row reads as it would without it.
  const found = field(tag2, "found") === FOUND_SEPARATED;
  return {
    src,
    site,
    ctr: field(tag2, "ctr") ?? "",
    cell: field(tag2, "cell") ?? "",
    ...(op ? { op } : {}),
    ...(found ? { found: FOUND_SEPARATED } : {}),
  };
}

/** The key a verdict is held under. Neither part can contain ";". */
export function splitKey(src: string, site: string): string {
  return `${src};${site}`;
}

export interface SplitDecision {
  id: number;
  tag: SplitVerdict;
  src: string;
  site: string;
  cell: string;
  op?: string;
  /** Set on a split recorded for a site found already separated. */
  found?: SplitFound;
  tag2: string;
  /** Server time of the row, ms since the epoch; 0 when unreadable. */
  created: number;
}

/**
 * `created` as milliseconds. The merge reader gets a number; the live query
 * the splitter uses may hand back an ISO or an HTTP date string instead, so
 * both are read. Anything else is 0, which loses to every dated row.
 */
export function createdMs(value: unknown): number {
  if (typeof value === "number") return Number.isFinite(value) ? value : 0;
  if (typeof value !== "string" || value === "") return 0;
  if (/^\d+(\.\d+)?$/.test(value)) return Number(value);
  const t = Date.parse(value);
  return Number.isNaN(t) ? 0 : t;
}

/** One raw table row as a split decision, or undefined if it is not one. */
export function splitDecisionOf(row: {
  [k: string]: unknown;
}): SplitDecision | undefined {
  if (!isSplitTag(row.tag)) return undefined;
  const tag2 = String(row.tag2 ?? "");
  const parsed = parseSplitTag2(tag2);
  if (parsed === undefined) return undefined;
  return {
    id: Number(row.id ?? 0),
    tag: row.tag,
    src: parsed.src,
    site: parsed.site,
    cell: parsed.cell,
    ...(parsed.op !== undefined ? { op: parsed.op } : {}),
    // The marker means something on split_executed only.
    ...(parsed.found !== undefined && row.tag === "split_executed"
      ? { found: parsed.found }
      : {}),
    tag2,
    created: createdMs(row.created),
  };
}

/** The later of two rows for one site: by `created`, then by `id`. */
export function laterSplitDecision(
  prev: SplitDecision | undefined,
  row: SplitDecision,
): SplitDecision {
  if (prev === undefined) return row;
  if (row.created !== prev.created) {
    return row.created > prev.created ? row : prev;
  }
  return row.id > prev.id ? row : prev;
}

/**
 * Fold raw rows into the latest verdict per site, keyed on splitKey.
 *
 * Skips every row that is not a split row: another tag, a tag2 with cand=,
 * or one without site=. Order of arrival does not matter. `into` lets a
 * caller add rows to what it already holds.
 */
export function foldSplitRows(
  rows: readonly { [k: string]: unknown }[],
  into: Map<string, SplitDecision> = new Map(),
): Map<string, SplitDecision> {
  for (const raw of rows) {
    if (raw === null || typeof raw !== "object") continue;
    const row = splitDecisionOf(raw);
    if (row === undefined) continue;
    const key = splitKey(row.src, row.site);
    into.set(key, laterSplitDecision(into.get(key), row));
  }
  return into;
}

/**
 * The sites that have a split_executed row at all, latest or not, keyed on
 * splitKey. With or without found=.
 *
 * This is what a record of a site found already separated is checked
 * against: such a row is never added to a site that has an executed row,
 * whatever was written after it, so it can neither duplicate one nor take
 * the place of one that carries an operation id.
 */
export function executedSplitKeys(
  rows: readonly { [k: string]: unknown }[],
): Set<string> {
  const keys = new Set<string>();
  for (const raw of rows) {
    if (raw === null || typeof raw !== "object") continue;
    const row = splitDecisionOf(raw);
    if (row?.tag === "split_executed") keys.add(splitKey(row.src, row.site));
  }
  return keys;
}

/**
 * The live-query filter for the split family. On the TAG, not on a root: a
 * retired root can never make it fail, and an executed split is found
 * whichever of its two new roots a point landed in.
 */
export const SPLIT_QUERY_FRAGMENT =
  `,"filter_in_dict":{"${DECISIONS_TABLE}":{"tag":` +
  `[${SPLIT_TAGS.map((t) => `"${t}"`).join(",")}]}}`;

/**
 * Every row of the split family in the datastack, as CAVE returns them.
 * One request, however many sites or files are open.
 *
 * A table nobody has written to yet has no segmentation table, and CAVE
 * answers "relation ... does not exist": that means no rows, not an error.
 */
export async function fetchSplitRows(
  store: Pick<DecisionStore, "liveQuery">,
  signal?: AbortSignal,
): Promise<{ [k: string]: unknown }[]> {
  let rows: unknown;
  try {
    rows = await store.liveQuery(
      DECISIONS_TABLE,
      new Date().toISOString(),
      SPLIT_QUERY_FRAGMENT,
      signal,
    );
  } catch (e) {
    if (/does not exist/i.test(String(e))) return [];
    throw e;
  }
  return Array.isArray(rows) ? rows : [];
}

/** Every split verdict in the datastack, latest per site: one request. */
export async function fetchSplitDecisions(
  store: Pick<DecisionStore, "liveQuery">,
  signal?: AbortSignal,
): Promise<Map<string, SplitDecision>> {
  return foldSplitRows(await fetchSplitRows(store, signal));
}

/**
 * Why a split verdict may NOT be written for this layer and file, or
 * undefined when it may.
 *
 * The same allowlist as the merge pane, and one more rule: the result
 * file must name its dataset, and that must be the layer's datastack. A
 * row posted against the wrong volume is a false label nothing in the row
 * would reveal. The pane hides its buttons on a refusal, but that is a
 * courtesy; the writer asks here again before every post.
 */
export function splitWriteRefusal(args: {
  urls: readonly string[];
  server: string | undefined;
  layerDatastack: string | undefined;
  fileDataset: string | undefined;
}): string | undefined {
  const { urls, server, layerDatastack, fileDataset } = args;
  if (!decisionsAllowed(urls)) {
    return (
      "decisions are not enabled for this segmentation source " +
      "(see DECISION_ALLOWLIST)"
    );
  }
  if (server === undefined || layerDatastack === undefined) {
    return "this layer has no known CAVE datastack";
  }
  // A file that does not say what it was written for cannot be checked,
  // and its ids may resolve in this layer's graph all the same: refused.
  // The python writer always sets `dataset`; a result computed in the
  // browser must set it from the layer's datastack.
  if (fileDataset === undefined) {
    return "this result names no dataset, so it cannot be matched to the layer";
  }
  if (fileDataset !== layerDatastack) {
    return (
      `this result is for ${fileDataset}, but the layer is ` +
      `${layerDatastack}`
    );
  }
  return undefined;
}

/** What the writer needs to know about a site; a SplitSite satisfies it. */
export interface SplitDecisionSite {
  id: string;
  center_nm: readonly number[];
  side_a: { point: { coordinate_nm: readonly number[] } };
  side_b: { point: { coordinate_nm: readonly number[] } };
}

/**
 * Write one split verdict. Returns the row as it will read back.
 *
 * pt is side A's point and pt2 side B's, both in nm. The caller has already
 * checked that decisions are allowed for the layer and that the file's
 * dataset is the layer's; this builds the row and refuses a malformed one.
 * A split_executed row may lack op= (the server returned none); no other
 * tag may carry one. `found` marks a split_executed row for a site found
 * already separated; no other tag may carry it, and it excludes op.
 */
export async function postSplitDecision(
  store: Pick<DecisionStore, "postRow" | "datastack">,
  args: {
    src: string;
    site: SplitDecisionSite;
    verdict: SplitVerdict;
    cell: string;
    op?: string;
    found?: SplitFound;
  },
): Promise<SplitDecision> {
  const { src, site, verdict, cell, found } = args;
  const op = args.op === "" ? undefined : args.op;
  if (!isSplitTag(verdict)) {
    throw new Error(`split decision: "${verdict}" is not a split verdict`);
  }
  if (op !== undefined && verdict !== "split_executed") {
    throw new Error(`split decision: ${verdict} cannot carry an operation id`);
  }
  if (found !== undefined && verdict !== "split_executed") {
    throw new Error(`split decision: ${verdict} cannot carry found=`);
  }
  const pt = site.side_a.point.coordinate_nm;
  const pt2 = site.side_b.point.coordinate_nm;
  for (const p of [pt, pt2]) {
    if (p.length < 3 || !p.slice(0, 3).every(Number.isFinite)) {
      throw new Error("split decision: a side has no point");
    }
  }
  const tag2 = buildSplitTag2({
    src,
    site: site.id,
    centerNm: site.center_nm,
    datastack: store.datastack,
    cell,
    op,
    found,
  });
  // The merge pane must never see this row. buildSplitTag2 cannot produce a
  // cand= field, and this is the check that it stays that way.
  if (candOf(tag2) !== "") {
    throw new Error("split decision: tag2 must not carry cand=");
  }
  const id = await store.postRow({
    pt: pt.slice(0, 3),
    pt2: pt2.slice(0, 3),
    tag: verdict,
    tag2,
  });
  return {
    id,
    tag: verdict,
    src,
    site: site.id,
    cell,
    ...(op !== undefined ? { op } : {}),
    ...(found !== undefined ? { found } : {}),
    tag2,
    created: Date.now(),
  };
}
