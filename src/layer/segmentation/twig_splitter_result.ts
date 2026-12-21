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
 * Twig Splitter result files: types, a tolerant parser, filter and sort.
 *
 * The contract is twig_capture_inference/SPLITTER.md, section 1. In short: a
 * file is one run over one neuron, `mode: "split"`, and holds SITES. A site
 * is a place where the neuron may be two cells wrongly joined: a centre and
 * two sides, each side given by supervoxels and points. Not an L2 edge,
 * because real cuts fall inside an L2 node.
 *
 * What the parser insists on, and why:
 *
 *   - every id is a JSON STRING. Root, L2 and supervoxel ids pass 2^53, so
 *     an id that arrived as a number may already be rounded to a different
 *     supervoxel. Such a site is dropped rather than shown, since its point
 *     would go into a real graph edit.
 *   - a site has an id, a centre and one point per side. Without them it
 *     cannot be navigated to, recorded or cut.
 *   - no supervoxel is on both sides: a multicut asked to separate a
 *     supervoxel from itself fails or cuts something else.
 *
 * Everything else is display only, may be null or absent, and survives the
 * parse as given: fields this file does not know are kept in `extra`.
 * Dropped sites are counted, with reasons, so the pane can say so.
 */

import { passesRange } from "#src/layer/segmentation/twig_capture_table.js";
import { scrubNonFinite } from "#src/layer/segmentation/twig_catalog.js";

export const SPLIT_CONTRACT = 1;

/** Site ids go into `site=` of a decision row, so their alphabet is narrow. */
const SITE_ID_PATTERN = /^[A-Za-z0-9_.-]{1,80}$/;

/** Extra points per side that are used; more are ignored. */
export const MAX_EXTRA_POINTS = 8;

/** A point known to lie inside its supervoxel. */
export interface SplitPoint {
  supervoxel_id: string;
  coordinate_nm: [number, number, number];
}

export interface SplitSide {
  point: SplitPoint;
  /** Up to MAX_EXTRA_POINTS more points on this side, deduplicated. */
  extra_points: SplitPoint[];
  n_l2: number | null;
  /**
   * The neuron's synapses on this side, pre and post; null when not counted.
   * Absent from sites the browser scan makes, which count none.
   */
  n_pre?: number | null;
  n_post?: number | null;
  n_supervoxels: number | null;
  volume_um3: number | null;
  volume_scope: "window" | "neuron" | null;
  supervoxel_ids: string[];
  supervoxel_ids_truncated: boolean;
}

export interface SplitSite {
  id: string;
  /** Probability the two sides should be SEPARATE; high = split. */
  score: number | null;
  center_nm: [number, number, number];
  side_a: SplitSide;
  side_b: SplitSide;
  /** Per-stage scores, each high = more likely a false merge. */
  stages: { a: number | null; b: number | null; c: number | null };
  p_merge: number | null;
  p_merge_orders: [number, number] | null;
  stage_a_rank: number | null;
  gen_score: number | null;
  gen_rank: number | null;
  n_cand: number | null;
  l2_id: string | null;
  smaller_side: "a" | "b" | null;
  cut: {
    area_nm2: number | null;
    mean_affinity: number | null;
    flat_frac: number | null;
  };
  /** Flags as given; a true one is shown as a chip. */
  flags: Record<string, boolean | null>;
  /** Position in the file, for the "file order" sort. */
  index: number;
  /** Fields of the site this parser does not know, unchanged. */
  extra: Record<string, unknown>;
}

export interface SplitResult {
  /** File name, e.g. split_<root>_<YYYYmmdd>_<HHMMSS>.json. */
  name: string;
  /** `name` without ".json": the src= of decision rows. */
  src: string;
  contract: number;
  dataset?: string;
  /** Root that was scanned. A label only: roots go out of date. */
  root_id?: string;
  requested_root_id?: string;
  root_was_resolved?: boolean;
  timestamp?: string;
  score_kind?: string;
  models?: Record<string, { name?: string; sha256?: string } | null>;
  params?: Record<string, unknown>;
  counts?: Record<string, number | null>;
  benchmark?: { total_seconds?: number | null; [k: string]: unknown };
  sites: SplitSite[];
  /** Sites in the file that were not usable, and why (first few). */
  dropped: { count: number; reasons: string[] };
  /** Header fields this parser does not know, unchanged. */
  extra: Record<string, unknown>;
}

const isObject = (x: unknown): x is Record<string, unknown> =>
  x !== null && typeof x === "object" && !Array.isArray(x);

const num = (x: unknown): number | null =>
  typeof x === "number" && Number.isFinite(x) ? x : null;

const int = (x: unknown): number | null => {
  const n = num(x);
  return n === null ? null : Math.round(n);
};

/** A 64-bit id: a string of digits. A number may already be rounded. */
const idString = (x: unknown): string | undefined =>
  typeof x === "string" && /^\d{1,20}$/.test(x) ? x : undefined;

const optionalString = (x: unknown): string | undefined =>
  typeof x === "string" && x !== "" ? x : undefined;

function xyz(x: unknown): [number, number, number] | undefined {
  if (!Array.isArray(x) || x.length < 3) return undefined;
  const out = [num(x[0]), num(x[1]), num(x[2])];
  if (out.some((v) => v === null)) return undefined;
  return out as [number, number, number];
}

function point(x: unknown): SplitPoint | string {
  if (!isObject(x)) return "no point";
  if (typeof x.supervoxel_id === "number") {
    return "a supervoxel id is a number (may be rounded), not a string";
  }
  const sv = idString(x.supervoxel_id);
  if (sv === undefined) return "a point has no supervoxel id";
  const nm = xyz(x.coordinate_nm);
  if (nm === undefined) return "a point has no coordinate";
  return { supervoxel_id: sv, coordinate_nm: nm };
}

function side(x: unknown, name: string): SplitSide | string {
  if (!isObject(x)) return `no ${name}`;
  const p = point(x.point);
  if (typeof p === "string") return `${name}: ${p}`;
  // Extra points are optional help for the multicut: a bad or repeated one
  // is left out, it does not cost the site.
  const extra: SplitPoint[] = [];
  const seen = new Set([p.supervoxel_id]);
  if (Array.isArray(x.extra_points)) {
    for (const raw of x.extra_points) {
      if (extra.length >= MAX_EXTRA_POINTS) break;
      const e = point(raw);
      if (typeof e === "string" || seen.has(e.supervoxel_id)) continue;
      seen.add(e.supervoxel_id);
      extra.push(e);
    }
  }
  const ids = Array.isArray(x.supervoxel_ids)
    ? x.supervoxel_ids.filter(
        (v): v is string => typeof v === "string" && /^\d{1,20}$/.test(v),
      )
    : [];
  return {
    point: p,
    extra_points: extra,
    n_l2: int(x.n_l2),
    n_pre: int(x.n_pre),
    n_post: int(x.n_post),
    n_supervoxels: int(x.n_supervoxels),
    volume_um3: num(x.volume_um3),
    volume_scope:
      x.volume_scope === "window" || x.volume_scope === "neuron"
        ? x.volume_scope
        : null,
    supervoxel_ids: ids,
    supervoxel_ids_truncated: x.supervoxel_ids_truncated === true,
  };
}

const SITE_KEYS = new Set([
  "id",
  "score",
  "center_nm",
  "side_a",
  "side_b",
  "stages",
  "p_merge",
  "p_merge_orders",
  "stage_a_rank",
  "gen_score",
  "gen_rank",
  "n_cand",
  "l2_id",
  "smaller_side",
  "cut",
  "flags",
]);

const HEADER_KEYS = new Set([
  "mode",
  "contract",
  "sites",
  "dataset",
  "root_id",
  "requested_root_id",
  "root_was_resolved",
  "timestamp",
  "score_kind",
  "models",
  "params",
  "counts",
  "benchmark",
]);

function rest(obj: Record<string, unknown>, known: Set<string>) {
  const out: Record<string, unknown> = {};
  for (const key of Object.keys(obj)) {
    if (!known.has(key)) out[key] = obj[key];
  }
  return out;
}

/** One site, or the reason it cannot be used. */
function site(x: unknown, index: number): SplitSite | string {
  if (!isObject(x)) return "not an object";
  if (typeof x.id === "number") {
    return "id is a number (may be rounded), not a string";
  }
  if (typeof x.id !== "string" || !SITE_ID_PATTERN.test(x.id)) {
    return "missing or malformed id";
  }
  const label = `site ${x.id}`;
  if (!("score" in x)) return `${label}: no score`;
  const center = xyz(x.center_nm);
  if (center === undefined) return `${label}: no center_nm`;
  const a = side(x.side_a, "side_a");
  if (typeof a === "string") return `${label}: ${a}`;
  const b = side(x.side_b, "side_b");
  if (typeof b === "string") return `${label}: ${b}`;
  const onA = new Set([
    a.point.supervoxel_id,
    ...a.extra_points.map((p) => p.supervoxel_id),
  ]);
  for (const p of [b.point, ...b.extra_points]) {
    if (onA.has(p.supervoxel_id)) {
      return `${label}: supervoxel ${p.supervoxel_id} is on both sides`;
    }
  }
  const stages = isObject(x.stages) ? x.stages : {};
  const cut = isObject(x.cut) ? x.cut : {};
  const flags: Record<string, boolean | null> = {};
  if (isObject(x.flags)) {
    for (const [key, value] of Object.entries(x.flags)) {
      flags[key] = typeof value === "boolean" ? value : null;
    }
  }
  const orders = Array.isArray(x.p_merge_orders)
    ? [num(x.p_merge_orders[0]), num(x.p_merge_orders[1])]
    : [null, null];
  return {
    id: x.id,
    score: num(x.score),
    center_nm: center,
    side_a: a,
    side_b: b,
    stages: { a: num(stages.a), b: num(stages.b), c: num(stages.c) },
    p_merge: num(x.p_merge),
    p_merge_orders:
      orders[0] !== null && orders[1] !== null ? [orders[0], orders[1]] : null,
    stage_a_rank: int(x.stage_a_rank),
    gen_score: num(x.gen_score),
    gen_rank: int(x.gen_rank),
    n_cand: int(x.n_cand),
    l2_id: idString(x.l2_id) ?? null,
    smaller_side:
      x.smaller_side === "a" || x.smaller_side === "b" ? x.smaller_side : null,
    cut: {
      area_nm2: num(cut.area_nm2),
      mean_affinity: num(cut.mean_affinity),
      flat_frac: num(cut.flat_frac),
    },
    flags,
    index,
    extra: rest(x, SITE_KEYS),
  };
}

/** How many reasons for dropped sites are kept for the reader. */
const MAX_DROP_REASONS = 5;

/**
 * A parsed result object -> SplitResult. Throws only when the object is not
 * a split result at all; a bad SITE is dropped and counted instead.
 *
 * This is the entry point for anything that already holds an object, so
 * results computed in the browser can be opened the same way later.
 */
export function parseSplitResultObject(
  name: string,
  obj: unknown,
): SplitResult {
  if (!isObject(obj) || obj.mode !== "split") {
    throw new Error(`${name}: not a split result (mode is not "split")`);
  }
  if (!Array.isArray(obj.sites)) {
    throw new Error(`${name}: no "sites" array -- not a split result file`);
  }
  if (typeof obj.contract === "number" && obj.contract > SPLIT_CONTRACT) {
    throw new Error(
      `${name}: result contract ${obj.contract} is newer than this viewer ` +
        `reads (${SPLIT_CONTRACT}); reload the viewer.`,
    );
  }
  const sites: SplitSite[] = [];
  const reasons: string[] = [];
  let dropped = 0;
  const seen = new Set<string>();
  obj.sites.forEach((raw, index) => {
    let parsed = site(raw, index);
    if (typeof parsed !== "string" && seen.has(parsed.id)) {
      parsed = `site ${parsed.id}: id used twice`;
    }
    if (typeof parsed === "string") {
      dropped++;
      if (reasons.length < MAX_DROP_REASONS) reasons.push(parsed);
      return;
    }
    seen.add(parsed.id);
    sites.push(parsed);
  });
  // The root in the file name is the fallback for the label: a numeric
  // root_id in the header may be rounded and is not shown.
  const fromName = /^split_(\d+)_/.exec(name)?.[1];
  const models: SplitResult["models"] = {};
  if (isObject(obj.models)) {
    for (const [key, value] of Object.entries(obj.models)) {
      models[key] = isObject(value)
        ? {
            name: optionalString(value.name),
            sha256: optionalString(value.sha256),
          }
        : null;
    }
  }
  const counts: Record<string, number | null> = {};
  if (isObject(obj.counts)) {
    for (const [key, value] of Object.entries(obj.counts)) {
      counts[key] = int(value);
    }
  }
  return {
    name,
    src: name.replace(/\.json$/, ""),
    contract: typeof obj.contract === "number" ? obj.contract : SPLIT_CONTRACT,
    dataset: optionalString(obj.dataset),
    root_id: idString(obj.root_id) ?? fromName,
    requested_root_id: idString(obj.requested_root_id),
    root_was_resolved:
      typeof obj.root_was_resolved === "boolean"
        ? obj.root_was_resolved
        : undefined,
    timestamp: optionalString(obj.timestamp),
    score_kind: optionalString(obj.score_kind),
    models: isObject(obj.models) ? models : undefined,
    params: isObject(obj.params) ? obj.params : undefined,
    counts: isObject(obj.counts) ? counts : undefined,
    benchmark: isObject(obj.benchmark) ? obj.benchmark : undefined,
    sites,
    dropped: { count: dropped, reasons },
    extra: rest(obj, HEADER_KEYS),
  };
}

/** Result file text -> SplitResult. Bare NaN / Infinity read as null. */
export function parseSplitResult(name: string, text: string): SplitResult {
  return parseSplitResultObject(name, JSON.parse(scrubNonFinite(text)));
}

// ---- catalog ---------------------------------------------------------------

/** One row of a split index.json (SPLITTER.md 1.6). */
export interface SplitCatalogEntry {
  file: string;
  root_id: string;
  timestamp?: string;
  dataset?: string;
  site_count?: number;
  max_score?: number | null;
  score_kind?: string;
}

/**
 * The split entries of a catalog. An entry of another mode (a merge result
 * indexed into the wrong directory) is ignored, as is one without a usable
 * file name or root id: the file name becomes part of a URL and of src=.
 */
export function splitCatalogEntries(
  results: readonly unknown[],
): SplitCatalogEntry[] {
  const out: SplitCatalogEntry[] = [];
  for (const raw of results) {
    if (!isObject(raw) || raw.mode !== "split") continue;
    const file = raw.file;
    if (typeof file !== "string" || !/^[^/\\?#;=]+\.json$/.test(file)) continue;
    const root = idString(raw.root_id);
    if (root === undefined) continue;
    out.push({
      file,
      root_id: root,
      timestamp: optionalString(raw.timestamp),
      dataset: optionalString(raw.dataset),
      site_count: int(raw.site_count) ?? undefined,
      max_score: num(raw.max_score),
      score_kind: optionalString(raw.score_kind),
    });
  }
  return out;
}

/** The newest run for a root: latest timestamp, first listed on a tie. */
export function newestForRoot(
  entries: readonly SplitCatalogEntry[],
  root: string,
): SplitCatalogEntry | undefined {
  let best: SplitCatalogEntry | undefined;
  for (const e of entries) {
    if (e.root_id !== root) continue;
    if (best === undefined || (e.timestamp ?? "") > (best.timestamp ?? "")) {
      best = e;
    }
  }
  return best;
}

/**
 * The newest run of every root, by the rule of newestForRoot, in ONE pass
 * over the catalog. Keys keep the order in which roots first appear.
 */
export function newestByRoot(
  entries: readonly SplitCatalogEntry[],
): Map<string, SplitCatalogEntry> {
  const newest = new Map<string, SplitCatalogEntry>();
  for (const e of entries) {
    const best = newest.get(e.root_id);
    if (best === undefined || (e.timestamp ?? "") > (best.timestamp ?? "")) {
      newest.set(e.root_id, e);
    }
  }
  return newest;
}

// ---- size, filter, sort ----------------------------------------------------

/**
 * The side believed smaller: the file's own call when it makes one, else
 * the side with fewer L2 nodes, less volume or fewer supervoxels, in that
 * order of preference. Undefined when nothing says.
 */
export function smallerSide(s: SplitSite): SplitSide | undefined {
  if (s.smaller_side === "a") return s.side_a;
  if (s.smaller_side === "b") return s.side_b;
  for (const key of ["n_l2", "volume_um3", "n_supervoxels"] as const) {
    const a = s.side_a[key];
    const b = s.side_b[key];
    if (a !== null && b !== null) return a <= b ? s.side_a : s.side_b;
  }
  return undefined;
}

/**
 * Text for the smaller side's size: L2 nodes when a graph division was done,
 * else volume. An in-window volume is a lower bound on the piece the neuron
 * would lose, and says so.
 */
export function smallerSideText(s: SplitSite): string {
  const small = smallerSide(s);
  if (small === undefined) return "";
  if (small.n_l2 !== null) return `${small.n_l2} L2`;
  if (small.volume_um3 !== null) {
    const v = small.volume_um3;
    const text = v >= 10 ? v.toFixed(0) : v >= 1 ? v.toFixed(1) : v.toFixed(2);
    return (
      `${text} µm³` + (small.volume_scope === "window" ? " in window" : "")
    );
  }
  if (small.n_supervoxels !== null) return `${small.n_supervoxels} sv`;
  return "";
}

/** A side's synapses, pre plus post; null when neither was counted. */
export function sideSynapses(side: SplitSide): number | null {
  if ((side.n_pre ?? null) === null && (side.n_post ?? null) === null) {
    return null;
  }
  return (side.n_pre ?? 0) + (side.n_post ?? 0);
}

/** The piece a cut separates: the smaller side's L2 nodes and synapses. */
export function separated(s: SplitSite): {
  l2: number | null;
  syn: number | null;
} {
  const small = smallerSide(s);
  if (small === undefined) return { l2: null, syn: null };
  return { l2: small.n_l2, syn: sideSynapses(small) };
}

/** "120 L2 · 45 syn": the smaller side's size, then its synapses if counted. */
export function separatedText(s: SplitSite): string {
  const size = smallerSideText(s);
  const small = smallerSide(s);
  const syn = small === undefined ? null : sideSynapses(small);
  return [size, syn === null ? "" : `${syn} syn`].filter(Boolean).join(" · ");
}

export type SplitReviewFilter =
  | "none"
  | "any"
  | "done"
  | "split_executed"
  | "split_rejected"
  | "split_unsure";

export type SplitSortKey = "score" | "size" | "synapses" | "file";

export interface SplitFilters {
  minScore: number;
  review: SplitReviewFilter;
  sortKey: SplitSortKey;
  /** Range on the separated piece's L2 nodes; null or absent = no bound. */
  l2Min?: number | null;
  l2Max?: number | null;
  /** Range on the separated piece's synapses; null or absent = no bound. */
  synMin?: number | null;
  synMax?: number | null;
}

/**
 * The sites to list, in order.
 *
 * `verdictOf` gives a site's latest verdict tag, or undefined. The review
 * filter is SKIPPED when decisions are not allowed for the layer: there are
 * then no verdicts to filter on, and "reviewed" would hide every row.
 *
 * A null score passes the score filter only at a threshold of 0, and sorts
 * last. Sorting by size puts sites whose smaller side is larger first; L2
 * counts rank above volumes so that the two are never compared.
 */
export function filterAndSortSites(
  sites: readonly SplitSite[],
  filters: SplitFilters,
  decisionsAllowed: boolean,
  verdictOf: (site: SplitSite) => string | undefined,
): SplitSite[] {
  const rows = sites.filter((s) => {
    if (s.score === null ? filters.minScore > 0 : s.score < filters.minScore) {
      return false;
    }
    const cut = separated(s);
    if (!passesRange(cut.l2, filters.l2Min ?? null, filters.l2Max ?? null)) {
      return false;
    }
    if (!passesRange(cut.syn, filters.synMin ?? null, filters.synMax ?? null)) {
      return false;
    }
    if (!decisionsAllowed || filters.review === "any") return true;
    const verdict = verdictOf(s);
    if (filters.review === "none") return verdict === undefined;
    if (filters.review === "done") return verdict !== undefined;
    return verdict === filters.review;
  });
  const byFile = (a: SplitSite, b: SplitSite) => a.index - b.index;
  if (filters.sortKey === "file") return rows.sort(byFile);
  if (filters.sortKey === "synapses") {
    const syn = new Map(rows.map((s) => [s, separated(s).syn]));
    return rows.sort((a, b) => {
      const x = syn.get(a)!;
      const y = syn.get(b)!;
      if (x === null || y === null) {
        if (x === y) return byFile(a, b);
        return x === null ? 1 : -1;
      }
      return y - x || byFile(a, b);
    });
  }
  if (filters.sortKey === "size") {
    const key = (s: SplitSite): [number, number] => {
      const small = smallerSide(s);
      if (small === undefined) return [0, 0];
      if (small.n_l2 !== null) return [2, small.n_l2];
      if (small.volume_um3 !== null) return [1, small.volume_um3];
      return [0, 0];
    };
    const keys = new Map(rows.map((s) => [s, key(s)]));
    return rows.sort((a, b) => {
      const ka = keys.get(a)!;
      const kb = keys.get(b)!;
      return kb[0] - ka[0] || kb[1] - ka[1] || byFile(a, b);
    });
  }
  return rows.sort((a, b) => {
    if (a.score === null || b.score === null) {
      if (a.score === b.score) return byFile(a, b);
      return a.score === null ? 1 : -1;
    }
    return b.score - a.score || byFile(a, b);
  });
}
