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
 * Swap files: types and parser. A SITE is a place where two objects meet,
 * with one or more OPTIONS, each a candidate fix: a join of the two objects,
 * a cut on one or both first, or a cut alone. The reviewer picks one. The
 * contract is twig_capture_inference/SPLITTER.md, section 6.
 *
 * Contract 2 lists the options; contract 1 held one swap per site, read as
 * a site with that one option.
 *
 * The review is BLINDED. Only the fields below are read, so a score or a
 * rank someone adds to a file reaches neither the pane nor the link, and the
 * order is the file's.
 */

import type { Annotation } from "#src/annotation/index.js";
import { AnnotationType } from "#src/annotation/index.js";
import { scrubNonFinite } from "#src/layer/segmentation/twig_catalog.js";
import { TWIG_DATASETS } from "#src/layer/segmentation/twig_inference/datasets.js";

/** The contracts this viewer reads. */
export const SWAP_CONTRACTS = [1, 2] as const;

/** swap_<dataset>_<YYYYmmdd>[_<HHMMSS>].json */
export const SWAP_RESULT_FILE_PATTERN =
  /^swap_([A-Za-z0-9_-]+?)_(\d{8})(?:_(\d{6}))?\.json$/;

/** Ids go into site= and opt= of a decision row: the splitter's alphabet. */
const SITE_ID_PATTERN = /^[A-Za-z0-9_.-]{1,80}$/;

export interface SwapPoint {
  nm: [number, number, number];
  supervoxel_id: string;
}

export interface SwapCut {
  /** The object the cut is on. */
  object: 1 | 2;
  keep: SwapPoint;
  off: SwapPoint;
  /** The piece taken off, as text; may be empty. */
  offSupervoxels: string[];
}

export const SWAP_OPTION_KINDS = [
  "merge",
  "swap",
  "swap_two_sided",
  "split",
] as const;

export type SwapOptionKind = (typeof SWAP_OPTION_KINDS)[number];

export interface SwapJoin {
  /** On object 1. */
  point_1: SwapPoint;
  /** On object 2. */
  point_2: SwapPoint;
}

export interface SwapOption {
  id: string;
  kind: SwapOptionKind;
  /** Undefined for a cut alone. */
  join?: SwapJoin;
  cuts: SwapCut[];
}

/** Where an option is looked at: the first piece cut off, else the join. */
export function optionFocusNm(
  option: SwapOption,
): readonly number[] | undefined {
  const cut = option.cuts[0];
  if (cut !== undefined) return cut.off.nm;
  const j = option.join;
  if (j === undefined) return undefined;
  return j.point_1.nm.map((x, i) => (x + j.point_2.nm[i]) / 2);
}

export interface SwapSite {
  id: string;
  /** The objects' roots when the file was written, as text. */
  object_1: string;
  object_2: string;
  center_nm: [number, number, number];
  /** In the file's order. */
  options: SwapOption[];
  /** A point on each object, the first an option gives; for the roots. */
  anchor_1?: SwapPoint;
  anchor_2?: SwapPoint;
}

export interface SwapResult {
  name: string;
  /** `name` without ".json": the src= of decision rows. */
  src: string;
  /** The CAVE datastack. */
  dataset: string;
  timestamp?: string;
  /** In the file's order. */
  sites: SwapSite[];
  dropped: { count: number; reasons: string[] };
}

const isObject = (x: unknown): x is Record<string, unknown> =>
  x !== null && typeof x === "object" && !Array.isArray(x);

/** Throws, with the reason, on anything but a string of digits. */
function id64(x: unknown, what: string): string {
  if (typeof x === "number") {
    throw new Error(`${what} is a number (may be rounded), not a string`);
  }
  if (typeof x !== "string" || !/^[1-9]\d{0,19}$/.test(x)) {
    throw new Error(`no ${what}`);
  }
  return x;
}

function xyz(x: unknown, what: string): [number, number, number] {
  if (
    !Array.isArray(x) ||
    x.length !== 3 ||
    !x.every((v) => typeof v === "number" && Number.isFinite(v))
  ) {
    throw new Error(`no ${what}`);
  }
  return [x[0], x[1], x[2]];
}

function point(x: unknown, what: string): SwapPoint {
  if (!isObject(x)) throw new Error(`no ${what}`);
  return {
    nm: xyz(x.nm, `${what} position`),
    supervoxel_id: id64(x.supervoxel_id, `${what} supervoxel id`),
  };
}

function ids(x: unknown, what: string): string[] {
  if (x === undefined || x === null) return [];
  if (!Array.isArray(x)) throw new Error(`${what} is not a list`);
  return x.map((id) => id64(id, `${what} entry`));
}

function cut(raw: unknown): SwapCut {
  if (!isObject(raw)) throw new Error("a cut is not an object");
  if (raw.object !== 1 && raw.object !== 2) {
    throw new Error("a cut does not say which object it is on");
  }
  ids(raw.keep_supervoxel_ids, "keep_supervoxel_ids");
  const offSupervoxels = ids(raw.off_supervoxel_ids, "off_supervoxel_ids");
  const keep = point(raw.keep, "keep point");
  const off = point(raw.off, "off point");
  if (keep.supervoxel_id === off.supervoxel_id) {
    throw new Error("a cut keeps and takes off the same supervoxel");
  }
  return { object: raw.object, keep, off, offSupervoxels };
}

function join(x: unknown): SwapJoin {
  const j = isObject(x) ? x : {};
  const point_1 = point(j.point_1, "join point 1");
  const point_2 = point(j.point_2, "join point 2");
  if (point_1.supervoxel_id === point_2.supervoxel_id) {
    throw new Error("the join points are on one supervoxel");
  }
  return { point_1, point_2 };
}

const isKind = (x: unknown): x is SwapOptionKind =>
  (SWAP_OPTION_KINDS as readonly unknown[]).includes(x);

function option(raw: unknown): SwapOption {
  if (!isObject(raw)) throw new Error("an option is not an object");
  if (typeof raw.id !== "string" || !SITE_ID_PATTERN.test(raw.id)) {
    throw new Error("an option has a missing or malformed id");
  }
  const what = `option ${raw.id}`;
  if (!isKind(raw.kind)) throw new Error(`${what} has no known kind`);
  const kind = raw.kind;
  if (!Array.isArray(raw.cuts)) throw new Error(`${what} has no cuts list`);
  const cuts = raw.cuts.map(cut);
  const objects = new Set(cuts.map((c) => c.object));
  const wantJoin = kind !== "split";
  if (!wantJoin && raw.join !== undefined && raw.join !== null) {
    throw new Error(`${what}: a split with a join`);
  }
  const ok =
    kind === "merge"
      ? cuts.length === 0
      : kind === "swap"
        ? objects.size === 1
        : kind === "swap_two_sided"
          ? objects.size === 2
          : cuts.length > 0;
  if (!ok) throw new Error(`${what}: its cuts do not fit "${kind}"`);
  return {
    id: raw.id,
    kind,
    join: wantJoin ? join(raw.join) : undefined,
    cuts,
  };
}

/** A contract 1 site: one swap, as the one option "1". */
function swapOption(x: Record<string, unknown>): SwapOption {
  const j = join(x.join);
  if (!Array.isArray(x.cuts) || x.cuts.length === 0) throw new Error("no cuts");
  const cuts = x.cuts.map(cut);
  if (new Set(cuts.map((c) => c.object)).size > 1) {
    throw new Error("cuts on both objects");
  }
  return { id: "1", kind: "swap", join: j, cuts };
}

function anchor(options: SwapOption[], object: 1 | 2): SwapPoint | undefined {
  for (const o of options) {
    if (o.join !== undefined) {
      return object === 1 ? o.join.point_1 : o.join.point_2;
    }
    const c = o.cuts.find((c) => c.object === object);
    if (c !== undefined) return c.keep;
  }
  return undefined;
}

function site(x: Record<string, unknown>, contract: number): SwapSite {
  const object_1 = id64(x.object_1, "object_1");
  const object_2 = id64(x.object_2, "object_2");
  if (object_1 === object_2) throw new Error("the two objects are the same");
  let options: SwapOption[];
  if (contract === 1) {
    options = [swapOption(x)];
  } else {
    if (!Array.isArray(x.options) || x.options.length === 0) {
      throw new Error("no options");
    }
    options = x.options.map(option);
    if (new Set(options.map((o) => o.id)).size !== options.length) {
      throw new Error("an option id used twice");
    }
  }
  return {
    id: x.id as string,
    object_1,
    object_2,
    center_nm: xyz(x.center_nm, "center_nm"),
    options,
    anchor_1: anchor(options, 1),
    anchor_2: anchor(options, 2),
  };
}

/** A twig dataset key ("banc") as its datastack; anything else as it is. */
export function swapDatastack(dataset: string): string {
  return TWIG_DATASETS.find((d) => d.key === dataset)?.datastack ?? dataset;
}

const MAX_DROP_REASONS = 5;

/**
 * Swap file text -> SwapResult. Throws when it is not a swap file of this
 * contract; a bad SITE is dropped and counted.
 */
export function parseSwapResult(name: string, text: string): SwapResult {
  const obj: unknown = JSON.parse(scrubNonFinite(text));
  if (!isObject(obj) || obj.mode !== "swap") {
    throw new Error(`${name}: not a swap file (mode is not "swap")`);
  }
  const contract = obj.contract;
  if (contract !== 1 && contract !== 2) {
    throw new Error(
      `${name}: swap contract ${String(contract)}; this viewer reads ` +
        `${SWAP_CONTRACTS.join(" and ")}.`,
    );
  }
  if (typeof obj.dataset !== "string" || obj.dataset === "") {
    throw new Error(`${name}: no dataset`);
  }
  if (!Array.isArray(obj.sites)) throw new Error(`${name}: no "sites" array`);
  const sites: SwapSite[] = [];
  const reasons: string[] = [];
  const seen = new Set<string>();
  let dropped = 0;
  for (const raw of obj.sites) {
    let label = "site";
    try {
      if (!isObject(raw)) throw new Error("not an object");
      if (typeof raw.id !== "string" || !SITE_ID_PATTERN.test(raw.id)) {
        throw new Error("missing or malformed id");
      }
      label = `site ${raw.id}`;
      if (seen.has(raw.id)) throw new Error("id used twice");
      sites.push(site(raw, contract));
      seen.add(raw.id);
    } catch (e) {
      dropped++;
      if (reasons.length < MAX_DROP_REASONS) {
        reasons.push(`${label}: ${(e as Error).message}`);
      }
    }
  }
  return {
    name,
    src: name.replace(/\.json$/, ""),
    dataset: swapDatastack(obj.dataset),
    timestamp: typeof obj.timestamp === "string" ? obj.timestamp : undefined,
    sites,
    dropped: { count: dropped, reasons },
  };
}

/** One swap file of an index.json. */
export interface SwapCatalogEntry {
  file: string;
  timestamp?: string;
  site_count?: number;
}

/** The swap files of a catalog, in its order. Other modes are ignored. */
export function swapCatalogEntries(
  results: readonly unknown[],
): SwapCatalogEntry[] {
  const out = new Map<string, SwapCatalogEntry>();
  for (const raw of results) {
    if (!isObject(raw) || typeof raw.file !== "string") continue;
    // The name becomes part of a URL and of src=.
    if (!SWAP_RESULT_FILE_PATTERN.test(raw.file)) continue;
    if (raw.mode !== undefined && raw.mode !== "swap") continue;
    if (out.has(raw.file)) continue;
    out.set(raw.file, {
      file: raw.file,
      timestamp: typeof raw.timestamp === "string" ? raw.timestamp : undefined,
      site_count:
        typeof raw.site_count === "number" ? raw.site_count : undefined,
    });
  }
  return [...out.values()];
}

export function shortSwapId(id: string): string {
  return id.length <= 10 ? id : `…${id.slice(-8)}`;
}

export type SwapReviewFilter = "none" | "any" | "done";

/** The shared review state as a swap filter; a split verdict means nothing. */
export function swapReviewFilter(review: string): SwapReviewFilter {
  return review === "any" || review === "done" ? review : "none";
}

/** What is drawn for an option, in nm. */
export interface SwapMarks {
  /** The two join points; none for a cut alone. */
  join: { nm: readonly number[]; label: string }[];
  /** One line per cut, from the kept piece to the piece taken off. */
  cuts: { keep: readonly number[]; off: readonly number[] }[];
}

export function swapMarks(o: SwapOption | undefined): SwapMarks {
  if (o === undefined) return { join: [], cuts: [] };
  return {
    join:
      o.join === undefined
        ? []
        : [
            { nm: o.join.point_1.nm, label: "join, object 1" },
            { nm: o.join.point_2.nm, label: "join, object 2" },
          ],
    cuts: o.cuts.map((c) => ({ keep: c.keep.nm, off: c.off.nm })),
  };
}

/** Every supervoxel an option takes off, once each, in the file's order. */
export function offcut(o: SwapOption | undefined): string[] {
  return [...new Set(o?.cuts.flatMap((c) => c.offSupervoxels) ?? [])];
}

/** The supervoxels an option cuts off one object, once each. */
export function offcutOf(o: SwapOption | undefined, object: 1 | 2): string[] {
  return [
    ...new Set(
      o?.cuts
        .filter((c) => c.object === object)
        .flatMap((c) => c.offSupervoxels) ?? [],
    ),
  ];
}

/**
 * What an option does, in the colours it is drawn in: "Join blue and
 * green", "Cut magenta off blue, then join". A join is always between what
 * the cuts keep.
 */
export function optionLabel(o: SwapOption): string {
  const objects = new Set(o.cuts.map((c) => c.object));
  const parts: string[] = [];
  if (objects.has(1)) parts.push("magenta off blue");
  if (objects.has(2)) parts.push("orange off green");
  const cut = parts.length === 0 ? "" : `Cut ${parts.join(" and ")}`;
  if (o.join === undefined) return cut;
  return cut === "" ? "Join blue and green" : `${cut}, then join`;
}

/** The labels of a site's options; one used twice gets (a), (b), ... */
export function optionLabels(site: SwapSite): string[] {
  const labels = site.options.map(optionLabel);
  const seen = new Map<string, number>();
  return labels.map((label) => {
    if (labels.filter((l) => l === label).length < 2) return label;
    const n = seen.get(label) ?? 0;
    seen.set(label, n + 1);
    return `${label} (${String.fromCharCode(97 + (n % 26))})`;
  });
}

/** The field of view a site is framed in, in nm. */
export const SITE_FIELD_NM = 2500;
export const SITE_FIELD_3D_MIN_NM = 4000;
export const SITE_FIELD_3D_MAX_NM = 20000;

/**
 * The 3D field for a site: wide enough for every drawn point, a margin
 * either side, within [MIN, MAX].
 */
export function siteField3d(site: SwapSite, o?: SwapOption): number {
  const points: (readonly number[])[] = [];
  for (const option of o === undefined ? site.options : [o]) {
    const m = swapMarks(option);
    points.push(...m.join.map((j) => j.nm));
    for (const c of m.cuts) points.push(c.keep, c.off);
  }
  let reach = 0;
  for (const p of points) {
    reach = Math.max(
      reach,
      Math.hypot(...p.map((v, i) => v - site.center_nm[i])),
    );
  }
  return Math.min(
    SITE_FIELD_3D_MAX_NM,
    Math.max(SITE_FIELD_3D_MIN_NM, 3 * reach),
  );
}

/**
 * Zoom values that show `fieldNm` across the shorter side of a panel.
 * Neuroglancer's cross-section zoom is canonical voxels per pixel; the 3D
 * zoom is canonical voxels per panel height.
 */
export function zoomFor(
  fieldNm: number,
  canonicalVoxelM: number,
  panel: { width: number; height: number },
): { crossSection: number; projection: number } | undefined {
  const { width, height } = panel;
  if (!(canonicalVoxelM > 0 && width > 0 && height > 0)) return undefined;
  const voxels = (fieldNm * 1e-9) / canonicalVoxelM;
  return {
    crossSection: voxels / Math.min(width, height),
    projection: voxels * Math.max(1, height / width),
  };
}

/** nm -> the coordinates of a source with these scales, in metres. */
export function nmToSource(
  nm: readonly number[],
  scales: ArrayLike<number>,
): Float32Array {
  return Float32Array.from(nm, (x, i) => (x * 1e-9) / scales[i]);
}

export function markAnnotations(
  marks: SwapMarks,
  scales: ArrayLike<number>,
): { join: Annotation[]; cuts: Annotation[] } {
  const point = (nm: readonly number[], description: string): Annotation => ({
    type: AnnotationType.POINT,
    id: "",
    point: nmToSource(nm, scales),
    description,
    properties: [],
  });
  return {
    join: marks.join.map(({ nm, label }) => point(nm, label)),
    cuts: marks.cuts.flatMap(({ keep, off }): Annotation[] => [
      point(keep, "keep"),
      point(off, "cut off"),
      {
        type: AnnotationType.LINE,
        id: "",
        pointA: nmToSource(keep, scales),
        pointB: nmToSource(off, scales),
        description: "cut",
        properties: [],
      },
    ]),
  };
}
