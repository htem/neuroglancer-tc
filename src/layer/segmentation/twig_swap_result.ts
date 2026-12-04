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
 * Swap files: types and parser. A SWAP is a cut on one object followed by a
 * join of the kept piece to another object. The contract is
 * twig_capture_inference/SPLITTER.md, section 6.
 *
 * The review is BLINDED. Only the fields below are read, so a score or a
 * rank someone adds to a file reaches neither the pane nor the link, and the
 * order is the file's.
 */

import type { Annotation } from "#src/annotation/index.js";
import { AnnotationType } from "#src/annotation/index.js";
import { scrubNonFinite } from "#src/layer/segmentation/twig_catalog.js";

export const SWAP_CONTRACT = 1;

/** swap_<dataset>_<YYYYmmdd>[_<HHMMSS>].json */
export const SWAP_RESULT_FILE_PATTERN =
  /^swap_([A-Za-z0-9_-]+?)_(\d{8})(?:_(\d{6}))?\.json$/;

/** Ids go into site= of a decision row: the splitter's alphabet. */
const SITE_ID_PATTERN = /^[A-Za-z0-9_.-]{1,80}$/;

export interface SwapPoint {
  nm: [number, number, number];
  supervoxel_id: string;
}

export interface SwapCut {
  keep: SwapPoint;
  off: SwapPoint;
}

export interface SwapSite {
  id: string;
  /** The objects' roots when the file was written, as text. */
  object_1: string;
  object_2: string;
  point_1: SwapPoint;
  point_2: SwapPoint;
  /** The object every cut of this site is on. */
  cutObject: 1 | 2;
  cuts: SwapCut[];
  center_nm: [number, number, number];
}

export interface SwapResult {
  name: string;
  /** `name` without ".json": the src= of decision rows. */
  src: string;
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

function checkIds(x: unknown, what: string) {
  if (x === undefined || x === null) return;
  if (!Array.isArray(x)) throw new Error(`${what} is not a list`);
  for (const id of x) id64(id, `${what} entry`);
}

function site(x: Record<string, unknown>): SwapSite {
  const object_1 = id64(x.object_1, "object_1");
  const object_2 = id64(x.object_2, "object_2");
  if (object_1 === object_2) throw new Error("the two objects are the same");
  const join = isObject(x.join) ? x.join : {};
  const point_1 = point(join.point_1, "join point 1");
  const point_2 = point(join.point_2, "join point 2");
  if (point_1.supervoxel_id === point_2.supervoxel_id) {
    throw new Error("the join points are on one supervoxel");
  }
  if (!Array.isArray(x.cuts) || x.cuts.length === 0) throw new Error("no cuts");
  const objects = new Set<unknown>();
  const cuts = x.cuts.map((raw): SwapCut => {
    if (!isObject(raw)) throw new Error("a cut is not an object");
    if (raw.object !== 1 && raw.object !== 2) {
      throw new Error("a cut does not say which object it is on");
    }
    objects.add(raw.object);
    checkIds(raw.keep_supervoxel_ids, "keep_supervoxel_ids");
    checkIds(raw.off_supervoxel_ids, "off_supervoxel_ids");
    const keep = point(raw.keep, "keep point");
    const off = point(raw.off, "off point");
    if (keep.supervoxel_id === off.supervoxel_id) {
      throw new Error("a cut keeps and takes off the same supervoxel");
    }
    return { keep, off };
  });
  // cut= of a decision row names one object.
  if (objects.size > 1) throw new Error("cuts on both objects");
  return {
    id: x.id as string,
    object_1,
    object_2,
    point_1,
    point_2,
    cutObject: [...objects][0] as 1 | 2,
    cuts,
    center_nm: xyz(x.center_nm, "center_nm"),
  };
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
  if (obj.contract !== SWAP_CONTRACT) {
    throw new Error(
      `${name}: swap contract ${String(obj.contract)}; this viewer reads ` +
        `${SWAP_CONTRACT}.`,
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
      sites.push(site(raw));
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
    dataset: obj.dataset,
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

/** What is drawn for a site, in nm. */
export interface SwapMarks {
  /** The two join points. */
  join: { nm: readonly number[]; label: string }[];
  /** One line per cut, from the kept piece to the piece taken off. */
  cuts: { keep: readonly number[]; off: readonly number[] }[];
}

export function swapMarks(s: SwapSite): SwapMarks {
  return {
    join: [
      { nm: s.point_1.nm, label: "join, object 1" },
      { nm: s.point_2.nm, label: "join, object 2" },
    ],
    cuts: s.cuts.map((c) => ({ keep: c.keep.nm, off: c.off.nm })),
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
