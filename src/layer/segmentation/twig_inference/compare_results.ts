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
 * Whether two results of the same neuron say the same thing: the check a
 * change to the inference code has to pass (README, "Checking a change").
 *
 * Compared: the suggestion rows (ids, order, and every field but the
 * probabilities exactly; the probabilities within `tol`), the reject counts,
 * the reject log, and, when both results carry them (`recordScores`), every
 * scored site's unrounded p in the order the scores were applied.
 */

/** A row's probability fields: compared within a tolerance, not exactly. */
const P_FIELDS = ["confidence", "prob_merge", "pred_local"];

export interface ResultComparison {
  /** Rows, reject counts, reject log and site order all agree. */
  same: boolean;
  /** `same`, and every probability is equal to the bit. */
  exact: boolean;
  rows: [number, number];
  /** Rows whose id or position differs. */
  rowsMoved: number;
  /** Rows at the same position whose other fields differ. */
  rowsChanged: number;
  /** Largest |prob_merge| difference over rows at the same position. */
  maxRowDp: number;
  rejectCountsSame: boolean;
  rejectLog: [number, number];
  /** Reject-log entries that differ (position by position). */
  rejectLogChanged: number;
  /** Scored sites, or undefined if either result has no `site_scores`. */
  sites?: [number, number];
  /** Sites whose pair, rank or level differs (position by position). */
  sitesMoved?: number;
  /** Largest |p| difference over sites at the same position. */
  maxSiteDp?: number;
  /** The first few differences, for a person to read. */
  notes: string[];
}

function strip(row: any, fields: string[]): string {
  const out: any = {};
  for (const k of Object.keys(row).sort())
    if (!fields.includes(k)) out[k] = row[k];
  return JSON.stringify(out);
}

/** A reject-log entry's p, if it has one (below_threshold entries). */
const rejectP = (r: any) =>
  typeof r?.prob_merge === "number" ? r.prob_merge : undefined;

export function compareResults(a: any, b: any, tol = 1e-5): ResultComparison {
  const notes: string[] = [];
  const note = (s: string) => {
    if (notes.length < 12) notes.push(s);
  };
  const ra: any[] = a.candidates ?? [];
  const rb: any[] = b.candidates ?? [];
  let rowsMoved = Math.abs(ra.length - rb.length);
  let rowsChanged = 0;
  let maxRowDp = 0;
  let pOver = false;
  for (let i = 0; i < Math.min(ra.length, rb.length); ++i) {
    if (ra[i].id !== rb[i].id) {
      rowsMoved++;
      note(`row ${i}: ${ra[i].id} vs ${rb[i].id}`);
      continue;
    }
    if (strip(ra[i], P_FIELDS) !== strip(rb[i], P_FIELDS)) {
      rowsChanged++;
      note(`row ${i} (${ra[i].id}): fields differ`);
    }
    const dp = Math.abs(ra[i].prob_merge - rb[i].prob_merge);
    if (dp > maxRowDp) maxRowDp = dp;
  }
  // Rows carry p rounded to 4 places, so a difference within `tol` can
  // still show as one step of 1e-4 there.
  if (maxRowDp > 1e-4 + 1e-9) pOver = true;

  const rejectCountsSame =
    strip(a.rejected ?? {}, []) === strip(b.rejected ?? {}, []);
  if (!rejectCountsSame) note("reject counts differ");
  const la: any[] = a.rejected_candidates ?? [];
  const lb: any[] = b.rejected_candidates ?? [];
  let rejectLogChanged = Math.abs(la.length - lb.length);
  for (let i = 0; i < Math.min(la.length, lb.length); ++i) {
    const pa = rejectP(la[i]);
    const pb = rejectP(lb[i]);
    if (
      strip(la[i], ["prob_merge"]) !== strip(lb[i], ["prob_merge"]) ||
      (pa === undefined) !== (pb === undefined)
    ) {
      rejectLogChanged++;
      note(`reject ${i}: ${la[i].target_segment_id} ${la[i].reason} differs`);
    } else if (pa !== undefined && Math.abs(pa - pb) > 1e-4 + 1e-9) {
      pOver = true;
      note(`reject ${i}: p ${pa} vs ${pb}`);
    }
  }

  const out: ResultComparison = {
    same: false,
    exact: false,
    rows: [ra.length, rb.length],
    rowsMoved,
    rowsChanged,
    maxRowDp,
    rejectCountsSame,
    rejectLog: [la.length, lb.length],
    rejectLogChanged,
    notes,
  };
  let sitesSame = true;
  let bitEqual =
    maxRowDp === 0 && la.every((r, i) => rejectP(r) === rejectP(lb[i] ?? {}));
  const sa: any[] | undefined = a.site_scores;
  const sb: any[] | undefined = b.site_scores;
  if (sa && sb) {
    let moved = Math.abs(sa.length - sb.length);
    let maxDp = 0;
    for (let i = 0; i < Math.min(sa.length, sb.length); ++i) {
      const x = sa[i];
      const y = sb[i];
      if (x.pair !== y.pair || x.rank !== y.rank || x.hop !== y.hop) {
        moved++;
        note(`site ${i}: ${x.pair}#${x.rank} vs ${y.pair}#${y.rank}`);
        continue;
      }
      const dp = Math.abs(x.p - y.p);
      if (dp > maxDp) maxDp = dp;
    }
    out.sites = [sa.length, sb.length];
    out.sitesMoved = moved;
    out.maxSiteDp = maxDp;
    sitesSame = moved === 0;
    if (maxDp > tol) pOver = true;
    if (maxDp !== 0) bitEqual = false;
  }
  out.same =
    rowsMoved === 0 &&
    rowsChanged === 0 &&
    rejectCountsSame &&
    rejectLogChanged === 0 &&
    sitesSame &&
    !pOver;
  out.exact = out.same && bitEqual;
  return out;
}

/** From the console: `twigCaptureCheck.compare(before, after)`. */
((globalThis as any).twigCaptureCheck ??= {}).compare = compareResults;
