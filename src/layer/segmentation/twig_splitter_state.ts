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
 * The part of the Twig Splitter tab worth putting in a shared link.
 *
 * On the LAYER, not the tab, for the same reason as TwigCaptureState: the
 * tab is built lazily and disposed whenever the panel hides, while the
 * layer's state has to serialise whether or not anyone has looked.
 *
 *   catalogUrl  set only when a link must carry it; otherwise the browser's
 *               remembered directory is used.
 *   file        the result file name. This is what makes the tab non-empty.
 *   all         the all-neurons list is open; `file` is then empty.
 *   site        the site last clicked, so the row can be marked. A link
 *               that names a site opens the file, marks the row and scrolls
 *               to it. It NEVER pre-fills the multicut: following a link
 *               must not arm a graph edit.
 *   minScore, review, sortKey, l2Min, l2Max, synMin, synMax
 *               which rows are shown and in what order. the ranges bound
 *               the piece a cut separates (its smaller side); absent = none.
 *   hideProofread
 *               leaves out the neuron's proofread label, for a blind review
 *               set that mixes in proofread cells. Set by a link only.
 *
 * Deliberately absent: the armed site, the pre-filled points, and what has
 * been cut. The chunkedgraph and the decisions table are the record of
 * those, and a stale claim about them is the error that leads to a bad edit.
 */

import type {
  SplitReviewFilter,
  SplitSortKey,
} from "#src/layer/segmentation/twig_splitter_result.js";
import { NullarySignal } from "#src/util/signal.js";

/** The layer JSON key this tab's state lives under. */
export const TWIG_SPLITTER_JSON_KEY = "twigSplitter";

export const SPLIT_REVIEW_FILTERS: readonly SplitReviewFilter[] = [
  "none",
  "any",
  "done",
  "split_executed",
  "split_rejected",
  "split_unsure",
];

export const SPLIT_SORT_KEYS: readonly SplitSortKey[] = [
  "score",
  "size",
  "synapses",
  "file",
];

export class TwigSplitterState {
  changed = new NullarySignal();
  catalogUrl = "";
  file = "";
  site = "";
  /**
   * Sites with score >= minScore. 0 until stage C has a calibrated
   * threshold: a default that hid rows would hide them for no known reason.
   */
  minScore = 0;
  /**
   * Defaults to "none" (not reviewed): a reviewer opening a neuron wants
   * what is left to do, not sites someone has already judged.
   */
  review: SplitReviewFilter = "none";
  sortKey: SplitSortKey = "score";
  /** Range on the separated piece's L2 nodes; null = no bound. */
  l2Min: number | null = null;
  l2Max: number | null = null;
  /** Range on the separated piece's synapses; null = no bound. */
  synMin: number | null = null;
  synMax: number | null = null;
  hideProofread = false;
  /** The all-neurons list is open, so a reload opens it again. */
  all = false;

  toJSON() {
    // Only what differs from a fresh tab, so an untouched layer adds nothing
    // to the link.
    const x: { [k: string]: unknown } = {};
    if (this.catalogUrl) x.catalogUrl = this.catalogUrl;
    if (this.file) x.file = this.file;
    if (this.site) x.site = this.site;
    if (this.minScore !== 0) x.minScore = this.minScore;
    if (this.review !== "none") x.review = this.review;
    if (this.sortKey !== "score") x.sortKey = this.sortKey;
    for (const k of ["l2Min", "l2Max", "synMin", "synMax"] as const) {
      if (this[k] !== null) x[k] = this[k];
    }
    if (this.hideProofread) x.hideProofread = true;
    if (this.all) x.all = true;
    return Object.keys(x).length ? x : undefined;
  }

  /**
   * Restore, tolerating anything. A link can outlive the file it names or a
   * field's type; none of that may throw, because a restoreState that throws
   * takes the whole viewer down rather than one tab.
   */
  restoreState(obj: unknown) {
    if (obj === undefined || obj === null || typeof obj !== "object") return;
    const o = obj as { [k: string]: unknown };
    if (typeof o.catalogUrl === "string") this.catalogUrl = o.catalogUrl;
    if (typeof o.file === "string") this.file = o.file;
    if (typeof o.site === "string") this.site = o.site;
    if (typeof o.minScore === "number" && Number.isFinite(o.minScore)) {
      this.minScore = Math.min(1, Math.max(0, o.minScore));
    }
    this.review = SPLIT_REVIEW_FILTERS.includes(o.review as SplitReviewFilter)
      ? (o.review as SplitReviewFilter)
      : "none";
    this.sortKey = SPLIT_SORT_KEYS.includes(o.sortKey as SplitSortKey)
      ? (o.sortKey as SplitSortKey)
      : "score";
    const bound = (v: unknown) =>
      typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : null;
    this.l2Min = bound(o.l2Min);
    this.l2Max = bound(o.l2Max);
    this.synMin = bound(o.synMin);
    this.synMax = bound(o.synMax);
    this.hideProofread = o.hideProofread === true;
    this.all = o.all === true;
    this.changed.dispatch();
  }
}
