/**
 * @license
 * Copyright 2026 Kevin Delgado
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
 * Twig Capture: review automated merge proposals inside Neuroglancer.
 *
 * Reads the per-neuron JSON that scripts/run_twigcapture.py writes (one file per
 * target neuron, e.g. <root>_<stamp>.json),
 * lists the candidates it proposed, and lets a proofreader jump to each contact
 * site with both segments selected.
 *
 * A shared results directory is reached through a CATALOG: point the tab at a
 * directory served over HTTP and it offers type-ahead over the root ids it
 * holds; picking one fetches only that neuron's file. The directory needs to
 * send Access-Control-Allow-Origin, and it is read one of two ways:
 *
 *   index.json from scripts/make_results_index.py, preferred, because it
 *   carries candidate and review counts that cost a download to discover; or
 *
 *   the server's own autoindex, parsed for hrefs. Server-specific and
 *   count-free, but it means a directory is usable the moment nginx serves
 *   it, with nothing generated and no step for anyone to forget.
 *
 * The URL is remembered in localStorage, so a reviewer who overrides
 * DEFAULT_CATALOG_URL keeps their choice.
 *
 * The Merge button WRITES TO THE CHUNKEDGRAPH. It calls graphene's
 * mergeSegmentsWithOperation with the two supervoxels and positions that
 * run_twigcapture.py recorded, which is a real edit to shared data, attributed
 * to whoever clicked and visible to everyone. Undo is itself a further edit,
 * not a retraction. Treat every button in here as live.
 *
 * DECISIONS are written to the CAVE table twig_capture_decisions -- see
 * twig_capture_decisions.ts. "Not a merge" and "Unsure" record a judgement
 * and change nothing else; merging records `merge` WITH the operation id, so
 * every row claiming a merge is backed by a real edit. Decisions for the
 * loaded neuron are fetched on load and on Refresh, which is what stops ten
 * reviewers redoing each other's work. A failure to read or write them is
 * reported but never blocks reviewing: the table is a record of review, not a
 * prerequisite for it.
 */

import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import type { Lineage } from "#src/layer/segmentation/twig_capture_branches.js";
import {
  branchIds,
  branchKey,
  buildLineage,
  descendantsOf,
  foldBranches,
  groupBranches,
  isDeeperRow,
  isLevelOne,
  rejectedAncestor,
  wholeBranches,
} from "#src/layer/segmentation/twig_capture_branches.js";
import type {
  DecisionRow,
  DecisionTarget,
  Verdict,
} from "#src/layer/segmentation/twig_capture_decisions.js";
import {
  DecisionStore,
  decisionsAllowed,
  findDecision,
  foldDecision,
  isNotAMerge,
} from "#src/layer/segmentation/twig_capture_decisions.js";
import type { RowChoice } from "#src/layer/segmentation/twig_capture_flow.js";
import {
  isActionable,
  Linger,
  nextRow,
  shouldAdvance,
} from "#src/layer/segmentation/twig_capture_flow.js";
import type {
  HotkeyAction,
  HotkeyMap,
} from "#src/layer/segmentation/twig_capture_hotkeys.js";
import {
  actionFor,
  assignHotkey,
  DEFAULT_HOTKEYS,
  HOTKEY_ACTIONS,
  hotkeyProblem,
  isTypingTarget,
  keyLabel,
  readHotkeys,
  strokeOf,
  writeHotkeys,
} from "#src/layer/segmentation/twig_capture_hotkeys.js";
import {
  pairIds,
  sinkRoots,
} from "#src/layer/segmentation/twig_capture_live.js";
import type {
  NeuronField,
  NeuronFilters,
  NeuronMeta,
} from "#src/layer/segmentation/twig_capture_neurons.js";
import {
  fetchLmbNeuronMeta,
  fetchNeuronMeta,
  fieldOptions,
  hasNeuronFilters,
  NEURON_FIELD_LABELS,
  NEURON_FIELDS,
  NEURON_META_FILE,
  neuronLabel,
  neuronTooltip,
  passesNeuronFilters,
} from "#src/layer/segmentation/twig_capture_neurons.js";
import type { ProofreadMark } from "#src/layer/segmentation/twig_capture_proofread.js";
import {
  fetchProofread,
  isKnownCell,
  proofreadTables,
  proofreadText,
} from "#src/layer/segmentation/twig_capture_proofread.js";
import type {
  CandidateTable,
  Range,
  RangeKey,
} from "#src/layer/segmentation/twig_capture_table.js";
import {
  CANDIDATE_TABLE_FILE,
  fetchCandidateTable,
  emptyRanges,
  newestFirstPerRoot,
  passesRange,
  RANGE_KEYS,
  rangeValue,
} from "#src/layer/segmentation/twig_capture_table.js";
import {
  MERGE_RESULT_FILE_PATTERN,
  fetchCatalogIndex,
  readStoredCatalogUrl as readStoredUrl,
  scrubNonFinite,
  storeCatalogUrl as storeUrl,
} from "#src/layer/segmentation/twig_catalog.js";
import {
  guardEnterAfterRelease,
  releaseFocusAfterUse,
} from "#src/layer/segmentation/twig_focus.js";
import type { TwigDataset } from "#src/layer/segmentation/twig_inference/datasets.js";
import {
  LARGE_MERGE_L2,
  datasetForUrls,
} from "#src/layer/segmentation/twig_inference/datasets.js";
import type { GraphAccess } from "#src/layer/segmentation/twig_inference/pipeline.js";
import { pointInRoot } from "#src/layer/segmentation/twig_inference/pipeline.js";
import {
  caveServer,
  nmToPosition,
  sourceUrls,
} from "#src/layer/segmentation/twig_layer.js";
import {
  LOCAL_RESULT_PREFIX,
  type LocalResultJson,
} from "#src/layer/segmentation/twig_local_results.js";
import {
  isLargeMerge,
  mergeOrder,
} from "#src/layer/segmentation/twig_merge_order.js";
import type { PairRole } from "#src/layer/segmentation/twig_pair_colors.js";
import { pairColors } from "#src/layer/segmentation/twig_pair_colors.js";
import { StatusMessage } from "#src/status.js";
import { Uint64Set } from "#src/uint64_set.js";
import { removeChildren } from "#src/util/dom.js";
import { NullarySignal } from "#src/util/signal.js";
import { Tab } from "#src/widget/tab_view.js";

/** The layer JSON key this tab's state lives under. */
/** Wait this long after an edit in the other pane before re-checking. */
export const EDIT_REFRESH_MS = 800;

export const TWIG_CAPTURE_JSON_KEY = "twigCapture";

/**
 * The part of this tab worth putting in a shared link.
 *
 * It lives on the LAYER, not on the tab, because the tab is constructed
 * lazily (`getter: () => new TwigCaptureTab(this)`) and so does not exist
 * until a reviewer opens it -- while the layer's state has to serialise
 * whether or not anyone has looked.
 *
 * What is here, and why each earns its bytes:
 *
 *   catalogUrl   without it the recipient falls back to their own
 *                localStorage, and the link is not self-contained.
 *   file         the filename, not the root id: a neuron can have several
 *                runs, and a followed-forward root means the file may be
 *                named after a successor. This is what makes the tab
 *                non-empty.
 *   minHops      Twig Linkage: chains with at least this many links; absent = 1.
 *   score        "cnn" when the shared view ranks and filters on the CNN's
 *                probability (pred_local) instead of the default "l2", the
 *                score the run decided on (prob_merge: the L2 tree's where
 *                it ran). Same thing on files without L2 scores.
 *   maxProb      upper bound on p; with minProb a range. Links made before
 *                2026-12-09 may carry probOp "<=" instead, read as 0..minProb.
 *   l2Min, l2Max, synMin, synMax, sitesMin, sitesMax, contactMin,
 *   contactMax, emMin, emMax
 *                ranges on the candidate's L2 node count, its synapses
 *                (cand_synapses_total), the places it touches the neuron
 *                (contact_sites_found), its contact size (contact_voxels)
 *                and its mean EM brightness; absent
 *                means no bound. Older links' l2/l2Op and syn/synOp are read.
 *   minProb, mito, gap, review, sortKey
 *                five scalars that decide WHICH rows are shown and in what
 *                order. Share "the top one by orphan synapses" without the
 *                sort and the row you meant is forty down. mito and review
 *                are facets ("any" / ...), and so is gap ("any" / "hide" /
 *                "only": candidates found only through --contact_gap, which
 *                do not touch the neuron at 32 nm); mito replaced an older pair of
 *                hideMito/mitoOnly booleans, which restoreState still reads
 *                so that links made before 2026-10-06 keep working.
 *   neuron       SeaTable filters on the neuron (super_class, cell_class,
 *                cell_type, status, flow -> chosen value), from the
 *                catalog's neurons.json. Narrow the all-neurons list and the
 *                root-id picker.
 *   candidate    the candidate's target_segment_id, so the row can be
 *                highlighted. The segment id and not `cand_22`, because the
 *                cand_N numbering shifts with ordering and threshold.
 *
 * What is deliberately ABSENT: the merge history and per-row merge status.
 * The chunkedgraph is the record of what has been merged, and the tab
 * re-derives it on load. Shipping a stale claim about what is already merged
 * is the one error here that could lead someone to a bad edit.
 *
 * The candidate list and the catalog are also absent: both are refetched,
 * and embedding them would bloat every link and go stale.
 */
function copyRanges(r: Record<RangeKey, Range>): Record<RangeKey, Range> {
  const out = emptyRanges();
  for (const k of RANGE_KEYS) out[k] = [r[k][0], r[k][1]];
  return out;
}

/**
 * What a fresh tab filters on (2026-12-26): p at or above
 * 0.8, at least one synapse on the candidate, likely mitochondria hidden.
 * Links carry only what differs from these, so a link that clears one of
 * them says so explicitly (synMin: null, mito: "any").
 */
export const DEFAULT_MIN_PROB = 0.8;
export const DEFAULT_MITO = "hide";
export function defaultRanges(): Record<RangeKey, Range> {
  const out = emptyRanges();
  out.syn = [1, null];
  return out;
}

/**
 * Proofread marks the proofread facet asks for per list pass (see
 * proofreadFiltered): 4 batches of 500 per proofreading table.
 */
const PROOFREAD_FILTER_LOOKUPS = 2000;

/**
 * Enclosure (share of the candidate's surface on the neuron) at or above
 * which the organelle facet counts a candidate as wrapped by its neuron.
 * Wider than likely_mito (enclosure > 0.6 AND mean EM < 100): no EM test.
 */
const ORGANELLE_ENCLOSURE = 0.85;

function isOrganelle(c: { enclosure?: number | null }): boolean {
  return c.enclosure != null && c.enclosure >= ORGANELLE_ENCLOSURE;
}

/** The filter row's "i" panel: one short line per control. */
const FILTER_INFO: readonly [string, string][] = [
  ["p", "merge probability (the score chosen under 'score')"],
  ["score", "+L2: CNN refined by the L2-context tree; CNN: the CNN alone"],
  ["L2", "candidate size, in L2 nodes"],
  ["syn", "synapses on the candidate"],
  ["sites", "places it touches the neuron"],
  ["contact", "contact size, in voxels"],
  ["EM", "mean EM brightness of the candidate"],
  ["mito", "likely mitochondrion (enclosure > 0.6 and dark EM)"],
  [
    "organelle",
    `potential organelle, wrapped by the neuron: enclosure \u2265 ${ORGANELLE_ENCLOSURE}`,
  ],
  ["gap", "close to the neuron but not touching"],
  ["large", `over ${LARGE_MERGE_L2} L2 nodes, or size unknown`],
  ["proofread", "candidate is already a proofread cell"],
  ["review", "verdicts recorded so far (anyone's)"],
  ["sort", "order of the list"],
];

export class TwigCaptureState {
  changed = new NullarySignal();
  catalogUrl = "";
  file = "";
  candidate = "";
  minProb = DEFAULT_MIN_PROB;
  /** Upper bound on p; null = none. */
  maxProb: number | null = null;
  /** "any" | "hide" | "only" -- replaced the hideMito/mitoOnly pair. */
  mito = DEFAULT_MITO;
  /** "any" | "hide" | "only": rows found only through --contact_gap. */
  gap = "any";
  /** "any" | "hide" | "only": enclosure >= ORGANELLE_ENCLOSURE. */
  organelle = "any";
  /** "any" | "hide" | "only": partners above LARGE_MERGE_L2 (or unknown size). */
  large = "any";
  /**
   * "any" | "hide" | "only": candidates a proofreading table already marks
   * (or recorded as a new neuron), i.e. a merge would join two cells.
   */
  proofread = "any";
  /**
   * "any" | "none" | "done" | or one of the verdicts. Defaults to "none"
   * (not reviewed): a reviewer opening a neuron wants what is left to do,
   * not rows someone has already judged.
   */
  review = "none";
  sortKey = "prob";
  /** "l2" (prob_merge, the decided score) | "cnn" (pred_local). */
  score = "l2";
  /** Twig Linkage: chains with at least this many links. */
  minHops = 1;
  /** Min-max ranges on candidate fields; null = no bound on that side. */
  ranges: Record<RangeKey, Range> = defaultRanges();
  /** SeaTable neuron filters: field -> value; absent means any. */
  neuron: NeuronFilters = {};

  toJSON() {
    // Only the fields that differ from a fresh tab, so an untouched layer
    // adds nothing to the state. Neuroglancer links get pasted into chat
    // windows and issue trackers; every key costs.
    const x: { [k: string]: any } = {};
    if (this.catalogUrl) x.catalogUrl = this.catalogUrl;
    if (this.file) x.file = this.file;
    if (this.candidate) x.candidate = this.candidate;
    if (this.minProb !== DEFAULT_MIN_PROB) x.minProb = this.minProb;
    if (this.maxProb !== null) x.maxProb = this.maxProb;
    if (this.mito !== DEFAULT_MITO) x.mito = this.mito;
    if (this.gap !== "any") x.gap = this.gap;
    if (this.organelle !== "any") x.organelle = this.organelle;
    if (this.large !== "any") x.large = this.large;
    if (this.proofread !== "any") x.proofread = this.proofread;
    if (this.review !== "none") x.review = this.review;
    if (this.sortKey !== "prob") x.sortKey = this.sortKey;
    if (this.score !== "l2") x.score = this.score;
    if (this.minHops !== 1) x.minHops = this.minHops;
    const d = defaultRanges();
    for (const k of RANGE_KEYS) {
      const [lo, hi] = this.ranges[k];
      // null is written when it clears a default bound (synMin: null).
      if (lo !== d[k][0]) x[`${k}Min`] = lo;
      if (hi !== d[k][1]) x[`${k}Max`] = hi;
    }
    if (hasNeuronFilters(this.neuron)) {
      const n: { [k: string]: string } = {};
      for (const f of NEURON_FIELDS) if (this.neuron[f]) n[f] = this.neuron[f]!;
      x.neuron = n;
    }
    return Object.keys(x).length ? x : undefined;
  }

  /**
   * Restore, tolerating anything. A link can outlive the file it names, the
   * directory it was served from, or a field's type; none of that may throw,
   * because a restoreState that throws takes the whole viewer down rather
   * than one tab.
   */
  restoreState(obj: unknown) {
    if (obj === undefined || obj === null || typeof obj !== "object") return;
    const o = obj as { [k: string]: any };
    if (typeof o.catalogUrl === "string") this.catalogUrl = o.catalogUrl;
    if (typeof o.file === "string") this.file = o.file;
    if (typeof o.candidate === "string") this.candidate = o.candidate;
    const num = (v: unknown) =>
      typeof v === "number" && Number.isFinite(v) ? v : null;
    if (num(o.minProb) !== null) this.minProb = o.minProb;
    this.maxProb = num(o.maxProb);
    // Links made before 2026-12-09: probOp "<=" meant p at or below minProb.
    if (o.probOp === "<=") {
      this.maxProb = this.minProb;
      this.minProb = 0;
    }
    // Links made before 2026-10-06 carry the hideMito/mitoOnly booleans, and
    // those links are already pasted into chats and tickets. Read them, then
    // let the new key win if both somehow appear.
    this.mito =
      o.hideMito === true
        ? "hide"
        : o.mitoOnly === true
          ? "only"
          : DEFAULT_MITO;
    if (["any", "hide", "only"].includes(o.mito)) this.mito = o.mito;
    this.gap = ["hide", "only"].includes(o.gap) ? o.gap : "any";
    this.organelle = ["hide", "only"].includes(o.organelle)
      ? o.organelle
      : "any";
    this.large = ["hide", "only"].includes(o.large) ? o.large : "any";
    this.proofread = ["hide", "only"].includes(o.proofread)
      ? o.proofread
      : "any";
    this.review = [
      "any",
      "none",
      "done",
      "merge",
      "no_merge",
      "unsure",
      "new_neuron",
      "split_needed",
    ].includes(o.review)
      ? o.review
      : "none";
    if (["prob", "size", "contact", "synapses"].includes(o.sortKey))
      this.sortKey = o.sortKey;
    this.score = o.score === "cnn" ? "cnn" : "l2";
    this.minHops =
      typeof o.minHops === "number" && o.minHops >= 1
        ? Math.round(o.minHops)
        : 1;
    // An absent key is the default bound; a key present as null clears it.
    const d = defaultRanges();
    this.ranges = defaultRanges();
    for (const k of RANGE_KEYS) {
      const lo = `${k}Min`;
      const hi = `${k}Max`;
      this.ranges[k] = [
        lo in o ? num(o[lo]) : d[k][0],
        hi in o ? num(o[hi]) : d[k][1],
      ];
    }
    // Links made on 2026-12-09 before ranges: one bound and its side.
    for (const k of ["l2", "syn"] as const) {
      const v = num(o[k]);
      if (v === null) continue;
      if (o[`${k}Op`] === ">=") this.ranges[k][0] = v;
      else this.ranges[k][1] = v;
    }
    // Only known fields with string values; anything else is dropped.
    const neuron: NeuronFilters = {};
    if (o.neuron !== null && typeof o.neuron === "object") {
      for (const f of NEURON_FIELDS) {
        const v = o.neuron[f];
        if (typeof v === "string" && v !== "") neuron[f] = v;
      }
    }
    this.neuron = neuron;
    this.changed.dispatch();
  }
}

/**
 * Sided buttons that are BUILT BUT NOT SHOWN, as "<verdict>:<role>".
 *
 * Hiding, not removing. Every verdict here is still a real Verdict: still
 * written if a row already carries it, still read back, still shown as a
 * chip, still selectable in the review filter. Only the button that would
 * create a NEW one is withheld, so turning one back on means deleting a
 * line from this set -- not restoring code from git history.
 *
 * Roles are the per-cell groups': "neuron" (the proofread cell under review,
 * neuron-first), "seed" (the orphan being grown, orphan-first), "via" (a
 * chain intermediate) and "candidate".
 *
 * Empty since 2026-12-07: the user asked for New neuron and Split needed on
 * both sides of every pair, the neuron under review included (it can carry
 * a false merge too). It hid split_needed:neuron before.
 */
const HIDDEN_SIDED_BUTTONS: ReadonlySet<string> = new Set<string>([]);

/**
 * Datastacks whose rows offer the "New neuron" button. BANC only for now
 * (2026-12-17); add a datastack here to turn it on there. Hiding, not
 * removing, as for HIDDEN_SIDED_BUTTONS: rows already tagged new_neuron are
 * still read back, shown as chips and selectable in the review filter on
 * every dataset -- only the button that would write a new one is withheld.
 */
const NEW_NEURON_DATASTACKS: ReadonlySet<string> = new Set<string>([
  "brain_and_nerve_cord",
]);

function newNeuronOffered(datastack: string | undefined): boolean {
  return datastack !== undefined && NEW_NEURON_DATASTACKS.has(datastack);
}

/**
 * Draw the per-candidate synapse line ("syn  orphan total 7  .  wide T 3/1
 * O 0/2")?
 *
 * Off. Hiding, not removing: makeSynapseLine() and every field it reads are
 * untouched, so this is one word to turn back on.
 *
 * Its first number, `orphan total`, is ALREADY on the main row as the "7
 * syn" chip -- the same `cand_synapses_total`, rendered twice. That chip is
 * where it belongs (for BANC, synapses gained is the metric, so it is read
 * while scanning), which left this line adding only `wide`: four more
 * numbers under a T/O convention that needs its tooltip to decode, and
 * absent altogether on older files or runs with no synapse index. A whole
 * line per candidate, on several hundred candidates, for a breakdown nobody
 * is reviewing on at the moment.
 *
 * Typed `boolean` rather than inferred `false` so the call site below does
 * not read as unreachable code.
 */
const SHOW_SYNAPSE_LINE: boolean = false;

/**
 * The seed of an orphan-first result: the result's root id (seed_id), which
 * is what the sink side of every hop grew from. Falls back to the
 * candidate's parent_root.
 */
function ref0Seed(
  active: { root_id: string } | undefined,
  candidate: TwigCandidate,
): string {
  // The row's own neuron first: in a combined list the active result's
  // root_id is not this row's neuron.
  return candidate._root ?? active?.root_id ?? candidate.parent_root ?? "";
}

/** One candidate as run_twigcapture.py emits it. */
interface TwigCandidate {
  id: string;
  target_segment_id: string;
  /**
   * Orphan-first results only (run_twigcapture_v2_orph.py): the root the
   * candidate joins, i.e. the growing seed object (the merge_sink side), and
   * the hop it was found on. Their presence is what marks a candidate as
   * orphan-first.
   */
  parent_root?: string;
  /**
   * In-browser results with level > 1 (twig_inference/pipeline.ts): the
   * earlier suggestion this candidate attaches to, when that is not the
   * neuron itself. Its merge_sink lies on via_root.
   */
  via_root?: string;
  hop?: number;
  confidence?: number;
  prob_merge: number;
  pred_local?: number;
  /**
   * v2.5 (run_twigcapture_v2_5.py): the L2-context tree's probability,
   * tree(logit(pred_local), L2 features). null where the tree did not score
   * the row (l2_status says why), absent in older files. prob_merge is this
   * where it is set, else pred_local.
   */
  pred_l2?: number | null;
  l2_status?: string;
  pred_context?: number;
  coordinate_nm: [number, number, number];
  num_l2_nodes: number;
  // added 2026-09-23; absent in files written before then
  contact_voxels?: number | null;
  cand_voxels?: number | null;
  cand_size_um3?: number | null;
  segment_size_um3?: number | null;
  segment_max_dt_nm?: number | null;
  em_zero_frac?: number | null;
  enclosure?: number | null;
  cand_em_mean?: number | null;
  /** Places the candidate touches the neuron. */
  contact_sites_found?: number | null;
  likely_mito?: boolean;
  /** Found only through the runner's --contact_gap (no 32 nm contact). */
  gap_contact?: boolean;
  description?: string;
  // added 2026-09-24: what the chunkedgraph /merge endpoint needs. Supervoxels
  // are immutable, so these stay valid however much the graph is edited --
  // unlike target_segment_id, which is a root as of inference time.
  merge_sink?: MergeEndpoint | null;
  merge_source?: MergeEndpoint | null;
  // added 2026-09-30. Null means NOT COUNTED, which is a different fact from
  // a zero count: null when the run had no synapse index. Files written
  // before 2026-09-30 omit these keys entirely.
  synapses_local?: SynapseCounts | null;
  /**
   * The wide counting window, sized by filtering.synapse_count_box_nm.
   *
   * Called synapses_context in files written on 2026-09-30 before the window
   * was decoupled from which models run; read both so those still display.
   */
  synapses_wide?: SynapseCounts | null;
  synapses_context?: SynapseCounts | null;
  /**
   * Synapses on the candidate's WHOLE extent, not just a counted window.
   *
   * This is the number a merge actually adds to the completion rate, and it
   * is what ranking should use. The windowed counts above see a mean of 76%
   * of a fragment's synapses and correlate at Spearman 0.70 with the true
   * total -- fine as a filter, too noisy as an ordering. Null in runs
   * without a supervoxel_synapses table.
   */
  cand_synapses_total?: number | null;
  /**
   * Which result file this candidate came from, set on load (parseResult) or
   * by the all-neurons table. `id` (cand_N) is unique only within one file,
   * so per-row state is keyed by file and id together -- see rowKey().
   */
  _file?: string;
  /** The neuron's root as recorded in that file (inference time). */
  _root?: string;
  /**
   * A row from the all-neurons table: display fields only. Acting on it
   * fetches the neuron's file for the full record (ensureFull).
   */
  _lite?: boolean;
  // --- orphan-first (run_twigcapture_v2_orph.py) -------------------------
  // Absent in forward v2 files, so every use is guarded. (hop and
  // parent_root are declared above.)
  /** Hops from the seed along this candidate's own ancestry. */
  depth?: number;
  /** True when this candidate is a catalogued cell, i.e. the chain ended. */
  is_cell?: boolean;
}

/** Per-row state key: cand_N is only unique within one result file. */
function rowKey(c: TwigCandidate): string {
  return `${c._file ?? ""}#${c.id}`;
}

/** Is `root` one of the staged neurons (not a candidate)? */
function isStagedNeuron(
  stage: { neurons: Map<string, bigint> },
  root: bigint,
): boolean {
  for (const r of stage.neurons.values()) if (r === root) return true;
  return false;
}

/** The result files a list of rows comes from, in order of first appearance. */
function rowFiles(rows: TwigCandidate[], fallback: { name: string }): string[] {
  return [...new Set(rows.map((c) => c._file ?? fallback.name))];
}

/**
 * How one merge attempt ended. `skipped` is a staged run declining a row it
 * would otherwise have to ask about; `cancelled` is a reviewer saying no.
 */
type MergeOutcome = "merged" | "already" | "skipped" | "failed" | "cancelled";

/** A full candidate record together with the result file it belongs to. */
interface RowRef {
  result: TwigResult;
  candidate: TwigCandidate;
}

/**
 * The all-neurons view renders this many rows at a time; "Show next" adds
 * another page. Rows are DOM nodes with listeners, and BANC alone has 1.56M
 * candidates, so the list is paged rather than drawn whole.
 */
const ALL_NEURONS_PAGE = 100;

/**
 * Real synapses inside one scoring window, attributed by supervoxel.
 *
 * `total` is every synapse in the box from any neuron, so the four
 * attributed fields do not sum to it -- most of what is in the box belongs
 * to neither of these two segments.
 */
interface SynapseCounts {
  total: number;
  target_pre: number;
  target_post: number;
  cand_pre: number;
  cand_post: number;
  /** Synapses FROM one of this pair TO the other. Argues against merging. */
  between: number;
}

interface MergeEndpoint {
  supervoxel_id: string;
  coordinate_nm: [number, number, number];
}

/**
 * The slice of graphene's GrapheneGraphSource this tab uses.
 *
 * Probed structurally rather than imported: the abstract SegmentationGraphSource
 * exposes merge(a, b), but graphene's implementation of it is a stub that
 * returns 0n and performs no edit. The working path is graphServer, and a
 * non-graphene graph simply will not have it.
 */
/**
 * Whether this browser has already been told, once, that a merge edits the
 * shared segmentation under the user's name. Storage can be unavailable
 * (private window, blocked site data); then the notice shows once per page.
 */
const NEXT_AFTER_MERGE_KEY = "neuroglancer-twig-capture-next-after-merge";
function readNextAfterMerge(): boolean {
  try {
    return localStorage.getItem(NEXT_AFTER_MERGE_KEY) !== "0";
  } catch {
    return true;
  }
}
const MERGE_NOTICE_KEY = "neuroglancer-twig-capture-merge-notice-seen";
let mergeNoticeSeenThisPage = false;
function mergeNoticeSeen(): boolean {
  if (mergeNoticeSeenThisPage) return true;
  try {
    return localStorage.getItem(MERGE_NOTICE_KEY) === "1";
  } catch {
    return false;
  }
}
function markMergeNoticeSeen() {
  mergeNoticeSeenThisPage = true;
  try {
    localStorage.setItem(MERGE_NOTICE_KEY, "1");
  } catch {
    // remembered for this page only
  }
}

/** See TwigCaptureTab.graphene(): one quiet view per graph object. */
const quietGraphs = new WeakMap<object, GrapheneLike>();

/** Say that a graph edit is slow after this long ... */
const SLOW_EDIT_MS = 8000;
/** ... and give up on it after this long, so later edits are not stuck
 * queued behind a request the server never answers. */
const EDIT_TIMEOUT_MS = 90000;

interface GrapheneLike {
  getRoot?(id: bigint, timestamp?: number): Promise<bigint>;
  graphServer?: {
    mergeSegmentsWithOperation(
      first: { segmentId: bigint; rootId: bigint; position: Float32Array },
      second: { segmentId: bigint; rootId: bigint; position: Float32Array },
      signal?: AbortSignal,
    ): Promise<{ newRoot: bigint; operationId: string | undefined }>;
    undoOperation(operationId: string): Promise<{
      newRoots: bigint[];
      operationId: string | undefined;
    }>;
  };
  state?: { replaceSegments(oldValues: Uint64Set, newValues: Uint64Set): void };
  /** Authenticated chunkedgraph GET (GrapheneGraphSource.fetchGraph). */
  fetchGraph?(path: string, init?: RequestInit): Promise<Response>;
}

/** One row of index.json, as scripts/make_results_index.py writes it. */
interface CatalogEntry {
  file: string;
  root_id: string;
  /** The datastack the run was against; the same for every entry. */
  dataset?: string;
  timestamp?: string;
  candidate_count?: number;
  n_review?: number;
  n_likely_mito?: number;
}

interface TwigResult {
  name: string;
  root_id: string;
  timestamp?: string;
  dataset?: string;
  models_used?: string;
  /** Runner version and model files, for the summary's model name. */
  pipeline_version?: string;
  local_model?: string;
  local_model_sha256?: string;
  l2_tree?: string;
  l2_tree_sha256?: string;
  merge_threshold?: number;
  connectivity?: number;
  candidate_count?: number;
  candidates: TwigCandidate[];
  rejected?: Record<string, number>;
  /**
   * The wide counting box in nm, from filters.synapse_box_wide_nm.
   *
   * Carried so the tooltip can state the real range rather than a hardcoded
   * "4 um": the box is a config value (filtering.synapse_count_box_nm) and
   * is expected to widen.
   */
  synapse_box_wide_nm?: [number, number, number];
  /**
   * Set on a combined list: the result files of the neurons it joins. Each
   * row keeps its own file (_file) and neuron (_root); the graph check,
   * decisions and staging work per member neuron.
   */
  members?: string[];
  // --- orphan-first ------------------------------------------------------
  /** "orphan_first" selects the chain view; undefined is a forward v2 file. */
  mode?: string;
  seed_id?: string;
  outcome?: string;
  reached_cell?: string | null;
  n_hops?: number;
  n_merges?: number;
  /** Product along the ancestry of the cell reached -- NOT over all merges. */
  path_probability?: number | null;
  path_to_cell?: string[];
  // --- in-browser runs still going --------------------------------------
  /** The suggestions so far of a Twig Selector run that has not finished. */
  partial?: boolean;
  /** A partial result whose run was stopped or failed: it will not grow. */
  stopped?: boolean;
  binned_regions_searched?: number;
  binned_regions_total?: number;
  /** The store's object this was parsed from, to tell when it is stale. */
  source?: unknown;
}

/**
 * Short names of the models in models/REGISTRY.md (twigcapture repo), by the
 * sha256 prefix each result records. A model not listed here shows its
 * prefix; add it when REGISTRY names it.
 */
const CNN_NAMES: Record<string, string> = {
  "2ecf8ec2f9cb80ef": "M3",
  f840b0f3bbf846a5: "M2",
  "788c8586bbb1caca": "M1",
};
const L2_TREE_NAMES: Record<string, string> = {
  "4ba0da5aed05a955": "L2gt",
  "78d2860444f94848": "L2",
  "8739a6beda109204": "L2",
};

/** "M3+L2gt (v2.6)"; a browser run keeps its models_used text. */
function modelLabel(r: TwigResult): string | undefined {
  const cnn = r.local_model_sha256
    ? (CNN_NAMES[r.local_model_sha256] ??
      `CNN ${r.local_model_sha256.slice(0, 7)}`)
    : undefined;
  if (cnn === undefined)
    return r.models_used ? `model ${r.models_used}` : undefined;
  const tree = r.l2_tree_sha256
    ? `+${L2_TREE_NAMES[r.l2_tree_sha256] ?? `L2 ${r.l2_tree_sha256.slice(0, 7)}`}`
    : "";
  return `${cnn}${tree}${r.pipeline_version ? ` (${r.pipeline_version})` : ""}`;
}

/** The run's settings, for the summary line's tooltip. */
function runDetails(r: TwigResult): string {
  const lines: string[] = [];
  if (r.pipeline_version) lines.push(`pipeline ${r.pipeline_version}`);
  if (r.local_model) lines.push(`CNN ${r.local_model}`);
  if (r.l2_tree) lines.push(`L2 tree ${r.l2_tree}`);
  if (r.models_used && !r.local_model) lines.push(`model ${r.models_used}`);
  if (r.connectivity !== undefined)
    lines.push(`${r.connectivity === 3 ? 26 : 6}-connectivity`);
  if (r.merge_threshold !== undefined)
    lines.push(`saved at p >= ${r.merge_threshold}`);
  if (r.timestamp) lines.push(`run ${r.timestamp.slice(0, 16)}`);
  return lines.join("\n");
}

/** One list of the candidates of several neurons' results. */
function combineResults(results: TwigResult[]): TwigResult {
  const stamp = new Date().toISOString().replace(/[-:]/g, "").slice(0, 15);
  return {
    name: `${LOCAL_RESULT_PREFIX}multi_${results.length}_${stamp}.json`,
    root_id: results.map((r) => r.root_id).join(","),
    timestamp: new Date().toISOString(),
    dataset: results[0]?.dataset,
    models_used: [...new Set(results.map((r) => r.models_used))].join("; "),
    merge_threshold: results[0]?.merge_threshold,
    candidates: results.flatMap((r) => r.candidates),
    members: results.map((r) => r.name),
  };
}

function parseResult(name: string, text: string): TwigResult {
  // run_twigcapture writes NaN for the unused branch, which JSON.parse rejects.
  // Only bare tokens are replaced, never anything inside a string.
  return parseResultObject(name, JSON.parse(scrubNonFinite(text)));
}

/**
 * A parsed result object -> TwigResult. Also the entry point for results
 * computed in this browser (twig_local_results.ts), which are already
 * objects. Candidates are copied so the stored object is not stamped.
 */
function parseResultObject(name: string, obj: any): TwigResult {
  if (!Array.isArray(obj.candidates)) {
    throw new Error(`${name}: no "candidates" array -- not an AMP result file`);
  }
  // Orphan-first files (run_twigcapture_v2_orph.py) name their root seed_id.
  const rootId = String(obj.root_id ?? obj.seed_id ?? "unknown");
  // Level 1 only: deeper rows are reviewed in Twig Linkage.
  const candidates = (obj.candidates as TwigCandidate[])
    .map((c) => ({ ...c, _file: name, _root: rootId }))
    .filter(isLevelOne);
  return {
    name,
    root_id: rootId,
    timestamp: obj.timestamp,
    dataset: obj.dataset,
    models_used: obj.models_used,
    pipeline_version: obj.pipeline_version ?? undefined,
    local_model: obj.local_model ?? undefined,
    local_model_sha256: obj.local_model_sha256 ?? undefined,
    l2_tree: obj.l2_tree ?? undefined,
    l2_tree_sha256: obj.l2_tree_sha256 ?? undefined,
    merge_threshold: obj.merge_threshold,
    connectivity: obj.connectivity,
    candidate_count: obj.candidate_count,
    candidates,
    rejected: obj.rejected,
    synapse_box_wide_nm: obj.filters?.synapse_box_wide_nm ?? undefined,
    mode: obj.mode,
    seed_id: obj.seed_id === undefined ? undefined : String(obj.seed_id),
    outcome: obj.outcome,
    reached_cell: obj.reached_cell == null ? null : String(obj.reached_cell),
    n_hops: obj.n_hops,
    n_merges: obj.n_merges,
    path_probability: obj.path_probability ?? null,
    path_to_cell: Array.isArray(obj.path_to_cell)
      ? (obj.path_to_cell as string[])
      : undefined,
    partial: obj.partial === true ? true : undefined,
    stopped: obj.stopped === true ? true : undefined,
    binned_regions_searched: obj.binned_regions_searched,
    binned_regions_total: obj.binned_regions_total,
  };
}

// The catalog URL is per-browser, not per-link: a lab points every reviewer at
// the same served directory once. localStorage can throw (private windows,
// blocked site data), so every access is guarded and an empty string is a
// perfectly good fallback.
const CATALOG_URL_KEY = "neuroglancer-twig-capture-catalog-url";

/**
 * Where results live unless a reviewer has pointed this browser elsewhere.
 *
 * Aedes only for now. When BANC results are published this stops being a
 * constant and becomes a per-dataset choice -- the two cannot share a
 * directory, because a candidate's ids are only meaningful in its own
 * datastack.
 */
/**
 * Version of THIS TAB, shown in its footer. Bump it with any change a
 * reviewer could notice.
 *
 * It is here rather than derived from the build because the thing a reviewer
 * needs to quote in a bug report is "which Twig Capture", not "which
 * Neuroglancer" -- this tab moves far faster than the fork around it, and a
 * git hash tells them nothing they can say out loud.
 *
 * v1.0 (2026-09-30): first version fit to hand to someone else. Catalog from
 * a served directory, per-candidate synapse counts, merge with undo/redo, the
 * already-merged and changed-hands checks on load.
 *
 * v1.1 (2026-11-21): an all-neurons view when no root id is chosen (every
 * candidate in the catalog that passes the filters, from candidates.json.gz,
 * with merge and verdicts inline), and a p >= / p <= toggle.
 *
 * v1.2 (2026-11-21): Stage all -> review -> Merge staged, one neuron at a
 * time, replacing the never-enabled Merge all; and optional neuron filters
 * (super class, class, type, status, flow) from the catalog's neurons.json,
 * a cache of the project's SeaTable.
 *
 * v2.0 (2026-12-21): the review flow since v1.3 -- hotkeys and auto next,
 * Undo on the row, Split needed and New neuron per cell, the CNN / +L2
 * score switch, Twig Linkage chains -- plus collapsible filters with an
 * "i" key and the large and proofread facets.
 */
const TWIG_CAPTURE_VERSION = "v2.0";
const TWIG_CAPTURE_DATE = "20261221";

const DEFAULT_CATALOG_URL =
  "https://catmaid2.hms.harvard.edu/twigcapture_aedes/";

/**
 * The remembered catalog, per dataset: a reviewer who works on BANC and on
 * Aedes must not have one's catalog carried over to the other. Falls back to
 * the dataset's own catalog, then to the old shared key and default.
 */
function readStoredCatalogUrl(dataset?: TwigDataset): string {
  return readStoredUrl(
    CATALOG_URL_KEY,
    dataset?.key,
    dataset?.catalogUrl ?? DEFAULT_CATALOG_URL,
  );
}

function storeCatalogUrl(url: string, dataset?: TwigDataset) {
  storeUrl(CATALOG_URL_KEY, dataset?.key, url);
}

/**
 * Synapses carried by the CANDIDATE, for ranking.
 *
 * pre + post, on the candidate only -- the target's own synapses say nothing
 * about whether this twig is worth attaching, and `total` is the neuropil's
 * density, which the search already filtered on.
 *
 * Prefers the wider window where a run has both: the local box is ~1 um^3
 * and reads zero for the great majority of candidates, so ranking by it
 * sorts almost nothing. Absent counts rank as 0, which puts files with no
 * synapse index at the bottom rather than the top.
 */
function candSynapses(c: TwigCandidate): number {
  // The whole-fragment count when the run has it. Falling back to a window
  // is a last resort: the wide box sees a mean of 76% of a fragment's
  // synapses, so ranking by it demotes exactly the fragments that extend
  // furthest -- which tend to be the ones worth attaching.
  if (c.cand_synapses_total != null) return c.cand_synapses_total;
  const w = c.synapses_wide ?? c.synapses_context ?? c.synapses_local;
  return w === null || w === undefined ? 0 : w.cand_pre + w.cand_post;
}

function fmt(x: number | null | undefined, digits = 3): string {
  return x === null || x === undefined || Number.isNaN(x)
    ? "–"
    : x.toFixed(digits);
}

/** The CNN's probability: pred_local, or prob_merge in files without it. */
function cnnProb(c: TwigCandidate): number {
  return c.pred_local ?? c.prob_merge;
}

/** Was the row written by a v2.5 run, i.e. does it carry an L2 field? */
function hasL2Field(c: TwigCandidate): boolean {
  return c.pred_l2 !== undefined;
}

export class TwigCaptureTab extends Tab {
  private results: TwigResult[] = [];
  private active: TwigResult | undefined;

  private fileSelect = document.createElement("select");
  private rootInput = document.createElement("input");
  private rootList = document.createElement("datalist");
  private catalogStatus = document.createElement("span");
  private catalog: CatalogEntry[] = [];
  private catalogUrl = "";
  private mitoSelect: HTMLSelectElement | undefined;
  private gapSelect: HTMLSelectElement | undefined;
  private largeSelect: HTMLSelectElement | undefined;
  private organelleSelect: HTMLSelectElement | undefined;
  private proofreadSelect: HTMLSelectElement | undefined;
  private reviewSelect: HTMLSelectElement | undefined;
  private mergeAllButton = document.createElement("button");
  /** candidate id -> outcome, so a row is not offered twice. */
  private mergeStatus = new Map<
    string,
    "queued" | "merging" | "done" | "failed" | "already" | "skipped"
  >();
  /**
   * Graph edits (Merge, Undo/Redo, Merge staged) run strictly one at a time.
   * Each merge gives the neuron a new root, and the chunkedgraph locks the
   * root while it edits: clicking Merge down a list used to fire several
   * edits at once on the same neuron, which was slow and often ended in
   * "Retry". Clicks now queue here and the row reads "Queued" until its turn.
   */
  private editQueue: Promise<unknown> = Promise.resolve();
  /** Why a staged merge was skipped rather than made, by rowKey. */
  private skipReason = new Map<string, string>();
  private refreshButton = document.createElement("button");

  /**
   * Decisions already recorded in CAVE for the active neuron, keyed by
   * target_segment_id. Refilled on load and on Refresh, so a reviewer sees
   * what other people have already judged instead of redoing it.
   */
  /**
   * Which result file the list was last rendered for, so render() can tell a
   * re-render of the SAME list from a switch to a different one.
   */
  private lastRenderedFile: string | undefined;
  private decisions = new Map<string, DecisionRow>();
  private decisionStore: DecisionStore | undefined;
  /**
   * Proofread marks by root id (twig_capture_proofread.ts), for the labels
   * beside "neuron ..." and "candidate ...". Fetched lazily for the rows on
   * screen, in one batch per render; `proofreadFor` is the datastack the
   * cache belongs to.
   */
  private proofread = new Map<string, ProofreadMark>();
  private proofreadQueue = new Set<string>();
  private proofreadScheduled = false;
  private proofreadFor = "";
  private proofreadFailed = false;
  /** Cells recorded as new_neuron in twig_capture_decisions (any reviewer):
   * counted as proofread. Loaded once per datastack; see proofreadMark. */
  private newNeuronCells = new Set<string>();
  private newNeuronCellsFor: string | undefined;
  /** A supervoxel of each queued root, to follow it if it is out of date. */
  private proofreadSv = new Map<string, string>();
  /** The result file of a queued neuron root, when no supervoxel is known. */
  private proofreadFile = new Map<string, string>();
  /** The result whose cell was last shown because it had no candidates. */
  private cellShownFor = "";
  /** Rows (rowKey) whose decision POST is in flight, so the row can show it. */
  private deciding = new Set<string>();
  /**
   * Each neuron's root TODAY, by result file name; changes with every merge
   * in this tab. Per file rather than one value because the all-neurons view
   * merges into many neurons.
   */
  private targetRoots = new Map<string, bigint>();
  /** The re-check after an edit in the Twig Splitter, pending. */
  private editRefresh: ReturnType<typeof setTimeout> | undefined;

  // ---- all-neurons view ----------------------------------------------------
  /** The catalog's candidates.json.gz, once fetched. */
  private table: CandidateTable | undefined;
  /** Which catalog `table` (and tableState) belong to. */
  private tableFor = "";
  private tableState: "none" | "loading" | "ready" | "missing" | "error" =
    "none";
  private tableError = "";
  /** Every decision in the table, by candidate id (all-neurons view). */
  private allDecisions = new Map<string, DecisionRow>();
  /** Bumped whenever allDecisions changes; part of the filter cache key. */
  private allDecisionsVersion = 0;
  /** Rows of the filtered all-neurons list currently rendered. */
  private allShown = ALL_NEURONS_PAGE;
  private allFiltered:
    | { table: CandidateTable; key: string; rows: TwigCandidate[] }
    | undefined;
  /** Full result files fetched to act on table rows, by file name. */
  private fileCache = new Map<string, Promise<TwigResult>>();
  private allButton = document.createElement("button");

  // ---- SeaTable neuron filters ----------------------------------------------
  /** The catalog's neurons.json, once fetched; undefined when it has none. */
  private neuronMeta: NeuronMeta | undefined;
  /** Which catalog neuronMeta belongs to. */
  private neuronMetaFor = "";
  private neuronFilters: NeuronFilters = {};
  private neuronRow = document.createElement("div");
  /**
   * Are the neuron filter selects shown? Collapsed by default: five selects
   * is a lot of row for something most reviews never touch. Purely local --
   * not published, so a shared link carries the filters themselves but not
   * whether the person who sent it had the selects open.
   */
  private neuronFiltersOpen = false;

  // ---- stage, review, merge staged ------------------------------------------
  /**
   * Candidates of ONE neuron staged for a sequential merge. `rows` is frozen
   * when staged -- what is listed is exactly what Merge staged will act on,
   * whatever the filters do meanwhile -- and `selected` is what is still
   * ticked. `roots` holds each candidate's root today, for showing it, and
   * `neuron` the neuron's, which stays shown whatever is unticked.
   */
  private stage:
    | {
        file: string;
        rows: TwigCandidate[];
        selected: Set<string>;
        roots: Map<string, bigint>;
        /**
         * Each staged neuron's root today, by its result file. One entry for
         * a single neuron; several when a combined list (several neurons
         * opened together from the Twig Selector) is staged.
         */
        neurons: Map<string, bigint>;
        /**
         * Built a row at a time with each row's Stage button, in the
         * one-neuron view, rather than frozen by Stage all. The filtered
         * list stays on screen and the view keeps showing one pair at a
         * time; Merge staged and every rule above are the same.
         */
        picked?: boolean;
      }
    | undefined;
  /** A Merge staged run in progress. */
  private batch: { stop: boolean; done: number; total: number } | undefined;
  private clearStageButton = document.createElement("button");
  /**
   * The staged list and the 3D view are kept in step, both ways. Pointing at
   * a staged fragment in the view marks its row (and scrolls it into sight);
   * hiding a fragment in the view (double-click, or unticking it in the
   * segment list) unticks its row, and showing it again ticks it.
   * `stageRowEls` is the rows as last drawn, by rowKey; `hoverKey` the row
   * last pointed at -- sticky, so it survives the mouse crossing from the
   * view to the panel. `ownSegmentEdits` is > 0 while the tab itself is
   * changing the segment sets, which must not read as the reviewer's choice.
   */
  private stageRowEls = new Map<string, HTMLElement>();
  private hoverKey: string | undefined;
  private ownSegmentEdits = 0;
  private stageRenderPending = false;
  /**
   * Progress of the check that runs on load, or undefined when not running.
   *
   * While it is set the candidate list is WITHHELD rather than shown and
   * then corrected: every row's merge button is about to change meaning --
   * "Merge" becoming "In neuron" for anything already done -- and a list
   * that rewrites itself under the cursor invites a click on a row whose
   * state was stale when it was drawn.
   */
  private checking: { done: number; total: number } | undefined;
  /** Whether the shared link's row has already been scrolled to. */
  private scrolledToShared = false;
  /**
   * Go to the next suggestion as soon as any choice is made on a row (per
   * browser). Named for Merge, which was the only choice that did this.
   */
  private nextAfterMerge = readNextAfterMerge();
  /**
   * Scroll the row being looked at to the middle of the list on the next
   * render (a shared link), or only as far as needed to show it (moving on
   * after a choice: the next row is usually on screen already, and
   * re-centring would move the list under the pointer).
   */
  private scrollBlock: ScrollLogicalPosition = "center";
  /** Rows just judged, kept listed for a while (twig_capture_flow.ts). */
  private linger = new Linger();
  /** Bumped when a lingering row leaves; part of the filter cache key. */
  private lingerVersion = 0;
  private lingerTimer: ReturnType<typeof setTimeout> | undefined;
  /** Keys per choice (twig_capture_hotkeys.ts), per browser. */
  private hotkeys: HotkeyMap = readHotkeys();
  /** The selected row's controls, by the hotkey that presses them. */
  private hotkeyButtons = new Map<HotkeyAction, HTMLButtonElement>();
  private keysButton = document.createElement("button");
  private keysPanel = document.createElement("div");
  /** The key editor is waiting for a key for this action. */
  private capturing: HotkeyAction | undefined;
  /**
   * Operation id per candidate, and which way round it currently stands.
   *
   * `undone` is what makes redo possible: an undo is itself an operation, so
   * undoing THAT re-applies the merge. The graph only ever moves forward --
   * nothing is erased from the log -- so this is a pointer into that history,
   * not a buffer of reversible state.
   */
  private history = new Map<string, { operationId: string; undone: boolean }>();
  private summary = document.createElement("div");
  private listEl = document.createElement("div");
  private countEl = document.createElement("div");

  // filters
  private minProb = DEFAULT_MIN_PROB;
  private maxProb: number | null = null;
  private mito = DEFAULT_MITO;
  private gap = "any";
  private large = "any";
  private organelle = "any";
  /** The candidate-proofread facet (TwigCaptureState.proofread). */
  private proofreadFilter = "any";
  /** Bumped whenever proofread marks land, so the cached list is redone. */
  private proofreadVersion = 0;
  /** Rows the proofread facet could not decide yet (marks still loading). */
  private proofreadUnknown = 0;
  /**
   * Is the candidate filter row open? Collapsed by default, like the neuron
   * row; while closed every filter in force is named as a chip. Local only,
   * as neuronFiltersOpen.
   */
  private filtersOpen = false;
  private filterHead = document.createElement("span");
  private filterChips = document.createElement("span");
  private filterBody = document.createElement("span");
  /** The filter row's "i" button and the short key it opens. */
  private filterInfoButton = document.createElement("button");
  private filterInfo = document.createElement("div");
  private review = "none";
  private sortKey: "prob" | "size" | "contact" | "synapses" = "prob";
  /**
   * Which probability the "p" range, the probability sort and the row's
   * number use: "l2" = prob_merge (the L2 tree's where it ran -- what the
   * run decided on), "cnn" = pred_local. The other is shown small beside it.
   */
  private score: "l2" | "cnn" = "l2";
  private ranges: Record<RangeKey, Range> = defaultRanges();
  private boundControls: (() => void)[] = [];

  /**
   * Copy the tab's shareable fields onto the layer, so a link carries them.
   *
   * Called after anything a recipient would need to see the same thing. The
   * layer dispatches specificationChanged, which is what makes the address
   * bar and the Share button pick it up.
   */
  private publish() {
    const t = this.layer.twigCapture;
    t.catalogUrl = this.catalogUrl;
    t.file = this.active?.name ?? "";
    t.minProb = this.minProb;
    t.maxProb = this.maxProb;
    t.mito = this.mito;
    t.gap = this.gap;
    t.large = this.large;
    t.organelle = this.organelle;
    t.proofread = this.proofreadFilter;
    t.review = this.review;
    t.sortKey = this.sortKey;
    t.score = this.score;
    t.ranges = copyRanges(this.ranges);
    t.neuron = { ...this.neuronFilters };
    t.changed.dispatch();
  }

  constructor(public layer: SegmentationUserLayer) {
    super();
    // Seed from the layer BEFORE the controls are built, so they render with
    // the shared link's values rather than snapping to them afterwards.
    const saved = layer.twigCapture;
    this.minProb = saved.minProb;
    this.maxProb = saved.maxProb;
    this.mito = saved.mito;
    this.gap = saved.gap;
    this.large = saved.large;
    this.organelle = saved.organelle;
    this.proofreadFilter = saved.proofread;
    this.review = saved.review;
    this.sortKey = saved.sortKey as typeof this.sortKey;
    this.score = saved.score === "cnn" ? "cnn" : "l2";
    this.ranges = copyRanges(saved.ranges);
    this.neuronFilters = { ...saved.neuron };
    const { element } = this;
    element.classList.add("neuroglancer-twig-capture-tab");
    releaseFocusAfterUse(element);
    // Results computed in this browser (Twig Selector). The store is on the
    // layer because this tab is disposed whenever the panel hides.
    const local = layer.localTwigResults;
    this.registerDisposer(local.changed.add(() => this.syncLocal()));
    void local.ready.then(() => {
      if (!this.wasDisposed) this.syncLocal();
    });
    element.appendChild(this.makeCatalogRow());
    element.appendChild(this.makeResultSelectRow());
    element.appendChild(this.makeFilterRow());
    element.appendChild(this.filterInfo);
    this.neuronRow.classList.add("neuroglancer-twig-capture-filters");
    this.neuronRow.classList.add("neuroglancer-twig-capture-neuron-filters");
    this.neuronRow.style.display = "none";
    element.appendChild(this.neuronRow);
    this.summary.classList.add("neuroglancer-twig-capture-summary");
    element.appendChild(this.summary);
    const countRow = document.createElement("div");
    countRow.classList.add("neuroglancer-twig-capture-countrow");
    this.countEl.classList.add("neuroglancer-twig-capture-count");
    countRow.appendChild(this.countEl);
    this.refreshButton.classList.add("neuroglancer-twig-capture-merge");
    this.refreshButton.textContent = "Refresh";
    this.refreshButton.title =
      "Check the listed candidates against the live graph and mark those " +
      "already in this neuron. Probabilities are not recomputed.";
    this.refreshButton.addEventListener("click", () => {
      // An in-browser result can have moved on since it was opened: a run
      // still going adds suggestions, and its finished result replaces the
      // partial one. Take the newest copy first, then re-check the graph.
      this.reloadLocalActive();
      void this.refreshAgainstGraph();
    });
    countRow.appendChild(this.refreshButton);
    // BULK MERGING, IN TWO DELIBERATE STEPS, ONE NEURON AT A TIME.
    //
    // "Stage all" edits nothing: it freezes the listed candidates of the
    // open neuron into a ticked list and shows them in the view, so the
    // reviewer sees every proposed join at once and unticks the wrong ones.
    // Only then does the same button read "Merge staged", which merges the
    // ticked ones sequentially -- each one re-resolved and re-checked first,
    // because every merge changes the neuron's root. While that runs the
    // button is "Stop". Across neurons only from a combined list (several
    // neurons opened together from the Twig Selector), and then neuron by
    // neuron, each against its own root.
    this.mergeAllButton.classList.add("neuroglancer-twig-capture-merge");
    this.mergeAllButton.textContent = "Stage all";
    this.mergeAllButton.addEventListener("click", () => {
      if (this.batch !== undefined) {
        this.batch.stop = true;
        this.updateBulkButtons();
      } else if (this.stage !== undefined) {
        void this.mergeStaged();
      } else {
        void this.stageAll();
      }
    });
    countRow.appendChild(this.mergeAllButton);
    this.clearStageButton.classList.add("neuroglancer-twig-capture-merge");
    this.clearStageButton.textContent = "Clear";
    this.clearStageButton.title =
      "Drop the staged list and return to the filtered candidates. Merges " +
      "already made stay.";
    this.clearStageButton.style.display = "none";
    this.clearStageButton.addEventListener("click", () => this.clearStage());
    countRow.appendChild(this.clearStageButton);
    const nextLabel = document.createElement("label");
    nextLabel.classList.add("neuroglancer-twig-capture-next-option");
    nextLabel.title =
      "After any choice on a row (Merge, Not a merge, Unsure, New neuron, " +
      "Split needed, Stage), go straight to the next suggestion while it is " +
      "saved in the background. A failed merge stays in the list, marked " +
      "Retry. Remembered in this browser.";
    const nextBox = document.createElement("input");
    nextBox.type = "checkbox";
    nextBox.checked = this.nextAfterMerge;
    nextBox.addEventListener("change", () => {
      this.nextAfterMerge = nextBox.checked;
      try {
        localStorage.setItem(NEXT_AFTER_MERGE_KEY, nextBox.checked ? "1" : "0");
      } catch {
        // kept for this page only
      }
    });
    nextLabel.append(nextBox, " auto next");
    countRow.appendChild(nextLabel);
    this.keysButton.classList.add("neuroglancer-twig-capture-merge");
    this.keysButton.textContent = "Keys";
    this.keysButton.title =
      "Keyboard keys for the choices on the selected row. Click a key to " +
      "change it. Remembered in this browser.";
    this.keysButton.addEventListener("click", () => {
      const open = this.keysPanel.style.display === "none";
      this.keysPanel.style.display = open ? "" : "none";
      this.keysButton.classList.toggle(
        "neuroglancer-twig-capture-overflow-open",
        open,
      );
      this.capturing = undefined;
      if (open) this.renderKeysPanel();
    });
    countRow.appendChild(this.keysButton);
    element.appendChild(countRow);
    this.keysPanel.classList.add("neuroglancer-twig-capture-keys");
    this.keysPanel.style.display = "none";
    element.appendChild(this.keysPanel);
    // Hotkeys. On window rather than on this pane: after clicking a row the
    // keyboard is with the viewer, and the keys must still work there. The
    // bubble phase, so Neuroglancer's own bindings see every key first; a
    // key they use is refused in the editor, so the two never compete.
    const onKey = (event: KeyboardEvent) => this.onHotkey(event);
    window.addEventListener("keydown", onKey);
    this.registerDisposer(() => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("keydown", this.onCaptureKey, true);
      if (this.lingerTimer !== undefined) clearTimeout(this.lingerTimer);
    });
    // A lingering row whose time is up waits while the pointer is over the
    // list, so nothing moves under it; it leaves once the pointer goes.
    this.listEl.addEventListener("mouseleave", () => this.expireLinger());
    this.listEl.classList.add("neuroglancer-twig-capture-list");
    element.appendChild(this.listEl);

    const footer = document.createElement("div");
    footer.classList.add("neuroglancer-twig-capture-version");
    footer.textContent = `Twig Capture ${TWIG_CAPTURE_VERSION} \u00b7 ${TWIG_CAPTURE_DATE}`;
    footer.title = "Quote this version when reporting a problem.";
    element.appendChild(footer);

    const display = layer.displayState;
    this.registerDisposer(
      display.segmentSelectionState.changed.add(() => this.onViewHover()),
    );
    // A cut made in the Twig Splitter changes which object each row's
    // contact is on: re-check the rows, once the edits stop coming.
    this.registerDisposer(
      layer.twigEdits.add((edit) => {
        if (edit.by === "capture") return;
        this.targetRoots.clear();
        clearTimeout(this.editRefresh);
        this.editRefresh = setTimeout(() => {
          if (this.wasDisposed) return;
          if (this.active !== undefined || this.isAllMode()) {
            void this.refreshAgainstGraph();
          }
        }, EDIT_REFRESH_MS);
      }),
    );
    this.registerDisposer(() => clearTimeout(this.editRefresh));
    this.registerDisposer(
      display.segmentationGroupState.value.visibleSegments.changed.add(
        (x, add) => this.onVisibleChanged(x, add),
      ),
    );

    this.render();
  }

  private makeCatalogRow(): HTMLElement {
    const row = document.createElement("div");
    row.classList.add("neuroglancer-twig-capture-controls");

    const urlInput = document.createElement("input");
    urlInput.type = "text";
    urlInput.classList.add("neuroglancer-twig-capture-url");
    urlInput.placeholder = "results directory URL (serves index.json)";
    urlInput.title =
      "URL of a served directory of result .json files, indexed by " +
      "scripts/make_results_index.py.";
    // A link's catalog wins over this browser's remembered one: the point of
    // putting it in the state is that the link is self-contained.
    urlInput.value = this.catalogUrl =
      this.layer.twigCapture.catalogUrl ||
      readStoredCatalogUrl(datasetForUrls(this.sourceUrls()));
    const connect = () => {
      const value = urlInput.value.trim();
      this.catalogUrl = value;
      this.publish();
      storeCatalogUrl(value, datasetForUrls(this.sourceUrls()));
      if (value) void this.loadCatalog(value);
    };
    urlInput.addEventListener("keydown", (event: KeyboardEvent) => {
      if (event.key === "Enter") connect();
    });
    urlInput.addEventListener("blur", () => {
      if (urlInput.value.trim() !== this.catalogUrl) connect();
    });

    const button = document.createElement("button");
    button.textContent = "Connect";
    button.addEventListener("click", connect);

    // Re-fetch the catalog.
    //
    // loadCatalog otherwise runs ONCE, when this row is built, so a tab left
    // open showed whatever index.json held at page load. Results arriving
    // from a running batch were invisible until the whole viewer was
    // reloaded, which looked like make_results_index.py had not run -- it
    // had; nothing was asking for it again.
    //
    // cache: "reload" because index.json is served with an ETag and no
    // Cache-Control, so an ordinary fetch may revalidate and the browser can
    // hand back the copy it already has. A refresh button that returns the
    // same stale list is worse than no button.
    const reload = document.createElement("button");
    reload.textContent = "↻";
    reload.title =
      "Re-read index.json to pick up new results from a running batch.";
    reload.addEventListener("click", () => {
      if (this.catalogUrl) void this.loadCatalog(this.catalogUrl, true);
    });

    this.catalogStatus.classList.add("neuroglancer-twig-capture-status");

    row.appendChild(urlInput);
    row.appendChild(button);
    row.appendChild(reload);
    row.appendChild(this.catalogStatus);

    // Type-ahead over root ids. A datalist gives native filtering as the
    // reviewer types, with no keyboard handling of our own to get wrong.
    const search = document.createElement("div");
    search.classList.add("neuroglancer-twig-capture-controls");
    this.rootInput.type = "text";
    this.rootInput.classList.add("neuroglancer-twig-capture-url");
    this.rootInput.placeholder = "type a root id\u2026";
    this.rootInput.disabled = true;
    this.rootList.id = `neuroglancer-twig-roots-${Math.random().toString(36).slice(2)}`;
    this.rootInput.setAttribute("list", this.rootList.id);
    const open = () => this.openFromCatalog(this.rootInput.value.trim());
    // Open as soon as a suggestion is PICKED, but not while typing or pasting.
    //
    // Picking from a datalist fires `input` at once but defers `change` until
    // the field is committed -- usually a blur. Bound to `change` alone,
    // clicking a suggestion did nothing until the reviewer clicked somewhere
    // else, which reads as the tab being broken rather than a focus rule.
    //
    // Distinguished by what PRECEDED the input event, not by the event's own
    // inputType. Two earlier attempts failed on that: matching "the value is
    // an exact catalog hit" fired mid-paste, and `inputType ===
    // "insertReplacementText"` -- which the spec gives for a datalist
    // selection -- never matched in Chrome here, so the delay came back.
    //
    // A mouse pick is the only one of the three that arrives with no
    // keystroke and no paste just before it, and that holds whatever the
    // browser reports.
    // Open as soon as the field holds a root id the catalog knows, however it
    // got there.
    //
    // Three narrower rules were tried and all failed, so this is written from
    // a logged event trace rather than from the spec:
    //
    //   inputType === "insertReplacementText"  never fired in Chrome here
    //   "no keystroke just before the input"   same
    //   wait for `change`                      only fires on blur, so a pick
    //                                          did nothing until you clicked
    //                                          somewhere else
    //
    // The reason none of them can work: when the id is already complete --
    // pasted, or fully typed -- CLICKING THE MATCHING SUGGESTION FIRES NO
    // EVENT AT ALL, because the value does not change. The trace shows only a
    // keyless `keydown` artifact and then `change` on blur. There is no
    // "picked it" signal to wait for, so waiting for one means waiting
    // forever.
    //
    // Hence: react to the value, not to the gesture. Pasting a complete id
    // opens it immediately and the suggestion click becomes unnecessary
    // rather than required; picking after typing a few digits also lands an
    // exact match and opens. Partial input never matches, so nothing fires
    // mid-type. openFromCatalog ignores a file already shown, so the later
    // `change` on blur cannot load it twice.
    this.rootInput.addEventListener("input", () => {
      const value = this.rootInput.value.trim();
      if (value && this.catalog.some((e) => e.root_id === value)) {
        open();
        this.rootInput.blur();
        // The viewer has the keyboard again, and there Enter submits an
        // open graph tool: an Enter meant for this box must not reach it.
        guardEnterAfterRelease();
      }
      // Emptying the box is "no root id selected": every neuron.
      else if (value === "" && this.active !== undefined) this.showAll();
    });
    this.rootInput.addEventListener("change", open);
    this.rootInput.addEventListener("keydown", (event: KeyboardEvent) => {
      if (event.key === "Enter") open();
    });
    this.allButton.textContent = "All neurons";
    this.allButton.title =
      "List the candidates of every catalogued neuron that pass the " +
      "filters. Merge and verdicts work here too.";
    this.allButton.disabled = true;
    this.allButton.addEventListener("click", () => this.showAll());
    search.appendChild(this.rootInput);
    search.appendChild(this.rootList);
    search.appendChild(this.allButton);
    row.appendChild(search);

    if (this.catalogUrl) void this.loadCatalog(this.catalogUrl);
    return row;
  }

  /**
   * @param force bypass the HTTP cache. index.json is served with an ETag and
   *   no Cache-Control, so a plain fetch may be answered from cache; the
   *   refresh button passes true so it cannot return the same stale list.
   */
  private async loadCatalog(url: string, force = false) {
    const base = url.endsWith("/") ? url : url + "/";
    this.catalogStatus.textContent = "loading\u2026";
    try {
      // index.json, or with no manifest the directory's own listing: a
      // directory is usable the moment it is served, before
      // make_results_index.py has ever run over it (twig_catalog.ts).
      const index = await fetchCatalogIndex(
        base,
        force,
        MERGE_RESULT_FILE_PATTERN,
      );
      this.catalog = newestFirstPerRoot(index.results as CatalogEntry[]);
      this.rootInput.disabled = this.catalog.length === 0;
      this.allButton.disabled = this.catalog.length === 0;
      // A different catalog, or a forced reload: the table is stale.
      if (this.tableFor !== base || force) {
        this.table = undefined;
        this.tableState = "none";
        this.tableFor = base;
      }
      void this.loadNeuronMeta(base, force);
      this.catalogStatus.textContent = `${this.catalog.length} file(s)`;
      this.catalogStatus.title = index.generated
        ? `index generated ${index.generated}`
        : "";
      // A shared link names a FILE. Open it once, here, rather than when the
      // tab was constructed: the catalog has to be in hand first so the file
      // can be resolved to a URL, and a tab opened before the fetch returned
      // would show an empty list under a link that promised a neuron.
      const want = this.layer.twigCapture.file;
      // A result computed in this browser is not in any catalog; syncLocal
      // opens it from the layer's store instead.
      if (want.startsWith(LOCAL_RESULT_PREFIX)) {
        // nothing to fetch
      } else if (want && !this.results.some((r) => r.name === want)) {
        void this.loadUrl(base + want);
      } else if (!want && this.active === undefined) {
        // No neuron named: the all-neurons view.
        void this.loadTable(force);
      }
      this.rebuildRootList();
    } catch (e) {
      this.catalog = [];
      this.rootInput.disabled = true;
      this.catalogStatus.textContent = "unreachable";
      StatusMessage.showTemporaryMessage(
        `Twig Capture: could not read ${base} (${e}). The directory needs ` +
          "either an index.json from scripts/make_results_index.py or a " +
          "browsable listing, and must send Access-Control-Allow-Origin.",
        6000,
      );
    }
  }

  /**
   * The root-id picker's options: the catalog's neurons that pass the neuron
   * filters, labelled with their SeaTable type where there is one.
   */
  private rebuildRootList() {
    removeChildren(this.rootList);
    // One option per root: its newest run (first, see newestFirstPerRoot),
    // which is what picking it opens. Every run of a root used to get its own
    // option, all with the same value, so they looked choosable but were not.
    const runs = new Map<string, number>();
    for (const e of this.catalog)
      runs.set(e.root_id, (runs.get(e.root_id) ?? 0) + 1);
    const listed = new Set<string>();
    for (const entry of this.catalog) {
      if (!this.neuronPasses(entry.root_id)) continue;
      if (listed.has(entry.root_id)) continue;
      listed.add(entry.root_id);
      const option = document.createElement("option");
      option.value = entry.root_id;
      const bits: string[] = [];
      const label = neuronLabel(this.neuronMeta?.neurons.get(entry.root_id));
      if (label) bits.push(label);
      bits.push(`${entry.candidate_count ?? "?"} cands`);
      if (entry.n_review !== undefined)
        bits.push(`${entry.n_review} to review`);
      if (entry.timestamp) bits.push(entry.timestamp.slice(0, 10));
      const n = runs.get(entry.root_id) ?? 1;
      if (n > 1) bits.push(`newest of ${n} runs`);
      option.label = bits.join(", ");
      this.rootList.appendChild(option);
    }
  }

  // ---- SeaTable neuron filters ----------------------------------------------

  /** Fetch the catalog's neurons.json (optional) and show its filters. */
  private async loadNeuronMeta(base: string, force: boolean) {
    if (!force && this.neuronMetaFor === base) return;
    this.neuronMetaFor = base;
    this.neuronMeta = undefined;
    // listDataset() reads the open result or the all-neurons table, neither
    // of which exists yet; the catalog's entries carry it.
    const datastack = this.catalog.find((e) => e.dataset)?.dataset;
    try {
      // The catalog's own file wins: it is generated for exactly these roots,
      // by this project, and does not depend on anyone else's uptime. Only
      // when there is none does the public service stand in.
      const meta =
        (await fetchNeuronMeta(base, force)) ??
        (await fetchLmbNeuronMeta(datastack, force));
      if (this.neuronMetaFor !== base) return; // catalog switched meanwhile
      this.neuronMeta = meta;
    } catch (e) {
      if (this.neuronMetaFor !== base) return;
      // Optional: without it the tab simply has no neuron filters. Forget
      // the attempt, so a blip is retried on the next listing rather than
      // leaving the tab without filters until Refresh.
      this.neuronMetaFor = "";
      console.warn(`[twig-capture] could not read neuron annotations: ${e}`);
    }
    this.renderNeuronFilters();
    this.rebuildRootList();
    this.render();
  }

  /** Neuron filters in force: chosen, and a neurons.json to apply them to. */
  private neuronFiltersActive(): boolean {
    return (
      this.neuronMeta !== undefined && hasNeuronFilters(this.neuronFilters)
    );
  }

  private neuronPasses(root: string): boolean {
    if (!this.neuronFiltersActive()) return true;
    return passesNeuronFilters(
      this.neuronMeta!.neurons.get(root),
      this.neuronFilters,
    );
  }

  private catalogRoots(): string[] {
    return [...new Set(this.catalog.map((e) => e.root_id))];
  }

  /**
   * One select per annotated field, each offering only values that some
   * neuron has under the other choices, with how many. A second row, so the
   * candidate filters above keep their place whether or not a catalog has
   * annotations.
   */
  private renderNeuronFilters() {
    const row = this.neuronRow;
    removeChildren(row);
    const meta = this.neuronMeta;
    if (meta === undefined || meta.fields.length === 0) {
      row.style.display = "none";
      return;
    }
    row.style.display = "";
    const roots = this.catalogRoots();
    const open = this.neuronFiltersOpen;
    const head = document.createElement("span");
    head.classList.add("neuroglancer-twig-capture-neuron-head");
    head.classList.add("neuroglancer-twig-capture-neuron-toggle");
    head.textContent = `neuron ${open ? "\u25be" : "\u25b8"}`;
    head.title =
      `Filter neurons by their ${meta.source ?? "SeaTable"} annotations ` +
      `(${meta.origin ?? NEURON_META_FILE}` +
      `${meta.generated ? `, ${meta.generated.slice(0, 16)}` : ""}). ` +
      "Narrows the all-neurons list and the root-id picker. " +
      `Click to ${open ? "hide" : "show"} them.`;
    head.addEventListener("click", () => {
      this.neuronFiltersOpen = !this.neuronFiltersOpen;
      this.renderNeuronFilters();
    });
    row.appendChild(head);
    // Collapsed: name the filters in force anyway. A hidden filter that
    // silently drops neurons from the list is worse than a crowded row.
    if (!open) {
      for (const field of NEURON_FIELDS) {
        const value = this.neuronFilters[field];
        if (value === undefined || value === "") continue;
        const chip = document.createElement("span");
        chip.classList.add("neuroglancer-twig-capture-tag");
        chip.classList.add("neuroglancer-twig-capture-neuron-chip");
        chip.textContent = `${NEURON_FIELD_LABELS[field]} ${value}`;
        chip.title = "Neuron filter in force. Click to show the filters.";
        chip.addEventListener("click", () => {
          this.neuronFiltersOpen = true;
          this.renderNeuronFilters();
        });
        row.appendChild(chip);
      }
    }
    for (const field of open ? NEURON_FIELDS : []) {
      if (!meta.fields.includes(field)) continue;
      const wrap = document.createElement("label");
      wrap.textContent = NEURON_FIELD_LABELS[field];
      const sel = document.createElement("select");
      const any = document.createElement("option");
      any.value = "";
      any.textContent = "any";
      sel.appendChild(any);
      const current = this.neuronFilters[field] ?? "";
      const options = fieldOptions(meta, field, roots, this.neuronFilters);
      if (current && !options.some(([v]) => v === current)) {
        options.unshift([current, 0]);
      }
      for (const [value, n] of options) {
        const opt = document.createElement("option");
        opt.value = value;
        opt.textContent = `${value} (${n})`;
        sel.appendChild(opt);
      }
      sel.value = current;
      sel.addEventListener("change", () => {
        this.setNeuronFilter(field, sel.value);
      });
      wrap.appendChild(sel);
      row.appendChild(wrap);
    }
    const matching = roots.filter((r) => this.neuronPasses(r)).length;
    const count = document.createElement("span");
    count.classList.add("neuroglancer-twig-capture-neuron-count");
    count.textContent = `${matching} of ${roots.length} neurons`;
    row.appendChild(count);
    if (hasNeuronFilters(this.neuronFilters)) {
      const clear = document.createElement("button");
      clear.classList.add("neuroglancer-twig-capture-merge");
      clear.textContent = "any";
      clear.title = "Clear the neuron filters.";
      clear.addEventListener("click", () => this.setNeuronFilter());
      row.appendChild(clear);
    }
  }

  /** Set one neuron filter ("" = any), or clear them all with no field. */
  private setNeuronFilter(field?: NeuronField, value = "") {
    if (field === undefined) this.neuronFilters = {};
    else if (value)
      this.neuronFilters = { ...this.neuronFilters, [field]: value };
    else {
      const next = { ...this.neuronFilters };
      delete next[field];
      this.neuronFilters = next;
    }
    this.publish();
    this.renderNeuronFilters();
    this.rebuildRootList();
    // Neuron filters choose NEURONS, so choosing one with a single neuron
    // open goes to the all-neurons list, narrowed to the matching neurons:
    // otherwise the filter visibly does nothing, since one neuron's own
    // candidates are not narrowed by what that neuron is. Not mid-run.
    if (
      this.active !== undefined &&
      this.batch === undefined &&
      hasNeuronFilters(this.neuronFilters)
    ) {
      this.showAll();
      return;
    }
    this.render();
  }

  private async openFromCatalog(rootId: string) {
    if (!rootId) return;
    // Entries are sorted newest-first per root, so the first hit is the
    // latest run for that neuron.
    const entry = this.catalog.find((e) => e.root_id === rootId);
    if (entry === undefined) {
      StatusMessage.showTemporaryMessage(
        `Twig Capture: no results for root ${rootId} in this catalog.`,
        4000,
      );
      return;
    }
    // Already showing it. Both `input` and `change` reach here for a single
    // pick -- the second on blur -- and re-fetching would restart the graph
    // check and throw away the reviewer's scroll position for no gain. The
    // Refresh button is how you deliberately re-read a file.
    if (this.active?.name === entry.file) return;
    const base = this.catalogUrl.endsWith("/")
      ? this.catalogUrl
      : this.catalogUrl + "/";
    await this.loadUrl(base + entry.file);
  }

  // ---- all-neurons view ----------------------------------------------------

  /** No neuron chosen and a catalog to list from. */
  private isAllMode(): boolean {
    return this.active === undefined && this.catalog.length > 0;
  }

  private catalogBase(): string {
    return this.catalogUrl.endsWith("/")
      ? this.catalogUrl
      : this.catalogUrl + "/";
  }

  /** Leave the current neuron and list candidates from every neuron. */
  private showAll() {
    this.active = undefined;
    this.rootInput.value = "";
    this.layer.twigCapture.candidate = "";
    this.publish();
    this.render();
    void this.loadTable();
  }

  /**
   * Fetch the catalog's candidate table (once per catalog unless forced),
   * then every decision, then check the listed rows against the graph.
   */
  private async loadTable(force = false) {
    if (!this.catalogUrl || this.catalog.length === 0) return;
    const base = this.catalogBase();
    if (!force && this.tableFor === base && this.tableState !== "none") {
      if (this.tableState === "ready") void this.loadAllDecisions();
      return;
    }
    this.tableFor = base;
    this.tableState = "loading";
    this.render();
    try {
      const table = await fetchCandidateTable(base, force);
      if (this.tableFor !== base) return; // catalog switched meanwhile
      this.table = table && { ...table, rows: table.rows.filter(isLevelOne) };
      this.tableState = table === undefined ? "missing" : "ready";
    } catch (e) {
      if (this.tableFor !== base) return;
      this.table = undefined;
      this.tableState = "error";
      this.tableError = String(e);
    }
    this.render();
    if (this.tableState === "ready") {
      await this.loadAllDecisions();
      if (this.isAllMode()) void this.refreshAllRows();
    }
  }

  /** The dataset (datastack) of the rows being listed. */
  private listDataset(): string | undefined {
    return (
      this.active?.dataset ??
      this.table?.files.find((f) => f.dataset)?.dataset ??
      undefined
    );
  }

  private async loadAllDecisions() {
    if (!this.decisionsAllowed()) return;
    const store = this.store(this.listDataset());
    if (store === undefined) return;
    try {
      this.allDecisions = await store.fetchAll();
      this.allDecisionsVersion++;
      this.render();
    } catch (e) {
      StatusMessage.showTemporaryMessage(
        `Twig Capture: could not read decisions: ${e}`,
        5000,
      );
    }
  }

  /** The recorded verdict for a row, from whichever view it is listed in. */
  private decisionFor(c: TwigCandidate): DecisionRow | undefined {
    return findDecision(
      c._lite ? this.allDecisions : this.decisions,
      c._root ?? this.active?.root_id,
      c.target_segment_id,
    );
  }

  /** A result file, fetched once and cached; the active file if it is that. */
  private fetchResultFile(file: string): Promise<TwigResult> {
    const loaded = this.results.find((r) => r.name === file);
    if (loaded !== undefined) return Promise.resolve(loaded);
    let p = this.fileCache.get(file);
    if (p === undefined) {
      const url = this.catalogBase() + file;
      p = (async () => {
        const response = await fetch(url);
        if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
        return parseResult(file, await response.text());
      })();
      // A failure must not stick: drop it so the next click retries.
      p.catch(() => this.fileCache.delete(file));
      this.fileCache.set(file, p);
    }
    return p;
  }

  /**
   * The full record behind a row, with its result file. A row from the
   * all-neurons table carries display fields only; merging and recording a
   * verdict need merge_sink / merge_source, which are in the neuron's file.
   */
  private async ensureFull(c: TwigCandidate): Promise<RowRef | undefined> {
    const file = c._file ?? this.active?.name;
    if (file === undefined) return undefined;
    try {
      const result = await this.fetchResultFile(file);
      const candidate = c._lite
        ? result.candidates.find((x) => x.id === c.id)
        : c;
      if (candidate === undefined) {
        throw new Error(`${c.id} is not in ${file}; the catalog may be stale`);
      }
      return { result, candidate };
    } catch (e) {
      StatusMessage.showTemporaryMessage(
        `Twig Capture: could not load the neuron's result file: ${e}`,
        6000,
      );
      return undefined;
    }
  }

  /**
   * Mark rows that are already part of their neuron, for the rows the
   * all-neurons view shows. One getRoot per row plus one per neuron, rather
   * than the single-neuron check's file download: the table has no
   * supervoxels, so this resolves the recorded root ids instead. It only
   * labels rows; doMerge re-checks from supervoxels before any edit.
   */
  private async refreshAllRows() {
    const graph = this.graphene();
    if (graph?.getRoot === undefined || !this.isAllMode()) return;
    const rows = this.filtered().slice(0, this.allShown);
    const neuronRoot = new Map<string, Promise<bigint>>();
    const rootOf = (c: TwigCandidate) => {
      const file = c._file ?? "";
      const known = this.targetRoots.get(file);
      if (known !== undefined) return Promise.resolve(known);
      let p = neuronRoot.get(file);
      if (p === undefined) {
        p = graph.getRoot!(BigInt(c._root ?? "0"));
        neuronRoot.set(file, p);
      }
      return p;
    };
    this.refreshButton.disabled = true;
    this.refreshButton.textContent = "Refreshing…";
    let already = 0;
    try {
      const queue = [...rows];
      const worker = async () => {
        for (;;) {
          const c = queue.shift();
          if (c === undefined) return;
          try {
            const [target, cand] = await Promise.all([
              rootOf(c),
              graph.getRoot!(BigInt(c.target_segment_id)),
            ]);
            const key = rowKey(c);
            if (cand === target) {
              already++;
              if (this.mergeStatus.get(key) !== "done") {
                this.mergeStatus.set(key, "already");
              }
            } else if (this.mergeStatus.get(key) === "already") {
              this.mergeStatus.delete(key);
            }
          } catch {
            // one failed lookup says nothing about the row either way
          }
        }
      };
      await Promise.all(
        Array.from({ length: Math.min(8, rows.length) }, worker),
      );
      if (rows.length > 0) {
        StatusMessage.showTemporaryMessage(
          `Twig Capture: checked the ${rows.length} listed candidate(s); ` +
            `${already} already part of their neuron.`,
          5000,
        );
      }
    } finally {
      this.refreshButton.disabled = false;
      this.refreshButton.textContent = "Refresh";
      this.render();
    }
  }

  /**
   * Which of the fetched results is being shown.
   *
   * Only a picker now. Results arrive solely from the catalog, so there is
   * nothing here to type into: no local file input (a reviewer's own copy of
   * a file is not what anyone else is looking at) and no free URL box (the
   * catalog already resolves every file in the served directory).
   */
  private makeResultSelectRow(): HTMLElement {
    const row = document.createElement("div");
    row.classList.add("neuroglancer-twig-capture-controls");
    this.fileSelect.classList.add("neuroglancer-twig-capture-select");
    this.fileSelect.addEventListener("change", () => {
      // Options carry their index into this.results; the placeholder shown
      // while no file is open has none.
      const value = this.fileSelect.value;
      if (value === "") return;
      this.active = this.results[Number(value)];
      this.publish();
      this.render();
    });
    row.appendChild(this.fileSelect);
    return row;
  }

  private makeFilterRow(): HTMLElement {
    const row = document.createElement("div");
    row.classList.add("neuroglancer-twig-capture-filters");
    // Collapsible, like the neuron row below: the head toggles, the controls
    // live in `body`, and while closed `chips` names each filter in force.
    const head = this.filterHead;
    head.classList.add("neuroglancer-twig-capture-neuron-head");
    head.classList.add("neuroglancer-twig-capture-neuron-toggle");
    head.addEventListener("click", () => {
      this.filtersOpen = !this.filtersOpen;
      this.renderFilterHead();
    });
    this.filterChips.classList.add("neuroglancer-twig-capture-filter-chips");
    const body = this.filterBody;
    body.classList.add("neuroglancer-twig-capture-filter-body");
    // "i": one line per filter, under the row. The tooltips keep the detail.
    const info = this.filterInfoButton;
    info.classList.add("neuroglancer-twig-capture-merge");
    info.classList.add("neuroglancer-twig-capture-info-button");
    info.textContent = "i";
    info.title = "What each filter does.";
    const panel = this.filterInfo;
    panel.classList.add("neuroglancer-twig-capture-keys");
    panel.classList.add("neuroglancer-twig-capture-info");
    panel.style.display = "none";
    const grid = document.createElement("div");
    grid.classList.add("neuroglancer-twig-capture-info-grid");
    for (const [name, text] of FILTER_INFO) {
      const k = document.createElement("span");
      k.textContent = name;
      const v = document.createElement("span");
      v.textContent = text;
      grid.append(k, v);
    }
    const foot = document.createElement("div");
    foot.classList.add("neuroglancer-twig-capture-info-foot");
    foot.textContent = "Empty box = no bound. Hover a filter for more.";
    panel.append(grid, foot);
    info.addEventListener("click", () => {
      const open = panel.style.display === "none";
      panel.style.display = open ? "" : "none";
      info.classList.toggle("neuroglancer-twig-capture-overflow-open", open);
    });
    row.append(head, info, this.filterChips, body);

    // Each filter is a range, min then max; an empty box is no bound on
    // that side. p's min box empty means 0.
    const addRange = (
      label: string,
      title: string,
      step: number,
      get: () => Range,
      set: (r: Range) => void,
    ) => {
      const wrap = document.createElement("label");
      wrap.textContent = label;
      wrap.title = title;
      const box = (side: string) => {
        const input = document.createElement("input");
        input.type = "number";
        input.min = "0";
        input.step = String(step);
        input.placeholder = side;
        input.classList.add("neuroglancer-twig-capture-bound");
        return input;
      };
      const lo = box("min");
      const hi = box("max");
      const dash = document.createElement("span");
      dash.textContent = "–";
      const sync = () => {
        const [a, b] = get();
        lo.value = a === null ? "" : String(a);
        hi.value = b === null ? "" : String(b);
      };
      sync();
      const read = (input: HTMLInputElement) => {
        if (input.value.trim() === "") return null;
        const v = Number(input.value);
        return Number.isFinite(v) ? v : null;
      };
      const apply = () => {
        set([read(lo), read(hi)]);
        this.publish();
        this.render();
      };
      lo.addEventListener("change", apply);
      hi.addEventListener("change", apply);
      wrap.append(lo, dash, hi);
      body.appendChild(wrap);
      this.boundControls.push(sync);
    };
    addRange(
      "p",
      "Merge probability: the score chosen under 'score' (+L2 or CNN)",
      0.05,
      () => [this.minProb, this.maxProb],
      ([a, b]) => {
        this.minProb = a ?? 0;
        this.maxProb = b;
      },
    );
    const RANGE_LABELS: Record<RangeKey, [string, string, number]> = {
      l2: ["L2", "Candidate size in L2 nodes", 1],
      syn: ["syn", "Candidate synapses (orphan synapses, total)", 1],
      sites: ["sites", "Places the candidate touches the neuron", 1],
      contact: ["contact", "Contact size in voxels", 10],
      em: ["EM", "Mean EM brightness of the candidate", 5],
    };
    for (const k of RANGE_KEYS) {
      const [label, title, step] = RANGE_LABELS[k];
      addRange(
        label,
        title,
        step,
        () => this.ranges[k],
        (r) => {
          this.ranges[k] = r;
        },
      );
    }
    // Two facets, each a SELECT rather than checkboxes.
    //
    // hide-mito and mito-only were a pair of booleans that could both be
    // ticked, which showed nothing at all and needed each to clear the other
    // on change. A tri-state cannot express the contradiction in the first
    // place. The same argument rules out a multi-select for review state:
    // "reviewed" and "not reviewed" together mean either everything or
    // nothing, depending on how you read it, and neither reading is useful.
    //
    // Review folds the verdicts in as extra options rather than a third
    // control, because "show me the unsure ones" is the question a reviewer
    // actually asks, and it is mutually exclusive with the others anyway.
    const addFacet = (
      label: string,
      title: string,
      options: [string, string][],
      get: () => string,
      set: (v: string) => void,
    ) => {
      const wrap = document.createElement("label");
      wrap.textContent = label;
      wrap.title = title;
      const sel = document.createElement("select");
      for (const [value, text] of options) {
        const opt = document.createElement("option");
        opt.value = value;
        opt.textContent = text;
        sel.appendChild(opt);
      }
      sel.value = get();
      sel.addEventListener("change", () => {
        set(sel.value);
        this.publish();
        this.render();
      });
      wrap.appendChild(sel);
      body.appendChild(wrap);
      return sel;
    };

    // One switch for which probability the list uses, rather than two
    // probability filters: "p" range, probability sort and each row's
    // number follow it, and the other score is shown small on the row.
    const scoreSelect = addFacet(
      "score",
      "Which probability the p range, the probability sort and each row's " +
        "number use. +L2: the score the run decided on (v2.5: the L2-context " +
        "tree on top of the CNN; rows the tree skipped keep the CNN's). CNN: " +
        "the CNN alone. Disabled for results without L2 scores, where the " +
        "two are the same.",
      [
        ["l2", "+L2"],
        ["cnn", "CNN"],
      ],
      () => this.score,
      (v) => (this.score = v === "cnn" ? "cnn" : "l2"),
    );
    this.boundControls.push(() => {
      scoreSelect.value = this.score;
      scoreSelect.disabled = !this.sourceRows().some(hasL2Field);
    });

    this.mitoSelect = addFacet(
      "mito",
      "Likely mitochondrion: enclosure > 0.6 and mean EM < 100. The " +
        "thresholds are provisional, set from the ground-truth distribution.",
      [
        ["any", "any"],
        ["hide", "hide mito"],
        ["only", "mito only"],
      ],
      () => this.mito,
      (v) => (this.mito = v),
    );

    this.organelleSelect = addFacet(
      "organelle",
      `Potential organelles: enclosure >= ${ORGANELLE_ENCLOSURE}, at least ` +
        "that share of the candidate's surface lies on the neuron, so it is " +
        "wrapped by it (mitochondrion, vesicle, other organelle), whatever " +
        "its EM. A flag from shape alone, not a confirmed organelle. Rows " +
        "without an enclosure (older results) are never hidden.",
      [
        ["any", "any"],
        ["hide", "hide organelles"],
        ["only", "organelles only"],
      ],
      () => this.organelle,
      (v) => (this.organelle = v),
    );

    this.gapSelect = addFacet(
      "gap",
      "A gap candidate comes close to the neuron without touching it. Its p " +
        "is a weak guide: the model was trained on touching pairs.",
      [
        ["any", "any"],
        ["hide", "hide gap"],
        ["only", "gap only"],
      ],
      () => this.gap,
      (v) => (this.gap = v),
    );

    this.largeSelect = addFacet(
      "large",
      `Partners above ${LARGE_MERGE_L2} L2 nodes, the largest the model was ` +
        "trained on, or whose size is unknown: the rows tagged 'large merge'.",
      [
        ["any", "any"],
        ["hide", "hide large"],
        ["only", "large only"],
      ],
      () => this.large,
      (v) => (this.large = v),
    );

    this.proofreadSelect = addFacet(
      "proofread",
      "Candidates a proofreading table already marks (backbone, first or " +
        "second pass; or recorded as a new neuron): merging one joins two " +
        "cells. Read live from CAVE for the listed rows, a batch at a time, " +
        "so rows whose status is still loading stay listed under 'hide' " +
        "until it arrives. Disabled for datasets without a proofreading table.",
      [
        ["any", "any"],
        ["hide", "hide proofread"],
        ["only", "proofread only"],
      ],
      () => this.proofreadFilter,
      (v) => (this.proofreadFilter = v),
    );

    this.reviewSelect = addFacet(
      "review",
      "Filter by the decisions in twig_capture_decisions, including other " +
        "people's. Disabled where decisions are not enabled for this segmentation.",
      [
        ["any", "any"],
        ["none", "not reviewed"],
        ["done", "reviewed"],
        ["merge", "merge"],
        ["no_merge", "not a merge"],
        ["unsure", "unsure"],
        ["new_neuron", "new neuron"],
        ["split_needed", "split needed"],
      ],
      () => this.review,
      (v) => (this.review = v),
    );

    const sortWrap = document.createElement("label");
    sortWrap.textContent = "sort";
    const sort = document.createElement("select");
    for (const [value, label] of [
      ["prob", "probability"],
      ["size", "size"],
      ["contact", "contact"],
      ["synapses", "orphan synapses (total)"],
    ] as const) {
      const opt = document.createElement("option");
      opt.value = value;
      opt.textContent = label;
      sort.appendChild(opt);
    }
    sort.title =
      "orphan synapses (total) ranks by every synapse on the candidate. " +
      "Files without synapse counts sort as zero.";
    sort.value = this.sortKey;
    sort.addEventListener("change", () => {
      this.sortKey = sort.value as typeof this.sortKey;
      this.publish();
      this.render();
    });
    sortWrap.appendChild(sort);
    body.appendChild(sortWrap);

    return row;
  }

  /**
   * Pick up results computed in this browser: list every one in the result
   * chooser, and open the one the Twig Selector asked for (or the one a
   * shared link names, if this browser has it).
   */
  private syncLocal() {
    const local = this.layer.localTwigResults;
    const want =
      local.pendingOpen ??
      (this.active === undefined &&
      this.layer.twigCapture.file.startsWith(LOCAL_RESULT_PREFIX)
        ? this.layer.twigCapture.file
        : undefined);
    local.pendingOpen = undefined;
    const combined = local.pendingCombined;
    local.pendingCombined = undefined;
    // Drop local results deleted from the store or belonging to another
    // dataset; a combined list (members) is not in the store and stays.
    const datastack = datasetForUrls(this.sourceUrls())?.datastack;
    this.results = this.results.filter(
      (r) =>
        !r.name.startsWith(LOCAL_RESULT_PREFIX) ||
        r.members !== undefined ||
        (local.get(r.name) !== undefined &&
          (datastack === undefined || r.dataset === datastack)),
    );
    if (this.active && !this.results.includes(this.active))
      this.active = undefined;
    // The local store is per browser origin, and the BANC, Aedes and CRANTb
    // viewers share one (radagast): list only this layer's dataset.
    for (const json of local.results) {
      if (datastack !== undefined && json.dataset !== datastack) continue;
      const existing = this.results.find((r) => r.name === json.name);
      if (existing && json.name !== want) continue;
      const result = parseResultObject(json.name, json as LocalResultJson);
      result.source = json;
      if (json.name === want) {
        this.addResult(result);
        this.publish();
        void this.refreshAgainstGraph(result);
      } else {
        this.results.push(result);
        this.fileCache.set(result.name, Promise.resolve(result));
      }
    }
    if (combined !== undefined && combined.length) {
      const members = combined
        .map((n) => this.results.find((r) => r.name === n))
        .filter((r): r is TwigResult => r !== undefined);
      if (members.length) {
        const result = combineResults(members);
        this.addResult(result);
        this.publish();
        void this.refreshAgainstGraph(result);
      }
    }
    this.render();
  }

  /**
   * Replace the open in-browser result with the store's newest copy, if it
   * has changed (more suggestions from a run still going, or the finished
   * result). Merge state and verdicts carry over: they are keyed by file
   * and candidate id, and browser candidate ids are segment ids.
   */
  private reloadLocalActive(): boolean {
    const a = this.active;
    if (a === undefined || a.members !== undefined) return false;
    if (!a.name.startsWith(LOCAL_RESULT_PREFIX)) return false;
    const json = this.layer.localTwigResults.get(a.name);
    if (json === undefined || json === a.source) return false;
    const result = parseResultObject(json.name, json as LocalResultJson);
    result.source = json;
    this.addResult(result);
    this.publish();
    return true;
  }

  private async loadUrl(url: string) {
    try {
      const response = await fetch(url);
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const name = url.split("/").pop() || url;
      const result = parseResult(name, await response.text());
      this.addResult(result);
      this.publish();
      this.render();
      // Check the graph straight away rather than waiting for a button.
      // Measured over the 202-neuron production run, the default filters
      // leave a median of 112 rows and at worst 501, which at the measured
      // 94 getRoot/s is 1.2 s typical and 5.3 s worst. Cheap enough that
      // making the reviewer ask for it only means the first thing they see
      // is out of date -- retired roots, and candidates someone else has
      // already merged shown as available.
      void this.refreshAgainstGraph(result);
    } catch (e) {
      StatusMessage.showTemporaryMessage(
        `Twig Capture: could not fetch ${url}: ${e}`,
        5000,
      );
    }
  }

  private addResult(result: TwigResult) {
    // Merge status and history are keyed by file AND cand_N (rowKey), so
    // they survive switching neurons -- a merge made in the all-neurons view
    // still reads "Merged" when that neuron is opened. The target root is
    // re-resolved by the load-time check, so a reloaded file drops it.
    this.targetRoots.delete(result.name);
    this.fileCache.set(result.name, Promise.resolve(result));
    // Fresh decisions. These are keyed by candidate id, which says
    // nothing about which neuron they belong to, so leaving them showed the
    // PREVIOUS neuron's verdicts against the new one's candidates until
    // loadDecisions returned. Where decisions are not enabled for the layer
    // loadDecisions returns early, so they would have persisted indefinitely
    // -- a chip claiming a candidate had been judged when it had not.
    this.decisions.clear();
    // Re-loading the same file replaces it rather than stacking duplicates.
    const existing = this.results.findIndex((r) => r.name === result.name);
    if (existing >= 0) {
      this.results[existing] = result;
    } else {
      this.results.push(result);
    }
    this.active = result;
  }

  /** nm -> voxels of the viewer's global coordinate space. */
  private nmToPosition(nm: readonly number[]): Float32Array | undefined {
    return nmToPosition(this.layer, nm);
  }

  private goTo(candidate: TwigCandidate) {
    // Which row was being looked at, by segment id rather than cand_N: the
    // numbering shifts with threshold and sort order, the id does not.
    this.layer.twigCapture.candidate = candidate.target_segment_id;
    this.layer.twigCapture.changed.dispatch();
    // Re-render so the row marks itself as the one being looked at. Nothing
    // listens to twigCapture.changed here, so without this the highlight only
    // appeared on the NEXT render -- after a merge or a filter change -- which
    // made it look like it was tracking something else entirely.
    //
    // scrolledToShared is set first: the reader just clicked this row, so it
    // is on screen, and scrolling it to centre would yank the list under the
    // cursor for no reason. The once-only scroll exists for shared links,
    // where the row may be hundreds down.
    this.scrolledToShared = true;
    this.render();
    const position = this.nmToPosition(candidate.coordinate_nm);
    if (position === undefined) {
      StatusMessage.showTemporaryMessage(
        "Twig Capture: viewer coordinate space is not in metres; cannot navigate.",
        4000,
      );
      return;
    }
    // The setter is a no-op if the rank disagrees, so write through
    // globalPosition and dispatch, as setLayerPosition does.
    const { globalPosition } = this.layer.manager.root;
    globalPosition.value.set(position);
    globalPosition.changed.dispatch();

    // In a staged list the view already shows the whole proposal -- the
    // neuron and every ticked candidate -- and swapping it for this one pair
    // would also untick the rest. Just fly there.
    if (this.frozenStage() !== undefined) return;

    // Show both sides of the proposed merge: the neuron under review and the
    // candidate.
    let ids: bigint[];
    let pairSupervoxels = new Set<bigint>();
    try {
      if (candidate.parent_root !== undefined) {
        // Orphan-first: the pair under review is (this hop, its PARENT), and
        // neither is the seed once past hop 1. Show the entire branch so the
        // contact being judged is actually visible in context.
        ids = this.chainIds(candidate).map((x) => BigInt(x));
      } else {
        // Both sides by SUPERVOXEL when the row has them: showSegments
        // resolves each to its root today. After a split, the row's own
        // sink supervoxel is on whichever piece its contact now belongs to,
        // which a neuron-wide root would not say. Otherwise targetRoots
        // (merges made in this session), then the file's root.
        const file = candidate._file ?? this.active?.name ?? "";
        const pair = pairIds(
          candidate,
          () =>
            this.targetRoots.get(file) ??
            BigInt(candidate._root ?? this.active!.root_id),
        );
        ids = pair.ids;
        pairSupervoxels = pair.supervoxels;
      }
    } catch {
      StatusMessage.showTemporaryMessage(
        `Twig Capture: "${candidate.target_segment_id}" is not a valid segment id.`,
        4000,
      );
      return;
    }
    // One-to-one view: the neuron / seed side lime, the suggestion magenta.
    // ids is seed-side first, candidate last, in both branches above.
    void this.showSegments(
      ids,
      ids.map((_, i) => (i === ids.length - 1 ? "candidate" : "seed")),
      pairSupervoxels,
    );
    // An All-list row from a table without chain columns: the branch is in
    // the seed's own file.
    if (
      candidate._lite &&
      candidate.parent_root === undefined &&
      /^(?:orph|ext)_/.test(candidate._file ?? "")
    ) {
      void this.showBranchFromFile(candidate);
    }
  }

  /** Show a row's whole branch, read from its result file. */
  private async showBranchFromFile(row: TwigCandidate) {
    const ref = await this.ensureFull(row);
    const full = ref?.candidate;
    if (full === undefined || !isDeeperRow(full)) return;
    // Still the row being looked at?
    if (this.layer.twigCapture.candidate !== row.target_segment_id) return;
    if (this.frozenStage() !== undefined) return;
    const lineage = buildLineage(ref!.result.candidates);
    let ids: bigint[];
    try {
      ids = branchIds(
        full,
        lineage.parents.get(full._file ?? ""),
        full._root,
      ).map((x) => BigInt(x));
    } catch {
      return;
    }
    void this.showSegments(
      ids,
      ids.map((_, i) => (i === ids.length - 1 ? "candidate" : "seed")),
    );
  }

  /**
   * Select and display segments, resolving each to its CURRENT root first.
   *
   * The ids in the file are roots as they stood when inference ran. Every
   * proofreading edit since then has retired some of them, and a retired root
   * has no mesh and no voxels to display -- the candidate is silently
   * invisible, which is what "the mesh does not pop up" looks like. Asking the
   * graph for today's root fixes that; a layer with no graph (or an id already
   * current) falls through unchanged.
   */
  /**
   * Show EXACTLY these segments, replacing whatever was displayed.
   *
   * This used to only add. Clicking down a list therefore accumulated every
   * candidate visited, so after a handful of rows the viewer showed a pile of
   * neurons and the pair actually under consideration was indistinguishable
   * among them -- which defeats the point of clicking a row.
   *
   * Both sets are cleared, not just visibleSegments: selectedSegments is what
   * keeps a segment in the visible set, and showSegments is what put the
   * earlier ones there, so leaving it would re-accumulate the same pile one
   * layer down.
   */
  private async showSegments(
    ids: bigint[],
    roles?: PairRole[],
    /** Ids that are supervoxels: always resolved, never "edited since". */
    supervoxels: ReadonlySet<bigint> = new Set(),
  ) {
    const group = this.layer.displayState.segmentationGroupState.value;
    group.visibleSegments.clear();
    group.selectedSegments.clear();
    this.clearPairColors();
    const shown: { root: bigint; role: PairRole }[] = [];
    // getRoot is on GrapheneGraphSource, not on the abstract base, so probe
    // for it structurally rather than widening the base class.
    const graph = this.graphene();
    let remapped = 0;
    for (const id of ids) {
      let show = id;
      if (graph?.getRoot !== undefined) {
        try {
          show = await graph.getRoot(id);
          if (show !== id && !supervoxels.has(id)) remapped++;
        } catch {
          show = id; // keep the stored id; it may still be current
        }
      }
      // selected before visible: this is the order the segment list uses, and
      // a segment that is not selected is not kept in the visible set.
      group.selectedSegments.add(show);
      group.visibleSegments.set(show, true);
      if (roles !== undefined) {
        shown.push({ root: show, role: roles[shown.length] ?? "seed" });
      }
    }
    if (shown.length > 0) this.setPairColors(pairColors(shown));
    if (remapped > 0) {
      StatusMessage.showTemporaryMessage(
        `Twig Capture: ${remapped} segment(s) had been edited since inference; ` +
          "showing today's root.",
        4000,
      );
    }
  }

  /**
   * The fixed pair colours this tab has set, so they can be taken off again
   * without touching a colour the user chose themselves.
   */
  private pairColored = new Map<bigint, bigint>();

  private setPairColors(colors: Map<bigint, bigint>) {
    const stated = this.layer.displayState.segmentStatedColors.value;
    for (const [root, color] of colors) {
      // A colour the user stated for this segment is theirs; leave it.
      if (stated.has(root)) continue;
      stated.set(root, color);
      this.pairColored.set(root, color);
    }
  }

  private clearPairColors() {
    const stated = this.layer.displayState.segmentStatedColors.value;
    for (const [root, color] of this.pairColored) {
      // Only if it is still ours: the user may have recoloured it since.
      if (stated.get(root) === color) stated.delete(root);
    }
    this.pairColored.clear();
  }

  /** The head of the candidate filter row, and its chips while closed. */
  private renderFilterHead() {
    const open = this.filtersOpen;
    this.filterHead.textContent = `filters ${open ? "\u25be" : "\u25b8"}`;
    this.filterHead.title = `Click to ${open ? "hide" : "show"} the filters.`;
    this.filterBody.style.display = open ? "contents" : "none";
    removeChildren(this.filterChips);
    this.filterChips.style.display = open ? "none" : "contents";
    if (open) return;
    // Closed: name every filter in force, so none acts unseen.
    for (const text of this.filterChipTexts()) {
      const chip = document.createElement("span");
      chip.classList.add("neuroglancer-twig-capture-tag");
      chip.classList.add("neuroglancer-twig-capture-neuron-chip");
      chip.textContent = text;
      chip.title = "Filter in force. Click to show the filters.";
      chip.addEventListener("click", () => {
        this.filtersOpen = true;
        this.renderFilterHead();
      });
      this.filterChips.appendChild(chip);
    }
  }

  /** One short text per candidate filter (or sort, or score) not at its default. */
  private filterChipTexts(): string[] {
    const out: string[] = [];
    const range = (label: string, [lo, hi]: Range) =>
      lo !== null && hi !== null
        ? `${label} ${lo}\u2013${hi}`
        : lo !== null
          ? `${label} \u2265 ${lo}`
          : hi !== null
            ? `${label} \u2264 ${hi}`
            : undefined;
    const p = range("p", [this.minProb || null, this.maxProb]);
    if (p) out.push(p);
    const labels: Record<RangeKey, string> = {
      l2: "L2",
      syn: "syn",
      sites: "sites",
      contact: "contact",
      em: "EM",
    };
    for (const k of RANGE_KEYS) {
      const t = range(labels[k], this.ranges[k]);
      if (t) out.push(t);
    }
    if (this.score === "cnn") out.push("score CNN");
    const facet = (v: string, what: string) => {
      if (v === "hide") out.push(`hide ${what}`);
      else if (v === "only") out.push(`${what} only`);
    };
    facet(this.mito, "mito");
    facet(this.organelle, "organelles");
    facet(this.gap, "gap");
    facet(this.large, "large");
    if (proofreadTables(this.listDataset()).length > 0)
      facet(this.proofreadFilter, "proofread");
    if (this.review !== "any" && this.decisionsAllowed()) {
      out.push(
        this.reviewSelect?.selectedOptions[0]?.textContent ?? this.review,
      );
    }
    if (this.sortKey !== "prob") out.push(`sort ${this.sortKey}`);
    return out;
  }

  /**
   * Re-sync the facet selects with state restored from a link, and grey out
   * the review facet when there are no decisions to filter on.
   */
  private renderFilters() {
    if (this.mitoSelect !== undefined) this.mitoSelect.value = this.mito;
    if (this.gapSelect !== undefined) this.gapSelect.value = this.gap;
    if (this.largeSelect !== undefined) this.largeSelect.value = this.large;
    if (this.organelleSelect !== undefined)
      this.organelleSelect.value = this.organelle;
    if (this.proofreadSelect !== undefined) {
      // No table to read (Aedes) or the read failed: the facet would filter
      // on nothing, so show "any" and grey it out, as review does.
      const usable =
        proofreadTables(this.listDataset()).length > 0 && !this.proofreadFailed;
      this.proofreadSelect.disabled = !usable;
      this.proofreadSelect.value = usable ? this.proofreadFilter : "any";
    }
    this.renderFilterHead();
    for (const sync of this.boundControls) sync();
    if (this.reviewSelect !== undefined) {
      // With no decisions to filter on the filter is skipped (see
      // filterAndSort), so show "any" rather than a "not reviewed" that is
      // not being applied.
      this.reviewSelect.value = this.decisionsAllowed() ? this.review : "any";
      this.reviewSelect.disabled = !this.decisionsAllowed();
    }
  }

  /**
   * Re-resolve every listed candidate against the live graph.
   *
   * The geometry columns (contact, enclosure, EM) are NOT refreshed -- they
   * were measured against the neuron as it stood when inference ran, and only
   * re-running run_twigcapture.py would update them. What this catches is the
   * thing that actually bites in a shared environment: a candidate that is
   * already part of the neuron, because an earlier row merged it, because
   * someone else merged it, or because it was merged between the inference run
   * and now. Offering "Merge" on those is at best a wasted click and at worst
   * confusing when the server refuses it.
   *
   * Cheap by construction: one getRoot per candidate, no re-inference. Roots
   * come from the SUPERVOXELS, so this works no matter how stale the file is.
   */

  /**
   * Undo a merge, or redo one that was undone.
   *
   * Both directions are the SAME call: /undo takes an operation id, and the
   * undo it performs is itself a new operation. So undoing the undo re-applies
   * the merge, and the id to act on is simply whichever operation currently
   * stands. Nothing is ever removed from the graph's history.
   *
   * Root ids change again on both paths, so the list is re-resolved afterwards
   * rather than assumed.
   */
  private undoOrRedo(candidate: TwigCandidate) {
    const key = rowKey(candidate);
    if (this.mergeStatus.get(key) === "queued") return Promise.resolve();
    this.mergeStatus.set(key, "queued");
    this.render();
    return this.serialEdit(() => this.undoOrRedoNow(candidate)).finally(() =>
      this.clearQueued(key),
    );
  }

  private async undoOrRedoNow(candidate: TwigCandidate) {
    const server = this.graphene()?.graphServer;
    const key = rowKey(candidate);
    const entry = this.history.get(key);
    if (server === undefined || entry === undefined) return;
    const redoing = entry.undone;
    this.mergeStatus.set(key, "merging");
    this.render();
    try {
      const { operationId } = await server.undoOperation(entry.operationId);
      // Act on the operation that now stands: after an undo, that is the undo
      // itself; undoing it again is the redo.
      this.history.set(key, {
        operationId: operationId ?? entry.operationId,
        undone: !entry.undone,
      });
      // The neuron's root changed again; let the next check resolve it.
      this.targetRoots.delete(candidate._file ?? "");
      this.layer.twigEdits.dispatch({ by: "capture", roots: [] });
      if (redoing) {
        this.mergeStatus.set(key, "done");
      } else {
        // Undone: the candidate stands apart again, so offer Merge afresh.
        this.mergeStatus.delete(key);
      }
      StatusMessage.showTemporaryMessage(
        redoing
          ? `Redone: ${candidate.target_segment_id} merged again.`
          : `Undone: ${candidate.target_segment_id} split back off.`,
        5000,
      );
      if (operationId === undefined) {
        StatusMessage.showTemporaryMessage(
          "The server did not return an operation id for that undo, so it " +
            "cannot be redone from here.",
          6000,
        );
        this.history.delete(key);
      }
      // Every root involved has changed; re-resolve rather than guess.
      await this.refreshAgainstGraph();
    } catch (e) {
      this.mergeStatus.set(key, "failed");
      console.error(
        `[twig-capture] ${redoing ? "redo" : "undo"} failed`,
        candidate.id,
        entry.operationId,
        e,
      );
      StatusMessage.showTemporaryMessage(
        `Twig Capture: ${redoing ? "redo" : "undo"} failed for ` +
          `${candidate.target_segment_id}: ${e}`,
        6000,
      );
      this.render();
    }
  }

  /**
   * Re-check the neuron and its candidates against the graph as it is now.
   *
   * `loadedFor` is set when this ran by itself on load, rather than from the
   * button. Two differences then: a missing graph is not worth a popup the
   * reviewer did not ask for, and the file may have been switched while the
   * requests were in flight, in which case the answers belong to a result
   * nobody is looking at and are dropped.
   */
  private async refreshAgainstGraph(loadedFor?: TwigResult) {
    const graph = this.graphene();
    const result = loadedFor ?? this.active;
    if (result === undefined) {
      // The all-neurons view: re-read decisions, re-check the listed rows.
      if (this.isAllMode()) {
        void this.loadAllDecisions();
        await this.refreshAllRows();
      }
      return;
    }
    // Decisions are independent of the graph check: they come from CAVE, not
    // the chunkedgraph, and a layer with no graph can still show what other
    // reviewers have already judged. Kick it off before the early return.
    void this.loadDecisions(result);
    if (graph?.getRoot === undefined) {
      if (loadedFor === undefined) {
        StatusMessage.showTemporaryMessage(
          "Twig Capture: this layer has no graph to refresh against.",
          4000,
        );
      }
      return;
    }
    if (result.members !== undefined) {
      await this.refreshMembers(result, loadedFor !== undefined);
      return;
    }
    const rows = this.filtered();
    this.refreshButton.disabled = true;
    this.refreshButton.textContent = "Refreshing\u2026";
    // Only the load-time run withholds the list. From the button the rows
    // are already on screen and already meaningful, so replacing them with
    // a spinner would lose the reviewer's place for no gain.
    if (loadedFor !== undefined) {
      this.checking = { done: 0, total: rows.length };
      this.render();
    }
    try {
      // The neuron's root today. Taken from a sink SUPERVOXEL when the file
      // has one -- the file's root_id may itself be retired.
      const anySink = result.candidates.find((c) => c.merge_sink)?.merge_sink;
      const targetRoot = anySink
        ? await graph.getRoot(BigInt(anySink.supervoxel_id))
        : await graph.getRoot(BigInt(result.root_id));
      if (loadedFor !== undefined && this.active !== result) return;
      this.targetRoots.set(result.name, targetRoot);
      if (String(targetRoot) !== result.root_id) {
        // A root is a version, not an identity. Say so, because the
        // alternative is a reviewer wondering why the header disagrees with
        // the id they searched for.
        StatusMessage.showTemporaryMessage(
          `Twig Capture: root ${result.root_id} has been edited since this ` +
            `file was written; the neuron is now ${targetRoot}. The ` +
            "candidates are still valid -- they are anchored on supervoxels.",
          6000,
        );
      }

      // Sink roots, looked up once per supervoxel: many rows share one.
      const sinkRootOf = sinkRoots((sv) => graph.getRoot!(sv), {
        sv: anySink?.supervoxel_id,
        root: targetRoot,
      });
      let already = 0;
      let checked = 0;
      // Bounded concurrency: this is one request per candidate against a
      // rate-limited server, and a list can run to hundreds of rows.
      const queue = [...rows];
      const worker = async () => {
        for (;;) {
          const candidate = queue.shift();
          if (candidate === undefined) return;
          const sv = candidate.merge_source?.supervoxel_id;
          try {
            const root = sv
              ? await graph.getRoot!(BigInt(sv))
              : await graph.getRoot!(BigInt(candidate.target_segment_id));
            // The object this row joins: its own sink's root. After a split
            // that may be a cut-off piece, not the neuron's main root.
            const rowTarget = await sinkRootOf(candidate);
            checked++;
            if (this.checking !== undefined) {
              this.checking.done = checked;
              // Repaint the one line rather than the whole tab: a full
              // render per candidate would be 500 rebuilds on a big file.
              const el = this.listEl.querySelector(
                ".neuroglancer-twig-capture-checking span:last-child",
              );
              if (el !== null) {
                el.textContent =
                  `Checking ${this.checking.total} candidate(s) against ` +
                  `the chunkedgraph\u2026 ${checked}/${this.checking.total}`;
              }
            }
            const key = rowKey(candidate);
            if (root === rowTarget) {
              already++;
              // Do not overwrite a merge this session already recorded.
              if (this.mergeStatus.get(key) !== "done") {
                this.mergeStatus.set(key, "already");
              }
            } else if (this.mergeStatus.get(key) === "already") {
              this.mergeStatus.delete(key);
            }
          } catch {
            // leave this row's state alone; a single failed lookup is not
            // evidence about the candidate either way
          }
        }
      };
      await Promise.all(
        Array.from({ length: Math.min(8, rows.length) }, worker),
      );
      if (loadedFor !== undefined && this.active !== result) return;
      StatusMessage.showTemporaryMessage(
        `Twig Capture: checked ${checked} candidate(s); ${already} already ` +
          `part of the neuron. Geometry columns are from the inference run ` +
          `and were not recomputed.`,
        6000,
      );
    } finally {
      this.checking = undefined;
      this.refreshButton.disabled = false;
      this.refreshButton.textContent = "Refresh";
      this.render();
    }
  }

  /**
   * The CAVE server this layer talks to, taken from the data source URL.
   *
   * A graphene source looks like
   *   graphene://middleauth+https://cave.fanc-fly.com/segmentation/...
   * so the first http(s) origin in any source is the CAVE deployment. Derived
   * rather than hardcoded because Aedes and BANC are different datastacks,
   * and a wrong server would write decisions into someone else's project.
   */
  private caveServer(): string | undefined {
    return caveServer(this.layer);
  }

  /** Every data source URL on this layer. */
  private sourceUrls(): string[] {
    return sourceUrls(this.layer);
  }

  /**
   * Is this layer one we are allowed to record decisions for?
   *
   * See DECISION_ALLOWLIST. Decisions are ground truth, and a row posted
   * against the wrong volume is a false label nothing in the row would
   * reveal, so an un-vouched-for volume gets no verdict control and no write.
   */
  private decisionsAllowed(): boolean {
    return decisionsAllowed(this.sourceUrls());
  }

  /**
   * The proofread mark for a root, or undefined when there is none to show
   * yet: the dataset has no proofreading table, or the root is queued for
   * the next batch (which re-renders when it lands).
   */
  private proofreadMark(
    root: string,
    sv?: string,
    file?: string,
  ): ProofreadMark | undefined {
    const datastack = this.listDataset();
    if (proofreadTables(datastack).length === 0 || this.proofreadFailed) {
      return undefined;
    }
    if (this.proofreadFor !== datastack) {
      this.proofreadFor = datastack!;
      this.proofread.clear();
      this.proofreadQueue.clear();
    }
    if (this.newNeuronCellsFor !== datastack) {
      this.newNeuronCellsFor = datastack;
      this.newNeuronCells = new Set();
      const store = this.decisionsAllowed() ? this.store(datastack) : undefined;
      void store
        ?.fetchNewNeuronCells()
        .then((cells) => {
          if (this.newNeuronCellsFor !== datastack || this.wasDisposed) return;
          for (const c of cells) this.newNeuronCells.add(c);
          this.render();
        })
        .catch(() => {}); // labels then fall back to the tables alone
    }
    const mark = this.proofread.get(root);
    // A cell someone recorded as a new neuron reads "new neuron" until a
    // proofreading table marks it (then the table's label wins), and
    // "New neuron" on it again would be a duplicate.
    const recorded =
      this.newNeuronCells.has(root) ||
      (mark?.now !== undefined && this.newNeuronCells.has(mark.now));
    if (recorded && mark !== undefined) return { ...mark, newNeuron: true };
    if (recorded && !this.proofreadQueue.has(root)) {
      this.queueProofread(root, sv, file);
    }
    if (recorded) return { labels: [], current: true, newNeuron: true };
    if (mark !== undefined) return mark;
    this.queueProofread(root, sv, file);
    return undefined;
  }

  private queueProofread(root: string, sv?: string, file?: string) {
    this.proofreadQueue.add(root);
    if (sv) this.proofreadSv.set(root, sv);
    else if (file) this.proofreadFile.set(root, file);
    if (!this.proofreadScheduled) {
      this.proofreadScheduled = true;
      setTimeout(() => void this.loadProofread(), 0);
    }
  }

  /**
   * A root's id today, followed through one of its supervoxels: the row's
   * own, or for a compact all-neurons row (which has none) the first sink
   * supervoxel in the neuron's result file. [] when it cannot be followed.
   * (The chunkedgraph's latest_roots would avoid the file, but it is not
   * reachable from the browser: CORS.)
   */
  private async rootsToday(root: string): Promise<string[]> {
    const graph = this.graphene();
    if (graph?.getRoot === undefined) return [];
    try {
      let sv = this.proofreadSv.get(root);
      const file = this.proofreadFile.get(root);
      if (sv === undefined && file !== undefined) {
        const result = await this.fetchResultFile(file);
        sv = result.candidates.find((c) => c.merge_sink)?.merge_sink
          ?.supervoxel_id;
      }
      if (sv === undefined) return [];
      return [String(await graph.getRoot(BigInt(sv)))];
    } catch {
      return []; // Unfollowable: the label stays "root out of date".
    }
  }

  private async loadProofread() {
    this.proofreadScheduled = false;
    const datastack = this.proofreadFor;
    const roots = [...this.proofreadQueue];
    this.proofreadQueue.clear();
    const store = this.store(datastack);
    if (roots.length === 0 || store === undefined) return;
    try {
      const marks = await fetchProofread(store, datastack, roots);
      // An out-of-date root (the neuron gained merges since inference) is
      // followed to its root(s) today and read there: through a supervoxel
      // when the row has one, else the chunkedgraph's latest_roots (the
      // compact all-neurons rows carry no supervoxels).
      const follow = roots.filter((r) => marks.get(r)!.outdated);
      if (follow.length > 0) {
        const now = await Promise.all(follow.map((r) => this.rootsToday(r)));
        const later = await fetchProofread(store, datastack, [
          ...new Set(now.flat()),
        ]);
        follow.forEach((r, i) => {
          // A split leaves several: prefer one that carries a mark.
          const ids = now[i].filter((id) => !later.get(id)?.outdated);
          const pick =
            ids.find((id) => later.get(id)!.labels.length > 0) ?? ids[0];
          if (pick !== undefined) {
            marks.set(r, { ...later.get(pick)!, outdated: true, now: pick });
          }
        });
      }
      if (this.proofreadFor !== datastack) return; // switched meanwhile
      for (const [root, mark] of marks) this.proofread.set(root, mark);
      this.proofreadVersion++;
      this.render();
    } catch (e) {
      // Once: a missing login or a refused table would otherwise retry on
      // every render. Reloading the page tries again.
      this.proofreadFailed = true;
      StatusMessage.showTemporaryMessage(
        `Twig Capture: could not read proofreading status: ${e}`,
        5000,
      );
    }
  }

  /**
   * The decision store for a dataset (default: the active result's, else the
   * all-neurons table's), or undefined when there is no datastack or server.
   */
  private store(dataset?: string): DecisionStore | undefined {
    const datastack = dataset ?? this.listDataset();
    const server = this.caveServer();
    if (datastack === undefined || server === undefined) return undefined;
    if (
      this.decisionStore === undefined ||
      this.decisionStore.datastack !== datastack ||
      this.decisionStore.server !== server
    ) {
      this.decisionStore = new DecisionStore(server, datastack);
    }
    return this.decisionStore;
  }

  /**
   * Load every decision recorded against this neuron.
   *
   * Failure is reported but never fatal: the decision table is a record of
   * review, not a prerequisite for doing any. A reviewer with no CAVE
   * credentials can still read candidates and merge.
   */
  /**
   * The neuron's root TODAY, for querying CAVE.
   *
   * NOT result.root_id. That is a snapshot from when inference ran, and a
   * root is a version rather than an identity: one merge in this tab retires
   * it. CAVE's live query rejects a retired root outright --
   * "Some root_ids passed are not valid at the query timestamp" -- so using
   * the file's id made decisions fail to load immediately after any merge.
   *
   * Resolved the same way refreshAgainstGraph does it: from a sink
   * SUPERVOXEL, which is immutable. targetRoots is preferred when set
   * because it reflects merges made in this session without another round
   * trip. Falls back to the file's root only when there is no graph to ask,
   * which is also the only case where it can still be stale.
   */
  private async currentNeuronRoot(result: TwigResult): Promise<string> {
    const known = this.targetRoots.get(result.name);
    if (known !== undefined) return String(known);
    const graph = this.graphene();
    const anySink = result.candidates.find((c) => c.merge_sink)?.merge_sink;
    if (graph?.getRoot !== undefined && anySink) {
      try {
        return String(await graph.getRoot(BigInt(anySink.supervoxel_id)));
      } catch {
        // Fall through: a failed lookup should cost the decisions panel, not
        // the refresh that is about to run anyway.
      }
    }
    return result.root_id;
  }

  private async loadDecisions(result: TwigResult) {
    if (!this.decisionsAllowed()) return;
    const store = this.store(result.dataset);
    if (store === undefined) return;
    if (result.members !== undefined) {
      // A combined list: every member neuron's decisions, in one map (keyed
      // by candidate segment, which does not collide across neurons).
      try {
        const all = new Map<string, DecisionRow>();
        for (const file of result.members) {
          const own = await this.resultForFile(file);
          if (own === undefined) continue;
          const root = await this.currentNeuronRoot(own);
          for (const [k, v] of await store.fetchForNeuron(root, own.root_id))
            all.set(k, v);
          if (this.active !== result) return;
        }
        this.decisions = all;
        this.render();
      } catch (e) {
        StatusMessage.showTemporaryMessage(
          `Twig Capture: could not read decisions: ${e}`,
          5000,
        );
      }
      return;
    }
    try {
      const root = await this.currentNeuronRoot(result);
      if (this.active !== result) return;
      const found = await store.fetchForNeuron(root, result.root_id);
      if (this.active !== result) return;
      this.decisions = found;
      this.render();
    } catch (e) {
      StatusMessage.showTemporaryMessage(
        `Twig Capture: could not read decisions: ${e}`,
        5000,
      );
    }
  }

  /**
   * Record one verdict in CAVE.
   *
   * `op` is set only when the merge was actually executed, so a row carrying
   * op= is evidence an edit happened and a row without it is a judgement
   * alone. The table is append-only: reviewing the same candidate twice
   * leaves both rows and the later one wins, which keeps the audit trail.
   */
  private async recordDecision(
    candidate: TwigCandidate,
    verdict: Verdict,
    op?: string,
    cell?: { side: "sink" | "source"; root: string },
  ): Promise<boolean> {
    if (!this.decisionsAllowed()) {
      // The control is hidden for these layers, so reaching here means a
      // stale render or a caller that did not check. Refuse loudly rather
      // than write ground truth against an unvouched volume.
      StatusMessage.showTemporaryMessage(
        "Twig Capture: decisions are not enabled for this segmentation " +
          "source, so nothing was written. See DECISION_ALLOWLIST.",
        6000,
      );
      return false;
    }
    const key = rowKey(candidate);
    // A staged row ruled "Not a merge" is unstaged at once, before the verdict
    // is written, so that a Merge staged run cannot reach it meanwhile.
    if (isNotAMerge(verdict)) this.unstage(candidate);
    // The row's own result file, not the active one: in the all-neurons view
    // every row belongs to a different neuron, and src= must name its file.
    this.deciding.add(key);
    this.render();
    const ref = await this.ensureFull(candidate);
    this.deciding.delete(key);
    if (ref === undefined) {
      this.render();
      return false;
    }
    const { result } = ref;
    const store = this.store(result.dataset);
    if (store === undefined) {
      StatusMessage.showTemporaryMessage(
        "Twig Capture: no CAVE datastack for this layer; decision not saved.",
        5000,
      );
      this.render();
      return false;
    }
    const sink = ref.candidate.merge_sink;
    const source = ref.candidate.merge_source;
    if (!sink || !source) {
      StatusMessage.showTemporaryMessage(
        "Twig Capture: this result file has no merge_sink / merge_source, so " +
          "the two sides cannot be bound. Re-run run_twigcapture.py.",
        6000,
      );
      this.render();
      return false;
    }
    // A sided verdict names its cell by the root it has NOW, looked up from
    // that side's supervoxel: the file's ids are a snapshot from inference,
    // and the cell has often been proofread since. cell= is what downstream
    // reads; pt/pt2 are contact-face points and can bind to the neighbour.
    if (cell !== undefined) {
      const graph = this.graphene();
      const sv = (cell.side === "sink" ? sink : source).supervoxel_id;
      try {
        if (graph?.getRoot !== undefined) {
          cell = {
            side: cell.side,
            root: String(await graph.getRoot(BigInt(sv))),
          };
        }
      } catch {
        // keep the file's id; it is still the right cell, only maybe stale
      }
      if (!/^\d+$/.test(cell.root)) {
        StatusMessage.showTemporaryMessage(
          "Twig Capture: could not tell which cell this is; nothing was written.",
          6000,
        );
        this.render();
        return false;
      }
    }
    // The result file stem, which is what src= has to point at.
    const src = result.name.replace(/\.json$/, "");
    const target: DecisionTarget = {
      sink,
      source,
      // the full record's: the table rounds coordinates to whole nm
      coordinate_nm: ref.candidate.coordinate_nm,
      cand: candidate.target_segment_id,
      src,
      cell,
    };
    this.deciding.add(key);
    this.render();
    try {
      const id = await store.post(target, verdict, op);
      if (verdict === "new_neuron" && cell) this.newNeuronCells.add(cell.root);
      const row: DecisionRow = {
        id,
        tag: verdict,
        cand: candidate.target_segment_id,
        tag2:
          `src=${src};cand=${candidate.target_segment_id}` +
          (cell ? `;cell=${cell.root};side=${cell.side}` : ""),
        created: Date.now(),
      };
      // Both views: the single-neuron map only if this is the neuron shown.
      const cid = candidate.target_segment_id;
      if (this.isShown(result)) {
        this.decisions.set(cid, foldDecision(this.decisions.get(cid), row));
      }
      this.allDecisions.set(cid, foldDecision(this.allDecisions.get(cid), row));
      this.allDecisionsVersion++;
      // Still listed for a while, showing the verdict, so it can be seen
      // and changed before a "not reviewed" filter drops it.
      this.lingerRow(key);
      return true;
    } catch (e) {
      StatusMessage.showTemporaryMessage(
        `Twig Capture: decision NOT saved: ${e}`,
        7000,
      );
      return false;
    } finally {
      this.deciding.delete(key);
      this.render();
    }
  }

  /**
   * Move on to the suggestion listed after `candidate` while its merge runs
   * in the background: select it, fly to it and show the pair. Rows already
   * joined, merging or queued are passed over. The merged row stays in the
   * list, showing its state, until the server confirms -- "Merged" (and,
   * with the review filter on "not reviewed", gone) or "Retry" with a
   * message if it failed -- so a failure is never silent. Not in a staged
   * list, where the view shows the whole proposal.
   */
  private advanceFrom(candidate: TwigCandidate) {
    if (this.frozenStage() !== undefined || this.batch !== undefined) return;
    const rows = this.filtered().slice(0, this.allShown);
    const at = rows.findIndex((r) => rowKey(r) === rowKey(candidate));
    // Rows already dealt with: joined or on their way, being saved, just
    // judged (still listed for a while), or staged.
    const stage = this.activeStage();
    const next = nextRow(rows, at, (r) => {
      const key = rowKey(r);
      return (
        this.isJoined(r) ||
        this.deciding.has(key) ||
        this.linger.has(key) ||
        (stage?.selected.has(key) ?? false)
      );
    });
    if (next === undefined) return;
    this.goTo(next);
    // goTo assumes its row was clicked and so is on screen; this one may
    // not be, so let render bring it into sight -- only as far as needed,
    // so a row already on screen does not move.
    this.scrolledToShared = false;
    this.scrollBlock = "nearest";
    this.render();
  }

  /** After a choice on a row: move on, if the option says so. */
  private afterChoice(candidate: TwigCandidate, choice: RowChoice) {
    if (
      shouldAdvance(choice, {
        enabled: this.nextAfterMerge,
        frozenStage: this.frozenStage() !== undefined,
        batchRunning: this.batch !== undefined,
      })
    ) {
      this.advanceFrom(candidate);
    }
  }

  // ---- lingering rows -------------------------------------------------------

  /** Keep a just-judged row listed for LINGER_MS (twig_capture_flow.ts). */
  private lingerRow(key: string) {
    this.linger.add(key, Date.now());
    this.scheduleLinger();
  }

  private scheduleLinger() {
    if (this.lingerTimer !== undefined) clearTimeout(this.lingerTimer);
    this.lingerTimer = undefined;
    const due = this.linger.nextDue();
    if (due === undefined) return;
    this.lingerTimer = setTimeout(
      () => {
        this.lingerTimer = undefined;
        this.expireLinger();
      },
      Math.max(0, due - Date.now()) + 50,
    );
  }

  /**
   * Let rows whose time is up leave the list -- unless the pointer is over
   * it: then they wait for it to leave (the list's mouseleave calls this
   * again), so no row moves under the pointer.
   */
  private expireLinger() {
    if (this.wasDisposed) return;
    const due = this.linger.due(Date.now());
    if (due.length > 0 && !this.listEl.matches(":hover")) {
      this.linger.remove(due);
      this.lingerVersion++;
      this.render();
    }
    if (!this.listEl.matches(":hover")) this.scheduleLinger();
  }

  // ---- hotkeys --------------------------------------------------------------

  /** A key bound to a choice presses that control on the selected row. */
  private onHotkey(event: KeyboardEvent) {
    if (this.capturing !== undefined || !this.visible) return;
    if (event.repeat || event.defaultPrevented) return;
    if (isTypingTarget(event.target as HTMLElement | null)) return;
    const stroke = strokeOf(event);
    if (stroke === undefined) return;
    const action = actionFor(this.hotkeys, stroke);
    if (action === undefined) return;
    event.preventDefault();
    event.stopPropagation();
    const button = this.hotkeyButtons.get(action);
    // Not offered on this row, or not now (disabled): nothing happens, as
    // for a click on a greyed-out button.
    if (button === undefined || button.disabled) return;
    button.click();
  }

  /** The key editor's capture of the next key, ahead of everything else. */
  private onCaptureKey = (event: KeyboardEvent) => {
    const action = this.capturing;
    if (action === undefined) return;
    const stroke = strokeOf(event);
    if (stroke === undefined) return; // a modifier on its own: keep waiting
    event.preventDefault();
    event.stopImmediatePropagation();
    window.removeEventListener("keydown", this.onCaptureKey, true);
    this.capturing = undefined;
    if (stroke === "escape") {
      this.renderKeysPanel();
      return;
    }
    if (stroke === "backspace" || stroke === "delete") {
      this.setHotkeys(assignHotkey(this.hotkeys, action, ""));
      return;
    }
    const problem = hotkeyProblem(stroke);
    if (problem !== undefined) {
      StatusMessage.showTemporaryMessage(
        `Twig Capture: not set. ${problem}.`,
        5000,
      );
      this.renderKeysPanel();
      return;
    }
    this.setHotkeys(assignHotkey(this.hotkeys, action, stroke));
  };

  private setHotkeys(map: HotkeyMap) {
    this.hotkeys = map;
    writeHotkeys(map);
    this.renderKeysPanel();
    // The selected row's tooltips name its keys.
    this.render();
  }

  /** The key editor: one line per choice, its key on a button. */
  private renderKeysPanel() {
    const panel = this.keysPanel;
    removeChildren(panel);
    for (const { action, label } of HOTKEY_ACTIONS) {
      const line = document.createElement("div");
      line.classList.add("neuroglancer-twig-capture-key");
      const name = document.createElement("span");
      name.textContent = label;
      const key = document.createElement("button");
      key.classList.add("neuroglancer-twig-capture-merge");
      key.classList.add("neuroglancer-twig-capture-key-button");
      const waiting = this.capturing === action;
      key.textContent = waiting
        ? "press a key"
        : keyLabel(this.hotkeys[action]);
      if (waiting) key.classList.add("neuroglancer-twig-capture-overflow-open");
      key.title = waiting
        ? "Press the new key. Esc keeps the old one; Backspace clears it."
        : `Change the key for ${label}. Keys Neuroglancer uses are refused.`;
      key.addEventListener("click", () => {
        window.removeEventListener("keydown", this.onCaptureKey, true);
        this.capturing = waiting ? undefined : action;
        if (!waiting) {
          window.addEventListener("keydown", this.onCaptureKey, true);
        }
        // The button keeps no focus: Space or Enter must not press it again.
        key.blur();
        this.renderKeysPanel();
      });
      line.append(name, key);
      panel.appendChild(line);
    }
    const reset = document.createElement("button");
    reset.classList.add("neuroglancer-twig-capture-merge");
    reset.textContent = "Defaults";
    reset.title = "Put every key back to its default.";
    reset.addEventListener("click", () => {
      window.removeEventListener("keydown", this.onCaptureKey, true);
      this.capturing = undefined;
      reset.blur();
      this.setHotkeys({ ...DEFAULT_HOTKEYS });
    });
    panel.appendChild(reset);
  }

  /** Register a control of the selected row under its hotkey. */
  private hotkeyButton(
    candidate: TwigCandidate,
    action: HotkeyAction,
    button: HTMLButtonElement,
  ) {
    if (
      this.layer.twigCapture.candidate !== candidate.target_segment_id ||
      this.hotkeyButtons.has(action)
    ) {
      return;
    }
    this.hotkeyButtons.set(action, button);
    const key = this.hotkeys[action];
    if (key !== "") button.title += ` [${keyLabel(key)}]`;
  }

  /**
   * The layer's graph, with QUIET root lookups.
   *
   * graphene's getRoot puts up a status line per call ("Retrieving root for
   * segment ...") and leaves an error line when one fails. This tab makes
   * them by the hundred, unasked: one per listed candidate on load and on
   * Refresh, more for proofread labels and every row click. On a slow or
   * busy server those lines stacked up over the view until the page was
   * reloaded (reported by a proofreader, 2026-12-01). The tab reports its
   * own failures where they matter (a merge, a verdict), so its lookups say
   * nothing.
   */
  private graphene(): GrapheneLike | undefined {
    const graph = this.layer.displayState.segmentationGroupState.value.graph
      .value as
      | (GrapheneLike & { getRootQuiet?(id: bigint): Promise<bigint> })
      | undefined;
    if (graph === undefined || graph.getRootQuiet === undefined) return graph;
    let quiet = quietGraphs.get(graph);
    if (quiet === undefined) {
      // Same object underneath (graphServer, state, fetchGraph ... through
      // the prototype); only getRoot differs. A lookup at a timestamp is
      // not what the quiet method does, so it keeps the original.
      quiet = Object.create(graph) as GrapheneLike;
      quiet.getRoot = (id: bigint, timestamp?: number) =>
        timestamp ? graph.getRoot!(id, timestamp) : graph.getRootQuiet!(id);
      quietGraphs.set(graph, quiet);
    }
    return quiet;
  }

  /**
   * Perform one merge against the chunkedgraph.
   *
   * THIS WRITES TO SHARED DATA. It adds an edge to the segmentation graph,
   * attributed to the signed-in user, and every other proofreader sees it.
   *
   * Roots are resolved from the SUPERVOXELS at call time, never taken from the
   * file: the file's roots are a snapshot from when inference ran, and the
   * server rejects a stale root. Supervoxels never change, which is why
   * run_twigcapture.py records them.
   */
  /** Queue one merge behind any graph edit already running (see editQueue). */
  private doMerge(
    row: TwigCandidate,
    batch?: { neuron: bigint },
  ): Promise<MergeOutcome> {
    const key = rowKey(row);
    const st = this.mergeStatus.get(key);
    if (st === "queued" || st === "merging") return Promise.resolve("failed");
    this.mergeStatus.set(key, "queued");
    this.render();
    return this.serialEdit(() => this.doMergeNow(row, batch)).finally(() =>
      this.clearQueued(key),
    );
  }

  /** An edit that ended without setting a status of its own is not still queued. */
  private clearQueued(key: string) {
    if (this.mergeStatus.get(key) === "queued") {
      this.mergeStatus.delete(key);
      this.render();
    }
  }

  /** Run a graph edit after every edit queued before it has finished. */
  private serialEdit<T>(fn: () => Promise<T>): Promise<T> {
    const run = this.editQueue.then(fn);
    this.editQueue = run.catch(() => undefined);
    return run;
  }

  private async doMergeNow(
    row: TwigCandidate,
    batch?: { neuron: bigint },
  ): Promise<MergeOutcome> {
    const graph = this.graphene();
    const server = graph?.graphServer;
    if (server === undefined) {
      StatusMessage.showTemporaryMessage(
        "Twig Capture: this layer has no graphene graph to merge on.",
        4000,
      );
      return "failed";
    }
    const key = rowKey(row);
    this.skipReason.delete(key);
    this.mergeStatus.set(key, "merging");
    this.render();
    // In a staged run nothing ever asks: whatever would need a confirm on a
    // single merge is SKIPPED instead, with the reason on the row, and left
    // for the reviewer to merge by hand.
    const skip = (reason: string): MergeOutcome => {
      this.mergeStatus.set(key, "skipped");
      this.skipReason.set(key, reason);
      this.render();
      return "skipped";
    };
    // The full record: a row from the all-neurons table has no merge
    // endpoints of its own.
    const ref = await this.ensureFull(row);
    if (ref === undefined) {
      this.mergeStatus.delete(key);
      this.render();
      return "failed";
    }
    const { candidate, result } = ref;
    // SAFEGUARD: the record fetched for a table row must be the same
    // candidate. cand_N is matched within the file; the segment id has to
    // agree too, or the table and the file are out of step and the merge
    // endpoints may belong to a different candidate.
    if (candidate.target_segment_id !== row.target_segment_id) {
      if (batch) return skip("the catalog and the result file disagree");
      StatusMessage.showTemporaryMessage(
        `Twig Capture: NOT merged. ${row.id} in ${result.name} is ` +
          `${candidate.target_segment_id}, but the list says ` +
          `${row.target_segment_id}. The catalog is stale: refresh it (\u21bb).`,
        8000,
      );
      this.mergeStatus.delete(key);
      this.render();
      return "cancelled";
    }
    const sink = candidate.merge_sink;
    const source = candidate.merge_source;
    if (!sink || !source) {
      if (batch) return skip("no merge endpoints in the result file");
      StatusMessage.showTemporaryMessage(
        "Twig Capture: this result file predates the merge endpoints " +
          "(merge_sink / merge_source). Re-run run_twigcapture.py to add them.",
        6000,
      );
      this.mergeStatus.delete(key);
      this.render();
      return "failed";
    }

    let waiting: StatusMessage | undefined;
    try {
      const sinkSv = BigInt(sink.supervoxel_id);
      const sourceSv = BigInt(source.supervoxel_id);
      // Today's roots for both sides.
      const [sinkRoot, sourceRoot] = await Promise.all([
        graph!.getRoot ? graph!.getRoot(sinkSv) : Promise.resolve(sinkSv),
        graph!.getRoot ? graph!.getRoot(sourceSv) : Promise.resolve(sourceSv),
      ]);
      if (sinkRoot === sourceRoot) {
        this.mergeStatus.set(key, "done");
        StatusMessage.showTemporaryMessage(
          "Already merged: both sides are the same segment today.",
          4000,
        );
        this.render();
        return "already";
      }
      // HAS THE CANDIDATE CHANGED HANDS SINCE INFERENCE?
      //
      // target_segment_id is the candidate's root at inference time, and the
      // filters guarantee it was a twig of at most 20 L2 nodes. If someone
      // has merged that twig into something else since, sourceRoot is now
      // that OTHER segment -- and merging would attach all of it to this
      // neuron. The row would still read as a 1-node twig at p=0.99, and
      // nothing above catches it: sinkRoot !== sourceRoot is perfectly true
      // when the source is an unrelated whole neuron.
      //
      // A changed root does not by itself mean the merge is wrong -- the twig
      // may simply have grown by one node -- so this asks rather than
      // refuses. It is the one case in this tab where proceeding silently
      // could produce an arbitrarily large edit.
      if (String(sourceRoot) !== candidate.target_segment_id) {
        if (batch) {
          return skip(
            `changed hands since inference: now part of ${sourceRoot}, ` +
              "which may be far larger than the twig scored",
          );
        }
        const ok = window.confirm(
          `Candidate ${candidate.target_segment_id} has been edited since ` +
            `this file was written -- it is now part of ${sourceRoot}.\n\n` +
            `Merging joins THAT segment to neuron ${result.root_id}, which may be much ` +
            "larger than the twig scored here " +
            `(${candidate.num_l2_nodes} L2 node(s)).\n\n` +
            "Check it in the viewer first. Merge anyway?",
        );
        if (!ok) {
          this.mergeStatus.delete(key);
          this.render();
          return "cancelled";
        }
      }
      // SAFEGUARD: IS THE CONTACT STILL ON THE NEURON?
      //
      // sinkRoot is whatever segment the neuron-side supervoxel belongs to
      // today. If the neuron has been split since inference, that may be a
      // detached piece rather than the neuron -- and the candidate would be
      // joined to the wrong object. The neuron's own root is taken from
      // several of its OTHER contact points (supervoxels, so valid however
      // stale the file); a sink that disagrees with them is refused from the
      // all-neurons list and needs explicit confirmation on the one-neuron
      // view, where the reviewer is looking at the neuron.
      // A staged run checks against the neuron root it is tracking instead:
      // established by the same consensus before the run, then advanced to
      // each merge's new root. A sink anywhere else is skipped.
      if (batch && sinkRoot !== batch.neuron) {
        return skip(
          `its contact is on segment ${sinkRoot}, not on the neuron ` +
            `(${batch.neuron})`,
        );
      }
      const neuron = batch
        ? undefined
        : await this.neuronRootConsensus(result, candidate);
      // A level-2 row attaches to an earlier suggestion: until that is
      // merged its contact is on the suggestion, which is not a split.
      // Orphan-first likewise: a deeper row's contact is on its parent, and
      // merging it before the parent joins the two and leaves the seed out.
      // Refused outright when the seed's root cannot be established.
      const deeper = isDeeperRow(candidate);
      const parent =
        candidate.via_root ?? (deeper ? candidate.parent_root : undefined);
      const seedRoot =
        !batch && deeper && neuron === undefined
          ? await this.neuronRootToday(result)
          : neuron?.root;
      // A row below a rejected one is still a merge of its own: it joins
      // the fragment it attaches to, which stays off the seed. Allowed when
      // its contact is on that fragment as it is today.
      let local = false;
      if (
        !batch &&
        deeper &&
        !candidate.via_root &&
        seedRoot !== sinkRoot &&
        this.blockedBy(row) !== undefined
      ) {
        const above = this.rowsOfSegment(row, candidate.parent_root!).find(
          (p) => p.merge_source,
        );
        const aboveRoot =
          above?.merge_source && graph!.getRoot
            ? await graph!.getRoot(BigInt(above.merge_source.supervoxel_id))
            : BigInt(candidate.parent_root!);
        local = aboveRoot === sinkRoot;
      }
      if (
        !local &&
        !batch &&
        parent !== undefined &&
        (seedRoot !== undefined ? seedRoot !== sinkRoot : deeper)
      ) {
        StatusMessage.showTemporaryMessage(
          `Twig Capture: NOT merged. ${candidate.target_segment_id} attaches to ` +
            `${parent}, which is not merged in yet. Merge that one first.`,
          8000,
        );
        this.mergeStatus.delete(key);
        this.render();
        return "cancelled";
      }
      // A combined list ("Open ticked together") shows its member neurons
      // as the one-neuron view does, not as the all-neurons table.
      const fromAll = !this.isShown(result);
      if (!local && neuron !== undefined && neuron.root !== sinkRoot) {
        const why =
          `This candidate's contact is on segment ${sinkRoot}, but ` +
          `${neuron.agree} of ${neuron.total} other contact points of neuron ` +
          `${result.root_id} are on ${neuron.root}. The neuron may have been ` +
          "split or edited since inference.";
        if (fromAll) {
          StatusMessage.showTemporaryMessage(
            `Twig Capture: NOT merged. ${why} Open it with "Neuron" to check.`,
            10000,
          );
          this.mergeStatus.delete(key);
          this.render();
          return "cancelled";
        }
        if (!window.confirm(`${why}\n\nMerge onto ${sinkRoot} anyway?`)) {
          this.mergeStatus.delete(key);
          this.render();
          return "cancelled";
        }
      }
      // From the all-neurons list every row is a different neuron, so say
      // which one. The first such merge in this browser asks, and explains
      // that merges edit the shared segmentation under the user's name;
      // after that the same facts go in a status line and the merge
      // proceeds. Reviewers merging down a list were dismissing the dialog
      // on every row, which made it noise and trained them to click through
      // the dialogs that do matter (a candidate that changed hands, a
      // contact off the neuron: those still always ask).
      if (fromAll && !batch) {
        const syn = candidate.cand_synapses_total;
        const what =
          `candidate ${candidate.target_segment_id} ` +
          `(${candidate.num_l2_nodes} L2 node(s), p ${fmt(candidate.prob_merge)}` +
          `${syn != null ? `, ${syn} synapses` : ""}) into neuron ` +
          `${result.root_id}` +
          `${String(sinkRoot) !== result.root_id ? ` (today ${sinkRoot})` : ""}`;
        if (mergeNoticeSeen()) {
          StatusMessage.showTemporaryMessage(
            `Twig Capture: merging ${what}.`,
            5000,
          );
        } else {
          const ok = window.confirm(
            `Merge ${what}?\n\n` +
              "This edits the shared segmentation and is attributed to you.\n\n" +
              "You will not be asked again in this browser: later merges from " +
              "this list go ahead and name the neuron in the status line.",
          );
          if (!ok) {
            this.mergeStatus.delete(key);
            this.render();
            return "cancelled";
          }
          markMergeNoticeSeen();
        }
      }
      // positions are already in nanometres in the file, which is the unit
      // mergeSegments expects -- graphene's own callers convert only because
      // their positions come from annotations in layer voxel space.
      console.log("[twig-capture] merge request", {
        candidate: candidate.id,
        sink: {
          supervoxel: String(sinkSv),
          root: String(sinkRoot),
          position_nm: sink.coordinate_nm,
        },
        source: {
          supervoxel: String(sourceSv),
          root: String(sourceRoot),
          position_nm: source.coordinate_nm,
        },
      });
      // A MERGE THAT NEVER ANSWERS MUST NOT FREEZE THE TAB.
      //
      // Edits run one at a time (serialEdit), and the request retries
      // silently while the server answers 503 / 504. With CAVE busy
      // (2026-11-30) one merge sat there for minutes showing only "...", and
      // every merge clicked after it sat "Queued" behind it: the pane looked
      // hung. So: say so after SLOW_EDIT_MS, and give up after
      // EDIT_TIMEOUT_MS, which frees the queue. What the server did with a
      // request it never answered is then read back from the graph below.
      const slow = setTimeout(() => {
        waiting = StatusMessage.showMessage(
          `Twig Capture: the server has not answered the merge of ` +
            `${candidate.target_segment_id} yet. It is retried while the ` +
            `server is busy, for up to ${EDIT_TIMEOUT_MS / 1000} s.`,
        );
      }, SLOW_EDIT_MS);
      let merged: { newRoot: bigint; operationId: string | undefined };
      try {
        merged = await server.mergeSegmentsWithOperation(
          {
            segmentId: sinkSv,
            rootId: sinkRoot,
            position: Float32Array.from(sink.coordinate_nm),
          },
          {
            segmentId: sourceSv,
            rootId: sourceRoot,
            position: Float32Array.from(source.coordinate_nm),
          },
          AbortSignal.timeout(EDIT_TIMEOUT_MS),
        );
      } catch (e) {
        // No answer is not "no merge": the edit may have gone through and
        // only the reply was lost. The graph knows.
        const [a, b] = await Promise.all([
          graph!.getRoot!(sinkSv),
          graph!.getRoot!(sourceSv),
        ]).catch(() => [0n, 1n]);
        if (a !== b) throw e;
        this.targetRoots.set(result.name, a);
        this.mergeStatus.set(key, "done");
        this.layer.twigEdits.dispatch({ by: "capture", roots: [a] });
        StatusMessage.showTemporaryMessage(
          `Twig Capture: ${candidate.target_segment_id} IS merged (now ${a}), ` +
            "but the server's reply was lost, so there is no operation id " +
            "and no decision row was written. Press Refresh to update the list.",
          12000,
        );
        this.render();
        return "merged";
      } finally {
        clearTimeout(slow);
        waiting?.dispose();
      }
      const { newRoot, operationId } = merged;
      // Swap the two old roots for the new one, exactly as graphene's own
      // submitMerge does -- otherwise the view keeps showing retired roots.
      const oldValues = new Uint64Set();
      oldValues.add(sinkRoot);
      oldValues.add(sourceRoot);
      const newValues = new Uint64Set();
      newValues.add(newRoot);
      this.ownEdit(() => {
        const group = this.layer.displayState.segmentationGroupState.value;
        // The reviewer may have moved on while this merge ran. Bring the
        // new root into view only where one of the old ones was shown, so a
        // merge finishing in the background does not add its neuron to
        // whatever is being looked at now.
        const inView =
          group.visibleSegments.has(sinkRoot) ||
          group.visibleSegments.has(sourceRoot);
        graph!.state?.replaceSegments(oldValues, newValues);
        group.selectedSegments.delete(sinkRoot);
        group.selectedSegments.delete(sourceRoot);
        if (inView) {
          group.selectedSegments.add(newRoot);
          group.visibleSegments.set(newRoot, true);
        }
        // The neuron keeps its colour across the change of root.
        const seedColor = this.pairColored.get(sinkRoot);
        if (inView && seedColor !== undefined) {
          const stated = this.layer.displayState.segmentStatedColors.value;
          if (!stated.has(newRoot)) {
            stated.set(newRoot, seedColor);
            this.pairColored.set(newRoot, seedColor);
          }
        }
      });

      // The neuron under review now has a new root; later merges in this
      // session must target it.
      console.log("[twig-capture] merge ok", {
        candidate: candidate.id,
        newRoot: String(newRoot),
        operationId,
      });
      this.targetRoots.set(result.name, newRoot);
      this.mergeStatus.set(key, "done");
      this.layer.twigEdits.dispatch({
        by: "capture",
        roots: [sinkRoot, sourceRoot, newRoot],
      });
      // The edit happened; record the judgement that caused it, carrying the
      // operation id so the row is evidence of a real graph change rather
      // than an opinion. Deliberately not awaited into the merge's own
      // success: a failed POST must not make a completed merge look failed.
      // recordDecision reports its own failure loudly.
      //
      // Skipped silently on a volume that is not in DECISION_ALLOWLIST: the
      // merge is perfectly valid there, there is simply nowhere vouched-for
      // to record it, and an error toast after every successful merge would
      // train people to ignore toasts.
      if (this.decisionsAllowed()) {
        void this.recordDecision(candidate, "merge", operationId);
      }
      if (operationId !== undefined) {
        this.history.set(key, { operationId, undone: false });
      }
      StatusMessage.showTemporaryMessage(
        `Merged ${candidate.target_segment_id} \u2192 new root ${newRoot}`,
        5000,
      );
      this.render();
      return "merged";
    } catch (e) {
      this.mergeStatus.set(key, "failed");
      // Full object, not just the message: graphene wraps HttpError and the
      // server's reason is often only in the stack or the response body.
      console.error("[twig-capture] merge failed", candidate.id, e);
      const timedOut =
        e instanceof Error &&
        (e.name === "TimeoutError" || e.name === "AbortError");
      StatusMessage.showTemporaryMessage(
        timedOut
          ? `Twig Capture: NOT merged. The server did not answer the merge of ` +
              `${candidate.target_segment_id} within ${EDIT_TIMEOUT_MS / 1000} s ` +
              "(it is busy or unreachable); the two are still separate. " +
              "Try again with Retry."
          : `Twig Capture: merge failed for ${candidate.target_segment_id}: ${e}`,
        timedOut ? 12000 : 6000,
      );
      this.render();
      return "failed";
    }
  }

  /**
   * The neuron's root TODAY, by majority over up to five of its contact
   * points other than `except`'s (sink supervoxels spread through the file).
   * undefined when there are fewer than two to ask or no graph.
   */
  private async neuronRootConsensus(
    result: TwigResult,
    except?: TwigCandidate,
  ): Promise<{ root: bigint; agree: number; total: number } | undefined> {
    const graph = this.graphene();
    if (graph?.getRoot === undefined) return undefined;
    const own = except?.merge_sink?.supervoxel_id;
    // Level-2+ rows (via_root) have their sink on a suggestion, not on the
    // neuron, so they say nothing about the neuron's root.
    const svs = [
      ...new Set(
        result.candidates
          .filter(isLevelOne)
          .map((c) => c.merge_sink?.supervoxel_id)
          .filter((sv): sv is string => !!sv && sv !== own),
      ),
    ];
    if (svs.length < 2) return undefined;
    const n = Math.min(5, svs.length);
    const picked = Array.from(
      { length: n },
      (_, i) => svs[Math.floor((i * svs.length) / n)],
    );
    const roots = await Promise.all(
      picked.map((sv) =>
        graph.getRoot!(BigInt(sv)).then(
          (r) => r,
          () => undefined,
        ),
      ),
    );
    const counts = new Map<bigint, number>();
    for (const r of roots) {
      if (r !== undefined) counts.set(r, (counts.get(r) ?? 0) + 1);
    }
    let best: bigint | undefined;
    let agree = 0;
    for (const [r, c] of counts) {
      if (c > agree) {
        best = r;
        agree = c;
      }
    }
    const total = [...counts.values()].reduce((a, b) => a + b, 0);
    if (best === undefined || total < 2) return undefined;
    return { root: best, agree, total };
  }

  // ---- stage, review, merge staged ------------------------------------------

  /** The staged list, if it belongs to the neuron on screen. */
  private activeStage() {
    const stage = this.stage;
    return stage !== undefined && stage.file === this.active?.name
      ? stage
      : undefined;
  }

  private isJoined(c: TwigCandidate): boolean {
    const st = this.mergeStatus.get(rowKey(c));
    return (
      st === "done" || st === "already" || st === "merging" || st === "queued"
    );
  }

  /**
   * What Stage all would take: the listed candidates of the open neuron that
   * can still be merged. Leaves out rows already joined, rows someone has
   * judged "no_merge", "new_neuron" or "split_needed", and rows without
   * merge endpoints. Orphan-first chains are taken as whole branches, parent
   * first: a deeper row only when its parent is merged or taken too.
   */
  private stageable(): TwigCandidate[] {
    if (this.active === undefined) return [];
    const rows = this.filtered().filter((c) => this.stageableRow(c));
    return wholeBranches(rows, (c) => this.parentJoined(c));
  }

  /** One row Stage all would take, before the whole-branch rule. */
  private stageableRow(c: TwigCandidate): boolean {
    return (
      !this.isJoined(c) &&
      !isNotAMerge(this.decisionFor(c)?.tag) &&
      this.decisionFor(c)?.tag !== "split_needed" &&
      !!c.merge_sink &&
      !!c.merge_source
    );
  }

  /** The staged list when it was frozen by Stage all (not built by Stage). */
  private frozenStage() {
    const stage = this.activeStage();
    return stage?.picked ? undefined : stage;
  }

  /**
   * A row's Stage button, in the one-neuron view: put the row in the staged
   * list, or take it out again. The list is the same one Stage all builds,
   * marked `picked`, so Merge staged merges it with the same checks. The
   * row must be one Stage all would take; a deeper row needs its parent
   * merged or staged first (parentPending), as for Merge. Returns whether
   * the row is staged now.
   */
  private stageRow(c: TwigCandidate): boolean {
    const result = this.active;
    if (result === undefined || this.batch !== undefined) return false;
    const key = rowKey(c);
    let stage = this.activeStage();
    if (stage?.selected.has(key)) {
      this.toggleStaged(c, false);
      return false;
    }
    if (stage !== undefined && !stage.picked) return false;
    if (!this.stageableRow(c) || this.parentPending(c) !== undefined) {
      return false;
    }
    if (stage === undefined) {
      stage = {
        file: result.name,
        rows: [],
        selected: new Set<string>(),
        roots: new Map<string, bigint>(),
        neurons: new Map<string, bigint>(),
        picked: true,
      };
      this.stage = stage;
    }
    if (!stage.rows.some((r) => rowKey(r) === key)) stage.rows.push(c);
    stage.selected.add(key);
    this.render();
    return true;
  }

  /** Staged, still ticked, and not merged yet. */
  private stagedPicks(): TwigCandidate[] {
    const stage = this.activeStage();
    if (stage === undefined) return [];
    return stage.rows.filter(
      (c) => stage.selected.has(rowKey(c)) && !this.isJoined(c),
    );
  }

  private updateBulkButtons() {
    const b = this.mergeAllButton;
    const stage = this.activeStage();
    this.clearStageButton.style.display = stage ? "" : "none";
    this.clearStageButton.disabled = this.batch !== undefined;
    if (this.batch !== undefined) {
      const { done, total, stop } = this.batch;
      b.textContent = stop ? "Stopping\u2026" : `Stop (${done}/${total})`;
      b.disabled = stop;
      b.title =
        "Stop after the merge in progress. Merges already made stay; each " +
        "has its own Undo.";
      return;
    }
    if (stage !== undefined) {
      const n = this.stagedPicks().length;
      b.textContent = `Merge staged (${n})`;
      b.disabled = n === 0;
      b.title =
        `Merge the ticked candidates into ${this.active?.members ? "their neurons, neuron by neuron" : "this neuron"}, one at a time. ` +
        "Candidates changed since inference are skipped; a failed merge " +
        "stops the run.";
      return;
    }
    if (this.active === undefined) {
      b.textContent = "Stage all";
      b.disabled = true;
      b.title = "Open one neuron by its root id to stage its candidates.";
      return;
    }
    const n = this.stageable().length;
    b.textContent = `Stage all (${n})`;
    b.disabled =
      n === 0 ||
      this.checking !== undefined ||
      this.graphene()?.graphServer === undefined;
    b.title =
      `Tick every listed candidate of ${this.active.members ? `these ${this.active.members.length} neurons` : "this neuron"} that can still be merged ` +
      "and show them in the view. Untick the wrong ones, then Merge staged.";
  }

  /** Select-and-show one segment: the segment list keeps only selected ones visible. */
  /** The neuron (or orphan seed) a result is about, as the file names it. */
  private cellOf(result: TwigResult): { role: string; root: string } {
    return result.mode === "orphan_first"
      ? { role: "seed", root: result.seed_id ?? result.root_id }
      : { role: "neuron", root: result.root_id };
  }

  private graphAccess(): GraphAccess | undefined {
    const g = this.graphene() as any;
    return g && typeof g.fetchGraph === "function" && g.info
      ? (g as GraphAccess)
      : undefined;
  }

  /**
   * The cell's root today and a point inside it: from a sink supervoxel when
   * the file has one, else the largest L2 node of the stored root.
   */
  private async cellPoint(
    result: TwigResult,
  ): Promise<{ root: string; coordinate_nm: number[] } | undefined> {
    const graph = this.graphene();
    const sink = result.candidates.find((c) => c.merge_sink)?.merge_sink;
    if (sink && graph?.getRoot !== undefined) {
      return {
        root: String(await graph.getRoot(BigInt(sink.supervoxel_id))),
        coordinate_nm: sink.coordinate_nm,
      };
    }
    const g = this.graphAccess();
    if (g === undefined) return undefined;
    const p = await pointInRoot(g, this.cellOf(result).root);
    if (p === undefined) return undefined;
    const root =
      graph?.getRoot !== undefined
        ? String(await graph.getRoot(BigInt(p.l2)))
        : this.cellOf(result).root;
    return { root, coordinate_nm: p.coordinate_nm };
  }

  /** Show the result's cell on its own and fly to a point inside it. */
  private async showCell(result: TwigResult) {
    try {
      const p = await this.cellPoint(result);
      if (this.active !== result) return;
      await this.showSegments(
        [BigInt(p?.root ?? this.cellOf(result).root)],
        ["seed"],
      );
      const position = p && this.nmToPosition(p.coordinate_nm);
      if (position !== undefined) {
        const { globalPosition } = this.layer.manager.root;
        globalPosition.value.set(position);
        globalPosition.changed.dispatch();
      }
    } catch (e) {
      StatusMessage.showTemporaryMessage(
        `Twig Capture: could not show ${this.cellOf(result).root}: ${e}`,
        5000,
      );
    }
  }

  /**
   * The row for the result's own cell, above its candidates: who it is, its
   * proofread mark, and the verdicts about it alone (Split needed; New
   * neuron for an orphan seed not already proofread). This is the only place
   * to judge a cell whose result has no candidates at all.
   */
  private makeCellRow(result: TwigResult): HTMLElement {
    const { role, root } = this.cellOf(result);
    const box = document.createElement("div");
    box.classList.add("neuroglancer-twig-capture-sides");
    box.classList.add("neuroglancer-twig-capture-cell-row");
    const group = document.createElement("div");
    group.classList.add("neuroglancer-twig-capture-side");
    const who = document.createElement("span");
    who.classList.add("neuroglancer-twig-capture-side-label");
    who.classList.add("neuroglancer-twig-capture-role-seed");
    who.textContent = `${role} \u2026${root.slice(-6)}`;
    who.title = `The ${role} this result is about: ${root}. Click to show it.`;
    who.style.cursor = "pointer";
    who.addEventListener("click", () => void this.showCell(result));
    group.appendChild(who);
    const mark = this.proofreadMark(
      root,
      result.candidates.find((c) => c.merge_sink)?.merge_sink?.supervoxel_id,
      result.name,
    );
    if (mark !== undefined) {
      const tag = document.createElement("span");
      tag.classList.add("neuroglancer-twig-capture-tag");
      tag.classList.add("neuroglancer-twig-capture-tag-proofread");
      if (isKnownCell(mark)) {
        tag.classList.add("neuroglancer-twig-capture-tag-proofread-yes");
      }
      tag.textContent = proofreadText(mark, this.listDataset());
      group.appendChild(tag);
    }
    const decided = this.decisions.get(root);
    if (decided !== undefined) {
      const chip = document.createElement("span");
      chip.classList.add("neuroglancer-twig-capture-tag");
      chip.textContent = decided.tag.replace("_", " ");
      chip.title = "Already recorded for this cell in twig_capture_decisions.";
      group.appendChild(chip);
    }
    if (this.decisionsAllowed()) {
      const key = `cell:${result.name}`;
      const pending = this.deciding.has(key);
      const verdicts: [Verdict, string, string][] = [
        [
          "split_needed",
          "Split needed",
          "contains a false merge, to split later.",
        ],
      ];
      if (newNeuronOffered(result.dataset ?? this.listDataset())) {
        verdicts.unshift([
          "new_neuron",
          "New neuron",
          "is a whole neuron, to add to the table and backbone proofread.",
        ]);
      }
      // The cell row is a SECOND place sided verdicts are offered, so it
      // honours the same hide table as the per-candidate line -- otherwise
      // hiding "Split needed" on the neuron there would leave it here, on
      // the one row that is unmistakably about the neuron under review.
      // A role whose every verdict is hidden simply keeps its label, its
      // proofreading tag and its recorded-verdict chip.
      const shown = verdicts.filter(
        ([verdict]) => !HIDDEN_SIDED_BUTTONS.has(`${verdict}:${role}`),
      );
      for (const [verdict, label, help] of shown) {
        const known = verdict === "new_neuron" && isKnownCell(mark);
        const b = document.createElement("button");
        b.classList.add("neuroglancer-twig-capture-merge");
        b.textContent = pending ? "\u2026" : label;
        b.disabled = pending || known;
        b.title = known
          ? mark!.labels.length === 0
            ? `The ${role} is already recorded as a new neuron.`
            : `The ${role} is already marked ` +
              `${proofreadText(mark!, this.listDataset())}, so it is not a ` +
              "new neuron."
          : `Record in twig_capture_decisions that the ${role} (${root}) ${help}`;
        b.addEventListener("click", (event: MouseEvent) => {
          event.stopPropagation();
          void this.recordCellDecision(result, verdict);
        });
        group.appendChild(b);
      }
    }
    box.appendChild(group);
    return box;
  }

  /**
   * A verdict about the result's own cell, with no candidate: cand= and
   * cell= are the cell's root (today's), side=sink, and pt/pt2 are a point
   * inside it, so the row binds to the cell itself.
   */
  private async recordCellDecision(result: TwigResult, verdict: Verdict) {
    if (!this.decisionsAllowed()) return;
    const store = this.store(result.dataset);
    if (store === undefined) {
      StatusMessage.showTemporaryMessage(
        "Twig Capture: no CAVE datastack for this layer; decision not saved.",
        5000,
      );
      return;
    }
    const key = `cell:${result.name}`;
    this.deciding.add(key);
    this.render();
    try {
      const p = await this.cellPoint(result);
      if (p === undefined || !/^\d+$/.test(p.root)) {
        throw new Error("could not find a point inside the cell");
      }
      const point = { supervoxel_id: "", coordinate_nm: p.coordinate_nm };
      const src = result.name.replace(/\.json$/, "");
      const cell = { side: "sink" as const, root: p.root };
      const id = await store.post(
        {
          sink: point,
          source: point,
          coordinate_nm: p.coordinate_nm,
          cand: p.root,
          src,
          cell,
        },
        verdict,
      );
      if (verdict === "new_neuron") this.newNeuronCells.add(p.root);
      const row: DecisionRow = {
        id,
        tag: verdict,
        cand: p.root,
        tag2: `src=${src};cand=${p.root};cell=${p.root};side=sink`,
        created: Date.now(),
      };
      const cellRoot = this.cellOf(result).root;
      this.decisions.set(
        cellRoot,
        foldDecision(this.decisions.get(cellRoot), row),
      );
      this.allDecisions.set(
        p.root,
        foldDecision(this.allDecisions.get(p.root), row),
      );
      this.allDecisionsVersion++;
    } catch (e) {
      StatusMessage.showTemporaryMessage(
        `Twig Capture: decision NOT saved: ${e}`,
        7000,
      );
    } finally {
      this.deciding.delete(key);
      this.render();
    }
  }

  private showSegment(root: bigint) {
    const group = this.layer.displayState.segmentationGroupState.value;
    this.ownEdit(() => {
      group.selectedSegments.add(root);
      group.visibleSegments.set(root, true);
    });
  }

  private hideSegment(root: bigint) {
    const group = this.layer.displayState.segmentationGroupState.value;
    this.ownEdit(() => {
      group.visibleSegments.delete(root);
      group.selectedSegments.delete(root);
    });
  }

  /** Change the segment sets without it reading as the reviewer's doing. */
  private ownEdit(fn: () => void) {
    this.ownSegmentEdits++;
    try {
      fn();
    } finally {
      this.ownSegmentEdits--;
    }
  }

  /** The staged row whose candidate is shown in the view as `root`. */
  private stagedKeyForRoot(root: bigint): string | undefined {
    const stage = this.frozenStage();
    if (stage === undefined || isStagedNeuron(stage, root)) return undefined;
    for (const [key, r] of stage.roots) if (r === root) return key;
    return undefined;
  }

  /**
   * The mouse is over a segment in the view: if it is a staged candidate,
   * mark its row and bring it into sight. Pointing at nothing, or at the
   * neuron, keeps the last mark, so it is still there once the mouse has
   * crossed to the panel to untick it.
   */
  private onViewHover() {
    const root = this.layer.displayState.segmentSelectionState.value;
    if (root === undefined) return;
    const key = this.stagedKeyForRoot(root);
    if (key === undefined || key === this.hoverKey) return;
    if (this.hoverKey !== undefined) {
      this.stageRowEls
        .get(this.hoverKey)
        ?.classList.remove("neuroglancer-twig-capture-row-hover");
    }
    this.hoverKey = key;
    const el = this.stageRowEls.get(key);
    if (el !== undefined) {
      el.classList.add("neuroglancer-twig-capture-row-hover");
      el.scrollIntoView({ block: "nearest" });
    }
  }

  /**
   * The visible set changed. A staged candidate hidden by the reviewer -- in
   * the 3D view, the segment list, or by clearing the layer -- is unticked;
   * one shown again is ticked. Changes the tab makes itself, and anything
   * during a Merge staged run, are ignored.
   */
  private onVisibleChanged(
    x: bigint | bigint[] | BigUint64Array | null,
    add: boolean,
  ) {
    if (this.ownSegmentEdits > 0 || this.batch !== undefined) return;
    const stage = this.frozenStage();
    if (stage === undefined || stage.roots.size === 0) return;
    const ids =
      x === null ? null : new Set(typeof x === "bigint" ? [x] : Array.from(x));
    let changed = false;
    for (const c of stage.rows) {
      const key = rowKey(c);
      const root = stage.roots.get(key);
      if (
        root === undefined ||
        isStagedNeuron(stage, root) ||
        this.isJoined(c)
      ) {
        continue;
      }
      if (ids !== null && !ids.has(root)) continue;
      const want = ids === null ? false : add;
      if (stage.selected.has(key) === want) continue;
      if (want) stage.selected.add(key);
      else stage.selected.delete(key);
      changed = true;
    }
    if (changed && !this.stageRenderPending) {
      // One redraw for a burst of changes (a clear, a multi-select).
      this.stageRenderPending = true;
      setTimeout(() => {
        this.stageRenderPending = false;
        this.render();
      }, 0);
    }
  }

  /**
   * Freeze the listed, mergeable candidates into a ticked list, and make the
   * view show exactly the proposal: everything else in the layer is
   * deselected, then the neuron (at its root today) and every staged
   * candidate (at ITS root today, from its own supervoxel -- the file's
   * segment ids may be retired) are selected.
   */
  private async stageAll() {
    const result = this.active;
    if (result === undefined || this.stage !== undefined) return;
    const rows = this.stageable();
    if (rows.length === 0) return;
    // A staged list shows many candidates: back to the layer's own colours.
    this.clearPairColors();
    const stage = {
      file: result.name,
      rows,
      selected: new Set(rows.map(rowKey)),
      roots: new Map<string, bigint>(),
      neurons: new Map<string, bigint>(),
    };
    this.stage = stage;
    this.render();
    const graph = this.graphene();
    if (graph?.getRoot === undefined) return;
    const group = this.layer.displayState.segmentationGroupState.value;
    this.hoverKey = undefined;
    this.ownEdit(() => {
      group.visibleSegments.clear();
      group.selectedSegments.clear();
    });
    // Each neuron in the list (one, or several in a combined list), at its
    // root today.
    for (const file of rowFiles(rows, result)) {
      const own = await this.resultForFile(file);
      if (this.stage !== stage) return;
      const consensus = own ? await this.neuronRootConsensus(own) : undefined;
      if (this.stage !== stage) return;
      const root = consensus?.root ?? this.targetRoots.get(file);
      if (root !== undefined) {
        stage.neurons.set(file, root);
        this.showSegment(root);
      }
    }
    const queue = [...rows];
    const worker = async () => {
      for (;;) {
        const c = queue.shift();
        if (c === undefined || this.stage !== stage) return;
        try {
          const root = await graph.getRoot!(
            BigInt(c.merge_source!.supervoxel_id),
          );
          if (this.stage !== stage) return;
          if (root === stage.neurons.get(c._file ?? result.name)) {
            // Already part of the neuron: nothing to merge.
            this.mergeStatus.set(rowKey(c), "already");
            continue;
          }
          stage.roots.set(rowKey(c), root);
          if (stage.selected.has(rowKey(c))) this.showSegment(root);
        } catch {
          // not shown; the merge re-resolves it anyway
        }
      }
    };
    await Promise.all(Array.from({ length: Math.min(8, rows.length) }, worker));
    if (this.stage === stage) this.render();
  }

  /** Tick or untick one staged row; its segment is shown or hidden to match. */
  private toggleStaged(c: TwigCandidate, on: boolean) {
    const stage = this.activeStage();
    if (stage === undefined) return;
    // Whole branches only: unticking a row unticks the rows beneath it, and
    // ticking a row ticks the staged rows it hangs from.
    const rows = on
      ? [
          c,
          ...stage.rows.filter((r) => descendantsOf(r, stage.rows).includes(c)),
        ]
      : [c, ...descendantsOf(c, stage.rows)];
    for (const r of rows) {
      const key = rowKey(r);
      if (on) stage.selected.add(key);
      else stage.selected.delete(key);
      const root = stage.roots.get(key);
      if (
        root !== undefined &&
        !isStagedNeuron(stage, root) &&
        !this.isJoined(r)
      ) {
        if (on) this.showSegment(root);
        else this.hideSegment(root);
      }
    }
    // A list built with Stage holds only what is staged: a row taken out
    // leaves it, and an empty list is no list (Stage all is offered again).
    if (stage.picked && !on && this.batch === undefined) {
      stage.rows = stage.rows.filter((r) => stage.selected.has(rowKey(r)));
      if (stage.rows.length === 0 && this.stage === stage) {
        this.stage = undefined;
      }
    }
    this.render();
  }

  /** Untick a row if it is staged; its segment is hidden. */
  private unstage(c: TwigCandidate) {
    if (this.activeStage()?.selected.has(rowKey(c)))
      this.toggleStaged(c, false);
  }

  /**
   * Drop the staged list. Candidates not merged are deselected; the neuron
   * (with whatever was merged into it) stays.
   */
  private clearStage() {
    const stage = this.stage;
    if (stage === undefined || this.batch !== undefined) return;
    for (const c of stage.rows) {
      const root = stage.roots.get(rowKey(c));
      if (root !== undefined && !this.isJoined(c)) this.hideSegment(root);
    }
    this.stage = undefined;
    this.render();
  }

  /**
   * Whether this result is shown as a neuron: the active result itself, or
   * one of the members of an active combined list ("Open ticked together").
   * Anything else came from the all-neurons table.
   */
  private isShown(result: TwigResult): boolean {
    const active = this.active;
    if (active === undefined) return false;
    return (
      active === result || (active.members?.includes(result.name) ?? false)
    );
  }

  /**
   * Merge the ticked staged candidates, one after another.
   *
   * Sequential because each merge gives the neuron a new root, which the
   * next merge must name. The neuron's root is established ONCE, up front,
   * from several of its contact points, and the run refuses to start if they
   * disagree (the neuron may have been split). From then on it is advanced
   * to each merge's new root, and every candidate's contact must resolve to
   * it -- anything else is skipped, never merged.
   */
  private async mergeStaged() {
    const result = this.active;
    const stage = this.activeStage();
    if (result === undefined || stage === undefined) return;
    if (this.batch !== undefined) return;
    const picks = this.stagedPicks();
    if (picks.length === 0) return;
    // One group per neuron, in list order. Each neuron's root is
    // established ONCE, up front, from several of its own contact points;
    // the run refuses to start if any neuron's points disagree.
    const groups = new Map<string, TwigCandidate[]>();
    for (const c of picks) {
      const file = c._file ?? result.name;
      let g = groups.get(file);
      if (g === undefined) groups.set(file, (g = []));
      g.push(c);
    }
    // Level-2 rows after the suggestion they attach to (mergeOrder), or
    // their contact is not on the neuron yet and they would be skipped.
    for (const [file, rows] of groups) groups.set(file, mergeOrder(rows));
    // Each neuron's root today, and whether it is safe to proceed. Safe
    // means: not split since inference. A changed root alone (a test merge,
    // someone else's merges) is expected and only warned about; a split may
    // have detached part of the neuron, so it still stops the run. Every
    // candidate is re-resolved before its own merge regardless, and one whose
    // contact is no longer on the neuron is skipped.
    const expectedRoot = new Map<string, bigint>();
    const warnings: string[] = [];
    for (const file of groups.keys()) {
      const own = await this.resultForFile(file);
      const label = own?.root_id ?? file;
      const neuron = own ? await this.neuronRootConsensus(own) : undefined;
      const root =
        neuron?.root ?? (own ? await this.neuronRootToday(own) : undefined);
      if (own === undefined || root === undefined) {
        StatusMessage.showTemporaryMessage(
          `Twig Capture: could not establish neuron ${label}'s root today, ` +
            "so nothing was merged. Merge one at a time.",
          8000,
        );
        return;
      }
      const since = own.timestamp ? Date.parse(own.timestamp) : NaN;
      const edits = Number.isFinite(since)
        ? await this.editsSince(root, since)
        : undefined;
      if (edits !== undefined && edits.splits > 0) {
        StatusMessage.showTemporaryMessage(
          `Twig Capture: nothing merged. Neuron ${label} (now ${root}) has been ` +
            `split ${edits.splits} time(s) since inference, last on ` +
            `${new Date(edits.lastSplit!).toLocaleString()}; part of it may ` +
            "have been detached. Check it, then merge one at a time.",
          12000,
        );
        return;
      }
      const unanimous = neuron !== undefined && neuron.agree === neuron.total;
      if (edits === undefined && !unanimous) {
        // No edit history to go on: keep the old, strict rule.
        StatusMessage.showTemporaryMessage(
          `Twig Capture: nothing merged. Neuron ${label}'s contact points ` +
            "disagree about its root and its edit history could not be read. " +
            "Merge one at a time.",
          10000,
        );
        return;
      }
      const bits: string[] = [];
      if (String(root) !== own.root_id) bits.push(`now ${root}`);
      if (edits !== undefined && edits.merges > 0) {
        bits.push(`${edits.merges} merge(s) since inference, no splits`);
      }
      if (neuron !== undefined && !unanimous) {
        bits.push(
          `${neuron.total - neuron.agree} of ${neuron.total} sampled contact ` +
            "points are no longer on it (their candidates will be skipped)",
        );
      }
      if (bits.length) warnings.push(`  neuron ${label}: ${bits.join("; ")}`);
      expectedRoot.set(file, root);
    }
    const syn = picks.reduce((a, c) => a + (c.cand_synapses_total ?? 0), 0);
    const large = picks.filter((c) => isLargeMerge(c));
    const into =
      groups.size === 1
        ? `neuron ${(await this.resultForFile([...groups.keys()][0]))?.root_id ?? result.root_id}`
        : `${groups.size} neurons`;
    const ok = window.confirm(
      `Merge ${picks.length} staged candidate(s) into ${into}?\n` +
        `  ${syn} synapses on them in total.\n\n` +
        "They are merged one at a time" +
        (groups.size > 1 ? ", neuron by neuron" : "") +
        ". Before each, both sides are " +
        "re-resolved from their supervoxels; a candidate that has changed " +
        "hands since inference, or whose contact is no longer on its " +
        "neuron, is SKIPPED and left for you. A failed merge stops the run, " +
        "and Stop ends it after the current merge.\n\n" +
        "Each merge edits the shared segmentation and is attributed to you." +
        (large.length
          ? `\n\nWARNING, ${large.length} LARGE MERGE(S): partner(s) above ` +
            `${LARGE_MERGE_L2} L2 nodes (largest ` +
            `${Math.max(...large.map((c) => c.num_l2_nodes ?? 0)) || "unknown"}), bigger ` +
            "than the model was trained on. Untick any you have not looked at."
          : "") +
        (warnings.length
          ? "\n\nNOTE, edited since inference:\n" + warnings.join("\n")
          : ""),
    );
    if (!ok) return;

    const batch = { stop: false, done: 0, total: picks.length };
    this.batch = batch;
    const tally = { merged: 0, already: 0, skipped: 0 };
    let failed: TwigCandidate | undefined;
    try {
      outer: for (const [file, rows] of groups) {
        let expected = expectedRoot.get(file)!;
        for (const c of rows) {
          if (batch.stop) break outer;
          // Unticked while the run was going.
          if (!stage.selected.has(rowKey(c))) {
            batch.total--;
            continue;
          }
          const out = await this.doMerge(c, { neuron: expected });
          batch.done++;
          if (out === "merged") {
            tally.merged++;
            expected = this.targetRoots.get(file) ?? expected;
            stage.neurons.set(file, expected);
          } else if (out === "already") {
            tally.already++;
          } else if (out === "skipped") {
            tally.skipped++;
          } else {
            failed = c;
            break outer;
          }
          this.updateBulkButtons();
        }
      }
    } finally {
      this.batch = undefined;
      // A list built with Stage is done with once nothing in it is left to
      // merge: back to the plain list, where its rows linger as merged.
      if (
        stage.picked &&
        this.stage === stage &&
        this.stagedPicks().length === 0
      ) {
        this.stage = undefined;
      }
      this.render();
    }
    const bits = [`${tally.merged} merged`];
    if (tally.already) bits.push(`${tally.already} already joined`);
    if (tally.skipped) bits.push(`${tally.skipped} skipped (see rows)`);
    const left = this.stagedPicks().length;
    StatusMessage.showTemporaryMessage(
      `Twig Capture: ${bits.join(", ")}` +
        (failed
          ? `; stopped at ${failed.target_segment_id}, which failed`
          : batch.stop
            ? "; stopped"
            : "") +
        (left ? `. ${left} still staged.` : "."),
      10000,
    );
  }

  /**
   * The graph check for a combined list: each member neuron's root today
   * (from one of its own level-1 sinks), then every row against ITS neuron.
   */
  private async refreshMembers(result: TwigResult, atLoad: boolean) {
    const graph = this.graphene();
    if (graph?.getRoot === undefined || result.members === undefined) return;
    const rows = this.filtered();
    this.refreshButton.disabled = true;
    this.refreshButton.textContent = "Refreshing\u2026";
    if (atLoad) {
      this.checking = { done: 0, total: rows.length };
      this.render();
    }
    try {
      for (const file of result.members) {
        const own = await this.resultForFile(file);
        const sink = own?.candidates.find(
          (c) => c.merge_sink && isLevelOne(c),
        )?.merge_sink;
        const root = sink
          ? await graph.getRoot(BigInt(sink.supervoxel_id))
          : own
            ? await graph.getRoot(BigInt(own.root_id))
            : undefined;
        if (root !== undefined) this.targetRoots.set(file, root);
      }
      if (atLoad && this.active !== result) return;
      let checked = 0;
      const queue = [...rows];
      const worker = async () => {
        for (;;) {
          const c = queue.shift();
          if (c === undefined) return;
          const target = this.targetRoots.get(c._file ?? "");
          const sv = c.merge_source?.supervoxel_id;
          try {
            const root = sv
              ? await graph.getRoot!(BigInt(sv))
              : await graph.getRoot!(BigInt(c.target_segment_id));
            const key = rowKey(c);
            if (target !== undefined && root === target) {
              if (this.mergeStatus.get(key) !== "done") {
                this.mergeStatus.set(key, "already");
              }
            } else if (this.mergeStatus.get(key) === "already") {
              this.mergeStatus.delete(key);
            }
          } catch {
            // leave this row alone
          }
          checked++;
          if (this.checking !== undefined) this.checking.done = checked;
        }
      };
      await Promise.all(
        Array.from({ length: Math.min(8, rows.length || 1) }, worker),
      );
    } finally {
      this.checking = undefined;
      this.refreshButton.disabled = false;
      this.refreshButton.textContent = "Refresh";
      this.render();
    }
  }

  /** The neuron's root today, from one of its own level-1 contact points. */
  private async neuronRootToday(
    result: TwigResult,
  ): Promise<bigint | undefined> {
    const graph = this.graphene();
    if (graph?.getRoot === undefined) return undefined;
    const sink = result.candidates.find(
      (c) => c.merge_sink && isLevelOne(c),
    )?.merge_sink;
    try {
      return await graph.getRoot(BigInt(sink?.supervoxel_id ?? result.root_id));
    } catch {
      return undefined;
    }
  }

  /**
   * Merges and splits in this root's history after `sinceMs` (the result's
   * inference time), from the chunkedgraph's tabular change log. Undefined
   * when the log cannot be read.
   */
  private async editsSince(
    root: bigint,
    sinceMs: number,
  ): Promise<
    { merges: number; splits: number; lastSplit?: number } | undefined
  > {
    const graph = this.graphene();
    if (graph?.fetchGraph === undefined) return undefined;
    try {
      const r = await graph.fetchGraph(`/root/${root}/tabular_change_log`);
      const log = await r.json();
      const ts: Record<string, number> = log.timestamp ?? {};
      const isMerge: Record<string, boolean> = log.is_merge ?? {};
      let merges = 0;
      let splits = 0;
      let lastSplit: number | undefined;
      for (const [k, t] of Object.entries(ts)) {
        if (!(t > sinceMs)) continue;
        if (isMerge[k]) merges++;
        else {
          splits++;
          lastSplit = Math.max(lastSplit ?? 0, t);
        }
      }
      return { merges, splits, lastSplit };
    } catch {
      return undefined;
    }
  }

  /** A loaded result by file name (the combined list's member neurons). */
  private async resultForFile(file: string): Promise<TwigResult | undefined> {
    try {
      return await this.fetchResultFile(file);
    } catch {
      return undefined;
    }
  }

  /** The rows to filter: the active neuron's, else the all-neurons table. */
  private sourceRows(): TwigCandidate[] {
    if (this.active !== undefined) return this.active.candidates;
    if (this.isAllMode() && this.table !== undefined) return this.table.rows;
    return [];
  }

  private filtered(): TwigCandidate[] {
    // The all-neurons table can hold millions of rows (BANC: 1.56M), and
    // every merge or verdict re-renders, so its filtered + sorted list is
    // cached until a filter, the table or the decisions change.
    if (this.active === undefined && this.table !== undefined) {
      const filterKey = JSON.stringify([
        this.minProb,
        this.maxProb,
        this.ranges,
        this.mito,
        this.gap,
        this.large,
        this.organelle,
        this.proofreadFilter,
        this.proofreadFilter !== "any" ? this.proofreadVersion : 0,
        this.review,
        this.sortKey,
        this.score,
        this.neuronFiltersActive() ? this.neuronFilters : null,
        this.neuronMeta?.generated ?? null,
      ]);
      const key =
        filterKey +
        `|${this.decisionsAllowed() ? this.allDecisionsVersion : -1}` +
        `.${this.lingerVersion}`;
      const cached = this.allFiltered;
      if (cached?.table === this.table && cached.key === key) {
        return cached.rows;
      }
      const rows = this.filterAndSort(this.sourceRows());
      this.allFiltered = { table: this.table, key, rows };
      // New filters: start again at the first page. Only new decisions (a
      // verdict just recorded): keep the reviewer's place.
      if (cached?.key.slice(0, cached.key.lastIndexOf("|")) !== filterKey) {
        this.allShown = ALL_NEURONS_PAGE;
      }
      return rows;
    }
    return this.filterAndSort(this.sourceRows());
  }

  /** The probability the list filters and sorts on (see `score`). */
  private scoreOf(c: TwigCandidate): number {
    return this.score === "cnn" ? cnnProb(c) : c.prob_merge;
  }

  private filterAndSort(source: TwigCandidate[]): TwigCandidate[] {
    const rows = source.filter((c) => {
      if (!isActionable(c)) return false;
      if (!passesRange(this.scoreOf(c), this.minProb, this.maxProb))
        return false;
      // Neuron filters pick neurons, so they apply to the all-neurons list
      // only; an opened neuron was chosen explicitly.
      if (c._lite && !this.neuronPasses(c._root ?? "")) return false;
      for (const k of RANGE_KEYS) {
        const [lo, hi] = this.ranges[k];
        const v = rangeValue(c, k);
        // The default synapse bound only applies where synapses were
        // counted: FANC runs carry none, and it would hide every row there.
        if (k === "syn" && v == null && lo === 1 && hi === null) continue;
        if (!passesRange(v, lo, hi)) return false;
      }
      const mito = c.likely_mito === true;
      if (this.mito === "hide" && mito) return false;
      if (this.mito === "only" && !mito) return false;
      const gap = c.gap_contact === true;
      if (this.gap === "hide" && gap) return false;
      if (this.gap === "only" && !gap) return false;
      const organelle = isOrganelle(c);
      if (this.organelle === "hide" && organelle) return false;
      if (this.organelle === "only" && !organelle) return false;
      const large = isLargeMerge(c);
      if (this.large === "hide" && large) return false;
      if (this.large === "only" && !large) return false;
      // Review state. Skipped entirely when decisions are not enabled for
      // this layer: this.decisions is then empty by construction, and
      // filtering on it would hide every row while claiming they are all
      // unreviewed, which is a lie rather than an empty result.
      // A row judged a moment ago stays, whatever its verdict now is, until
      // its time is up (lingerRow).
      if (
        this.review !== "any" &&
        this.decisionsAllowed() &&
        !this.linger.has(rowKey(c))
      ) {
        const d = this.decisionFor(c);
        if (this.review === "none" && d !== undefined) return false;
        if (this.review === "done" && d === undefined) return false;
        if (
          [
            "merge",
            "no_merge",
            "unsure",
            "new_neuron",
            "split_needed",
          ].includes(this.review) &&
          d?.tag !== this.review &&
          !(this.review === "new_neuron" && (d?.newNeuron?.length ?? 0) > 0) &&
          !(this.review === "split_needed" && (d?.splitNeeded?.length ?? 0) > 0)
        ) {
          return false;
        }
      }
      return true;
    });
    const key = this.sortKey;
    const sc = (c: TwigCandidate) => this.scoreOf(c);
    rows.sort((a, b) => {
      if (key === "prob") return sc(b) - sc(a);
      if (key === "size")
        return (b.cand_size_um3 ?? 0) - (a.cand_size_um3 ?? 0);
      if (key === "synapses") {
        const d = candSynapses(b) - candSynapses(a);
        // Ties are the common case -- most candidates carry no synapses at
        // all -- so fall through to probability rather than leaving hundreds
        // of rows in whatever order the file happened to list them.
        return d !== 0 ? d : sc(b) - sc(a);
      }
      return (b.contact_voxels ?? 0) - (a.contact_voxels ?? 0);
    });
    // Orphan-first chains: each deeper row directly under its parent row.
    return groupBranches(this.proofreadFiltered(rows));
  }

  /** Count-line suffix while the proofread facet waits on marks. */
  private proofreadNote(): string {
    return this.proofreadUnknown > 0
      ? `  ·  proofread status loading for ${this.proofreadUnknown}`
      : "";
  }

  /**
   * The proofread facet. Marks come from CAVE, so they are looked up here
   * for the rows that pass everything else, top of the sorted list first,
   * at most PROOFREAD_FILTER_LOOKUPS per pass (each landing batch re-renders
   * and the next pass asks for more). A row not yet known stays under
   * "hide" and is left out of "only"; proofreadUnknown counts them so the
   * list can say it is still settling.
   */
  private proofreadFiltered(rows: TwigCandidate[]): TwigCandidate[] {
    this.proofreadUnknown = 0;
    const want = this.proofreadFilter;
    if (
      want === "any" ||
      proofreadTables(this.listDataset()).length === 0 ||
      this.proofreadFailed
    ) {
      return rows;
    }
    let asked = 0;
    return rows.filter((c) => {
      const root = c.target_segment_id;
      let mark = this.proofread.get(root);
      if (mark === undefined && asked < PROOFREAD_FILTER_LOOKUPS) {
        if (!this.proofreadQueue.has(root)) asked++;
        mark = this.proofreadMark(root, c.merge_source?.supervoxel_id);
      }
      if (mark === undefined) {
        this.proofreadUnknown++;
        return want === "hide";
      }
      return isKnownCell(mark) === (want === "only");
    });
  }

  /** Rows whose deeper rows are dropped down, by rowKey. */
  private openBranches = new Set<string>();
  /** How many rows hang under each row of the list last drawn. */
  private rowsBelow = new Map<TwigCandidate, number>();

  /**
   * The list with each chain folded under its first row. A row's deeper rows
   * show once it is opened or merged, and around the row being looked at.
   */
  private folded(rows: TwigCandidate[]): TwigCandidate[] {
    const current = this.layer.twigCapture.candidate;
    const around = new Set<TwigCandidate>();
    if (current) {
      for (const r of rows) {
        if (r.target_segment_id !== current) continue;
        const chain = new Set(this.chainIds(r));
        for (const p of rows) {
          if (
            p !== r &&
            p._file === r._file &&
            chain.has(p.target_segment_id)
          ) {
            around.add(p);
          }
        }
      }
    }
    const { shown, below } = foldBranches(
      rows,
      (c) =>
        this.openBranches.has(rowKey(c)) || around.has(c) || this.isJoined(c),
    );
    this.rowsBelow = below;
    return shown;
  }

  private render() {
    // Set again below only for a one-neuron result (its run details).
    this.summary.title = "";
    // Keeps the facet selects in step with state restored from a link, and
    // disables `review` once we know whether any decisions can be loaded.
    this.renderFilters();
    // A staged list belongs to one neuron; leaving it drops the list (the
    // segments it showed stay visible -- hiding them unasked would be worse).
    if (
      this.stage !== undefined &&
      this.batch === undefined &&
      this.stage.file !== this.active?.name
    ) {
      this.stage = undefined;
    }
    this.updateBulkButtons();

    // PRESERVE THE SCROLL POSITION ACROSS A RE-RENDER.
    //
    // listEl is the scroller, and render() empties it with removeChildren
    // before rebuilding every row, which resets scrollTop to 0. Every merge
    // and every verdict calls render(), so acting on a row two hundred down
    // threw the reviewer back to the top and they had to find their place
    // again -- on a list of several hundred candidates that is the difference
    // between a usable tool and an infuriating one.
    //
    // Only when the SAME file is still loaded. Switching files should start
    // at the top, and a restored scrollTop from the previous neuron's list
    // would be meaningless. This also keeps out of the way of the
    // scrollIntoView that a shared link performs on first render, which runs
    // exactly when the file has just changed.
    // The all-neurons list counts as one "file" for this purpose.
    const listName =
      this.active?.name ?? (this.isAllMode() ? "\u0000all" : undefined);
    const sameFile =
      listName !== undefined && this.lastRenderedFile === listName;
    // Rows linger in the list they were judged in, not in the next one.
    if (!sameFile && this.linger.size > 0) {
      this.linger.clear();
      this.lingerVersion++;
    }
    // The selected row's controls, as this render draws them (makeRow).
    this.hotkeyButtons.clear();
    const keptScrollTop = this.listEl.scrollTop;
    const restoreScroll = () => {
      // The browser clamps to the new scrollHeight, so a list that shrank
      // under a filter change lands at the bottom rather than out of bounds.
      if (sameFile) this.listEl.scrollTop = keptScrollTop;
      this.lastRenderedFile = listName;
    };
    // file chooser
    removeChildren(this.fileSelect);
    // No file open (all-neurons view): say so, rather than showing the first
    // opened file as if it were the one listed.
    if (this.active === undefined && this.results.length) {
      const none = document.createElement("option");
      none.value = "";
      none.textContent = `opened results (${this.results.length})`;
      none.title =
        "Results opened in this tab; pick one to list only its candidates.";
      this.fileSelect.appendChild(none);
    }
    for (const [i, result] of this.results.entries()) {
      const option = document.createElement("option");
      option.value = String(i);
      option.textContent =
        `${result.root_id}  (${result.candidates.length})` +
        (result.partial
          ? result.stopped
            ? "  [stopped]"
            : "  [running]"
          : result.name.startsWith(LOCAL_RESULT_PREFIX)
            ? "  [this browser]"
            : "");
      option.title = result.name;
      this.fileSelect.appendChild(option);
    }
    this.fileSelect.style.display = this.results.length ? "" : "none";
    this.fileSelect.value =
      this.active !== undefined
        ? String(this.results.indexOf(this.active))
        : "";

    removeChildren(this.summary);
    removeChildren(this.listEl);

    const result = this.active;
    if (result === undefined) {
      if (this.isAllMode()) {
        this.renderAll();
      } else {
        this.countEl.textContent = "";
      }
      restoreScroll();
      return;
    }

    const bits = [
      result.mode === "orphan_first"
        ? `seed ${result.seed_id ?? result.root_id}`
        : `neuron ${result.root_id}`,
    ];
    if (result.mode === "orphan_first") {
      // The outcome IS the result for an orphan walk: "exhausted" means the
      // fragment was never connected to anything catalogued, which is a
      // different fact from "no candidates" and must not look the same.
      const reached = result.reached_cell;
      bits.push(
        reached
          ? `reached ${reached}`
          : `${result.outcome ?? "unresolved"} -- no cell reached`,
      );
      if (result.path_probability != null) {
        bits.push(`path p ${fmt(result.path_probability)}`);
      }
      bits.push(
        `${result.n_merges ?? 0} merge(s) over ${result.n_hops ?? 0} hop(s)`,
      );
    }
    if (result.partial) {
      const total = result.binned_regions_total;
      const fresh =
        this.layer.localTwigResults.get(result.name) !== result.source;
      const regions =
        `${result.binned_regions_searched ?? "?"}` +
        `${total ? `/${total}` : ""} regions`;
      bits.push(
        result.stopped
          ? `stopped after ${regions}: incomplete`
          : `still running (${regions})` +
              (fresh ? ": more found, press Refresh" : ""),
      );
    }
    const annot = this.neuronMeta?.neurons.get(result.root_id);
    if (neuronLabel(annot)) bits.push(neuronLabel(annot));
    // Only the model's name on the line; the run's settings on hover.
    const model = modelLabel(result);
    if (model) bits.push(model);
    this.summary.title = runDetails(result);
    // The seed / neuron id in its view colour (lime), so the id in the pane
    // and the object in the view are visibly the same thing.
    const [who, ...rest] = bits;
    const whoEl = document.createElement("span");
    whoEl.classList.add("neuroglancer-twig-capture-role-seed");
    whoEl.textContent = who;
    this.summary.replaceChildren(
      whoEl,
      rest.length ? `  ·  ${rest.join("  ·  ")}` : "",
    );

    // Stage all freezes the list; a list built a row at a time with Stage
    // leaves the filtered list on screen.
    const stage = this.frozenStage();
    const rows = stage !== undefined ? stage.rows : this.filtered();
    this.stageRowEls.clear();
    if (stage !== undefined) {
      const picks = this.stagedPicks();
      const syn = picks.reduce((a, c) => a + (c.cand_synapses_total ?? 0), 0);
      this.countEl.textContent =
        `${picks.length} of ${rows.length} staged to merge` +
        (syn ? `  ·  ${syn} syn` : "");
    } else {
      const picked = this.activeStage() !== undefined;
      this.countEl.textContent =
        `${rows.length} of ${result.candidates.length} candidates` +
        (picked ? `  ·  ${this.stagedPicks().length} staged` : "") +
        this.proofreadNote();
    }

    if (this.checking !== undefined) {
      const { done, total } = this.checking;
      const wait = document.createElement("div");
      wait.classList.add("neuroglancer-twig-capture-checking");
      const spinner = document.createElement("span");
      spinner.classList.add("neuroglancer-twig-capture-spinner");
      const text = document.createElement("span");
      text.textContent =
        `Checking ${total} candidate(s) against the chunkedgraph\u2026 ` +
        `${done}/${total}`;
      wait.appendChild(spinner);
      wait.appendChild(text);
      const why = document.createElement("div");
      why.classList.add("neuroglancer-twig-capture-hint");
      why.textContent =
        "Resolving today's root for the neuron and each candidate, so " +
        "anything already merged is marked before you can click it.";
      this.listEl.appendChild(wait);
      this.listEl.appendChild(why);
      restoreScroll();
      return;
    }

    if (stage !== undefined) {
      const note = document.createElement("div");
      note.classList.add("neuroglancer-twig-capture-hint");
      note.classList.add("neuroglancer-twig-capture-stage-note");
      note.textContent =
        `Staged: ${rows.length} candidate(s) of ${this.active?.members ? `${this.active.members.length} neurons` : "this neuron"}, frozen from the ` +
        "filters when staged. The view shows only the neuron and the ticked " +
        "candidates. Untick any you do not want, then Merge staged. Clear " +
        "returns to the filtered list.";
      this.listEl.appendChild(note);
    }
    if (stage === undefined && result.members === undefined) {
      this.listEl.appendChild(this.makeCellRow(result));
    }
    // A result with nothing to review still shows its cell, so it can be
    // looked at and marked (New neuron / Split needed) from the row above.
    if (
      result.candidates.length === 0 &&
      result.members === undefined &&
      this.cellShownFor !== result.name
    ) {
      this.cellShownFor = result.name;
      void this.showCell(result);
    }
    for (const candidate of stage !== undefined ? rows : this.folded(rows)) {
      this.listEl.appendChild(this.makeRow(candidate));
    }
    if (rows.length === 0) {
      const empty = document.createElement("div");
      empty.classList.add("neuroglancer-twig-capture-hint");
      empty.textContent =
        result.candidates.length === 0
          ? result.mode === "orphan_first"
            ? `No merge candidates (outcome: ${result.outcome ?? "?"}).`
            : "No merge candidates."
          : "No candidates pass the current filters.";
      this.listEl.appendChild(empty);
    }
    restoreScroll();
  }

  /** The all-neurons list: every neuron's candidates that pass the filters. */
  private renderAll() {
    const hint = (text: string) => {
      const el = document.createElement("div");
      el.classList.add("neuroglancer-twig-capture-hint");
      el.textContent = text;
      this.listEl.appendChild(el);
    };
    if (this.tableState !== "ready" || this.table === undefined) {
      this.countEl.textContent = "";
      this.summary.textContent = "all neurons";
      if (this.tableState === "loading" || this.tableState === "none") {
        hint(
          `Loading every neuron's candidates (${CANDIDATE_TABLE_FILE})… ` +
            "or pick a root id above.",
        );
      } else if (this.tableState === "missing") {
        hint(
          `This catalog has no ${CANDIDATE_TABLE_FILE}, so candidates can ` +
            "only be listed one neuron at a time: pick a root id above. " +
            "Re-run scripts/make_results_index.py on the directory to add it.",
        );
      } else {
        hint(
          `Could not read ${CANDIDATE_TABLE_FILE}: ${this.tableError}. ` +
            "Pick a root id above.",
        );
      }
      return;
    }
    const { files, rows: all } = this.table;
    const neurons = this.neuronFiltersActive()
      ? `${files.filter((f) => this.neuronPasses(f.root_id)).length} of ` +
        `${files.length} neuron(s)`
      : `${files.length} neuron(s)`;
    this.summary.textContent =
      `all neurons  ·  ${neurons}  ·  latest run of each` +
      (this.table.generated
        ? `  ·  table ${this.table.generated.slice(0, 16)}`
        : "");
    const rows = this.filtered();
    const folded = this.folded(rows);
    const shown = folded.slice(0, this.allShown);
    this.countEl.textContent =
      (folded.length > shown.length
        ? `${shown.length} of ${rows.length} matching shown (${all.length} candidates)`
        : `${rows.length} of ${all.length} candidates`) + this.proofreadNote();
    for (const candidate of shown) {
      this.listEl.appendChild(this.makeRow(candidate));
    }
    if (rows.length === 0) {
      hint("No candidates pass the current filters.");
    } else if (folded.length > shown.length) {
      const more = document.createElement("button");
      more.classList.add("neuroglancer-twig-capture-merge");
      more.classList.add("neuroglancer-twig-capture-more");
      const next = Math.min(ALL_NEURONS_PAGE, rows.length - shown.length);
      more.textContent = `Show next ${next} (${rows.length - shown.length} more)`;
      more.addEventListener("click", () => {
        this.allShown += ALL_NEURONS_PAGE;
        this.render();
      });
      this.listEl.appendChild(more);
    }
  }

  /**
   * Every chain link of the rows being listed (the open file's candidates,
   * or the whole All-list table), by file. Rebuilt when that source changes.
   */
  private lineageCache:
    | { source: TwigCandidate[]; lineage: Lineage<TwigCandidate> }
    | undefined;

  private lineage(): Lineage<TwigCandidate> {
    const source = this.sourceRows();
    if (this.lineageCache?.source !== source) {
      this.lineageCache = { source, lineage: buildLineage(source) };
    }
    return this.lineageCache.lineage;
  }

  /** target -> parent for the file this candidate came from. */
  private parentsFor(c: TwigCandidate): Map<string, string> | undefined {
    return this.lineage().parents.get(c._file ?? "");
  }

  /** The listed rows of `segment` in `c`'s file. */
  private rowsOfSegment(c: TwigCandidate, segment: string): TwigCandidate[] {
    return this.lineage().rows.get(branchKey(c._file, segment)) ?? [];
  }

  /**
   * The nearest ancestor a reviewer has already rejected, if any.
   *
   * Rows below a rejected hop no longer lead to the seed, but each is still
   * a merge of its own onto the fragment it attaches to (doMerge allows it).
   */
  private blockedBy(candidate: TwigCandidate): string | undefined {
    const decisions = candidate._lite ? this.allDecisions : this.decisions;
    return rejectedAncestor(
      candidate,
      this.parentsFor(candidate),
      (segment) =>
        findDecision(
          decisions,
          candidate._root ?? this.active?.root_id,
          segment,
        )?.tag === "no_merge",
    );
  }

  /**
   * A deeper row whose parent is not part of the seed yet: not merged here,
   * not found merged on load, not recorded as a merge, and not staged.
   * Merging it now would join it to the parent alone. Returns the parent.
   */
  private parentPending(c: TwigCandidate): string | undefined {
    if (!isDeeperRow(c) || this.parentJoined(c)) return undefined;
    // The row above was rejected: this one joins it where it is.
    if (
      this.rowsOfSegment(c, c.parent_root!).some(
        (p) => this.decisionFor(p)?.tag === "no_merge",
      )
    ) {
      return undefined;
    }
    const stage = this.activeStage();
    const parents = this.rowsOfSegment(c, c.parent_root!);
    if (parents.some((p) => stage?.selected.has(rowKey(p)))) return undefined;
    return c.parent_root;
  }

  /** A deeper row's parent is part of the seed: merged, found or recorded. */
  private parentJoined(c: TwigCandidate): boolean {
    return this.rowsOfSegment(c, c.parent_root ?? "").some(
      (p) => this.isJoined(p) || this.decisionFor(p)?.tag === "merge",
    );
  }

  /**
   * Every segment on this candidate's branch: the seed, each ancestor in
   * order, then the candidate itself.
   *
   * Showing a hop on its own is misleading. Hop 3 abuts hop 2, not the seed,
   * so a viewer displaying only {seed, hop3} shows two objects that do not
   * touch and leaves the reviewer hunting for a contact that is not there.
   * The whole branch has to be on screen for the question to make sense.
   */
  private chainIds(candidate: TwigCandidate): string[] {
    return branchIds(
      candidate,
      this.parentsFor(candidate),
      candidate._root ?? this.active?.seed_id,
    );
  }

  private makeRow(candidate: TwigCandidate): HTMLElement {
    const row = document.createElement("div");
    row.classList.add("neuroglancer-twig-capture-row");
    if (candidate.likely_mito) {
      row.classList.add("neuroglancer-twig-capture-row-mito");
    }
    // The row being looked at: either clicked here, or pointed at by a shared
    // link. Both are the same thing -- twigCapture.candidate is what a link
    // carries and what goTo sets. Marked, and scrolled to once --
    // a link that says "look at this one" should not land the reader at the
    // top of four hundred rows. Cleared after scrolling so that later
    // re-renders, e.g. after a merge, do not keep yanking the list back.
    if (
      this.layer.twigCapture.candidate &&
      candidate.target_segment_id === this.layer.twigCapture.candidate
    ) {
      row.classList.add("neuroglancer-twig-capture-row-shared");
      if (!this.scrolledToShared) {
        this.scrolledToShared = true;
        const block = this.scrollBlock;
        this.scrollBlock = "center";
        setTimeout(() => row.scrollIntoView({ block }), 0);
      }
    }
    // Judged a moment ago and kept listed for a while (lingerRow).
    if (this.linger.has(rowKey(candidate))) {
      row.classList.add("neuroglancer-twig-capture-row-lingering");
    }

    const main = document.createElement("div");
    main.classList.add("neuroglancer-twig-capture-main");

    // Staged list (Stage all): a tick per row, for what Merge staged will
    // include. A list built with Stage has the row's Stage button instead.
    const stage = this.frozenStage();
    if (stage !== undefined) {
      const box = document.createElement("input");
      box.type = "checkbox";
      box.classList.add("neuroglancer-twig-capture-stagebox");
      box.checked = stage.selected.has(rowKey(candidate));
      box.disabled = this.isJoined(candidate);
      box.title = box.disabled
        ? "Already part of the neuron."
        : "Untick to leave this row out of Merge staged and hide it in the " +
          "view.";
      box.addEventListener("click", (event: MouseEvent) => {
        event.stopPropagation();
        this.toggleStaged(candidate, box.checked);
      });
      main.appendChild(box);
      if (!box.checked && !box.disabled) {
        row.classList.add("neuroglancer-twig-capture-row-unstaged");
      }
      // Linked to the view: this row is marked when its fragment is pointed
      // at there, and pointing at the row highlights the fragment.
      const key = rowKey(candidate);
      this.stageRowEls.set(key, row);
      if (key === this.hoverKey) {
        row.classList.add("neuroglancer-twig-capture-row-hover");
      }
      row.addEventListener("mouseenter", () => {
        const root = stage.roots.get(key);
        if (root !== undefined) {
          this.layer.displayState.segmentSelectionState.set(root);
        }
      });
      row.addEventListener("mouseleave", () => {
        this.layer.displayState.segmentSelectionState.set(null);
      });
    }

    // --- chain position, for orphan-first files only ---------------------
    // Keyed on parent_root too: in-browser results carry hop on every row.
    if (candidate.hop !== undefined && candidate.parent_root !== undefined) {
      const depth =
        candidate.depth ?? Math.max(1, this.chainIds(candidate).length - 1);
      // Indent by ancestry depth so a branch reads as a branch. Capped: a
      // 10-hop chain indented 10 times would push the probability off-row.
      row.style.marginLeft = `${Math.min(depth - 1, 4) * 14}px`;
      row.classList.add("neuroglancer-twig-capture-row-chain");

      // Deeper merges drop down from the row they attach to.
      const below = stage === undefined ? this.rowsBelow.get(candidate) : 0;
      if (below) {
        const key = rowKey(candidate);
        const joined = this.isJoined(candidate);
        const isOpen = joined || this.openBranches.has(key);
        const fold = document.createElement("button");
        fold.classList.add("neuroglancer-twig-capture-chain-fold");
        fold.textContent = `${isOpen ? "\u25be" : "\u25b8"} ${below}`;
        fold.title = `${below} merge(s) continue from this one`;
        fold.disabled = joined;
        fold.addEventListener("click", (event: MouseEvent) => {
          event.stopPropagation();
          if (isOpen) this.openBranches.delete(key);
          else this.openBranches.add(key);
          this.render();
        });
        main.appendChild(fold);
      }

      // A tree glyph, because indentation alone does not say WHAT a row hangs
      // off: two hops at the same depth on different branches indent
      // identically. The parent id is on the chip and in the tooltip.
      if (depth > 1) {
        const tee = document.createElement("span");
        tee.classList.add("neuroglancer-twig-capture-chain-tee");
        tee.textContent = "\u2514\u2500";
        tee.title = `attaches to ${candidate.parent_root}`;
        main.appendChild(tee);
      }

      const hop = document.createElement("span");
      hop.classList.add("neuroglancer-twig-capture-tag");
      hop.classList.add("neuroglancer-twig-capture-tag-hop");
      // "hop 2 of 1" would be nonsense, so the chip states the LINEAGE --
      // which hop produced it and how far down the branch it sits -- rather
      // than the iteration number alone.
      hop.textContent =
        depth > 1
          ? `hop ${candidate.hop} \u00b7 d${depth}`
          : `hop ${candidate.hop}`;
      hop.title =
        `Hop ${candidate.hop}, ${depth} merge(s) from the seed` +
        (candidate.parent_root
          ? `, attached to ${candidate.parent_root}`
          : "") +
        `. Valid only if every earlier hop on this branch is right; click ` +
        `the row to show the branch.`;
      main.appendChild(hop);

      if (candidate.is_cell) {
        const tag = document.createElement("span");
        tag.classList.add("neuroglancer-twig-capture-tag");
        tag.textContent = "reaches cell";
        tag.title =
          "This candidate is a catalogued cell, so the walk stopped here.";
        main.appendChild(tag);
      }
    }

    const prob = document.createElement("span");
    prob.classList.add("neuroglancer-twig-capture-prob");
    prob.textContent = fmt(this.scoreOf(candidate));
    main.appendChild(prob);
    // v2.5 rows: the other score, small, so a disagreement between the CNN
    // and the L2 tree (a rescue or a veto) is visible without switching.
    if (hasL2Field(candidate)) {
      const alt = document.createElement("span");
      alt.classList.add("neuroglancer-twig-capture-prob-alt");
      const l2 = candidate.pred_l2;
      const why = candidate.l2_status
        ? ` (l2_status: ${candidate.l2_status})`
        : "";
      if (this.score === "cnn") {
        alt.textContent = l2 == null ? "no L2" : `+L2 ${fmt(l2)}`;
        alt.title =
          l2 == null
            ? `The L2 tree did not score this row${why}; the run used the CNN's ${fmt(cnnProb(candidate))}.`
            : `With L2 context: ${fmt(l2)}, the score the run decided on.`;
      } else {
        alt.textContent =
          l2 == null ? "CNN only" : `CNN ${fmt(cnnProb(candidate))}`;
        alt.title =
          l2 == null
            ? `The L2 tree did not score this row${why}: the number is the CNN's.`
            : `The CNN alone: ${fmt(cnnProb(candidate))}. The number is the L2 tree's.`;
      }
      main.appendChild(alt);
    }

    const id = document.createElement("span");
    id.classList.add("neuroglancer-twig-capture-id");
    // Magenta, as the candidate is drawn in the view when its row is clicked.
    id.classList.add("neuroglancer-twig-capture-role-candidate");
    id.textContent = candidate.target_segment_id;
    // The id and its own tag share ONE flex item. `.id` is `flex: 1` -- it
    // grows to fill the row, which is what pushes the right-hand chips to
    // the edge -- so a tag appended after it as a sibling lands across that
    // whole gap, far from the id it describes. The growing is moved out to
    // this box, and the id shrinks to its text inside it.
    const idBox = document.createElement("div");
    idBox.classList.add("neuroglancer-twig-capture-idbox");
    idBox.appendChild(id);
    main.appendChild(idBox);

    // Proofreading status BESIDE THE ID it is about. It used to sit on a
    // per-cell line under the row, which had to spell out "candidate
    // ...753542" to say which cell it meant -- an id this row already shows
    // in full, in the candidate's own colour. Here the tag needs no label,
    // and the row loses a line.
    const candMark = this.proofreadMark(
      candidate.target_segment_id,
      candidate.merge_source?.supervoxel_id,
    );
    if (candMark !== undefined) {
      idBox.appendChild(
        this.makeProofreadTag(
          candidate.target_segment_id,
          candMark,
          "candidate",
          !this.isJoined(candidate),
        ),
      );
    }

    // All-neurons view: which neuron this candidate would join.
    if (this.active === undefined && candidate._root) {
      const neuron = document.createElement("span");
      neuron.classList.add("neuroglancer-twig-capture-tag");
      neuron.classList.add("neuroglancer-twig-capture-tag-neuron");
      neuron.classList.add("neuroglancer-twig-capture-role-seed");
      const annot = this.neuronMeta?.neurons.get(candidate._root);
      const label = neuronLabel(annot);
      neuron.textContent = `→ ${candidate._root}${label ? ` ${label}` : ""}`;
      neuron.title =
        `Candidate for neuron ${candidate._root}, from ${candidate._file}. ` +
        "Merge joins it to that neuron." +
        (this.neuronMeta ? `\n\n${neuronTooltip(annot)}` : "");
      main.appendChild(neuron);
      // Only in this view. In the one-neuron view every row shares the same
      // neuron, so its status goes on the cell row at the top of the list
      // rather than repeated down several hundred rows.
      const seedMark = this.proofreadMark(
        candidate._root,
        candidate.merge_sink?.supervoxel_id,
        candidate._file,
      );
      if (seedMark !== undefined) {
        main.appendChild(
          this.makeProofreadTag(candidate._root, seedMark, "neuron", false),
        );
      }
    }

    if ((candidate.hop ?? 1) > 1 && candidate.parent_root === undefined) {
      const tag = document.createElement("span");
      tag.classList.add("neuroglancer-twig-capture-tag");
      tag.classList.add("neuroglancer-twig-capture-tag-hop");
      tag.textContent = `level ${candidate.hop}`;
      tag.title =
        `A level-${candidate.hop} suggestion that attaches to ` +
        (candidate.via_root
          ? `${candidate.via_root}, an earlier suggestion. Merge that one first.`
          : "the neuron through an earlier suggestion. Merge that one first.");
      main.appendChild(tag);
    }

    // Bigger than any partner the model was trained on. Never hidden: the
    // reviewer decides, but should look at the whole fragment first.
    if (isLargeMerge(candidate)) {
      const tag = document.createElement("span");
      tag.classList.add("neuroglancer-twig-capture-tag");
      tag.classList.add("neuroglancer-twig-capture-tag-warn");
      const unknown = candidate.num_l2_nodes == null;
      tag.textContent = unknown ? "unknown size" : "large merge";
      tag.title =
        (unknown
          ? "This partner's size could not be looked up, so it may be large. "
          : `This partner has ${candidate.num_l2_nodes} L2 nodes; the model ` +
            `was trained on partners of up to ${LARGE_MERGE_L2}. `) +
        "Look at the whole fragment before merging.";
      main.appendChild(tag);
    }

    if (candidate.likely_mito) {
      const tag = document.createElement("span");
      tag.classList.add("neuroglancer-twig-capture-tag");
      tag.textContent = "mito?";
      tag.title =
        "Likely a mitochondrion: enclosure > 0.6 and mean EM < 100. The rule " +
        "is provisional, so check the EM.";
      main.appendChild(tag);
    }

    if (candidate.gap_contact) {
      const tag = document.createElement("span");
      tag.classList.add("neuroglancer-twig-capture-tag");
      tag.textContent = "gap";
      tag.title =
        "Comes close to the neuron without touching it. The model was not " +
        "trained on gaps, so judge it from the EM.";
      main.appendChild(tag);
    }

    // A synapse whose two partners ARE this pair. Two segments that synapse
    // on each other are most likely two different neurons, so this is
    // counter-evidence and belongs next to the confidence, not buried in the
    // metadata line. Normally zero; when it is not, look before merging.
    const wide = candidate.synapses_wide ?? candidate.synapses_context;
    const between = Math.max(
      candidate.synapses_local?.between ?? 0,
      wide?.between ?? 0,
    );
    if (between > 0) {
      const tag = document.createElement("span");
      tag.classList.add("neuroglancer-twig-capture-tag");
      tag.classList.add("neuroglancer-twig-capture-tag-warn");
      tag.textContent = `${between} syn A\u2194B`;
      tag.title =
        `${between} synapse(s) near this contact connect the neuron and ` +
        "this candidate, a sign they are different neurons. Check before " +
        "merging.";
      main.appendChild(tag);
    }

    // What merging this would actually recover. In the main row, not the
    // metadata line, because for BANC it is the point: completion rate
    // counts synapses whose two partners are both identified, so attaching
    // a fragment converts this many. Shown only when known and non-zero --
    // most candidates carry none, and a row of "0 syn" would be noise.
    const totalSyn = candidate.cand_synapses_total;
    if (totalSyn != null && totalSyn > 0) {
      const chip = document.createElement("span");
      chip.classList.add("neuroglancer-twig-capture-tag");
      chip.classList.add("neuroglancer-twig-capture-tag-syn");
      chip.textContent = `${totalSyn} syn`;
      chip.title =
        `${totalSyn} synapses on the whole candidate, which a merge would ` +
        "add to the neuron.";
      main.appendChild(chip);
    }

    const key = rowKey(candidate);
    const status = this.mergeStatus.get(key);
    const decided = this.decisionFor(candidate);
    const pending = this.deciding.has(key);
    const allowed = this.decisionsAllowed();

    if (status === "skipped") {
      const chip = document.createElement("span");
      chip.classList.add("neuroglancer-twig-capture-tag");
      chip.classList.add("neuroglancer-twig-capture-tag-warn");
      chip.textContent = "skipped";
      chip.title =
        `Skipped by Merge staged: ${this.skipReason.get(key) ?? "?"}. ` +
        "Check it, and merge it on its own if it is right.";
      main.appendChild(chip);
    }

    // The recorded verdict stays on the TOP row, beside the other chips: it
    // is a fact about the candidate, like the synapse count, and belongs with
    // the things a reviewer scans rather than with the controls.
    if (decided !== undefined) {
      const chip = document.createElement("span");
      chip.classList.add("neuroglancer-twig-capture-tag");
      if (isNotAMerge(decided.tag) || decided.tag === "split_needed") {
        chip.classList.add("neuroglancer-twig-capture-tag-warn");
      }
      chip.textContent = decided.tag;
      chip.title =
        `Recorded in CAVE as "${decided.tag}" (annotation ${decided.id}). ` +
        "Reviewing again adds a new row; the latest wins.";
      main.appendChild(chip);
      if (decided.tag !== "new_neuron" && decided.newNeuron?.length) {
        const nn = document.createElement("span");
        nn.classList.add("neuroglancer-twig-capture-tag");
        nn.textContent = "+ new neuron";
        nn.title = `Also marked new_neuron: ${decided.newNeuron.join(", ")}.`;
        main.appendChild(nn);
      }
      if (decided.tag !== "split_needed" && decided.splitNeeded?.length) {
        const sn = document.createElement("span");
        sn.classList.add("neuroglancer-twig-capture-tag");
        sn.classList.add("neuroglancer-twig-capture-tag-warn");
        sn.textContent = "+ split needed";
        sn.title = `Also marked split_needed: ${decided.splitNeeded.join(", ")}.`;
        main.appendChild(sn);
      }
    }
    row.appendChild(main);

    // ---- SECOND LINE: the actions ----------------------------------------
    //
    // Three buttons, on their own row. They were briefly a hover-revealed
    // select, which kept the list compact but hid the primary workflow behind
    // a pointer and a second click; reviewers asked for the buttons back.
    //
    // They are NOT on the top row. That row carries the probability, the
    // synapse count and whether the candidate has already been judged -- what
    // you read while scanning. Controls mixed in among them made both harder:
    // the numbers were interrupted by buttons, and the buttons moved sideways
    // as chips appeared and disappeared.
    const actions = document.createElement("div");
    actions.classList.add("neuroglancer-twig-capture-actions");
    // Verdicts about ONE cell of the pair get their own line under the row,
    // one group per cell: who it is first, then what is wrong with it.
    const sidesBox = document.createElement("div");
    sidesBox.classList.add("neuroglancer-twig-capture-sides");

    // THE OVERFLOW. Merge / Not a merge / Split needed are what a reviewer
    // presses on nearly every candidate and stay on the row; the rest hide
    // behind "...", so the row keeps a constant width however many of them
    // apply. It expands INLINE, under the row, rather than floating: the
    // list is `overflow-y: auto`, so an absolutely positioned menu would be
    // clipped for any row near the bottom, and a fixed-position one would
    // need repositioning on every scroll.
    //
    // The per-cell line does NOT go in here: it carries the proofreading
    // tags, which are read while scanning, not pressed.
    const overflowBox = document.createElement("div");
    overflowBox.classList.add("neuroglancer-twig-capture-overflow");
    overflowBox.style.display = "none";
    // The row itself navigates on click; the overflow must not.
    overflowBox.addEventListener("click", (event: MouseEvent) => {
      event.stopPropagation();
    });

    const merge = document.createElement("button");
    merge.classList.add("neuroglancer-twig-capture-merge");
    merge.textContent =
      status === "done"
        ? "Merged"
        : status === "already"
          ? "In neuron"
          : status === "merging"
            ? "\u2026"
            : status === "queued"
              ? "Queued"
              : status === "failed"
                ? "Retry"
                : "Merge";
    // A deeper row's merge points are on its parent: until the parent is in
    // (merged or staged), merging would join the two and leave the seed out.
    const waitsFor =
      status === undefined || status === "failed" || status === "skipped"
        ? this.parentPending(candidate)
        : undefined;
    // Also while a staged run is going: merges must be strictly one at a
    // time, since each changes the neuron's root.
    merge.disabled =
      status === "done" ||
      status === "merging" ||
      status === "queued" ||
      status === "already" ||
      waitsFor !== undefined ||
      this.batch !== undefined;
    merge.title =
      waitsFor !== undefined
        ? `Merge ${waitsFor} first.`
        : "Join this candidate to the neuron in the shared segmentation, " +
          "under your name." +
          (allowed ? " Also records a merge in twig_capture_decisions." : "");
    // A fixed width, whatever its state says ("Merge", "Queued", "In
    // neuron"): the buttons beside it must not move while a merge runs.
    merge.classList.add("neuroglancer-twig-capture-merge-main");
    merge.addEventListener("click", (event: MouseEvent) => {
      event.stopPropagation();
      void this.doMerge(candidate);
      // The merge is on its way; do not make the reviewer wait for the
      // server (a second or more, longer when it is busy) before looking
      // at the next suggestion.
      this.afterChoice(candidate, "merge");
    });
    actions.appendChild(merge);
    this.hotkeyButton(candidate, "merge", merge);

    // Stage: add this row to the staged list, to merge with the others in
    // one Merge staged instead of one at a time. One-neuron view only, and
    // not in a list frozen by Stage all, which has its ticks instead.
    if (this.active !== undefined && this.frozenStage() === undefined) {
      const picked = this.activeStage();
      const staged = picked?.selected.has(key) ?? false;
      const st = document.createElement("button");
      st.classList.add("neuroglancer-twig-capture-merge");
      st.classList.add("neuroglancer-twig-capture-stage-button");
      st.textContent = staged ? "Staged" : "Stage";
      if (staged) st.classList.add("neuroglancer-twig-capture-staged");
      st.disabled =
        this.batch !== undefined ||
        (!staged && (!this.stageableRow(candidate) || waitsFor !== undefined));
      st.title = staged
        ? "Staged for Merge staged. Click to take it out."
        : waitsFor !== undefined
          ? `Stage or merge ${waitsFor} first.`
          : "Add to the staged list. Merge staged (above) merges every " +
            "staged row in one go, so the neuron reloads once.";
      st.addEventListener("click", (event: MouseEvent) => {
        event.stopPropagation();
        const now = this.stageRow(candidate);
        this.afterChoice(candidate, now ? "stage" : "unstage");
      });
      actions.appendChild(st);
      this.hotkeyButton(candidate, "stage", st);
    }

    // Merging IS the merge verdict -- doMerge records it with the operation
    // id -- so these two only cover the cases that change nothing in the
    // graph. A third button writing `merge` without merging would produce
    // rows indistinguishable from executed ones.
    if (allowed) {
      // Already joined to the neuron -- merged here, merged by someone else
      // before this list loaded, or mid-merge right now. "Not a merge" and
      // "Unsure" are then incoherent: the two segments are one object, so
      // the question the verdict answers no longer exists, and a row saying
      // no_merge about an executed merge is a false label in the GT. Merge
      // itself is already disabled in these states.
      const joined =
        status === "already" ||
        status === "done" ||
        status === "merging" ||
        status === "queued";
      // Split needed and New neuron are on each cell's own line below,
      // for both sides, so the button says which cell it is about.
      //
      // Unsure moves the other way, into the overflow: it is pressed far
      // less than the other three, and a fourth button on every row to
      // carry it cost more than it was worth. It is HIDDEN, not removed.
      for (const [verdict, label, help, where] of [
        ["no_merge", "Not a merge", "these are different neurons.", "row"],
        ["unsure", "Unsure", "this one needs a second opinion.", "overflow"],
      ] as [Verdict, string, string, "row" | "overflow"][]) {
        const b = document.createElement("button");
        b.classList.add("neuroglancer-twig-capture-merge");
        // The label stays while it is saved (dimmed, not swapped for
        // "..."), so the button keeps its width and nothing moves.
        b.textContent = label;
        if (pending) b.classList.add("neuroglancer-twig-capture-pending");
        b.disabled = pending || joined;
        b.title = joined
          ? "Already part of the neuron. Undo the merge first if it was wrong."
          : `Record in twig_capture_decisions that ${help}`;
        b.addEventListener("click", (event: MouseEvent) => {
          event.stopPropagation();
          // SIDED_VERDICTS still require a cell, so the promoted button
          // supplies the candidate's: the data model is unchanged, only the
          // question the reviewer is asked.
          void this.recordDecision(
            candidate,
            verdict,
            undefined,
            verdict === "split_needed"
              ? { side: "source", root: candidate.target_segment_id }
              : undefined,
          );
          this.afterChoice(candidate, verdict);
        });
        (where === "row" ? actions : overflowBox).appendChild(b);
        this.hotkeyButton(candidate, verdict as HotkeyAction, b);
      }

      // Verdicts about ONE side of the pair. Each button names the cell it
      // marks, by role and id, because "which end of the suggested merge?"
      // is otherwise ambiguous. Neuron-first: the sink is the neuron under
      // review, the source the candidate. Orphan-first (parent_root set):
      // the sink is the seed being grown, the source the candidate.
      // Orphan-first: a full row carries parent_root; an All-neurons row is
      // a compact table row without it, so fall back to the file name
      // (run_twigcapture_v2_orph.py writes orph_<seed>_<stamp>.json).
      const orph =
        candidate.parent_root !== undefined ||
        (candidate._file ?? "").startsWith("orph_");
      const sinkRoot = ref0Seed(this.active, candidate);
      const sides: Record<"sink" | "source", [string, string]> = {
        sink: candidate.via_root
          ? ["via", candidate.via_root]
          : [orph ? "seed" : "neuron", sinkRoot],
        source: ["candidate", candidate.target_segment_id],
      };
      const sided: [Verdict, string, ("sink" | "source")[], string][] = [
        [
          "new_neuron",
          "New neuron",
          ["sink", "source"],
          "is a whole neuron. The pair still needs Merge or Not a merge.",
        ],
        [
          "split_needed",
          "Split needed",
          ["sink", "source"],
          "contains a false merge. Alone: split it before this pair is " +
            "judged. With Merge or Not a merge: a split is needed here too.",
        ],
      ];
      for (const side of ["sink", "source"] as const) {
        const [role, root] = sides[side];
        if (!root) continue;
        const mine = sided.filter(
          ([verdict, , which]) =>
            which.includes(side) &&
            !HIDDEN_SIDED_BUTTONS.has(`${verdict}:${role}`) &&
            (verdict !== "new_neuron" || newNeuronOffered(this.listDataset())),
        );
        // `mark` is still needed: it decides whether "New neuron" is
        // offered at all (a cell already in a proofreading table is not a
        // new one). It no longer DRAWS anything here -- the tag is on the
        // main row, beside the id it describes -- so a group now lives or
        // dies by its buttons.
        const mark = this.proofreadMark(
          root,
          side === "sink"
            ? candidate.merge_sink?.supervoxel_id
            : candidate.merge_source?.supervoxel_id,
          side === "sink" && !candidate.via_root ? candidate._file : undefined,
        );
        // Every sided verdict is on its cell's line, which names the cell.
        const onLine = mine;
        if (onLine.length === 0) continue;
        const group = document.createElement("div");
        group.classList.add("neuroglancer-twig-capture-side");
        const who = document.createElement("span");
        who.classList.add("neuroglancer-twig-capture-side-label");
        who.classList.add(
          role === "candidate"
            ? "neuroglancer-twig-capture-role-candidate"
            : "neuroglancer-twig-capture-role-seed",
        );
        who.textContent = `${role} \u2026${root.slice(-6)}`;
        who.title =
          `${role === "candidate" ? "The candidate" : role === "seed" ? "The seed being grown" : "The neuron under review"}: ` +
          `${root}. The buttons beside it are about this cell only.`;
        group.appendChild(who);
        const makeSided = (verdict: Verdict, label: string, help: string) => {
          const b = document.createElement("button");
          b.classList.add("neuroglancer-twig-capture-merge");
          // The cell's line names the role, so the label stays plain. It
          // stays while saving too (dimmed), so the button keeps its width.
          b.textContent = label;
          if (pending) b.classList.add("neuroglancer-twig-capture-pending");
          // A cell already in the proofreading table is already a neuron:
          // "new neuron" would be a false label (and a no_merge for
          // training that the table itself contradicts).
          const known = verdict === "new_neuron" && isKnownCell(mark);
          // Both are notes about the cell, so they stay open after a merge:
          // the seed grown by this merge can still be a new neuron, and a
          // merge can be right while a split is still needed nearby.
          const already =
            verdict === "new_neuron"
              ? (decided?.newNeuron?.includes(root) ?? false)
              : (decided?.splitNeeded?.includes(root) ?? false);
          if (already) b.textContent = `${label} \u2713`;
          b.disabled = pending || known || already;
          const recorded =
            verdict === "new_neuron"
              ? `Already recorded: the ${role} (${root}) is a new neuron.`
              : `Already recorded: the ${role} (${root}) needs a split.`;
          b.title = already
            ? recorded
            : known && mark!.labels.length === 0
              ? `The ${role} (${mark!.now ?? root}) is already recorded ` +
                "as a new neuron."
              : known
                ? `The ${role} (${mark!.now ?? root}) is already marked ` +
                  `${proofreadText(mark!, this.listDataset())}, so it is not a ` +
                  "new neuron. If it should not join, use Not a merge."
                : `Record in twig_capture_decisions that the ${role} (${root}) ${help}`;
          b.addEventListener("click", (event: MouseEvent) => {
            event.stopPropagation();
            void this.recordDecision(candidate, verdict, undefined, {
              side,
              root,
            });
            this.afterChoice(candidate, verdict);
          });
          return b;
        };

        for (const [verdict, label, , help] of onLine) {
          const b = makeSided(verdict, label, help);
          group.appendChild(b);
          this.hotkeyButton(candidate, `${verdict}:${side}` as HotkeyAction, b);
        }
        if (group.childElementCount > 1 || onLine.length > 0) {
          sidesBox.appendChild(group);
        }
      }
    }

    // Undo / Redo, only where this session actually holds an operation id.
    // On the row itself, not in the overflow: a reviewer who has just merged
    // the wrong thing must find it at once.
    const entry = this.history.get(key);
    if (entry !== undefined && status !== "merging" && status !== "queued") {
      const undo = document.createElement("button");
      undo.disabled = this.batch !== undefined;
      undo.classList.add("neuroglancer-twig-capture-merge");
      undo.textContent = entry.undone ? "Redo" : "Undo";
      undo.title = entry.undone
        ? `Redo operation ${entry.operationId}, as a new edit under your name.`
        : `Undo operation ${entry.operationId}, as a new edit under your name.`;
      undo.addEventListener("click", (event: MouseEvent) => {
        event.stopPropagation();
        void this.undoOrRedo(candidate);
      });
      actions.appendChild(undo);
      this.hotkeyButton(candidate, "undo", undo);
    }

    // All-neurons view: open this candidate's neuron in the one-neuron view.
    if (this.active === undefined && candidate._root) {
      const open = document.createElement("button");
      open.classList.add("neuroglancer-twig-capture-merge");
      open.textContent = "Open";
      open.title =
        `Open neuron ${candidate._root} on its own, with this candidate ` +
        'selected. "All neurons" brings this list back.';
      open.addEventListener("click", (event: MouseEvent) => {
        event.stopPropagation();
        this.layer.twigCapture.candidate = candidate.target_segment_id;
        this.scrolledToShared = false; // scroll to it once the neuron opens
        this.rootInput.value = candidate._root ?? "";
        void this.openFromCatalog(candidate._root ?? "");
      });
      overflowBox.appendChild(open);
    }

    if (status === "failed" || status === "skipped") {
      row.classList.add("neuroglancer-twig-capture-row-failed");
    } else if (
      status === "done" ||
      status === "already" ||
      isNotAMerge(decided?.tag)
    ) {
      // Settled either way: merged, or recorded as Not a merge. The row stays
      // usable (a later verdict still wins), only dimmed.
      row.classList.add("neuroglancer-twig-capture-row-done");
    }

    // The metadata and the buttons SHARE a line: text left, controls pinned
    // right. They were briefly separate rows, which cost a whole extra line
    // of height on every one of several hundred candidates for a row that
    // was already half empty.
    const metaLine = document.createElement("div");
    metaLine.classList.add("neuroglancer-twig-capture-metaline");
    const meta = document.createElement("div");
    meta.classList.add("neuroglancer-twig-capture-meta");
    const parts: string[] = [`${candidate.num_l2_nodes} L2`];
    if (candidate.cand_size_um3 != null)
      parts.push(`${fmt(candidate.cand_size_um3, 4)} µm³`);
    if (candidate.segment_max_dt_nm != null)
      parts.push(`${candidate.segment_max_dt_nm} nm thick`);
    if (candidate.contact_voxels != null)
      parts.push(`contact ${candidate.contact_voxels}`);
    if (candidate.enclosure != null)
      parts.push(`enc ${fmt(candidate.enclosure, 2)}`);
    if (candidate.cand_em_mean != null)
      parts.push(`EM ${fmt(candidate.cand_em_mean, 0)}`);
    meta.textContent = parts.join("  ·  ");
    metaLine.appendChild(meta);

    if (overflowBox.childElementCount > 0) {
      const more = document.createElement("button");
      more.classList.add("neuroglancer-twig-capture-merge");
      more.classList.add("neuroglancer-twig-capture-overflow-toggle");
      more.textContent = "\u22ef";
      more.title =
        "More for this candidate: Unsure, undo/redo and opening the neuron. " +
        "Hidden by default so the row keeps a constant width \u2014 these are " +
        "pressed rarely, unlike the three beside them.";
      more.addEventListener("click", (event: MouseEvent) => {
        event.stopPropagation();
        const wasOpen = overflowBox.style.display !== "none";
        // One at a time: two open overflows in a list this dense read as a
        // single run-on block of buttons with no clear owner.
        for (const other of this.listEl.querySelectorAll(
          ".neuroglancer-twig-capture-overflow",
        )) {
          (other as HTMLElement).style.display = "none";
        }
        for (const other of this.listEl.querySelectorAll(
          ".neuroglancer-twig-capture-overflow-toggle",
        )) {
          other.classList.remove("neuroglancer-twig-capture-overflow-open");
        }
        if (!wasOpen) {
          overflowBox.style.display = "";
          more.classList.add("neuroglancer-twig-capture-overflow-open");
        }
      });
      actions.appendChild(more);
    }

    metaLine.appendChild(actions);
    row.appendChild(metaLine);
    if (overflowBox.childElementCount > 0) row.appendChild(overflowBox);
    if (sidesBox.childElementCount > 0) row.appendChild(sidesBox);

    if (SHOW_SYNAPSE_LINE) {
      const syn = this.makeSynapseLine(candidate);
      if (syn !== undefined) row.appendChild(syn);
    }

    row.addEventListener("click", () => this.goTo(candidate));
    row.title = "Click to jump to the contact site and select both segments";
    return row;
  }

  /**
   * The synapse line: what merging this candidate would recover.
   *
   * Two numbers, and deliberately not three. The LOCAL window is no longer
   * shown: it is ~1 um^3, reads zero for the great majority of candidates,
   * and a column of zeroes beside a meaningful number invited the reading
   * that the candidate has no synapses at all. It stays in the JSON for
   * analysis.
   *
   *   orphan total  every synapse on the candidate's whole extent. What a
   *                 merge actually converts, and what the sort ranks on.
   *   wide          the same restricted to a box around the contact, which
   *                 is the only thing that can say what is NEAR the join --
   *                 and so the only thing `between` can be derived from.
   *
   * Absent entirely when nothing was counted: an older file, or a run with
   * no synapse index. The row then looks as it did before rather than
   * claiming zero.
   */
  /**
   * The proofreading tag for one cell of a pair.
   *
   * Factored out because it is now built in two places: beside the cell's id
   * on the main row (where the id already is, so the tag needs no label of
   * its own), and in a per-cell group on the rare rows that still draw one.
   *
   * `warn` is for a candidate still APART from the neuron: a marked cell
   * there means merging two finished neurons. Once joined its root is the
   * neuron's, so the same mark is not a warning.
   */
  private makeProofreadTag(
    root: string,
    mark: ProofreadMark,
    role: string,
    warn: boolean,
  ): HTMLElement {
    const tag = document.createElement("span");
    tag.classList.add("neuroglancer-twig-capture-tag");
    tag.classList.add("neuroglancer-twig-capture-tag-proofread");
    if (isKnownCell(mark)) {
      tag.classList.add(
        warn
          ? "neuroglancer-twig-capture-tag-warn"
          : "neuroglancer-twig-capture-tag-proofread-yes",
      );
    }
    tag.textContent = proofreadText(mark, this.listDataset());
    tag.title =
      `The ${role} (${root}). Read live from ${proofreadTables(
        this.listDataset(),
      )
        .map(([t]) => t)
        .join(" / ")} for root ${mark.now ?? root}` +
      (mark.now !== undefined ? `, today's root of ${root}. ` : ". ") +
      (mark.outdated
        ? "This root has been edited since inference, so its status cannot " +
          "be read."
        : mark.labels.length === 0
          ? mark.newNeuron
            ? "Recorded as a new neuron in twig_capture_decisions; no " +
              "proofreading table has it yet."
            : "No proofreading mark on this root."
          : (mark.current
              ? "Marked on this exact root"
              : "Marked on an earlier version of the cell") +
            (warn ? "; check before merging two finished cells." : "."));
    return tag;
  }

  private makeSynapseLine(candidate: TwigCandidate): HTMLElement | undefined {
    const wide = candidate.synapses_wide ?? candidate.synapses_context;
    const total = candidate.cand_synapses_total;
    if (wide == null && total == null) return undefined;

    const el = document.createElement("div");
    el.classList.add("neuroglancer-twig-capture-meta");
    el.classList.add("neuroglancer-twig-capture-syn");
    const bits: string[] = [];
    if (total != null) bits.push(`orphan total ${total}`);
    if (wide != null)
      bits.push(
        `wide T ${wide.target_pre}/${wide.target_post}` +
          ` O ${wide.cand_pre}/${wide.cand_post}`,
      );
    el.textContent = "syn  " + bits.join("  \u00b7  ");

    // The box in um, read from the run rather than hardcoded: it is a config
    // value (filtering.synapse_count_box_nm) and is expected to widen.
    const box = this.active?.synapse_box_wide_nm;
    const boxText = box
      ? `${(box[0] / 1000).toFixed(1)} \u00d7 ${(box[1] / 1000).toFixed(1)} ` +
        `\u00d7 ${(box[2] / 1000).toFixed(1)} \u00b5m`
      : "a fixed box";

    const lines: string[] = [];
    if (total != null) {
      lines.push(
        `orphan total ${total}: every synapse on the whole candidate.`,
      );
    }
    if (wide != null) {
      lines.push(
        `wide: synapses within ${boxText} around the contact, as pre/post ` +
          "for this neuron (T) and the candidate (O).",
      );
    }
    el.title = lines.join("\n");
    return el;
  }
}
