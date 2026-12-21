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
 * Twig Splitter: the part that must outlive the tab.
 *
 * Neuroglancer builds a tab lazily and disposes it whenever the panel hides.
 * A reviewer may well confirm a cut while another tab is showing, so the
 * things a finished cut depends on live here, on the LAYER:
 *
 *   - the ARMED site: the one whose points this session put into graphene's
 *     multicut tool;
 *   - the listener for finished multicuts, which records split_executed;
 *   - the verdict cache and the writer, with its refusals;
 *   - today's roots of the open file's supervoxels.
 *
 * Nothing here is in the link. See twig_capture_inference/SPLITTER.md.
 *
 * IT EDITS THE SEGMENTATION in two places only, both on a button press: the
 * Split button submits the points it placed through graphene's own multicut
 * code (submitArmed), and Undo cut undoes the newest cut (undoLastCut). A row
 * click only fills and opens the multicut tool. What it writes besides is
 * verdict rows in CAVE, after the checks in splitWriteRefusal.
 */

import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import {
  DecisionStore,
  decisionsAllowed,
} from "#src/layer/segmentation/twig_capture_decisions.js";
import type { ProofreadMark } from "#src/layer/segmentation/twig_capture_proofread.js";
import {
  fetchProofread,
  proofreadTables,
} from "#src/layer/segmentation/twig_capture_proofread.js";
import { datasetForUrls } from "#src/layer/segmentation/twig_inference/datasets.js";
import { parseSubgraph } from "#src/layer/segmentation/twig_inference/split/graph_requests.js";
import type { GraphEdges } from "#src/layer/segmentation/twig_inference/split/region_graph.js";
import {
  caveServer,
  showOnly,
  sourceUrls,
} from "#src/layer/segmentation/twig_layer.js";
import { runPool } from "#src/layer/segmentation/twig_pool.js";
import type {
  SplitDecision,
  SplitFound,
  SplitVerdict,
} from "#src/layer/segmentation/twig_splitter_decisions.js";
import {
  FOUND_SEPARATED,
  executedSplitKeys,
  fetchSplitRows,
  foldSplitRows,
  laterSplitDecision,
  postSplitDecision,
  splitKey,
  splitWriteRefusal,
} from "#src/layer/segmentation/twig_splitter_decisions.js";
import type {
  PlannedPoint,
  SplitOutcome,
  ArmedSite,
  MulticutCompletionLike,
  MulticutPoint,
  MulticutStateLike,
  SplitterConnection,
  SplitterGraph,
} from "#src/layer/segmentation/twig_splitter_prefill.js";
import {
  listedSupervoxels,
  widenPlan,
  applyPrefill,
  completionConcerns,
  holdsPrefill,
  isLeftoverPrefill,
  multicutInUse,
  planPrefill,
  siteSupervoxels,
  splitOutcome,
} from "#src/layer/segmentation/twig_splitter_prefill.js";
import type {
  SplitResult,
  SplitSite,
} from "#src/layer/segmentation/twig_splitter_result.js";
import {
  siteBounds,
  wholeSides,
} from "#src/layer/segmentation/twig_splitter_sides.js";
import { StatusMessage } from "#src/status.js";
import { restoreTool } from "#src/ui/tool.js";
import { RefCounted } from "#src/util/disposable.js";
import { NullarySignal } from "#src/util/signal.js";

/** graphene's multicut tool, by the id it is registered under. */
const MULTICUT_TOOL_ID = "grapheneMulticutSegments";

/** Chunkedgraph lookups in flight at once. */
const LOOKUPS_AT_ONCE = 8;

/** Say so when the server has not answered a cut in this long. */
const SLOW_EDIT_MS = 8000;
/** Give up on a cut the server has not answered in this long. */
const EDIT_TIMEOUT_MS = 90000;
/** When to look at the graph again after a cut nobody answered. */
const RECHECK_MS = [15000, 30000, 60000, 120000];
const UNCERTAIN_TEXT =
  "the server did not answer this cut, so it is not known whether it was " +
  "made. It is checked for the next few minutes; nothing can be cut or " +
  "recorded for this suggestion until then.";

/** A point as it stands in the tool, to be placed again. */
function toPlanned(p: MulticutPoint): PlannedPoint {
  return { sv: p.segmentId, position: p.position };
}

/** The server's refusal of a cut that takes off labelled points only. */
function isIsolatingCut(error: unknown): boolean {
  return (
    error instanceof Error &&
    /^\[400\] .*cut off only the labeled points/.test(error.message)
  );
}

/** Did the server answer, with an error? withErrorMessageHTTP's form. */
function answered(error: unknown): boolean {
  return error instanceof Error && /^\[4\d\d\] /.test(error.message);
}

/** A cut made in this layer; site is the suggestion it was submitted for. */
interface CutMade {
  op: string | undefined;
  result?: SplitResult;
  site?: SplitSite;
  /** It put the two sides of the site on different roots. */
  separated: boolean;
}

/** What a finished multicut did to the armed site; "other": not about it. */
export type CutOutcome = SplitOutcome["kind"] | "other";

/** The verdict cache is refetched on opening a file once it is this old. */
const DECISIONS_MAX_AGE_MS = 30_000;

/** What arming a site came to. */
export type ArmOutcome =
  /** The multicut tool holds the site's points and is open. */
  | "armed"
  /** The two sides are already on different roots; nothing was placed. */
  | "separated"
  /** No graphene graph on this layer: the row only navigates. */
  | "no-graph"
  /** The layer shows an older state, where the tool refuses to edit. */
  | "old-state"
  /** A multicut that is not this session's is in progress. */
  | "busy"
  /** A root could not be looked up, or the layer's scale is unknown. */
  | "failed"
  /** A later click took over while this one was still looking things up. */
  | "superseded";

/**
 * What a page sweep came to: it ran to the end, the tab moved on (or the
 * session went away), or a lookup failed and the rest were not asked.
 */
export type SweepOutcome = "done" | "stopped" | "failed";

/** What recording a site found already separated came to. */
export type FoundOutcome =
  /** One split_executed row with found=separated was written. */
  | "recorded"
  /** The site already has a split_executed row; nothing was written. */
  | "already-recorded"
  /** The two sides are one cell again; nothing was written. */
  | "joined"
  /** Refused, or a read, a lookup or the post failed; nothing was written. */
  | "not-recorded";

interface Armed extends ArmedSite {
  result: SplitResult;
  target: SplitSite;
  /** The point objects placed in the multicut state: see holdsPrefill. */
  placed: Set<MulticutPoint>;
}

/** What a row shows about its site, beyond what the file says. */
export interface SiteStatus {
  verdict: SplitDecision | undefined;
  /**
   * The site has a split_executed row, the latest or an earlier one. A
   * site found already separated can then not be recorded again.
   */
  splitRecorded: boolean;
  /** A post for this site is in flight, or the checks before one. */
  posting: boolean;
  /** The two sides are on different roots today. */
  separated: { rootA: bigint; rootB: bigint } | undefined;
  /**
   * Both sides were looked up and are on ONE root today. With a latest
   * verdict of split_executed this is a cut that was undone (or merged
   * back): the site can be judged, and cut, again.
   */
  joined: boolean;
  /** A cut was made from this pane and its record did not go through. */
  unrecorded: boolean;
  armed: boolean;
}

/** What one press of Split came to. */
export type SplitPress =
  | ArmOutcome
  | "recorded"
  | "not-recorded"
  /** The cut was made and separated the two sides. */
  | "submitted"
  /** A cut was made, but not this one. */
  | "elsewhere"
  | "not-submitted";

export class TwigSplitterSession extends RefCounted {
  /** Something a row shows has changed: a verdict, a root, the armed site. */
  changed = new NullarySignal();

  private armed: Armed | undefined;
  /** Bumped by every arm(); an older one stops when it sees a newer. */
  private clicks = 0;
  private unbind: (() => unknown) | undefined;
  /** Whether the armed site's points were in the tool at the last look. */
  private shownArmed = false;
  /**
   * The pre-fill was to be cleared while a submitted multicut was still
   * waiting for the server. Done once the submit is over: see clearPrefill.
   */
  private clearAfterSubmit = false;

  private decisionStore: DecisionStore | undefined;
  /** Server and datastack the cached verdicts belong to. */
  private decisionsFor = "";
  private decisions = new Map<string, SplitDecision>();
  private decisionsAt = 0;
  private decisionsLoading: Promise<boolean> | undefined;
  /**
   * The sites with a split_executed row at the last read, latest or not:
   * see executedSplitKeys.
   */
  private executed = new Set<string>();
  /** The sites this session posted split_executed for. Never dropped. */
  private ownExecuted = new Set<string>();
  /** This session's own posts, with when each was made (local clock). */
  private ownPosts: { at: number; row: SplitDecision }[] = [];
  private posting = new Set<string>();
  /** Cuts made from this pane in this session, oldest first: what Undo undoes. */
  private cutsMade: CutMade[] = [];
  /** The follow-up of the last finished multicut, for whoever submitted it. */
  private completing: Promise<CutOutcome> | undefined;
  /**
   * Sites whose cut was submitted and whose result is not known yet. Nothing
   * is submitted or recorded for them until the graph has been read again.
   */
  private uncertain = new Set<string>();
  private undoing = false;
  /** Sites whose "found already separated" record is being checked. */
  private recording = new Set<string>();
  /**
   * Cuts made from this pane whose split_executed row is still to be
   * written: the post failed, or the roots could not be looked up after
   * the cut. Kept with the operation id, which cannot be recovered later;
   * the row's Record split button retries from here.
   *
   * `unchecked` is set when the lookups after the cut failed, so it is not
   * yet known that the cut separated the site's two sides. It holds the
   * roots the cut made; split() looks the sides up again and posts only if
   * both are on those roots.
   */
  private unrecorded = new Map<
    string,
    { cell: string; op?: string; unchecked?: readonly bigint[] }
  >();
  /** One post at a time per site: the post in flight, or the queue's end. */
  private postQueue = new Map<string, Promise<unknown>>();
  /**
   * Bumped by every finished multicut, as it is reported. A root looked up
   * before that may be from before the cut: recordVerdict looks again.
   */
  private cuts = 0;

  /** Today's root per supervoxel, for one result file at a time. */
  private rootsFile = "";
  private roots = new Map<string, bigint>();
  /**
   * Bumped whenever the roots are dropped (another file, a reload, a cut).
   * The tab sweeps a page once per epoch, so a lookup that keeps failing
   * cannot make it sweep for ever.
   */
  rootsEpoch = 0;

  /**
   * The result the tab last opened, parsed. Kept so that a tab rebuilt after
   * the panel was hidden shows it at once instead of fetching it again.
   */
  opened: SplitResult | undefined;

  private proofreadFor = "";
  private proofread = new Map<string, ProofreadMark>();
  private proofreadAsked = new Set<string>();
  private proofreadFailed = false;

  constructor(
    public layer: SegmentationUserLayer,
    /** Tell the reviewer something. Replaceable so tests can listen. */
    private notify: (text: string, ms: number) => void = (text, ms) => {
      StatusMessage.showTemporaryMessage(`Twig Splitter: ${text}`, ms);
    },
  ) {
    super();
    // The graph connection comes and goes with the data source, and the
    // completion signal lives on its state: follow it. Only graphConnection
    // is touched here, because the layer is still being constructed.
    this.registerDisposer(layer.graphConnection.changed.add(() => this.bind()));
    // A merge made in Twig Capture retires roots looked up here.
    const edits = layer.twigEdits;
    if (edits !== undefined) {
      this.registerDisposer(
        edits.add((edit) => {
          if (edit.by === "splitter") return;
          this.forgetRoots();
          this.changed.dispatch();
        }),
      );
    }
    this.registerDisposer(() => this.unbind?.());
    this.bind();
  }

  // ---- the layer's graph ---------------------------------------------------

  private graph(): SplitterGraph | undefined {
    return this.layer.displayState?.segmentationGroupState.value.graph.value as
      | SplitterGraph
      | undefined;
  }

  private connection(): SplitterConnection | undefined {
    return this.layer.graphConnection.value as SplitterConnection | undefined;
  }

  private multicutState(): MulticutStateLike | undefined {
    return (
      this.connection()?.state?.multicutState ??
      this.graph()?.state?.multicutState
    );
  }

  private bind() {
    this.unbind?.();
    this.unbind = undefined;
    const signal = this.connection()?.state?.multicutCompleted;
    if (signal === undefined) return;
    const unbindCompleted = signal.add((completion) => {
      // Dispatched from inside the tool's own submit. Nothing thrown here
      // may reach it: the cut has already been made.
      this.completing = this.onCompleted(completion).catch((e) => {
        this.notify(`could not follow up a finished multicut: ${e}`, 7000);
        return "unknown" as const;
      });
    });
    // The tool's Clear button empties the points without telling anyone
    // else. Rows then must stop saying "in multicut", so watch for that.
    // ONLY to redraw: the armed site itself is kept, because the tool also
    // empties the state just before it reports a finished cut, and that
    // report must still find the site it belongs to.
    const unbindChanged = this.multicutState()?.changed?.add(() => {
      const shown = this.armedShown();
      if (shown === this.shownArmed) return;
      this.shownArmed = shown;
      this.changed.dispatch();
    });
    // A clear that was put off while a submit was in flight. The flag drops
    // AFTER the completion has been dispatched, so a cut that succeeded has
    // already taken the armed site by now and this finds nothing to do; it
    // acts when the submit failed, or was about something else.
    const submitting = this.connection()?.state?.multicutSubmitting;
    const unbindSubmitting = submitting?.changed.add(() => {
      if (submitting.value || !this.clearAfterSubmit) return;
      this.clearPrefill();
      this.changed.dispatch();
    });
    this.unbind = () => {
      unbindCompleted();
      unbindChanged?.();
      unbindSubmitting?.();
    };
  }

  /**
   * Is a submitted multicut waiting for the server? The points in the tool
   * are then the ones its completion will be about: this session neither
   * replaces nor clears them, and keeps the armed site they belong to.
   */
  private submitting(): boolean {
    return this.connection()?.state?.multicutSubmitting?.value === true;
  }

  /** Are the armed site's points in the multicut tool right now? */
  private armedShown(): boolean {
    const state = this.multicutState();
    return state !== undefined && this.ownsPrefill(state);
  }

  /** Is there a graph to resolve roots with? Without one rows only navigate. */
  hasGraph(): boolean {
    return this.graph()?.getRoot !== undefined;
  }

  /**
   * Today's root of a supervoxel; undefined when it cannot be read.
   *
   * QUIETLY: graphene's own getRoot puts up a status message per call and
   * leaves a sticky error behind when the server refuses, which is right
   * for one lookup the user asked for and not for a page of them made
   * unasked. Its quiet form is used where the graph has one.
   */
  private async rootOf(sv: string): Promise<bigint | undefined> {
    const graph = this.graph();
    if (graph?.getRoot === undefined) return undefined;
    try {
      return graph.getRootQuiet !== undefined
        ? await graph.getRootQuiet(BigInt(sv))
        : await graph.getRoot(BigInt(sv));
    } catch {
      return undefined;
    }
  }

  // ---- decisions: who may write, the store, the cache --------------------

  /** The CAVE datastack of this LAYER, never taken from a result file. */
  layerDatastack(): string | undefined {
    return datasetForUrls(sourceUrls(this.layer))?.datastack;
  }

  /**
   * Was this file written for another datastack than the layer's, or does it
   * not say which it was written for? Its supervoxel ids then mean nothing
   * in this layer's graph, or worse, name unrelated cells (datastacks on one
   * CAVE server build their ids the same way, so an id of one can resolve
   * in another): no root is looked up and nothing is pre-filled from it.
   */
  foreign(result: SplitResult): boolean {
    return this.foreignReason(result) !== undefined;
  }

  /** Why the file is treated as foreign, for the reviewer; else undefined. */
  foreignReason(result: SplitResult): string | undefined {
    if (result.dataset === undefined) {
      return "this result names no dataset, so it cannot be matched to the layer";
    }
    const datastack = this.layerDatastack();
    if (datastack !== undefined && result.dataset !== datastack) {
      return `this result is for ${result.dataset}, but the layer is ${datastack}`;
    }
    return undefined;
  }

  /** May verdicts be recorded for this layer at all? */
  decisionsAllowed(): boolean {
    return decisionsAllowed(sourceUrls(this.layer));
  }

  /** Why a verdict on this file cannot be written; undefined when it can. */
  refusal(result: SplitResult): string | undefined {
    return splitWriteRefusal({
      urls: sourceUrls(this.layer),
      server: caveServer(this.layer),
      layerDatastack: this.layerDatastack(),
      fileDataset: result.dataset,
    });
  }

  /** The store for the layer's server and datastack; one, cached. */
  private store(): DecisionStore | undefined {
    const server = caveServer(this.layer);
    const datastack = this.layerDatastack();
    if (server === undefined || datastack === undefined) return undefined;
    if (
      this.decisionStore === undefined ||
      this.decisionStore.server !== server ||
      this.decisionStore.datastack !== datastack
    ) {
      this.decisionStore = this.makeStore(server, datastack);
    }
    const key = `${server}|${datastack}`;
    if (key !== this.decisionsFor) {
      this.decisionsFor = key;
      this.decisions = new Map();
      this.decisionsAt = 0;
      this.decisionsLoading = undefined;
      this.executed = new Set();
      this.ownExecuted = new Set();
      this.ownPosts = [];
    }
    return this.decisionStore;
  }

  /** Separate so a test can hand in a store that talks to nothing. */
  protected makeStore(server: string, datastack: string): DecisionStore {
    return new DecisionStore(server, datastack);
  }

  /**
   * Read every split verdict of the datastack: ONE query, whatever the
   * number of sites or files. Cached; refetched when older than 30 s, or
   * when forced by the reload button.
   */
  async loadDecisions(force = false): Promise<void> {
    await this.readDecisions(force);
  }

  /**
   * loadDecisions, saying whether the cache now holds what CAVE answered
   * (or, unforced, is still young enough). False when decisions are not
   * allowed, the read failed, or the layer changed datastack meanwhile.
   */
  private async readDecisions(force: boolean): Promise<boolean> {
    if (!this.decisionsAllowed()) return false;
    const store = this.store();
    if (store === undefined) return false;
    if (!force && Date.now() - this.decisionsAt < DECISIONS_MAX_AGE_MS) {
      return true;
    }
    if (this.decisionsLoading !== undefined) return this.decisionsLoading;
    const key = this.decisionsFor;
    const started = Date.now();
    const loading = (async () => {
      try {
        const rows = await fetchSplitRows(store);
        if (this.decisionsFor !== key || this.wasDisposed) return false;
        const found = foldSplitRows(rows);
        // A verdict posted while the query was in flight may not be in its
        // answer. Fold those back in; older ones are in the answer already.
        this.ownPosts = this.ownPosts.filter((p) => p.at >= started);
        for (const { row } of this.ownPosts) {
          const k = splitKey(row.src, row.site);
          found.set(k, laterSplitDecision(found.get(k), row));
        }
        this.decisions = found;
        this.executed = executedSplitKeys(rows);
        this.decisionsAt = Date.now();
        this.changed.dispatch();
        return true;
      } catch (e) {
        // Reported, never fatal: the table is a record of review, not a
        // prerequisite for looking at sites.
        this.notify(`could not read decisions: ${e}`, 5000);
        return false;
      }
    })();
    this.decisionsLoading = loading;
    try {
      return await loading;
    } finally {
      if (this.decisionsLoading === loading) this.decisionsLoading = undefined;
    }
  }

  /**
   * Read the verdicts again, now: a read that started after this call, not
   * the cache and not a read that was already on its way. What a record of
   * a site found already separated is checked against.
   */
  private async freshDecisions(): Promise<boolean> {
    while (this.decisionsLoading !== undefined) await this.decisionsLoading;
    return this.readDecisions(true);
  }

  /** Does the site have a split_executed row, as far as this session knows? */
  private hasExecuted(key: string): boolean {
    return (
      this.executed.has(key) ||
      this.ownExecuted.has(key) ||
      this.decisions.get(key)?.tag === "split_executed"
    );
  }

  /** The latest verdict on a site, if any. */
  verdict(src: string, site: string): SplitDecision | undefined {
    return this.decisions.get(splitKey(src, site));
  }

  status(result: SplitResult, site: SplitSite): SiteStatus {
    const key = splitKey(result.src, site.id);
    return {
      verdict: this.decisions.get(key),
      splitRecorded: this.hasExecuted(key),
      posting:
        this.posting.has(key) ||
        this.recording.has(key) ||
        this.uncertain.has(key),
      separated: this.separation(result, site),
      joined: this.joined(result, site),
      unrecorded: this.unrecorded.has(key),
      armed:
        this.armed !== undefined &&
        this.armed.src === result.src &&
        this.armed.site === site.id &&
        this.armedShown(),
    };
  }

  // ---- today's roots -------------------------------------------------------

  private useFile(name: string) {
    if (this.rootsFile === name) return;
    this.rootsFile = name;
    this.roots = new Map();
    this.rootsEpoch++;
  }

  /**
   * A file was opened in the tab. A pre-fill for a site of another file is
   * cleared: its points sit in the layer state, travel in links and hold the
   * layer's time lock, and its row is no longer on screen.
   */
  fileOpened(result: SplitResult) {
    // An arm() still looking roots up for a site of the file shown before
    // must not place its points now: that row is no longer on screen.
    if (this.opened?.name !== result.name) this.clicks++;
    this.opened = result;
    this.useFile(result.name);
    if (this.armed !== undefined && this.armed.result.name !== result.name) {
      this.clearPrefill();
      this.changed.dispatch();
    }
  }

  /**
   * Stop an arm() that is still looking roots up: it places nothing when
   * its lookups return. For the moment the reviewer asks for another file,
   * which is before that file has arrived (fileOpened comes too late: the
   * lookups of a row clicked just before can return during the fetch).
   */
  cancelPendingArm() {
    this.clicks++;
  }

  /** The tab no longer shows any file (it connected to another catalog). */
  fileClosed() {
    // As in fileOpened: a pending arm() is for a file no longer shown.
    this.clicks++;
    this.opened = undefined;
    this.useFile("");
    if (this.armed !== undefined) {
      this.clearPrefill();
      this.changed.dispatch();
    }
  }

  /** Forget the open file's roots, so the next sweep looks them up again. */
  forgetRoots() {
    this.roots = new Map();
    this.rootsEpoch++;
  }

  private separation(
    result: SplitResult,
    site: SplitSite,
  ): { rootA: bigint; rootB: bigint } | undefined {
    if (this.rootsFile !== result.name) return undefined;
    const rootA = this.roots.get(site.side_a.point.supervoxel_id);
    const rootB = this.roots.get(site.side_b.point.supervoxel_id);
    if (rootA === undefined || rootB === undefined || rootA === rootB) {
      return undefined;
    }
    return { rootA, rootB };
  }

  /** Both sides looked up, and on one root today. */
  private joined(result: SplitResult, site: SplitSite): boolean {
    if (this.rootsFile !== result.name) return false;
    const rootA = this.roots.get(site.side_a.point.supervoxel_id);
    return (
      rootA !== undefined &&
      rootA === this.roots.get(site.side_b.point.supervoxel_id)
    );
  }

  /**
   * The neuron's root today: the root most of the file's resolved points
   * are on. Never the file's root_id, which goes out of date with any edit.
   */
  neuronRoot(result: SplitResult): string | undefined {
    if (this.rootsFile !== result.name || this.roots.size === 0) {
      return undefined;
    }
    const counts = new Map<bigint, number>();
    let best: bigint | undefined;
    for (const root of this.roots.values()) {
      const n = (counts.get(root) ?? 0) + 1;
      counts.set(root, n);
      if (best === undefined || n > counts.get(best)!) best = root;
    }
    return best === undefined ? undefined : String(best);
  }

  /**
   * Resolve the representative supervoxels of `sites` (the rows of one
   * page) to today's roots, eight at a time, so rows already separated can
   * say so. Supervoxels already resolved are skipped.
   *
   * `current` is asked before each lookup; the sweep stops when it turns
   * false (another file or page). It also stops at the first lookup that
   * fails: a server that is down or refusing would otherwise be asked up to
   * 200 times, unasked. The lookups already on their way (at most eight)
   * are let finish. The caller re-renders once after "done"; `progress` is
   * for patching one line.
   */
  async sweep(
    result: SplitResult,
    sites: readonly SplitSite[],
    current: () => boolean,
    progress?: (done: number, total: number) => void,
  ): Promise<SweepOutcome> {
    if (!this.hasGraph() || this.foreign(result)) return "stopped";
    this.useFile(result.name);
    const roots = this.roots;
    const wanted = new Set<string>();
    for (const s of sites) {
      for (const sv of [
        s.side_a.point.supervoxel_id,
        s.side_b.point.supervoxel_id,
      ]) {
        if (!roots.has(sv)) wanted.add(sv);
      }
    }
    const list = [...wanted];
    let done = 0;
    let failed = false;
    await runPool(list, LOOKUPS_AT_ONCE, async (sv) => {
      if (failed || !current() || this.wasDisposed) return;
      const root = await this.rootOf(sv);
      if (root === undefined) {
        failed = true;
        return;
      }
      // Into the map this sweep started with: if the file changed meanwhile
      // that map has been dropped, and the answer with it.
      roots.set(sv, root);
      progress?.(++done, list.length);
    });
    if (!current() || this.wasDisposed) return "stopped";
    return failed ? "failed" : "done";
  }

  // ---- proofread label of the neuron ---------------------------------------

  /**
   * The proofread mark of one root, or undefined when there is none to show
   * yet: the dataset has no proofreading table, or the answer has not
   * arrived (`changed` fires when it does). One query per root asked.
   */
  proofreadMark(root: string): ProofreadMark | undefined {
    const datastack = this.layerDatastack();
    if (datastack === undefined || proofreadTables(datastack).length === 0) {
      return undefined;
    }
    if (this.proofreadFor !== datastack) {
      // Another datastack: its marks, and a failure, are not this one's.
      this.proofreadFor = datastack;
      this.proofread = new Map();
      this.proofreadAsked = new Set();
      this.proofreadFailed = false;
    }
    if (this.proofreadFailed) return undefined;
    const mark = this.proofread.get(root);
    if (mark !== undefined || this.proofreadAsked.has(root)) return mark;
    const store = this.store();
    if (store === undefined) return undefined;
    this.proofreadAsked.add(root);
    fetchProofread(store, datastack, [root])
      .then((marks) => {
        if (this.proofreadFor !== datastack || this.wasDisposed) return;
        for (const [r, m] of marks) this.proofread.set(r, m);
        this.changed.dispatch();
      })
      .catch(() => {
        if (this.proofreadFor !== datastack) return;
        // Once: a missing login would otherwise retry on every render. The
        // label is context, so its absence is not worth a toast. Until the
        // reviewer reloads: see retryProofread.
        this.proofreadFailed = true;
        this.proofreadAsked.delete(root);
      });
    return undefined;
  }

  /**
   * Ask for proofread marks again after a failed query (the reload button).
   * One failure otherwise silences the label for the life of the layer,
   * and the usual cause, a login that had run out, is one a reviewer fixes.
   */
  retryProofread() {
    this.proofreadFailed = false;
  }

  // ---- arming: pre-fill the multicut tool ------------------------------------

  /** Is the site armed, with its points still in the multicut tool? */
  private ownsPrefill(state: MulticutStateLike): boolean {
    return holdsPrefill(state, this.armed?.placed);
  }

  /** Does the multicut tool hold points that are not a suggestion's? */
  private othersMulticut(result: SplitResult): boolean {
    const state = this.multicutState();
    return (
      state !== undefined &&
      multicutInUse(state) &&
      !this.ownsPrefill(state) &&
      !isLeftoverPrefill(state, result.sites)
    );
  }

  /** Empty the multicut tool, whoever placed the points. */
  clearPoints() {
    const state = this.multicutState();
    if (state === undefined || this.submitting()) return;
    this.armed = undefined;
    this.clearAfterSubmit = false;
    state.reset();
    this.closeMulticutTool();
    this.changed.dispatch();
  }

  /**
   * Drop the armed site, removing its points from the multicut tool if they
   * are still this session's own. Points a reviewer placed are never wiped.
   *
   * NOT while a submitted multicut waits for the server. Its completion
   * reads the tool's state and must find the armed site to record the cut
   * under, with the operation id that nothing can recover later. The clear
   * is put off until the submit is over (see bind).
   */
  clearPrefill() {
    if (this.armed !== undefined && this.submitting()) {
      this.clearAfterSubmit = true;
      return;
    }
    this.clearAfterSubmit = false;
    const state = this.multicutState();
    if (state !== undefined && this.ownsPrefill(state)) state.reset();
    this.armed = undefined;
  }

  /**
   * Arm a site: resolve today's roots, and if its two sides are still one
   * cell, show that cell, put side A (red) and side B (blue) into the
   * multicut tool and open the tool. The reviewer then looks, adjusts the
   * points if they wish, and submits the cut there.
   *
   * Every awaited step re-checks that no later click has taken over.
   */
  async arm(result: SplitResult, site: SplitSite): Promise<ArmOutcome> {
    const click = ++this.clicks;
    const superseded = () => click !== this.clicks || this.wasDisposed;
    const graph = this.graph();
    const state = this.multicutState();
    if (graph?.getRoot === undefined || state === undefined) return "no-graph";
    const foreign = this.foreignReason(result);
    if (foreign !== undefined) {
      this.notify(`${foreign}; nothing was placed.`, 6000);
      return "failed";
    }
    if (this.connection()?.segmentsState?.timestamp?.value !== undefined) {
      this.notify(
        "the segmentation is shown at an older state, where it cannot be " +
          "edited. Set the layer's time back to now to split.",
        6000,
      );
      return "old-state";
    }
    // A submitted cut waiting for the server comes first: its points look
    // like this session's own pre-fill, and replacing them now would hand
    // its completion to the wrong site.
    const busy = (): string | undefined =>
      this.submitting()
        ? "a multicut is being submitted. Wait for the server's answer; " +
          "nothing was placed."
        : this.othersMulticut(result)
          ? "the multicut tool already holds points. Press Clear points " +
            "above the list to drop them."
          : undefined;
    const busyAtClick = busy();
    if (busyAtClick !== undefined) {
      this.notify(busyAtClick, 6000);
      return "busy";
    }

    // Today's roots, always asked afresh at click time: this is what the
    // correctness of the pre-fill rests on. The two representative points
    // first; the extra points only if those two are still one cell.
    const svs = siteSupervoxels(site);
    const roots = new Map<string, bigint>();
    const lookup = async (sv: string) => {
      const root = await this.rootOf(sv);
      if (root !== undefined) roots.set(sv, root);
    };
    await Promise.all(svs.slice(0, 2).map(lookup));
    if (superseded()) return "superseded";
    const rootA = roots.get(svs[0]);
    const rootB = roots.get(svs[1]);
    if (rootA !== undefined && rootA === rootB) {
      await runPool([...new Set(svs.slice(2))], LOOKUPS_AT_ONCE, lookup);
      if (superseded()) return "superseded";
    }
    // Fresh answers, so the row can say "already separated" straight away.
    this.useFile(result.name);
    for (const [sv, root] of roots) this.roots.set(sv, root);

    const plan = planPrefill(
      site,
      roots,
      this.connection()?.annotationToNanometers?.(),
    );
    if (plan.kind === "unresolved") {
      this.notify(
        "could not look up this site's supervoxels in the chunkedgraph; " +
          "nothing was placed.",
        6000,
      );
      return "failed";
    }
    if (plan.kind === "no-scale") {
      this.notify(
        "could not read the graph layer's voxel size, so points cannot be " +
          "placed.",
        6000,
      );
      return "failed";
    }
    // The reviewer may have started a multicut of their own, or submitted
    // the one in the tool, while the lookups were in flight.
    const busyNow = busy();
    if (busyNow !== undefined) {
      this.notify(busyNow, 6000);
      return "busy";
    }
    if (plan.kind === "separated") {
      // Already two cells: nothing to cut. Show both, so the reviewer sees
      // what the cut left, and let the row say so.
      this.clearPrefill();
      showOnly(this.layer, [plan.rootA, plan.rootB]);
      this.changed.dispatch();
      this.notify(
        `the two sides are already separate cells (${plan.rootA} and ` +
          `${plan.rootB}); nothing to cut.`,
        6000,
      );
      return "separated";
    }

    // Order matters. The old pre-fill goes before the visible set changes
    // (graphene re-shows a hidden multicut focus segment), and the points go
    // in before the tool opens, so its display is built once.
    this.clearPrefill();
    state.reset();
    showOnly(this.layer, [plan.root]);
    const placed = applyPrefill(state, plan);
    this.armed = {
      src: result.src,
      site: site.id,
      root: plan.root,
      svA: BigInt(site.side_a.point.supervoxel_id),
      svB: BigInt(site.side_b.point.supervoxel_id),
      result,
      target: site,
      placed,
    };
    this.shownArmed = true;
    this.activateMulticutTool();
    this.changed.dispatch();
    return "armed";
  }

  /**
   * Open graphene's multicut tool for this layer, by id and never by key:
   * the default key C may be taken or unbound.
   *
   * The tool is a toggle, so activating it while it is active would CLOSE
   * it; hence the check first.
   */
  private activateMulticutTool() {
    const binder = this.layer.toolBinder;
    const { globalBinder } = binder;
    const active = globalBinder.activeTool_?.tool;
    if (
      active !== undefined &&
      active.context === this.layer &&
      active.toJSON() === MULTICUT_TOOL_ID
    ) {
      return;
    }
    const key = binder.jsonToKey.get(JSON.stringify(MULTICUT_TOOL_ID));
    if (key !== undefined && binder.get(key) !== undefined) {
      globalBinder.activate(key);
      return;
    }
    const tool = restoreTool(this.layer, MULTICUT_TOOL_ID);
    if (tool === undefined) {
      this.notify(
        "the multicut tool is not available on this layer. The points are " +
          "placed; open the tool from the Graph tab.",
        6000,
      );
      return;
    }
    globalBinder.activateDirect(tool);
  }

  // ---- undo ----------------------------------------------------------------

  /** The cut Undo would undo: the newest one, if its operation is known. */
  get lastCut(): { op: string; site: SplitSite | undefined } | undefined {
    const last = this.cutsMade.at(-1);
    return this.undoing || last?.op === undefined
      ? undefined
      : { op: last.op, site: last.site };
  }

  /**
   * Undo the last cut made in this layer, by its operation id. The server
   * makes a new edit, under the reviewer's name. A split_executed row stays in
   * the table (it records what was done); the site then reads "one cell again"
   * and can be ruled on again, and the latest ruling stands.
   */
  async undoLastCut(): Promise<boolean> {
    const last = this.cutsMade.at(-1);
    const server = this.graph()?.graphServer;
    if (last?.op === undefined || server === undefined || this.undoing) {
      return false;
    }
    if (this.submitting() || this.uncertain.size > 0) {
      this.notify(
        "a cut is still being submitted; undo once it is made.",
        5000,
      );
      return false;
    }
    const foreign =
      last.result === undefined ? undefined : this.foreignReason(last.result);
    if (foreign !== undefined) {
      this.notify(`${foreign}; nothing was undone.`, 6000);
      return false;
    }
    this.undoing = true;
    this.changed.dispatch();
    try {
      let failure: unknown;
      try {
        await server.undoOperation(
          last.op,
          AbortSignal.timeout(EDIT_TIMEOUT_MS),
        );
      } catch (e) {
        failure = e;
      }
      this.cuts++;
      // Whatever the reply, the graph may have changed under Twig Capture.
      this.layer.twigEdits?.dispatch({ by: "splitter", roots: [] });
      const { result, site } = last;
      // A cut that separated a site's sides can be read off the graph,
      // whatever the reply was. For any other cut the reply is all there is.
      let root: bigint | undefined;
      if (last.separated && site !== undefined) {
        const [rootA, rootB] = await this.sideRoots(site);
        if (rootA !== undefined && rootA === rootB) root = rootA;
      }
      const undone =
        root !== undefined || (failure === undefined && !last.separated);
      if (!undone) {
        this.notify(
          failure !== undefined
            ? `undo failed: ${failure}`
            : "the server accepted the undo, but the two sides are not one " +
                "cell now. Check the cell before going on.",
          9000,
        );
        // Accepted: it must not be sent a second time.
        if (failure === undefined) this.cutsMade.pop();
        return false;
      }
      this.cutsMade.pop();
      this.clearPrefill();
      this.forgetRoots();
      if (result !== undefined && site !== undefined) {
        // Nothing of an undone cut is left to record.
        this.unrecorded.delete(splitKey(result.src, site.id));
        if (root !== undefined) {
          this.keepRoots(result, site, root, root);
          showOnly(this.layer, [root]);
        }
      }
      this.notify(
        root !== undefined
          ? `undone: the two sides are one cell again (${root}). Rule on the ` +
              "suggestion again if it was wrong."
          : "undone. Press reload to see the cell as it is now.",
        7000,
      );
      return true;
    } finally {
      this.undoing = false;
      this.changed.dispatch();
    }
  }

  /** Close the multicut tool if it is this layer's active one. */
  private closeMulticutTool() {
    const { globalBinder } = this.layer.toolBinder;
    const active = globalBinder.activeTool_?.tool;
    if (
      active !== undefined &&
      active.context === this.layer &&
      active.toJSON() === MULTICUT_TOOL_ID
    ) {
      globalBinder.deactivate_();
    }
  }

  // ---- a multicut finished -------------------------------------------------

  private async onCompleted(
    completion: MulticutCompletionLike,
  ): Promise<CutOutcome> {
    // A root looked up before this moment may be from before the cut.
    this.cuts++;
    // The Twig Capture pane re-reads its rows: a contact may now be on the
    // cut-off piece.
    this.layer.twigEdits?.dispatch({
      by: "splitter",
      roots: [completion.oldRoot, ...completion.newRoots],
    });
    const armed = this.armed;
    // Every cut made here, at once and whatever it turns out to have done, so
    // that Undo never reaches past the newest one.
    const made: CutMade = {
      op: /^\d+$/.test(completion.operationId ?? "")
        ? completion.operationId
        : undefined,
      separated: false,
    };
    this.cutsMade.push(made);
    if (!completionConcerns(armed, completion)) {
      // Not the armed site's cut, but perhaps a cut of a cell the open
      // file's rows are on (made by hand in the tool): their roots are
      // then out of date, and so is "already separated" on every row.
      const touched = new Set([completion.oldRoot, ...completion.newRoots]);
      for (const root of this.roots.values()) {
        if (!touched.has(root)) continue;
        this.forgetRoots();
        this.changed.dispatch();
        break;
      }
      this.changed.dispatch();
      return "other";
    }
    made.result = armed.result;
    made.site = armed.target;
    // The tool has emptied the multicut state: nothing of ours is in it.
    this.armed = undefined;
    this.clearAfterSubmit = false;
    const { result, target: site } = armed;
    const [rootA, rootB] = await Promise.all([
      this.rootOf(site.side_a.point.supervoxel_id),
      this.rootOf(site.side_b.point.supervoxel_id),
    ]);
    // Every other site of the file may now be on a different root.
    if (this.rootsFile === result.name) {
      this.roots = new Map();
      this.rootsEpoch++;
      if (rootA !== undefined) {
        this.roots.set(site.side_a.point.supervoxel_id, rootA);
      }
      if (rootB !== undefined) {
        this.roots.set(site.side_b.point.supervoxel_id, rootB);
      }
    }
    const outcome = splitOutcome(armed, completion, rootA, rootB);
    const key = splitKey(result.src, site.id);
    // An operation id that is not a plain number cannot go into tag2.
    const op =
      completion.operationId !== undefined &&
      /^\d+$/.test(completion.operationId)
        ? completion.operationId
        : undefined;
    made.separated = outcome.kind === "executed";
    if (outcome.kind === "executed") {
      const refusal = this.refusal(result);
      if (refusal !== undefined) {
        this.notify(`the cut was made but not recorded: ${refusal}.`, 7000);
      } else {
        // Held BEFORE the post, so a failed post can be retried with the
        // operation id, which nothing can recover afterwards.
        this.unrecorded.set(key, { cell: String(outcome.cell), op });
        // Recorded at once, as the merge pane does after a merge: an
        // executed edit waiting for a second click is easily left unrecorded.
        const saved = await this.post(
          result,
          site,
          "split_executed",
          String(outcome.cell),
          op,
        );
        if (saved && op === undefined) {
          this.notify(
            "the split was recorded without an operation id: the server " +
              "returned none.",
            6000,
          );
        } else if (!saved) {
          this.notify(
            "the cut was made but its record was NOT saved. Press Record " +
              "split on the row to try again.",
            9000,
          );
        }
      }
    } else if (outcome.kind === "elsewhere") {
      this.notify(
        "that cut did not separate the two sides of the suggested site, so " +
          "nothing was recorded for it.",
        7000,
      );
    } else if (outcome.kind === "apart-before") {
      this.notify(
        "the two sides of the suggested site were already separate cells " +
          "before that cut (an edit this tab had not seen), so nothing was " +
          "recorded for it.",
        8000,
      );
    } else if (outcome.kind === "unknown") {
      // Whether this cut separated the two sides is not known yet. Its
      // operation id is kept all the same, with the roots it made: were it
      // dropped, the site would later be seen as "found already separated"
      // and a cut made from this pane recorded without its id. Record split
      // looks the sides up again (see split).
      const refusal = this.refusal(result);
      if (refusal !== undefined) {
        this.notify(`the cut was made but not recorded: ${refusal}.`, 7000);
      } else {
        this.unrecorded.set(key, {
          cell: String(completion.oldRoot),
          op,
          unchecked: [...completion.newRoots],
        });
        this.notify(
          "a cut was made, but the site's sides could not be looked up " +
            "afterwards, so it is NOT recorded yet. Press Record split on " +
            "the row to check again and record it.",
          9000,
        );
      }
    }
    this.changed.dispatch();
    return outcome.kind;
  }

  // ---- writing verdicts ----------------------------------------------------

  /**
   * Post one row. Refuses when decisions are not allowed for the layer or
   * the file belongs to another datastack. A missing CAVE token makes the
   * store throw: it never opens a login.
   *
   * One post at a time per site. While one is in flight a second
   * split_rejected / split_unsure is dropped (a double click), but a
   * split_executed WAITS for it and is then posted: it records an edit
   * that has been made, and written after the other row it is the latest,
   * which is what a site that was cut must read as.
   */
  private async post(
    result: SplitResult,
    site: SplitSite,
    verdict: SplitVerdict,
    cell: string,
    op?: string,
    found?: SplitFound,
  ): Promise<boolean> {
    const refusal = this.refusal(result);
    if (refusal !== undefined) {
      this.notify(`nothing was written: ${refusal}.`, 6000);
      return false;
    }
    const store = this.store();
    if (store === undefined) return false;
    const key = splitKey(result.src, site.id);
    if (this.postQueue.has(key)) {
      if (verdict !== "split_executed") return false;
      for (
        let ahead = this.postQueue.get(key);
        ahead !== undefined;
        ahead = this.postQueue.get(key)
      ) {
        await ahead;
      }
      // From the top: the layer may have changed datastack meanwhile.
      return this.post(result, site, verdict, cell, op, found);
    }
    const forStore = this.decisionsFor;
    const posting = (async () => {
      try {
        const row = await postSplitDecision(store, {
          src: result.src,
          site,
          verdict,
          cell,
          op,
          found,
        });
        if (verdict === "split_executed") this.unrecorded.delete(key);
        if (this.decisionsFor === forStore) {
          if (verdict === "split_executed") this.ownExecuted.add(key);
          this.ownPosts.push({ at: Date.now(), row });
          // The new row is the latest whatever the clocks say: the cached
          // one was read before it was written.
          this.decisions.set(key, row);
        }
        return true;
      } catch (e) {
        this.notify(`decision NOT saved: ${e}`, 7000);
        return false;
      }
    })();
    this.postQueue.set(key, posting);
    this.posting.add(key);
    this.changed.dispatch();
    try {
      return await posting;
    } finally {
      this.postQueue.delete(key);
      this.posting.delete(key);
      this.changed.dispatch();
    }
  }

  /** Is this site's own cut waiting for the server's answer? */
  private submittingSite(result: SplitResult, site: SplitSite): boolean {
    return (
      this.submitting() &&
      this.armed !== undefined &&
      this.armed.src === result.src &&
      this.armed.site === site.id
    );
  }

  /**
   * Record "Not a split" or "Unsure". Writes one row and changes nothing in
   * the segmentation. `cell=` is the root of both sides today.
   *
   * ONLY FOR A SITE THAT IS UNCUT TODAY, checked here and not left to the
   * disabled button, which is drawn from a sweep and a verdict cache that
   * may both be out of date. A split_rejected row written after the cut
   * would replace split_executed under latest-wins and read as a hard
   * negative in training. "Uncut" is what the GRAPH says, asked afresh (two
   * lookups): nothing is written when the sides are on different roots.
   * Not what the verdict cache says: a site whose latest verdict is
   * split_executed and whose two sides are one cell again (the cut was
   * undone, or merged back) can be judged again.
   *
   * Nor is anything written while this session still has a cut of its own
   * to record for the site, or while the site's cut is being submitted;
   * both are asked again after the lookups. A multicut that finishes while
   * the lookups are in flight makes them be asked once more, since their
   * answers may be from before it.
   */
  async recordVerdict(
    result: SplitResult,
    site: SplitSite,
    verdict: "split_rejected" | "split_unsure",
  ): Promise<boolean> {
    const refusal = this.refusal(result);
    if (refusal !== undefined) {
      this.notify(`nothing was written: ${refusal}.`, 6000);
      return false;
    }
    const key = splitKey(result.src, site.id);
    const held = (): string | undefined =>
      this.unrecorded.has(key)
        ? "a cut made from this pane is still to be recorded for this " +
          "site; nothing was written. Press Record split on the row first."
        : this.submittingSite(result, site)
          ? "this site's cut is being submitted; nothing was written. " +
            "Wait for the server's answer."
          : this.uncertain.has(key)
            ? UNCERTAIN_TEXT
            : undefined;
    const heldAtClick = held();
    if (heldAtClick !== undefined) {
      this.notify(heldAtClick, 6000);
      return false;
    }
    const svA = site.side_a.point.supervoxel_id;
    const svB = site.side_b.point.supervoxel_id;
    let rootA: bigint | undefined;
    let rootB: bigint | undefined;
    for (let cuts = -1; cuts !== this.cuts; ) {
      cuts = this.cuts;
      [rootA, rootB] = await Promise.all([this.rootOf(svA), this.rootOf(svB)]);
    }
    if (this.rootsFile === result.name) {
      if (rootA !== undefined) this.roots.set(svA, rootA);
      if (rootB !== undefined) this.roots.set(svB, rootB);
    }
    if (rootA === undefined || rootB === undefined) {
      this.notify(
        "could not tell which cell this is today; nothing was written.",
        6000,
      );
      return false;
    }
    if (rootA !== rootB) {
      // The row now knows it too, and redraws as "already separated".
      this.changed.dispatch();
      this.notify(
        `the two sides are already separate cells (${rootA} and ${rootB}), ` +
          "so there is no split decision left to record; nothing was written.",
        7000,
      );
      return false;
    }
    // The reviewer may have submitted this site's cut during the lookups,
    // or a cut of it may have come back and still be waiting to be recorded.
    const heldNow = held();
    if (heldNow !== undefined) {
      this.changed.dispatch();
      this.notify(heldNow, 6000);
      return false;
    }
    const saved = await this.post(result, site, verdict, String(rootA));
    // The verdict is in: the pre-fill for this site has done its job. Not
    // if its cut was submitted meanwhile: clearPrefill puts that off.
    if (
      saved &&
      this.armed !== undefined &&
      this.armed.src === result.src &&
      this.armed.site === site.id
    ) {
      this.clearPrefill();
    }
    // The roots just read may have changed what the row shows.
    this.changed.dispatch();
    return saved;
  }

  /**
   * The Split button. One of two things:
   *
   *   1. a cut made from this pane that is still to be recorded: post it,
   *      with the cell and the operation id that were kept. If the roots
   *      could not be looked up after the cut, they are looked up now
   *      first, and the row is written only if both sides are on roots that
   *      cut made (the test splitOutcome applies straight after a cut);
   *   2. otherwise arm the site, as clicking the row does, and submit the cut.
   *
   * It cuts only points it placed itself, and it never records a split this
   * session did not see being made: the row written here is for a multicut
   * submitted from the tool while the site was armed, which is where its
   * operation id comes from. A site found already separated (cut before a
   * reload, or by someone else) is only shown by this: arm() shows its two
   * cells. Recording it is recordFound, on its own button.
   */
  async split(result: SplitResult, site: SplitSite): Promise<SplitPress> {
    const key = splitKey(result.src, site.id);
    if (this.uncertain.has(key)) {
      this.notify(UNCERTAIN_TEXT, 6000);
      return "not-submitted";
    }
    const kept = this.unrecorded.get(key);
    if (kept !== undefined) {
      // A second click while the first is still checking or posting.
      if (this.recording.has(key) || this.posting.has(key)) {
        return "not-recorded";
      }
      const ready =
        kept.unchecked !== undefined
          ? await this.checkKept(result, site)
          : await this.stillApart(result, site);
      if (!ready) return "not-recorded";
      return (await this.post(
        result,
        site,
        "split_executed",
        kept.cell,
        kept.op,
      ))
        ? "recorded"
        : "not-recorded";
    }
    if (!this.status(result, site).armed) {
      const outcome = await this.arm(result, site);
      if (outcome !== "armed") return outcome;
    }
    return this.submitArmed(result, site);
  }

  /**
   * Is a cut that could not be recorded still there? It may have been undone
   * since, and an undone cut must not be recorded.
   */
  private async stillApart(
    result: SplitResult,
    site: SplitSite,
  ): Promise<boolean> {
    const [rootA, rootB] = await this.sideRoots(site);
    if (rootA === undefined || rootB === undefined) {
      this.notify(
        "could not look up the two sides; nothing was recorded.",
        6000,
      );
      return false;
    }
    if (rootA !== rootB) return true;
    this.unrecorded.delete(splitKey(result.src, site.id));
    this.keepRoots(result, site, rootA, rootB);
    this.changed.dispatch();
    this.notify(
      "the two sides are one cell again, so there is no cut to record.",
      7000,
    );
    return false;
  }

  private sideRoots(
    site: SplitSite,
  ): Promise<[bigint | undefined, bigint | undefined]> {
    const [svA, svB] = siteSupervoxels(site);
    return Promise.all([this.rootOf(svA), this.rootOf(svB)]);
  }

  private keepRoots(
    result: SplitResult,
    site: SplitSite,
    rootA: bigint,
    rootB: bigint,
  ) {
    if (this.rootsFile !== result.name) return;
    const [svA, svB] = siteSupervoxels(site);
    this.roots.set(svA, rootA);
    this.roots.set(svB, rootB);
  }

  /**
   * Submit the multicut of the armed site, as the tool's Submit does: only
   * points this session placed, and one submit at a time. A failed submit
   * leaves them in the tool. The completion handler records the cut.
   */
  private async submitArmed(
    result: SplitResult,
    site: SplitSite,
  ): Promise<"submitted" | "elsewhere" | "not-submitted"> {
    const connection = this.connection();
    if (this.submitting()) {
      this.notify("this cut is already being submitted.", 4000);
      return "not-submitted";
    }
    const foreign = this.foreignReason(result);
    if (foreign !== undefined) {
      this.notify(`${foreign}; nothing was cut.`, 6000);
      return "not-submitted";
    }
    if (connection?.segmentsState?.timestamp?.value !== undefined) {
      this.notify(
        "the segmentation is shown at an older state, where it cannot be " +
          "edited. Set the layer's time back to now to split.",
        6000,
      );
      return "not-submitted";
    }
    const scale = connection?.annotationToNanometers?.();
    if (connection?.submitMulticut === undefined || scale === undefined) {
      this.notify("use Submit in the multicut tool to make this cut.", 6000);
      return "not-submitted";
    }
    // The request is retried silently while the server is busy, so a cut that
    // is never answered would hold the pane. As for a merge.
    let waiting: StatusMessage | undefined;
    const slow = setTimeout(() => {
      waiting = StatusMessage.showMessage(
        "Twig Splitter: the server has not answered this cut yet. It is " +
          `retried while the server is busy, for up to ${EDIT_TIMEOUT_MS / 1000} s.`,
      );
    }, SLOW_EDIT_MS);
    this.completing = undefined;
    let cut = false;
    try {
      const submit = () =>
        connection.submitMulticut!(
          scale,
          AbortSignal.timeout(EDIT_TIMEOUT_MS),
          true,
        );
      try {
        cut = await submit();
      } catch (e) {
        // Refused because the piece held labelled points only: label the whole
        // of both sides, once.
        if (!isIsolatingCut(e) || !(await this.labelWholeSides(result, site)))
          throw e;
        cut = await submit();
      }
    } catch (e) {
      await this.afterFailedSubmit(result, site, e);
    } finally {
      clearTimeout(slow);
      waiting?.dispose();
    }
    if (!cut) return "not-submitted";
    this.closeMulticutTool();
    // A cut was made. Whether it is THIS cut is the completion's to say.
    const outcome = await (this.completing as Promise<CutOutcome> | undefined);
    return outcome === "executed" ? "submitted" : "elsewhere";
  }

  /**
   * Put every supervoxel of the armed site's two sides into the multicut.
   * False when there is nothing to add, or the reviewer went elsewhere.
   */
  private async labelWholeSides(
    result: SplitResult,
    site: SplitSite,
  ): Promise<boolean> {
    const state = this.multicutState();
    const armed = this.armed;
    if (
      state === undefined ||
      armed === undefined ||
      !this.status(result, site).armed
    ) {
      return false;
    }
    const graph = this.graph();
    const scale = this.connection()?.annotationToNanometers?.();
    if (graph?.fetchGraph === undefined || scale === undefined) return false;
    let edges: GraphEdges;
    try {
      const bounds = siteBounds(site.center_nm, scale);
      const response = await graph.fetchGraph(
        `/node/${armed.root}/subgraph?int64_as_str=1&bounds=${bounds}`,
        { signal: AbortSignal.timeout(EDIT_TIMEOUT_MS) },
      );
      edges = parseSubgraph(await response.text());
    } catch {
      return false;
    }
    if (this.armed !== armed || !this.ownsPrefill(state)) return false;
    const placed = (points: Iterable<{ segmentId: bigint }>) =>
      [...points].map((p) => p.segmentId);
    const sides = wholeSides(
      edges,
      [
        ...placed(state.sinks),
        ...listedSupervoxels(site.side_a).map((sv) => BigInt(sv)),
      ],
      [
        ...placed(state.sources),
        ...listedSupervoxels(site.side_b).map((sv) => BigInt(sv)),
      ],
    );
    if (sides === undefined) return false;
    const plan = {
      kind: "prefill" as const,
      root: armed.root,
      dropped: 0,
      sinks: [...state.sinks].map(toPlanned),
      sources: [...state.sources].map(toPlanned),
    };
    const wide = widenPlan(plan, sides);
    if (
      wide.sinks.length + wide.sources.length <=
      plan.sinks.length + plan.sources.length
    ) {
      return false;
    }
    armed.placed = applyPrefill(state, wide);
    return true;
  }

  /**
   * No answer is not "no cut": giving up on the request does not stop the
   * server, and the reply of a cut that was made can be lost. A server that
   * answered with an error made none. Otherwise the result is unknown until
   * the graph has been read for a while.
   */
  private async afterFailedSubmit(
    result: SplitResult,
    site: SplitSite,
    error: unknown,
  ) {
    const key = splitKey(result.src, site.id);
    this.uncertain.add(key);
    const look = async (last: boolean): Promise<boolean> => {
      const [rootA, rootB] = await this.sideRoots(site);
      if (rootA === undefined || rootB === undefined) {
        if (!last) return false;
        this.uncertain.delete(key);
        this.notify(
          "could not find out whether the cut was made. Press reload and " +
            "look at the cell before ruling on it.",
          12000,
        );
        return true;
      }
      if (rootA !== rootB) {
        this.uncertain.delete(key);
        this.cuts++;
        // Made here, but without an operation id: Undo must not reach past it.
        this.cutsMade.push({ result, site, op: undefined, separated: true });
        this.keepRoots(result, site, rootA, rootB);
        if (this.armed?.src === result.src && this.armed.site === site.id) {
          this.clearPrefill();
        }
        this.notify(
          "the two sides ARE cut, but the server's reply was lost, so the " +
            "split is not recorded. Press Record split on the row.",
          12000,
        );
        return true;
      }
      if (!answered(error) && !last) return false;
      this.uncertain.delete(key);
      this.notify(`the split failed: ${error}`, 8000);
      return true;
    };
    const recheck = (left: readonly number[]) => {
      if (left.length === 0 || this.wasDisposed) return;
      setTimeout(() => {
        void look(left.length === 1).then((done) => {
          if (!done) recheck(left.slice(1));
          this.changed.dispatch();
        });
      }, left[0]);
    };
    if (!(await look(false))) {
      this.notify(UNCERTAIN_TEXT, 8000);
      recheck(RECHECK_MS);
    }
    this.changed.dispatch();
  }

  /**
   * A cut made from this pane whose two sides could not be looked up after
   * it: look them up now. True when both are on roots that cut made, so
   * the cut separated them and its row may be written with its operation
   * id. Otherwise nothing is to be posted, and why is said:
   *
   *   - a lookup failed again: the cut stays held, to be tried again;
   *   - the sides are one cell: the cut was elsewhere on the cell (or has
   *     been undone), and there is nothing to record. No longer held;
   *   - the sides are apart but not both on that cut's roots: later edits
   *     have moved them on, or they were apart before it. That this cut
   *     separated them can no longer be shown, so its id is not put on a
   *     row. No longer held; the site reads as found already separated.
   */
  private async checkKept(
    result: SplitResult,
    site: SplitSite,
  ): Promise<boolean> {
    const key = splitKey(result.src, site.id);
    const svA = site.side_a.point.supervoxel_id;
    const svB = site.side_b.point.supervoxel_id;
    this.recording.add(key);
    this.changed.dispatch();
    try {
      const [rootA, rootB] = await Promise.all([
        this.rootOf(svA),
        this.rootOf(svB),
      ]);
      const kept = this.unrecorded.get(key);
      if (kept?.unchecked === undefined) return kept !== undefined;
      if (rootA === undefined || rootB === undefined) {
        this.notify(
          "this site's two sides still cannot be looked up in the " +
            "chunkedgraph; nothing was written. The cut is kept, with its " +
            "operation id: try Record split again.",
          7000,
        );
        return false;
      }
      if (this.rootsFile === result.name) {
        this.roots.set(svA, rootA);
        this.roots.set(svB, rootB);
      }
      if (rootA === rootB) {
        this.unrecorded.delete(key);
        this.notify(
          "the two sides of this site are one cell today, so the cut made " +
            "here did not separate them (or was undone); nothing was " +
            "recorded for it.",
          8000,
        );
        return false;
      }
      if (!kept.unchecked.includes(rootA) || !kept.unchecked.includes(rootB)) {
        this.unrecorded.delete(key);
        this.notify(
          "the two sides are separate cells, but no longer on the roots " +
            "the cut made here left, so it cannot be shown that this cut " +
            "separated them; nothing was recorded with its operation id.",
          9000,
        );
        return false;
      }
      this.unrecorded.set(key, { cell: kept.cell, op: kept.op });
      return true;
    } finally {
      this.recording.delete(key);
      this.changed.dispatch();
    }
  }

  /**
   * The "Record split" button of a site FOUND already separated: its two
   * sides are on different roots today, by an edit this pane did not see
   * (made before a reload, or by someone else). Writes one split_executed
   * row with `found=separated` and no op=, so it can always be told from a
   * cut made here. `cell=` is side A's root today: the root before the cut
   * is not known. Nothing in the segmentation changes.
   *
   * Only ever from that click, and only after checking everything again,
   * because the row the button was drawn on came from a sweep and a verdict
   * cache that may both be out of date:
   *
   *   1. not while this site's cut is being submitted, nor while this
   *      session holds a cut of its own still to be recorded for it (that
   *      one carries an operation id and is retried by split());
   *   2. the verdicts are read from CAVE again, and nothing is written if
   *      the site has a split_executed row, the latest or an earlier one:
   *      no duplicate, and no row with op= is displaced. If the read fails
   *      nothing is written either;
   *   3. both representative supervoxels are looked up again, and nothing
   *      is written unless they are still on different roots.
   */
  async recordFound(
    result: SplitResult,
    site: SplitSite,
  ): Promise<FoundOutcome> {
    const refusal = this.refusal(result);
    if (refusal !== undefined) {
      this.notify(`nothing was written: ${refusal}.`, 6000);
      return "not-recorded";
    }
    const key = splitKey(result.src, site.id);
    // A second click while the first is still checking or posting.
    if (this.recording.has(key) || this.posting.has(key)) return "not-recorded";
    const held = (): string | undefined =>
      this.unrecorded.has(key)
        ? "a cut made from this pane is still to be recorded for this " +
          "site, with its operation id; nothing else was written."
        : this.submittingSite(result, site)
          ? "this site's cut is being submitted; nothing was written. " +
            "Wait for the server's answer."
          : this.uncertain.has(key)
            ? UNCERTAIN_TEXT
            : undefined;
    const refuse = (text: string): "not-recorded" => {
      this.notify(text, 6000);
      return "not-recorded";
    };
    const already = (): "already-recorded" => {
      this.notify(
        "a split is already recorded for this site; nothing was written.",
        6000,
      );
      return "already-recorded";
    };
    const heldAtClick = held();
    if (heldAtClick !== undefined) return refuse(heldAtClick);
    this.recording.add(key);
    this.changed.dispatch();
    try {
      if (!(await this.freshDecisions())) {
        return refuse(
          "could not read the decisions already recorded, so nothing was " +
            "written for this site.",
        );
      }
      if (this.hasExecuted(key)) return already();
      const svA = site.side_a.point.supervoxel_id;
      const svB = site.side_b.point.supervoxel_id;
      const [rootA, rootB] = await Promise.all([
        this.rootOf(svA),
        this.rootOf(svB),
      ]);
      if (this.rootsFile === result.name) {
        if (rootA !== undefined) this.roots.set(svA, rootA);
        if (rootB !== undefined) this.roots.set(svB, rootB);
      }
      if (rootA === undefined || rootB === undefined) {
        return refuse(
          "could not look up this site's two sides in the chunkedgraph; " +
            "nothing was written.",
        );
      }
      if (rootA === rootB) {
        // Joined again since the sweep (an undo, or a merge). The row
        // redraws as uncut and offers the cut.
        this.notify(
          `the two sides are one cell again (${rootA}), so there is no ` +
            "split to record; nothing was written.",
          7000,
        );
        return "joined";
      }
      // A cut of this session's own may have come in during the lookups.
      const heldNow = held();
      if (heldNow !== undefined) return refuse(heldNow);
      if (this.hasExecuted(key)) return already();
      const saved = await this.post(
        result,
        site,
        "split_executed",
        String(rootA),
        undefined,
        FOUND_SEPARATED,
      );
      if (
        saved &&
        this.armed !== undefined &&
        this.armed.src === result.src &&
        this.armed.site === site.id
      ) {
        this.clearPrefill();
      }
      return saved ? "recorded" : "not-recorded";
    } finally {
      this.recording.delete(key);
      this.changed.dispatch();
    }
  }
}
