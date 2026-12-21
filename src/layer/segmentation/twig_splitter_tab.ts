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
 * Twig Splitter: review suggested SPLITS (false merges) inside Neuroglancer.
 *
 * The counterpart of Twig Capture, which suggests merges. A python run scans
 * one neuron and writes a result file of SITES: places where the neuron may
 * be two cells wrongly joined, each with a centre and two sides. This tab
 * lists them. Clicking a row flies there, shows the cell, puts side A (red)
 * and side B (blue) into graphene's own multicut tool and opens it. The
 * reviewer looks, and either cuts or records "Not a split" / "Unsure" here.
 *
 * TWO BUTTONS EDIT THE SHARED SEGMENTATION: Split submits the cut, through
 * Neuroglancer's multicut code, and Undo cut undoes the newest one. The cut
 * can also be submitted in the tool (Submit, or Enter). When a cut
 * separates the two sides, the session records split_executed with the
 * operation id. A site found already separated, by an edit not made here,
 * can be recorded with its own button; that row is marked found=separated
 * and has no operation id. Verdicts are rows in the CAVE table
 * twig_capture_decisions, in a tag family the merge pane never reads.
 *
 * The tab holds only controls and rows. It is disposed whenever the panel
 * hides, so everything that must survive (the armed site, the listener for
 * finished cuts, verdicts, roots) is in TwigSplitterSession, on the layer;
 * and what a shared link carries is in TwigSplitterState.
 *
 * Contract and design: twig_capture_inference/SPLITTER.md.
 */

import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import {
  isKnownCell,
  proofreadText,
} from "#src/layer/segmentation/twig_capture_proofread.js";
import {
  REVIEW_RESULT_FILE_PATTERN,
  SPLIT_RESULT_FILE_PATTERN,
  fetchCatalogIndex,
  readStoredCatalogUrl,
  storeCatalogUrl,
} from "#src/layer/segmentation/twig_catalog.js";
import {
  guardEnterAfterRelease,
  releaseFocusAfterUse,
} from "#src/layer/segmentation/twig_focus.js";
import { datasetForUrls } from "#src/layer/segmentation/twig_inference/datasets.js";
import { flyToNm, sourceUrls } from "#src/layer/segmentation/twig_layer.js";
import type { LocalSplitJson } from "#src/layer/segmentation/twig_local_results.js";
import { LOCAL_RESULT_PREFIX } from "#src/layer/segmentation/twig_local_results.js";
import { runPool } from "#src/layer/segmentation/twig_pool.js";
import { SPLIT_VERDICT_LABELS } from "#src/layer/segmentation/twig_splitter_decisions.js";
import type {
  SplitCatalogEntry,
  SplitResult,
  SplitReviewFilter,
  SplitSite,
  SplitSortKey,
} from "#src/layer/segmentation/twig_splitter_result.js";
import {
  filterAndSortSites,
  newestByRoot,
  parseSplitResult,
  parseSplitResultObject,
  separatedText,
  splitCatalogEntries,
} from "#src/layer/segmentation/twig_splitter_result.js";
import type {
  SiteStatus,
  TwigSplitterSession,
} from "#src/layer/segmentation/twig_splitter_session.js";
import type { TwigSplitterState } from "#src/layer/segmentation/twig_splitter_state.js";
import { SwapPane } from "#src/layer/segmentation/twig_swap_pane.js";
import type { SwapCatalogEntry } from "#src/layer/segmentation/twig_swap_result.js";
import { swapCatalogEntries } from "#src/layer/segmentation/twig_swap_result.js";
import { StatusMessage } from "#src/status.js";
import { removeChildren } from "#src/util/dom.js";
import { Tab } from "#src/widget/tab_view.js";

/**
 * Version of THIS TAB, shown in its footer. Bump it with any change a
 * reviewer could notice; it is what they quote in a bug report.
 *
 * v0.1 (2026-11-30): first version. Catalog of split results, site list
 * with filters, pre-fill of the multicut tool, verdicts in CAVE.
 * v0.2 (2026-11-30): "Record split" on a site found already separated.
 * v0.3 (2026-12-01): an undone cut can be judged again; a cut whose sides
 * could not be looked up keeps its operation id; quiet root lookups.
 * v0.4 (2026-12-02): Split makes the cut; Undo cut; Clear points; cell
 * buttons; next after ruling; a cut that is not answered is checked.
 * v0.5 (2026-12-02): a cut refused for taking off labelled points only is
 * tried again with both sides labelled whole; v0.6: from the graph itself;
 * All neurons, and Neuron on its rows; v0.9: a reload keeps the list.
 * v1.0 (2026-12-03): blinded review of swaps.
 * v1.1 (2026-12-05): a swap site lists its options and the reviewer picks
 * one; the site is framed, the objects coloured, the piece shown.
 */
const TWIG_SPLITTER_VERSION = "v1.1";
const TWIG_SPLITTER_DATE = "20261205";

/**
 * The remembered split catalog, per browser and per dataset. Its own key, so
 * it can never overwrite the merge pane's remembered directory.
 */
const SPLIT_CATALOG_URL_KEY = "neuroglancer-twig-splitter-catalog-url";

/** A suggestion and the result it belongs to. */
interface Row {
  result: SplitResult;
  site: SplitSite;
}

/** The all-neurons list: files fetched at once, and how many at most. */
const FILES_AT_ONCE = 6;
const MAX_ALL = 300;

/** Rows per page. A neuron can have hundreds of sites. */
const PAGE = 100;

/** Per browser: whether a ruling goes on to the next suggestion. */
const NEXT_AFTER_RULING_KEY = "neuroglancer-twig-splitter-next-after-ruling";
function readNextAfterRuling(): boolean {
  try {
    return localStorage.getItem(NEXT_AFTER_RULING_KEY) !== "0";
  } catch {
    return true;
  }
}

function fmt(x: number | null | undefined, digits = 2): string {
  return x === null || x === undefined || Number.isNaN(x)
    ? "–"
    : x.toFixed(digits);
}

/** nm^2 as um^2, to two significant figures at the small end. */
function areaText(nm2: number): string {
  const um2 = nm2 / 1e6;
  return `${um2 >= 1 ? um2.toFixed(1) : um2 >= 0.01 ? um2.toFixed(2) : um2.toFixed(3)} µm²`;
}

const FLAG_LABELS: Record<string, string> = {
  undo_like: "undo-like",
  two_nuclei: "two nuclei",
};

const FLAG_HELP: Record<string, string> = {
  undo_like:
    "This cut looks like the reverse of an earlier merge on this cell.",
  two_nuclei: "Each side holds a nucleus: two cells joined.",
};

/** Everything about a site that does not earn a place on the row. */
function siteTooltip(site: SplitSite, status: SiteStatus): string {
  const lines = [`site ${site.id}`];
  const stages = (["a", "b", "c"] as const)
    .filter((k) => site.stages[k] !== null)
    .map((k) => `${k.toUpperCase()} ${fmt(site.stages[k], 3)}`);
  if (stages.length)
    lines.push(`stage scores (high = split): ${stages.join(", ")}`);
  if (site.p_merge !== null) {
    lines.push(
      `p(merge) ${fmt(site.p_merge, 3)}` +
        (site.p_merge_orders !== null
          ? ` (mask orders ${fmt(site.p_merge_orders[0], 3)}, ${fmt(site.p_merge_orders[1], 3)})`
          : ""),
    );
  }
  if (site.stage_a_rank !== null) {
    lines.push(`stage A rank of its L2 node: ${site.stage_a_rank}`);
  }
  if (site.l2_id !== null) lines.push(`L2 node ${site.l2_id}`);
  const gen = [
    site.gen_score !== null
      ? `score ${fmt(site.gen_score, 4)} (low = suspicious)`
      : "",
    site.gen_rank !== null ? `rank ${site.gen_rank}` : "",
    site.n_cand !== null ? `of ${site.n_cand} candidates` : "",
  ].filter(Boolean);
  if (gen.length) lines.push(`generator: ${gen.join(", ")}`);
  if (site.cut.flat_frac !== null) {
    lines.push(
      `share of the cut on a chunk boundary: ${fmt(site.cut.flat_frac)}`,
    );
  }
  for (const [name, side] of [
    ["A (red)", site.side_a],
    ["B (blue)", site.side_b],
  ] as const) {
    const parts = [
      `supervoxel ${side.point.supervoxel_id}`,
      `${1 + side.extra_points.length} point(s)`,
      side.n_l2 !== null ? `${side.n_l2} L2` : "",
      side.volume_um3 !== null
        ? `${fmt(side.volume_um3)} µm³` +
          (side.volume_scope === "window" ? " in window" : "")
        : "",
    ].filter(Boolean);
    lines.push(`side ${name}: ${parts.join(", ")}`);
  }
  if (status.separated !== undefined) {
    lines.push(
      `already separate cells: ${status.separated.rootA} and ${status.separated.rootB}`,
    );
  }
  const v = status.verdict;
  if (v !== undefined) {
    lines.push(
      `recorded: ${SPLIT_VERDICT_LABELS[v.tag]}` +
        (v.found ? ", found already separated" : "") +
        (v.cell ? `, cell ${v.cell}` : "") +
        (v.op ? `, operation ${v.op}` : ""),
    );
  }
  return lines.join("\n");
}

export class TwigSplitterTab extends Tab {
  private session: TwigSplitterSession;
  private state: TwigSplitterState;

  private catalogUrl = "";
  /**
   * Every cell's newest result, in the all-neurons list; undefined when one
   * cell is open. `result` is then undefined: a row carries its own.
   */
  private all: SplitResult[] | undefined;
  /** The all-neurons list being fetched, so that a later open cancels it. */
  private allLoad = 0;
  private allButton: HTMLButtonElement | undefined;
  private cellNav = document.createElement("div");
  private cellCount = document.createElement("span");
  private prevCell: HTMLButtonElement | undefined;
  private nextCell: HTMLButtonElement | undefined;
  private undoButton: HTMLButtonElement | undefined;
  private clearButton: HTMLButtonElement | undefined;
  private nextAfterRuling = readNextAfterRuling();
  private nextLabel = document.createElement("label");
  /** The swap list, once a catalogue with swap files has been read. */
  private swap: SwapPane | undefined;
  private swapEntries: SwapCatalogEntry[] = [];
  /** What the swap list takes the place of. */
  private splitParts: HTMLElement[] = [];
  private catalog: SplitCatalogEntry[] = [];
  /** The newest run of each root in the catalog; built once per load. */
  private newest = new Map<string, SplitCatalogEntry>();
  /** Bumped per catalog load; an older load that returns late is dropped. */
  private catalogLoad = 0;
  /** The open result file. */
  private result: SplitResult | undefined;
  /** Bumped per file open; an older fetch that returns late is dropped. */
  private fileLoad = 0;
  /**
   * The file being fetched, "" when none is. One pick of a root reaches
   * openFile two or three times (`input`, the `change` its blur fires,
   * Enter): the file is downloaded once.
   */
  private fetching = "";
  private page = 0;
  /** Results of this browser opened together, for the run select. */
  private localNames: string[] = [];

  private catalogStatus = document.createElement("span");
  private rootInput = document.createElement("input");
  private rootList = document.createElement("datalist");
  private runSelect = document.createElement("select");
  private scoreInput = document.createElement("input");
  private reviewSelect = document.createElement("select");
  /** Re-show the L2 and syn ranges from the state. */
  private boundControls: (() => void)[] = [];
  private sortSelect = document.createElement("select");
  private summary = document.createElement("div");
  private countEl = document.createElement("span");
  private checkEl = document.createElement("span");
  private listEl = document.createElement("div");

  /** What the list last showed, to keep the scroll position across renders. */
  private lastRendered = "";
  /** The shared link's row has been scrolled to; do it once only. */
  private scrolledToShared = false;
  /**
   * The marked row (named by a link, or the one last clicked before the
   * panel was hidden) still decides which page shows: see seekMarked.
   */
  private seekingMarked = true;
  /** Where the marked row was at the last look, among the filtered rows. */
  private markedIndex = -1;
  /** The verdicts asked for when the open result was shown have arrived. */
  private verdictsIn = false;
  private renderPending = false;
  /** True while this tab itself is dispatching the state's `changed`. */
  private publishing = false;
  private sweeping = false;
  /** Supervoxels a finished sweep has asked about, per file and roots epoch. */
  private swept = { key: "", svs: new Set<string>() };
  /**
   * The file, roots epoch and page of a sweep that stopped short: a lookup
   * failed, or for a reason of the session's (it was disposed, the graph
   * went away). Not tried again until the epoch changes: see maybeSweep.
   */
  private sweepStalled = "";
  /** The page (as sweepStalled) the "could not be looked up" line is for. */
  private sweepNote = "";

  constructor(public layer: SegmentationUserLayer) {
    super();
    this.session = layer.twigSplitterSession;
    this.state = layer.twigSplitter;
    const { element } = this;
    element.classList.add("neuroglancer-twig-capture-tab");
    // Selects, checkboxes and Enter in a text box hand the keyboard back to
    // the viewer; buttons do it themselves (see button()).
    releaseFocusAfterUse(element);

    element.appendChild(this.makeCatalogRow());
    this.summary.classList.add("neuroglancer-twig-capture-summary");
    this.summary.classList.add("neuroglancer-twig-splitter-summary");
    element.appendChild(this.summary);
    const filterRow = this.makeFilterRow();
    element.appendChild(filterRow);
    const countRow = document.createElement("div");
    countRow.classList.add("neuroglancer-twig-capture-countrow");
    this.countEl.classList.add("neuroglancer-twig-capture-count");
    this.checkEl.classList.add("neuroglancer-twig-capture-status");
    countRow.appendChild(this.countEl);
    countRow.appendChild(this.checkEl);
    element.appendChild(countRow);
    this.listEl.classList.add("neuroglancer-twig-capture-list");
    element.appendChild(this.listEl);
    this.splitParts.push(this.summary, filterRow, countRow, this.listEl);

    const footer = document.createElement("div");
    footer.classList.add("neuroglancer-twig-capture-version");
    footer.textContent = `Twig Splitter ${TWIG_SPLITTER_VERSION} · ${TWIG_SPLITTER_DATE}`;
    footer.title = "Quote this version when reporting a problem.";
    element.appendChild(footer);

    this.registerDisposer(
      this.session.changed.add(() => this.scheduleRender()),
    );
    this.registerDisposer(this.state.changed.add(() => this.onStateChanged()));

    // The file this tab showed before the panel was hidden is still parsed,
    // on the session: show it at once rather than fetching it again.
    const kept = this.session.opened;
    if (kept !== undefined && kept.name === this.state.file) {
      this.result = kept;
      this.afterOpen(kept);
      this.syncRunSelect();
    }
    const local = layer.localSplitResults;
    this.registerDisposer(local.changed.add(() => this.takeLocal()));
    this.takeLocal();
    const want = this.state.file;
    if (
      this.result === undefined &&
      this.localNames.length === 0 &&
      want.startsWith(LOCAL_RESULT_PREFIX)
    )
      void this.openFile(want);
    this.render();
  }

  /** Open what the Twig Selector asked for, if it did. */
  private takeLocal() {
    const store = this.layer.localSplitResults;
    const names = store.pendingOpen;
    if (names === undefined || names.length === 0) return;
    store.pendingOpen = undefined;
    this.localNames = names;
    void this.openFile(names[0]);
  }

  /**
   * Show a result made in this browser. Its file is in IndexedDB, so a link
   * that names one opens only where it was made.
   */
  private async openLocal(name: string) {
    const load = ++this.fileLoad;
    this.fetching = "";
    // As in openFile: the site armed from the old file goes now.
    if (name !== this.result?.name) {
      this.session.clearPrefill();
      this.session.cancelPendingArm();
    }
    await this.layer.localSplitResults.ready;
    if (load !== this.fileLoad || this.wasDisposed) return;
    const found: LocalSplitJson | undefined =
      this.layer.localSplitResults.get(name);
    if (found === undefined) {
      this.message(
        `"${name}" was made in another browser and is not stored here.`,
        6000,
      );
      return;
    }
    if (!this.localNames.includes(name)) this.localNames = [name];
    this.openResult(parseSplitResultObject(name, found));
    this.syncRunSelect();
  }

  // ---- small pieces ----------------------------------------------------------

  /**
   * A button that lets go of the keyboard after its click.
   *
   * While the multicut tool is active, Enter SUBMITS A REAL EDIT, and a
   * focused button also fires on Enter. So no button in this pane keeps
   * focus: the next Enter must mean what the reviewer sees in the tool.
   */
  private button(
    label: string,
    title: string,
    onClick: () => void,
  ): HTMLButtonElement {
    const b = document.createElement("button");
    b.classList.add("neuroglancer-twig-capture-merge");
    b.textContent = label;
    b.title = title;
    b.addEventListener("click", (event: MouseEvent) => {
      // Never the row's own click as well.
      event.stopPropagation();
      b.blur();
      // Pressed with the keyboard (detail 0): the Enter that did it may
      // still be down, and must not go on to the viewer.
      if (event.detail === 0) guardEnterAfterRelease();
      onClick();
    });
    return b;
  }

  private message(text: string, ms = 5000) {
    StatusMessage.showTemporaryMessage(`Twig Splitter: ${text}`, ms);
  }

  private base(): string {
    return this.catalogUrl.endsWith("/")
      ? this.catalogUrl
      : this.catalogUrl + "/";
  }

  /** Coalesce: several session changes in one tick are one rebuild. */
  private scheduleRender() {
    if (this.renderPending) return;
    this.renderPending = true;
    setTimeout(() => {
      this.renderPending = false;
      if (!this.wasDisposed) this.render();
    }, 0);
  }

  /** Tell the layer its shareable state changed, so links pick it up. */
  private publish() {
    this.publishing = true;
    try {
      this.state.changed.dispatch();
    } finally {
      this.publishing = false;
    }
  }

  /** The layer's state changed under the tab, e.g. a link was applied. */
  private onStateChanged() {
    if (this.publishing) return;
    this.syncFilterControls();
    const want = this.state.file;
    if (this.swap?.active) {
      if (this.swap.has(want) || !want) this.swap.sync();
      else void this.openFile(want);
    } else if (this.swapEntries.some((e) => e.file === want)) {
      this.enterSwap();
    } else if (
      want &&
      want !== this.result?.name &&
      (this.catalogUrl || want.startsWith(LOCAL_RESULT_PREFIX))
    ) {
      void this.openFile(want);
    }
    this.scheduleRender();
  }

  // ---- catalog ---------------------------------------------------------------

  private makeCatalogRow(): HTMLElement {
    const row = document.createElement("div");
    row.classList.add("neuroglancer-twig-capture-controls");
    const dataset = datasetForUrls(sourceUrls(this.layer));

    const urlInput = document.createElement("input");
    urlInput.type = "text";
    urlInput.classList.add("neuroglancer-twig-capture-url");
    urlInput.placeholder = "split results directory URL";
    urlInput.title =
      "URL of a served directory of split_<root>_<date>_<time>.json files, " +
      "with an index.json.";
    // A link's catalog wins over this browser's remembered one.
    urlInput.value = this.catalogUrl =
      this.state.catalogUrl ||
      readStoredCatalogUrl(
        SPLIT_CATALOG_URL_KEY,
        dataset?.key,
        dataset?.splitCatalogUrl ?? "",
      );
    const connect = () => {
      const value = urlInput.value.trim();
      if (value === this.catalogUrl && this.catalog.length > 0) return;
      if (value !== this.catalogUrl) {
        // Another directory: the open file is not one of its files.
        this.closeResult();
        this.leaveSwap();
        this.swapEntries = [];
        this.setCatalog([]);
        this.catalogStatus.textContent = "";
      }
      this.catalogUrl = value;
      this.state.catalogUrl = value;
      this.publish();
      storeCatalogUrl(SPLIT_CATALOG_URL_KEY, dataset?.key, value);
      if (value) void this.loadCatalog(false);
    };
    urlInput.addEventListener("keydown", (event: KeyboardEvent) => {
      if (event.key === "Enter") connect();
    });
    urlInput.addEventListener("blur", () => {
      if (urlInput.value.trim() !== this.catalogUrl) connect();
    });
    row.appendChild(urlInput);
    row.appendChild(
      this.button("Connect", "Read the directory's index.json.", connect),
    );
    row.appendChild(
      this.button(
        "↻",
        "Re-read index.json, the recorded verdicts and today's roots, to " +
          "pick up new results and other reviewers' verdicts.",
        () => this.reload(),
      ),
    );
    this.catalogStatus.classList.add("neuroglancer-twig-capture-status");
    row.appendChild(this.catalogStatus);

    // Type-ahead over the root ids the catalog holds.
    const search = document.createElement("div");
    search.classList.add("neuroglancer-twig-capture-controls");
    this.rootInput.type = "text";
    this.rootInput.classList.add("neuroglancer-twig-capture-url");
    this.rootInput.placeholder = "type a root id…";
    this.rootInput.disabled = true;
    this.rootList.id = `neuroglancer-twig-split-roots-${Math.random().toString(36).slice(2)}`;
    this.rootInput.setAttribute("list", this.rootList.id);
    const open = () => this.openRoot(this.rootInput.value.trim());
    // Open as soon as the field holds a root the catalog knows, however it
    // got there (typed, pasted, or picked from the list), and let go of the
    // keyboard: releaseFocusAfterUse only does that on Enter. Partial input
    // never matches, so nothing fires mid-type. See the merge tab for why
    // waiting for a "picked" event does not work.
    //
    // The blur hands the keyboard to the viewer, where ENTER SUBMITS THE
    // MULTICUT TOOL. An Enter pressed out of habit after pasting a root
    // must not submit the cut of the site armed before: openFile drops that
    // pre-fill before anything else, and the Enter itself is swallowed.
    this.rootInput.addEventListener("input", () => {
      const value = this.rootInput.value.trim();
      if (value && this.newest.has(value)) {
        open();
        this.rootInput.blur();
        guardEnterAfterRelease();
      }
    });
    this.rootInput.addEventListener("change", open);
    this.rootInput.addEventListener("keydown", (event: KeyboardEvent) => {
      if (event.key === "Enter") open();
    });
    // Repeat runs of one neuron: shown only when there is a choice.
    this.runSelect.classList.add("neuroglancer-twig-capture-select");
    this.runSelect.title = "Runs of this neuron, newest first.";
    this.runSelect.style.display = "none";
    this.runSelect.addEventListener("change", () => {
      if (this.runSelect.value) void this.openFile(this.runSelect.value);
    });
    search.appendChild(this.rootInput);
    search.appendChild(this.rootList);
    search.appendChild(this.runSelect);
    this.allButton = this.button(
      "All neurons",
      "List the suggestions of every neuron in this directory together.",
      () => void this.showAll(),
    );
    this.allButton.disabled = true;
    search.appendChild(this.allButton);
    row.appendChild(search);
    this.splitParts.push(search, this.cellNav);

    // Through the catalog, in its own order.
    this.cellNav.classList.add("neuroglancer-twig-capture-controls");
    this.prevCell = this.button("‹ Cell", "The cell before this one.", () =>
      this.stepCell(-1),
    );
    this.nextCell = this.button("Cell ›", "The next cell of the list.", () =>
      this.stepCell(1),
    );
    this.cellCount.classList.add("neuroglancer-twig-capture-status");
    this.undoButton = this.button("Undo cut", "", () => void this.undoCut());
    const { nextLabel } = this;
    nextLabel.classList.add("neuroglancer-twig-capture-next-option");
    nextLabel.title =
      "After Split, Not a split or Unsure, go to the next suggestion of this " +
      "cell.";
    const nextBox = document.createElement("input");
    nextBox.type = "checkbox";
    nextBox.checked = this.nextAfterRuling;
    nextBox.addEventListener("change", () => {
      this.nextAfterRuling = nextBox.checked;
      try {
        localStorage.setItem(
          NEXT_AFTER_RULING_KEY,
          nextBox.checked ? "1" : "0",
        );
      } catch {
        // kept for this page only
      }
    });
    nextLabel.append(nextBox, " next after ruling");
    this.clearButton = this.button(
      "Clear points",
      "Empty the multicut tool, including points left from before a reload.",
      () => this.session.clearPoints(),
    );
    this.cellNav.append(
      this.prevCell,
      this.nextCell,
      this.cellCount,
      this.undoButton,
      this.clearButton,
      nextLabel,
    );
    row.appendChild(this.cellNav);
    this.updateCellNav();

    if (this.catalogUrl) void this.loadCatalog(false);
    return row;
  }

  private reload() {
    this.session.forgetRoots();
    this.session.retryProofread();
    this.swept = { key: "", svs: new Set() };
    if (this.swap?.active) {
      void this.layer.twigSwapSession.loadDecisions(true);
    } else {
      void this.session.loadDecisions(true);
    }
    if (this.catalogUrl) void this.loadCatalog(true);
    this.render();
  }

  /** ONE request: index.json, or the directory listing when there is none. */
  private async loadCatalog(force: boolean) {
    const load = ++this.catalogLoad;
    const base = this.base();
    this.catalogStatus.textContent = "loading…";
    try {
      const index = await fetchCatalogIndex(
        base,
        force,
        REVIEW_RESULT_FILE_PATTERN,
      );
      if (load !== this.catalogLoad || this.wasDisposed) return;
      // A name recovered from a listing is all that says a file's mode.
      const results = index.fromListing
        ? index.results.map((e) => {
            const entry = e as { file: string };
            return { ...entry, mode: entry.file.split("_")[0] };
          })
        : index.results;
      this.setCatalog(splitCatalogEntries(results));
      this.swapEntries = swapCatalogEntries(results);
      const n = this.catalog.length + this.swapEntries.length;
      this.catalogStatus.textContent = `${n} file(s)`;
      this.catalogStatus.title = index.generated
        ? `index generated ${index.generated}`
        : "";
      this.syncRunSelect();
      // A shared link names a FILE. Open it here, once the catalog is in
      // hand, unless it is already showing.
      const want = this.state.file;
      if (
        this.swapEntries.some((e) => e.file === want) ||
        (this.swapEntries.length > 0 &&
          this.catalog.length === 0 &&
          !want.startsWith(LOCAL_RESULT_PREFIX)) ||
        // a reload while the swap list shows All (no file is named then)
        (this.swap?.active === true && !want && this.swapEntries.length > 0)
      ) {
        this.enterSwap();
        return;
      }
      this.leaveSwap();
      if (want && want !== this.result?.name) void this.openFile(want);
      else if (this.state.all && this.all === undefined) void this.showAll();
    } catch (e) {
      if (load !== this.catalogLoad || this.wasDisposed) return;
      this.setCatalog([]);
      this.catalogStatus.textContent = "unreachable";
      this.message(
        `could not read ${base} (${e}). The directory needs an index.json ` +
          "or a browsable listing, and must send Access-Control-Allow-Origin.",
        6000,
      );
    }
  }

  /**
   * Show the swap list in place of the split list. What the split list had
   * open goes, with the points it put into the multicut tool.
   */
  private enterSwap() {
    if (!this.swap?.active) {
      this.allLoad++;
      this.fileLoad++;
      this.fetching = "";
      this.all = undefined;
      this.result = undefined;
      this.session.clearPrefill();
      this.session.fileClosed();
      removeChildren(this.listEl);
    }
    if (this.swap === undefined) {
      this.swap = new SwapPane({
        layer: this.layer,
        state: this.state,
        session: this.layer.twigSwapSession,
        button: (label, title, onClick) => this.button(label, title, onClick),
        message: (text, ms) => this.message(text, ms),
        publish: () => this.publish(),
        base: () => this.base(),
        catalogUrl: () => this.catalogUrl,
        nextLabel: this.nextLabel,
        nextAfterRuling: () => this.nextAfterRuling,
      });
      this.element.insertBefore(this.swap.element, this.element.lastChild);
      this.registerDisposer(
        this.layer.twigSwapSession.changed.add(() => this.scheduleRender()),
      );
    }
    this.swap.activate();
    for (const el of this.splitParts) el.style.display = "none";
    this.swap.setEntries(this.swapEntries);
  }

  private leaveSwap() {
    if (!this.swap?.active) return;
    this.swap.deactivate();
    for (const el of this.splitParts) el.style.display = "";
    this.cellNav.appendChild(this.nextLabel);
  }

  disposed() {
    this.swap?.dispose();
    super.disposed();
  }

  /**
   * Take a catalog: its entries, the newest run of each root (one pass, not
   * one scan of the catalog per root) and the root box's suggestions.
   */
  private setCatalog(catalog: SplitCatalogEntry[]) {
    this.catalog = catalog;
    this.newest = newestByRoot(catalog);
    this.rootInput.disabled = catalog.length === 0;
    if (this.allButton) this.allButton.disabled = catalog.length === 0;
    removeChildren(this.rootList);
    const options = document.createDocumentFragment();
    for (const [root, newest] of this.newest) {
      const option = document.createElement("option");
      option.value = root;
      option.label =
        newest.site_count !== undefined ? `${newest.site_count} site(s)` : "";
      options.appendChild(option);
    }
    this.rootList.appendChild(options);
    this.updateCellNav();
  }

  /** Where the open cell stands in the catalog; -1 when it is not in it. */
  private cellIndex(): number {
    const root = this.result?.root_id;
    return root === undefined ? -1 : [...this.newest.keys()].indexOf(root);
  }

  private stepCell(delta: number) {
    const roots = [...this.newest.keys()];
    const i = this.cellIndex();
    // From nothing open, either button starts at the first cell.
    const root = roots[i < 0 ? 0 : i + delta];
    if (root !== undefined) void this.openCell(root);
  }

  /** Open a cell and go to its first suggestion still to be judged. */
  private async openCell(root: string) {
    const entry = this.newest.get(root);
    if (entry === undefined) return;
    await this.openFile(entry.file);
    const result = this.result;
    if (result === undefined || result.name !== entry.file) return;
    await this.session.loadDecisions();
    // Not if the reviewer has opened something else or clicked a row.
    if (this.result !== result || this.state.site || this.wasDisposed) return;
    const first = this.filtered(result)[0];
    if (first !== undefined) void this.goTo(result, first, false);
  }

  /** Undo the last cut made here and go back to its suggestion. */
  private async undoCut() {
    const site = this.session.lastCut?.site;
    if (!(await this.session.undoLastCut()) || site === undefined) return;
    if (this.listed().some((x) => x.sites.some((s) => s.id === site.id))) {
      this.state.site = site.id;
      this.publish();
      flyToNm(this.layer, site.center_nm);
    }
    this.render();
  }

  private updateCellNav() {
    if (this.undoButton) {
      const last = this.session.lastCut;
      this.undoButton.disabled = last === undefined;
      this.undoButton.title =
        last === undefined
          ? "No cut made from this pane since it was opened."
          : `Undo operation ${last.op}, the last cut made here, as a new ` +
            "edit under your name.";
    }
    const total = this.newest.size;
    const i = this.cellIndex();
    this.cellCount.textContent =
      total === 0 ? "" : i < 0 ? `${total} cells` : `cell ${i + 1} of ${total}`;
    if (this.prevCell) this.prevCell.disabled = i <= 0;
    if (this.nextCell) this.nextCell.disabled = total === 0 || i === total - 1;
  }

  /** The newest run of a root. */
  private openRoot(root: string) {
    if (!root) return;
    const entry = this.newest.get(root);
    if (entry === undefined) {
      this.message(`no split results for root ${root} in this catalog.`, 4000);
      return;
    }
    // Both `input` and `change` reach here for one pick; once is enough.
    // (While the file is still on its way, openFile is what says so.)
    if (this.result?.name === entry.file) return;
    void this.openFile(entry.file);
  }

  private syncRunSelect() {
    removeChildren(this.runSelect);
    const result = this.result;
    if (result?.name.startsWith(LOCAL_RESULT_PREFIX)) {
      this.listLocalRuns(result.name);
      return;
    }
    const runs =
      result?.root_id === undefined
        ? []
        : this.catalog
            .filter((e) => e.root_id === result.root_id)
            .sort((a, b) =>
              (b.timestamp ?? "").localeCompare(a.timestamp ?? ""),
            );
    for (const run of runs) {
      const option = document.createElement("option");
      option.value = run.file;
      option.textContent =
        (run.timestamp ?? run.file).replace("T", " ") +
        (run.site_count !== undefined ? `  (${run.site_count})` : "");
      option.title = run.file;
      this.runSelect.appendChild(option);
    }
    this.runSelect.style.display = runs.length > 1 ? "" : "none";
    if (result !== undefined) this.runSelect.value = result.name;
  }

  /** The run select, for results of this browser opened together. */
  private listLocalRuns(current: string) {
    for (const name of this.localNames) {
      const r = this.layer.localSplitResults.get(name);
      if (r === undefined) continue;
      const option = document.createElement("option");
      option.value = name;
      option.textContent =
        `${r.root_id}  (${r.sites.length})` +
        (r.stopped ? " stopped" : r.partial ? " running" : "");
      option.title = name;
      this.runSelect.appendChild(option);
    }
    this.runSelect.style.display = this.localNames.length > 1 ? "" : "none";
    this.runSelect.value = current;
  }

  // ---- opening a result ------------------------------------------------------

  /** ONE request: the file. Only names of the split kind are fetched. */
  private async openFile(name: string) {
    if (name.startsWith(LOCAL_RESULT_PREFIX)) {
      await this.openLocal(name);
      return;
    }
    if (
      !SPLIT_RESULT_FILE_PATTERN.test(name) &&
      !this.catalog.some((e) => e.file === name)
    ) {
      this.message(`"${name}" is not a split result file name.`, 5000);
      return;
    }
    // Already on its way: the same pick, heard a second time.
    if (name === this.fetching) return;
    // Another file is about to replace the one shown. The site armed from
    // the old file goes NOW, not when the fetch returns: the control that
    // asked for this has just handed the keyboard back to the viewer, where
    // Enter submits whatever the multicut tool holds. So does a row click
    // still looking its roots up: left alone it would place its points
    // while the new file is being fetched.
    if (name !== this.result?.name) {
      this.session.clearPrefill();
      this.session.cancelPendingArm();
    }
    const load = ++this.fileLoad;
    this.fetching = name;
    const url = this.base() + name;
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const result = parseSplitResult(name, await response.text());
      if (load !== this.fileLoad || this.wasDisposed) return;
      this.openResult(result);
    } catch (e) {
      if (load !== this.fileLoad || this.wasDisposed) return;
      this.message(`could not open ${url}: ${e}`, 6000);
    } finally {
      if (load === this.fileLoad) this.fetching = "";
    }
  }

  /**
   * Show a parsed result. Everything that opens one comes through here, so
   * a result that never was a file (one computed in this browser, later)
   * can be shown the same way. Such a result must carry `dataset`, set from
   * the layer's datastack: one that names none only navigates.
   */
  openResult(result: SplitResult) {
    this.leaveSwap();
    this.leaveAll();
    this.result = result;
    this.page = 0;
    this.state.file = result.name;
    // A link that names a file must also say where the file is. Until a
    // file is open the link carries no catalog, and the recipient's own
    // remembered directory applies.
    this.state.catalogUrl = this.catalogUrl;
    // A site id means nothing in another file.
    if (!result.sites.some((s) => s.id === this.state.site)) {
      this.state.site = "";
    }
    this.scrolledToShared = false;
    this.seekingMarked = true;
    this.markedIndex = -1;
    this.publish();
    this.afterOpen(result);
    if (result.dropped.count > 0) {
      this.message(
        `${result.dropped.count} site(s) of ${result.name} could not be ` +
          `used (${result.dropped.reasons.join("; ")}).`,
        8000,
      );
    }
    this.render();
  }

  private leaveAll() {
    this.allLoad++;
    this.all = undefined;
    this.state.all = false;
  }

  /**
   * The suggestions of every neuron of the catalog in one list. The files are
   * fetched here, a few at a time: there is no table of all sites to read.
   */
  private async showAll() {
    const entries = [...this.newest.values()];
    if (entries.length === 0) return;
    if (entries.length > MAX_ALL) {
      this.message(
        `this directory has ${entries.length} neurons; the list shows the ` +
          `first ${MAX_ALL}.`,
        6000,
      );
      entries.length = MAX_ALL;
    }
    this.closeResult();
    const load = ++this.allLoad;
    const base = this.base();
    let done = 0;
    let failed = 0;
    const loaded = await runPool(entries, FILES_AT_ONCE, async (entry) => {
      if (load !== this.allLoad || this.wasDisposed) return undefined;
      try {
        const response = await fetch(base + entry.file);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return parseSplitResult(entry.file, await response.text());
      } catch {
        failed++;
        return undefined;
      } finally {
        done++;
        if (load === this.allLoad && !this.wasDisposed) {
          this.countEl.textContent = `loading ${done} of ${entries.length} neurons`;
        }
      }
    });
    if (load !== this.allLoad || this.wasDisposed) return;
    if (failed > 0) {
      this.message(`${failed} result file(s) could not be read.`, 5000);
    }
    this.all = loaded.filter((x) => x !== undefined);
    this.page = 0;
    // As for a file: the link must say where the results are.
    this.state.all = true;
    this.state.catalogUrl = this.catalogUrl;
    this.publish();
    this.render();
    await this.session.loadDecisions();
    if (load === this.allLoad && !this.wasDisposed) this.render();
  }

  private closeResult() {
    this.leaveAll();
    if (this.result === undefined && !this.state.file) return;
    this.fileLoad++;
    this.fetching = "";
    this.result = undefined;
    this.page = 0;
    this.state.file = "";
    this.state.site = "";
    // Kept: without it a reload of this page has no directory to read.
    this.state.catalogUrl = this.catalogUrl;
    this.rootInput.value = "";
    this.session.fileClosed();
    this.syncRunSelect();
    this.publish();
    this.render();
  }

  private afterOpen(result: SplitResult) {
    this.session.fileOpened(result);
    if (result.root_id !== undefined) this.rootInput.value = result.root_id;
    this.syncRunSelect();
    // One query for every verdict of the datastack; cached on the session.
    // It never rejects: a failed read is reported there and leaves no rows.
    this.verdictsIn = false;
    const arrived = () => {
      if (this.result === result) this.verdictsIn = true;
    };
    void this.session.loadDecisions().then(arrived, arrived);
  }

  // ---- filters ---------------------------------------------------------------

  private makeFilterRow(): HTMLElement {
    const row = document.createElement("div");
    row.classList.add("neuroglancer-twig-capture-filters");

    const scoreWrap = document.createElement("label");
    scoreWrap.textContent = "score ≥";
    scoreWrap.title =
      "Show sites with at least this probability that the two sides should " +
      "be separate. Unscored sites show only at 0.";
    this.scoreInput.type = "number";
    this.scoreInput.step = "0.05";
    this.scoreInput.min = "0";
    this.scoreInput.max = "1";
    this.scoreInput.addEventListener("change", () => {
      const v = Number(this.scoreInput.value);
      this.state.minScore = Number.isFinite(v)
        ? Math.min(1, Math.max(0, v))
        : 0;
      this.page = 0;
      this.publish();
      this.render();
    });
    scoreWrap.appendChild(this.scoreInput);
    row.appendChild(scoreWrap);

    const facet = (
      label: string,
      title: string,
      select: HTMLSelectElement,
      options: [string, string][],
      set: (v: string) => void,
    ) => {
      const wrap = document.createElement("label");
      wrap.textContent = label;
      wrap.title = title;
      for (const [value, text] of options) {
        const opt = document.createElement("option");
        opt.value = value;
        opt.textContent = text;
        select.appendChild(opt);
      }
      select.addEventListener("change", () => {
        set(select.value);
        this.page = 0;
        this.publish();
        this.render();
      });
      wrap.appendChild(select);
      row.appendChild(wrap);
    };
    facet(
      "review",
      "Filter by each site's latest verdict in CAVE.",
      this.reviewSelect,
      [
        ["none", "not reviewed"],
        ["any", "any"],
        ["done", "reviewed"],
        ["split_executed", "split"],
        ["split_rejected", "not a split"],
        ["split_unsure", "unsure"],
      ],
      (v) => {
        this.state.review = v as SplitReviewFilter;
      },
    );
    facet(
      "sort",
      "Order of the list.",
      this.sortSelect,
      [
        ["score", "score"],
        ["size", "smaller side"],
        ["synapses", "synapses cut off"],
        ["file", "file order"],
      ],
      (v) => {
        this.state.sortKey = v as SplitSortKey;
      },
    );
    // Ranges on what a cut separates (its smaller side), min then max; an
    // empty box is no bound. As the Twig Capture list's L2 and syn.
    const addRange = (
      label: string,
      title: string,
      get: () => [number | null, number | null],
      set: (lo: number | null, hi: number | null) => void,
    ) => {
      const wrap = document.createElement("label");
      wrap.textContent = label;
      wrap.title = title;
      const box = (side: string) => {
        const input = document.createElement("input");
        input.type = "number";
        input.min = "0";
        input.step = "1";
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
        if (document.activeElement !== lo) {
          lo.value = a === null ? "" : String(a);
        }
        if (document.activeElement !== hi) {
          hi.value = b === null ? "" : String(b);
        }
      };
      const read = (input: HTMLInputElement) => {
        if (input.value.trim() === "") return null;
        const v = Number(input.value);
        return Number.isFinite(v) && v >= 0 ? v : null;
      };
      const apply = () => {
        set(read(lo), read(hi));
        this.page = 0;
        this.publish();
        this.render();
      };
      lo.addEventListener("change", apply);
      hi.addEventListener("change", apply);
      wrap.append(lo, dash, hi);
      row.appendChild(wrap);
      this.boundControls.push(sync);
    };
    addRange(
      "L2",
      "Size of the piece the cut separates, in L2 nodes",
      () => [this.state.l2Min, this.state.l2Max],
      (a, b) => {
        this.state.l2Min = a;
        this.state.l2Max = b;
      },
    );
    addRange(
      "syn",
      "Synapses on the piece the cut separates",
      () => [this.state.synMin, this.state.synMax],
      (a, b) => {
        this.state.synMin = a;
        this.state.synMax = b;
      },
    );
    this.syncFilterControls();
    return row;
  }

  private syncFilterControls() {
    if (document.activeElement !== this.scoreInput) {
      this.scoreInput.value = String(this.state.minScore);
    }
    this.reviewSelect.value = this.state.review;
    this.sortSelect.value = this.state.sortKey;
    for (const sync of this.boundControls) sync();
  }

  /** May verdicts be written for the open file? Buttons and filter follow. */
  private allowed(result: SplitResult): boolean {
    return this.session.refusal(result) === undefined;
  }

  private filtered(result: SplitResult): SplitSite[] {
    return this.filteredRows([result]).map((row) => row.site);
  }

  /** The rows of these results that pass the filters, in the chosen order. */
  private filteredRows(results: readonly SplitResult[]): Row[] {
    const owner = new Map<SplitSite, SplitResult>();
    for (const result of results) {
      for (const site of result.sites) owner.set(site, result);
    }
    return filterAndSortSites(
      [...owner.keys()],
      {
        minScore: this.state.minScore,
        review: this.state.review,
        sortKey: this.state.sortKey,
        l2Min: this.state.l2Min,
        l2Max: this.state.l2Max,
        synMin: this.state.synMin,
        synMax: this.state.synMax,
      },
      // With no verdicts to filter on, "reviewed" would hide every row.
      results.some((result) => this.allowed(result)),
      (site) => this.session.verdict(owner.get(site)!.src, site.id)?.tag,
    ).map((site) => ({ result: owner.get(site)!, site }));
  }

  /** What the list shows now: one cell's results, or everyone's. */
  private listed(): readonly SplitResult[] {
    return this.all ?? (this.result === undefined ? [] : [this.result]);
  }

  // ---- rendering -------------------------------------------------------------

  private render() {
    if (this.swap?.active) {
      this.swap.render();
      return;
    }
    const result = this.result;
    this.updateCellNav();
    const listed = this.listed();
    const rows = this.filteredRows(listed);
    this.seekMarked(rows.map((row) => row.site));
    // Keep the scroll position across a rebuild of the SAME list: every
    // verdict re-renders, and losing one's place two hundred rows down is
    // what makes a review tool unusable.
    const listName =
      listed.length === 0
        ? ""
        : `${this.all ? "\u0000all" : listed[0].name}|${this.page}`;
    const keptScrollTop =
      listName !== "" && listName === this.lastRendered
        ? this.listEl.scrollTop
        : 0;
    this.lastRendered = listName;
    removeChildren(this.summary);
    removeChildren(this.listEl);
    this.reviewSelect.disabled =
      listed.length > 0 && !listed.some((x) => this.allowed(x));
    this.reviewSelect.title = this.reviewSelect.disabled
      ? "Verdicts are not recorded for this layer or file, so there is " +
        "nothing to filter on."
      : "";

    if (result === undefined && this.all === undefined) {
      this.countEl.textContent = "";
      const hint = document.createElement("div");
      hint.classList.add("neuroglancer-twig-capture-hint");
      hint.textContent = this.catalogUrl
        ? "Type a root id above to open its split suggestions."
        : "Enter the URL of a split results directory above. Twig Splitter " +
          "lists places where a neuron may be two cells wrongly joined.";
      this.listEl.appendChild(hint);
      return;
    }

    const pages = Math.max(1, Math.ceil(rows.length / PAGE));
    if (this.page >= pages) this.page = pages - 1;
    const shown = rows.slice(this.page * PAGE, (this.page + 1) * PAGE);
    if (result !== undefined) this.renderSummary(result);
    const total = listed.reduce((n, x) => n + x.sites.length, 0);
    this.countEl.textContent =
      `${rows.length} of ${total} site(s)` +
      (this.all ? ` of ${listed.length} neurons` : "") +
      (pages > 1 ? ` · page ${this.page + 1} of ${pages}` : "");

    if (rows.length === 0) {
      const hint = document.createElement("div");
      hint.classList.add("neuroglancer-twig-capture-hint");
      hint.textContent =
        total === 0
          ? "This run suggested no sites."
          : "No site passes the filters.";
      this.listEl.appendChild(hint);
    }
    shown.forEach((row, i) => {
      this.listEl.appendChild(
        this.makeRow(
          row.result,
          row.site,
          this.page * PAGE + i + 1,
          this.allowed(row.result),
        ),
      );
    });
    if (pages > 1) {
      const pager = document.createElement("div");
      pager.classList.add("neuroglancer-twig-capture-actions");
      pager.classList.add("neuroglancer-twig-splitter-pager");
      const go = (delta: number) => {
        this.page += delta;
        // The reviewer chose a page: the marked row no longer decides it.
        this.seekingMarked = false;
        this.scrolledToShared = true;
        this.listEl.scrollTop = 0;
        this.render();
      };
      const prev = this.button("‹ Previous", "", () => go(-1));
      prev.disabled = this.page === 0;
      const next = this.button("Next ›", "", () => go(1));
      next.disabled = this.page >= pages - 1;
      pager.appendChild(prev);
      pager.appendChild(next);
      this.listEl.appendChild(pager);
    }
    this.listEl.scrollTop = keptScrollTop;
    // Not over everyone's rows: a lookup or two each, unasked.
    if (result !== undefined) {
      void this.maybeSweep(
        result,
        shown.map((row) => row.site),
      );
    }
  }

  /**
   * Turn to the page that holds the marked row: the site a link names, or
   * the row last clicked before the panel was hidden. It may be anywhere in
   * a list of hundreds, and page 1 is where every open starts.
   *
   * Once is not enough. The first render comes before the verdicts, and
   * when they arrive the review filter takes rows out, which moves the
   * marked one to another place and often another page. So the row is
   * followed until it has been found with the verdicts in hand, and
   * scrolled to again whenever it moved. After that, and as soon as the
   * reviewer pages or clicks a row, the page is theirs.
   */
  private seekMarked(rows: readonly SplitSite[]) {
    if (!this.seekingMarked || !this.state.site) return;
    const i = rows.findIndex((s) => s.id === this.state.site);
    if (i < 0) return;
    this.page = Math.floor(i / PAGE);
    if (i !== this.markedIndex) {
      this.markedIndex = i;
      this.scrolledToShared = false;
    }
    if (this.verdictsIn) this.seekingMarked = false;
  }

  /** One line about the neuron and the run. Unknown fields are left out. */
  private renderSummary(result: SplitResult) {
    const chip = (text: string, title: string, ...classes: string[]) => {
      const el = document.createElement("span");
      el.classList.add("neuroglancer-twig-capture-tag", ...classes);
      el.textContent = text;
      el.title = title;
      this.summary.appendChild(el);
      return el;
    };
    const text = (value: string, title = "") => {
      const el = document.createElement("span");
      el.textContent = value;
      el.title = title;
      this.summary.appendChild(el);
    };
    // The root TODAY, from the file's supervoxels. Until the first lookups
    // land, the root the file was written for, labelled as such.
    const today = this.session.neuronRoot(result);
    const root = today ?? result.root_id;
    if (root !== undefined) {
      text(
        root,
        today === undefined
          ? "The root this file was written for. It may have been edited since."
          : today !== result.root_id
            ? `The neuron's root today. The file was written for ${result.root_id}; ` +
              "its sites, anchored on supervoxels, still apply."
            : "The neuron's root today.",
      );
    }
    if (today !== undefined && !this.state.hideProofread) {
      const mark = this.session.proofreadMark(today);
      if (mark !== undefined) {
        chip(
          proofreadText(mark, this.session.layerDatastack()),
          "Proofreading status, read now from the dataset's tables in CAVE.",
          "neuroglancer-twig-capture-tag-proofread",
          ...(isKnownCell(mark)
            ? ["neuroglancer-twig-capture-tag-proofread-yes"]
            : []),
        );
      }
    }
    const model =
      result.models?.stage_c?.name ??
      result.models?.stage_b?.name ??
      result.models?.stage_a?.name;
    const run = [
      result.score_kind ? `score: ${result.score_kind.replace(/_/g, " ")}` : "",
      model ?? "",
      result.timestamp ? result.timestamp.replace("T", " ").slice(0, 16) : "",
      typeof result.benchmark?.total_seconds === "number"
        ? `${Math.round(result.benchmark.total_seconds)} s`
        : "",
    ].filter(Boolean);
    if (run.length) text(run.join(" · "), result.name);
    if (result.dropped.count > 0) {
      chip(
        `${result.dropped.count} unusable`,
        "Sites in the file that could not be used:\n" +
          result.dropped.reasons.join("\n"),
        "neuroglancer-twig-capture-tag-warn",
      );
    }
    const foreign = this.session.foreignReason(result);
    if (foreign !== undefined) {
      chip(
        result.dataset === undefined ? "no dataset" : "another dataset",
        `${foreign[0].toUpperCase()}${foreign.slice(1)}. Rows here only ` +
          "move the view.",
        "neuroglancer-twig-capture-tag-warn",
      );
    }
  }

  private makeRow(
    result: SplitResult,
    site: SplitSite,
    rank: number,
    allowed: boolean,
  ): HTMLElement {
    const status = this.session.status(result, site);
    const row = document.createElement("div");
    row.classList.add("neuroglancer-twig-capture-row");
    row.title = siteTooltip(site, status);
    // The row being looked at: clicked here, or named by a shared link.
    // Marked, and scrolled to once.
    if (this.state.site && site.id === this.state.site) {
      row.classList.add("neuroglancer-twig-capture-row-shared");
      if (!this.scrolledToShared) {
        this.scrolledToShared = true;
        setTimeout(() => {
          // Whichever element is that row by now: a render in between will
          // have replaced the one built here.
          this.listEl
            .querySelector(".neuroglancer-twig-capture-row-shared")
            ?.scrollIntoView({ block: "center" });
        }, 0);
      }
    }
    const executed = status.verdict?.tag === "split_executed";
    // A split was recorded AND the two sides are one cell today: the cut
    // was undone, or merged back. The site is uncut and can be judged, and
    // cut, again.
    const rejoined = executed && status.joined;
    // Cut, as far as the row can tell: what the graph says today, a cut
    // made here still to be recorded, or a recorded split whose sides have
    // not been looked up yet (the sweep is on its way, or failed; a click
    // on the row looks them up). The session decides again, from fresh
    // lookups, whatever is drawn here.
    const cut =
      status.separated !== undefined ||
      status.unrecorded ||
      (executed && !status.joined);
    if (status.verdict !== undefined) {
      row.classList.add("neuroglancer-twig-capture-row-done");
    }

    const main = document.createElement("div");
    main.classList.add("neuroglancer-twig-capture-main");
    if (this.all !== undefined && result.root_id !== undefined) {
      const cell = document.createElement("span");
      cell.classList.add("neuroglancer-twig-capture-tag");
      cell.classList.add("neuroglancer-twig-capture-tag-neuron");
      cell.textContent = `…${result.root_id.slice(-6)}`;
      cell.title = `Neuron ${result.root_id}.`;
      main.appendChild(cell);
    }
    const add = (text: string, title: string, ...classes: string[]) => {
      const el = document.createElement("span");
      el.classList.add(...classes);
      el.textContent = text;
      if (title) el.title = title;
      main.appendChild(el);
      return el;
    };
    add(`${rank}`, "", "neuroglancer-twig-splitter-rank");
    add(
      fmt(site.score),
      "Probability that the two sides should be separate.",
      "neuroglancer-twig-capture-prob",
    );
    for (const stage of ["a", "b", "c"] as const) {
      const value = site.stages[stage];
      if (value === null) continue;
      add(
        stage.toUpperCase(),
        `Stage ${stage.toUpperCase()} score ${fmt(value, 3)}; higher means more likely a false merge.`,
        "neuroglancer-twig-capture-tag",
        "neuroglancer-twig-splitter-stage",
      );
    }
    for (const [flag, value] of Object.entries(site.flags)) {
      if (value !== true) continue;
      add(
        FLAG_LABELS[flag] ?? flag,
        FLAG_HELP[flag] ?? "",
        "neuroglancer-twig-capture-tag",
        "neuroglancer-twig-capture-tag-warn",
      );
    }
    const spacer = document.createElement("span");
    spacer.classList.add("neuroglancer-twig-capture-id");
    main.appendChild(spacer);
    // Status: one chip. A post in flight, else what the graph says, else
    // the latest verdict.
    if (status.posting) {
      add("…", "Saving.", "neuroglancer-twig-capture-tag");
    } else if (status.unrecorded) {
      add(
        "cut, not recorded",
        "The cut was made but its record did not reach CAVE. Press Record split.",
        "neuroglancer-twig-capture-tag",
        "neuroglancer-twig-capture-tag-warn",
      );
    } else if (status.verdict !== undefined) {
      add(
        SPLIT_VERDICT_LABELS[status.verdict.tag],
        rejoined
          ? "The latest verdict in CAVE. The two sides are one cell again " +
              "today, so the site can be judged or cut again."
          : status.verdict.found
            ? "The latest verdict in CAVE, for a site found already separated."
            : "The latest verdict recorded in CAVE.",
        "neuroglancer-twig-capture-tag",
        `neuroglancer-twig-splitter-verdict-${status.verdict.tag}`,
      );
    } else if (status.separated !== undefined) {
      add(
        "already separated",
        "The two sides are separate cells today, from an edit made outside " +
          "this pane. Press Record split to record it.",
        "neuroglancer-twig-capture-tag",
        "neuroglancer-twig-splitter-verdict-split_executed",
      );
    }
    if (rejoined && !status.posting && !status.unrecorded) {
      add(
        "one cell again",
        "A split is recorded here, but the two sides are one cell today: " +
          "the cut was undone or merged back.",
        "neuroglancer-twig-capture-tag",
        "neuroglancer-twig-capture-tag-warn",
      );
    }
    if (status.armed) {
      add(
        "in multicut",
        "This site's points are in the multicut tool: red is side A, blue " +
          "side B. Press Split, or Submit in the tool.",
        "neuroglancer-twig-capture-tag",
        "neuroglancer-twig-splitter-armed",
      );
    }
    row.appendChild(main);

    const metaline = document.createElement("div");
    metaline.classList.add("neuroglancer-twig-capture-metaline");
    metaline.classList.add("neuroglancer-twig-splitter-metaline");
    const meta = document.createElement("span");
    meta.classList.add("neuroglancer-twig-capture-meta");
    const size = separatedText(site);
    meta.textContent = [
      size ? `smaller side ${size}` : "",
      site.cut.area_nm2 !== null ? `cut ${areaText(site.cut.area_nm2)}` : "",
      site.cut.mean_affinity !== null
        ? `affinity ${fmt(site.cut.mean_affinity)}`
        : "",
    ]
      .filter(Boolean)
      .join(" · ");
    metaline.appendChild(meta);

    // Verdict buttons, only where a verdict may be written. The row itself
    // still navigates and fills the multicut tool without them.
    if (allowed || this.all !== undefined) {
      const actions = document.createElement("div");
      actions.classList.add("neuroglancer-twig-capture-actions");
      metaline.appendChild(actions);
      if (allowed)
        this.addVerdictButtons(actions, result, site, status, cut, {
          executed,
          rejoined,
        });
      if (this.all !== undefined) {
        actions.appendChild(
          this.button("Neuron", "List this neuron's suggestions alone.", () =>
            this.openResult(result),
          ),
        );
      }
    }
    row.appendChild(metaline);
    row.addEventListener("click", () => void this.goTo(result, site, false));
    return row;
  }

  /** Split, Not a split and Unsure of one row. */
  private addVerdictButtons(
    actions: HTMLElement,
    result: SplitResult,
    site: SplitSite,
    status: SiteStatus,
    cut: boolean,
    { executed, rejoined }: { executed: boolean; rejoined: boolean },
  ) {
    // "Record split" in two cases, and they write different rows:
    //   - a cut made from this pane whose record did not go through: its
    //     operation id is still held, and the row carries it;
    //   - a site FOUND already separated, by an edit this pane did not
    //     see, with no split recorded for it: the reviewer may record
    //     that, as a row marked found=separated and without op=. Only on
    //     this click, never by itself; the session checks it all again.
    const record = status.unrecorded;
    const found =
      !record && status.separated !== undefined && !status.splitRecorded;
    const split = this.button(
      status.posting ? "…" : record || found ? "Record split" : "Split",
      record
        ? "Record in CAVE the cut you made here, with its operation id."
        : found
          ? "Record in CAVE a split found already separated, without an " +
            "operation id."
          : executed && !rejoined
            ? "This split is already recorded."
            : status.separated !== undefined
              ? "The two sides are already separate and a split is " +
                "recorded. Click the row to see them."
              : "Cut the two sides apart in the shared segmentation and " +
                "record the split. Click the row first to see them.",
      found
        ? () => void this.session.recordFound(result, site)
        : () => void this.splitAndAdvance(result, site),
    );
    split.disabled = status.posting || (cut && !record && !found);
    actions.appendChild(split);
    for (const [verdict, label, help] of [
      ["split_rejected", "Not a split", "this is one cell here."],
      ["split_unsure", "Unsure", "this needs a second opinion."],
    ] as const) {
      const b = this.button(
        status.posting ? "…" : label,
        cut
          ? "Already cut, so there is no decision left to record."
          : `Record in twig_capture_decisions that ${help}`,
        () => {
          // Taken before the verdict, which may filter this row out.
          const next = this.siteAfter(site);
          void this.ruleAndAdvance(result, site, verdict, next);
        },
      );
      b.disabled = status.posting || cut;
      actions.appendChild(b);
    }
  }

  // ---- acting on a row -------------------------------------------------------

  /** The next site of the list still to be judged, if there is one. */
  private siteAfter(site: SplitSite): Row | undefined {
    const rows = this.filteredRows(this.listed());
    const i = rows.findIndex((row) => row.site === site);
    return rows.slice(i + 1).find((row) => {
      const status = this.session.status(row.result, row.site);
      return (
        status.verdict === undefined &&
        !status.posting &&
        !status.unrecorded &&
        status.separated === undefined
      );
    });
  }

  private advanceTo(result: SplitResult, next: Row | undefined) {
    // Not from a tab hidden while the server worked: it would move the view.
    if (this.wasDisposed) return;
    if (!this.nextAfterRuling || !this.listed().includes(result)) return;
    if (next === undefined) {
      this.message("that was the last suggestion of this list.", 3000);
      return;
    }
    void this.goTo(next.result, next.site, false);
  }

  /** Record, then move on; a ruling that was not saved stays on screen. */
  private async ruleAndAdvance(
    result: SplitResult,
    site: SplitSite,
    verdict: "split_rejected" | "split_unsure",
    next: Row | undefined,
  ) {
    const marked = this.state.site;
    if (!(await this.session.recordVerdict(result, site, verdict))) return;
    // The reviewer may have gone to another row meanwhile.
    if (this.state.site === marked) this.advanceTo(result, next);
  }

  /** Cut, then move on; unless this very cut was made, stay. */
  private async splitAndAdvance(result: SplitResult, site: SplitSite) {
    const next = this.siteAfter(site);
    const outcome = await this.goTo(result, site, true);
    // The reviewer may have gone to another row while the server worked.
    if (this.state.site !== site.id) return;
    if (outcome === "submitted" || outcome === "recorded") {
      this.advanceTo(result, next);
    }
  }

  /**
   * Go to a site and arm it. From a row click, or the Split button, which
   * first retries the record of a cut made here (TwigSplitterSession.split).
   */
  private async goTo(result: SplitResult, site: SplitSite, viaButton: boolean) {
    // In the all-neurons list the session follows the row's own file.
    if (this.all !== undefined) this.session.fileOpened(result);
    this.state.site = site.id;
    // The reviewer just clicked this row: it is on screen already.
    this.seekingMarked = false;
    this.scrolledToShared = true;
    this.publish();
    this.render();
    if (!flyToNm(this.layer, site.center_nm)) {
      this.message(
        "the viewer's coordinate space is not in metres; cannot navigate.",
        4000,
      );
    }
    // The session resolves today's roots, fills the multicut tool and opens
    // it; it reports through StatusMessage and its `changed` re-renders.
    return viaButton
      ? await this.session.split(result, site)
      : await this.session.arm(result, site);
  }

  // ---- today's roots for the rows on screen ----------------------------------

  /**
   * Label rows that are already separated: resolve the representative
   * supervoxels of the rows on this page, at most 200 lookups, eight at a
   * time. Each supervoxel is asked once per file and roots epoch. Progress
   * is patched into one line; the list is rebuilt once, at the end.
   *
   * A sweep that meets a failing lookup stops there, and this page is not
   * swept again until the roots epoch changes (the reload button, a cut):
   * the lookups are made unasked, and a server that is down is not to be
   * asked a hundred times a page. One line under the list says so.
   */
  private async maybeSweep(result: SplitResult, shown: readonly SplitSite[]) {
    const stallKey = `${result.name}|${this.session.rootsEpoch}|${this.page}`;
    // The line about a failed sweep is about one page of one file.
    if (!this.sweeping && this.sweepNote && this.sweepNote !== stallKey) {
      this.sweepNote = "";
      this.checkEl.textContent = "";
    }
    if (
      this.sweeping ||
      this.session.wasDisposed ||
      !this.session.hasGraph() ||
      this.session.foreign(result)
    ) {
      return;
    }
    const key = `${result.name}|${this.session.rootsEpoch}`;
    if (this.sweepStalled === stallKey) return;
    if (this.swept.key !== key) this.swept = { key, svs: new Set() };
    const swept = this.swept;
    const todo = shown.filter(
      (s) =>
        !swept.svs.has(s.side_a.point.supervoxel_id) ||
        !swept.svs.has(s.side_b.point.supervoxel_id),
    );
    if (todo.length === 0) return;
    const page = this.page;
    // Still the list this sweep was started for?
    const current = () =>
      !this.wasDisposed &&
      this.result === result &&
      this.page === page &&
      this.swept === swept;
    this.sweeping = true;
    let finished = false;
    let failed = false;
    try {
      const outcome = await this.session.sweep(
        result,
        todo,
        current,
        (done, total) => {
          if (this.wasDisposed) return;
          this.checkEl.textContent = `checking roots ${done}/${total}`;
        },
      );
      finished = outcome === "done";
      failed = outcome === "failed";
      if (finished) {
        for (const s of todo) {
          swept.svs.add(s.side_a.point.supervoxel_id);
          swept.svs.add(s.side_b.point.supervoxel_id);
        }
      }
    } finally {
      this.sweeping = false;
      if (!this.wasDisposed) {
        this.checkEl.textContent = "";
        if (finished || !current()) {
          // Once, with every root in hand. If the file or page changed
          // meanwhile this also starts the sweep for the rows now showing.
          this.render();
        } else {
          // It stopped short and nothing here changed: a lookup failed, or
          // the reason is the session's (disposed with its layer, or the
          // graph went away), and it will be the same next time. Rendering
          // would start the same sweep again, without end and without a
          // pause; wait for the roots epoch to change (a reload, a cut)
          // instead.
          this.sweepStalled = stallKey;
          if (failed) {
            this.sweepNote = stallKey;
            this.checkEl.textContent =
              "today's roots could not be looked up for every row here; " +
              "↻ tries again";
            // With the roots that did arrive.
            this.render();
          }
        }
      }
    }
  }
}
