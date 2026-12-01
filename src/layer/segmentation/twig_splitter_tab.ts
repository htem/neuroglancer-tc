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
 * reviewer looks, and either submits the cut IN THAT TOOL or records "Not a
 * split" / "Unsure" here.
 *
 * THIS TAB NEVER EDITS THE SEGMENTATION. The cut goes through Neuroglancer's
 * multicut code and is confirmed there (Submit, or Enter). When that cut
 * separates the two sides, the session records split_executed with the
 * operation id. Verdicts are rows in the CAVE table twig_capture_decisions,
 * in a tag family the merge pane never reads.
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
  SPLIT_RESULT_FILE_PATTERN,
  fetchCatalogIndex,
  readStoredCatalogUrl,
  storeCatalogUrl,
} from "#src/layer/segmentation/twig_catalog.js";
import { releaseFocusAfterUse } from "#src/layer/segmentation/twig_focus.js";
import { datasetForUrls } from "#src/layer/segmentation/twig_inference/datasets.js";
import { flyToNm, sourceUrls } from "#src/layer/segmentation/twig_layer.js";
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
  newestForRoot,
  parseSplitResult,
  smallerSideText,
  splitCatalogEntries,
} from "#src/layer/segmentation/twig_splitter_result.js";
import type {
  SiteStatus,
  TwigSplitterSession,
} from "#src/layer/segmentation/twig_splitter_session.js";
import type { TwigSplitterState } from "#src/layer/segmentation/twig_splitter_state.js";
import { StatusMessage } from "#src/status.js";
import { removeChildren } from "#src/util/dom.js";
import { Tab } from "#src/widget/tab_view.js";

/**
 * Version of THIS TAB, shown in its footer. Bump it with any change a
 * reviewer could notice; it is what they quote in a bug report.
 *
 * v0.1 (2026-11-30): first version. Catalog of split results, site list
 * with filters, pre-fill of the multicut tool, verdicts in CAVE.
 */
const TWIG_SPLITTER_VERSION = "v0.1";
const TWIG_SPLITTER_DATE = "20261130";

/**
 * The remembered split catalog, per browser and per dataset. Its own key, so
 * it can never overwrite the merge pane's remembered directory.
 */
const SPLIT_CATALOG_URL_KEY = "neuroglancer-twig-splitter-catalog-url";

/** Rows per page. A neuron can have hundreds of sites. */
const PAGE = 100;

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
  private catalog: SplitCatalogEntry[] = [];
  /** Bumped per catalog load; an older load that returns late is dropped. */
  private catalogLoad = 0;
  /** The open result file. */
  private result: SplitResult | undefined;
  /** Bumped per file open; an older fetch that returns late is dropped. */
  private fileLoad = 0;
  private page = 0;

  private catalogStatus = document.createElement("span");
  private rootInput = document.createElement("input");
  private rootList = document.createElement("datalist");
  private runSelect = document.createElement("select");
  private scoreInput = document.createElement("input");
  private reviewSelect = document.createElement("select");
  private sortSelect = document.createElement("select");
  private summary = document.createElement("div");
  private countEl = document.createElement("span");
  private checkEl = document.createElement("span");
  private listEl = document.createElement("div");

  /** What the list last showed, to keep the scroll position across renders. */
  private lastRendered = "";
  /** The shared link's row has been scrolled to; do it once only. */
  private scrolledToShared = false;
  private renderPending = false;
  /** True while this tab itself is dispatching the state's `changed`. */
  private publishing = false;
  private sweeping = false;
  /** Supervoxels a finished sweep has asked about, per file and roots epoch. */
  private swept = { key: "", svs: new Set<string>() };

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
    element.appendChild(this.makeFilterRow());
    const countRow = document.createElement("div");
    countRow.classList.add("neuroglancer-twig-capture-countrow");
    this.countEl.classList.add("neuroglancer-twig-capture-count");
    this.checkEl.classList.add("neuroglancer-twig-capture-status");
    countRow.appendChild(this.countEl);
    countRow.appendChild(this.checkEl);
    element.appendChild(countRow);
    this.listEl.classList.add("neuroglancer-twig-capture-list");
    element.appendChild(this.listEl);

    const footer = document.createElement("div");
    footer.classList.add("neuroglancer-twig-capture-version");
    footer.textContent = `Twig Splitter ${TWIG_SPLITTER_VERSION} · ${TWIG_SPLITTER_DATE}`;
    footer.title =
      "Quote this when reporting anything odd. A cut is made in the " +
      "multicut tool, goes to the chunkedgraph and is attributed to you.";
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
    }
    this.render();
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
    if (want && want !== this.result?.name && this.catalogUrl) {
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
      "A directory of split_<root>_<date>_<time>.json files served over " +
      "HTTP, with an index.json. Not the merge results directory. " +
      "Remembered in this browser.";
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
        this.catalog = [];
        this.rootInput.disabled = true;
        this.catalogStatus.textContent = "";
      }
      this.catalogUrl = value;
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
        "Re-read index.json, the recorded verdicts and today's roots. New " +
          "results and other reviewers' verdicts do not appear on their own.",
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
    this.rootInput.addEventListener("input", () => {
      const value = this.rootInput.value.trim();
      if (value && this.catalog.some((e) => e.root_id === value)) {
        open();
        this.rootInput.blur();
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
    row.appendChild(search);

    if (this.catalogUrl) void this.loadCatalog(false);
    return row;
  }

  private reload() {
    this.session.forgetRoots();
    this.swept = { key: "", svs: new Set() };
    void this.session.loadDecisions(true);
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
        SPLIT_RESULT_FILE_PATTERN,
      );
      if (load !== this.catalogLoad || this.wasDisposed) return;
      // Names recovered from a listing matched the split pattern, which is
      // all a listing can say about a file's mode.
      this.catalog = splitCatalogEntries(
        index.fromListing
          ? index.results.map((e) => ({ ...(e as object), mode: "split" }))
          : index.results,
      );
      this.rootInput.disabled = this.catalog.length === 0;
      this.catalogStatus.textContent = `${this.catalog.length} file(s)`;
      this.catalogStatus.title = index.generated
        ? `index generated ${index.generated}`
        : "";
      removeChildren(this.rootList);
      const seen = new Set<string>();
      for (const entry of this.catalog) {
        if (seen.has(entry.root_id)) continue;
        seen.add(entry.root_id);
        const option = document.createElement("option");
        option.value = entry.root_id;
        const newest = newestForRoot(this.catalog, entry.root_id) ?? entry;
        option.label =
          newest.site_count !== undefined ? `${newest.site_count} site(s)` : "";
        this.rootList.appendChild(option);
      }
      this.syncRunSelect();
      // A shared link names a FILE. Open it here, once the catalog is in
      // hand, unless it is already showing.
      const want = this.state.file;
      if (want && want !== this.result?.name) void this.openFile(want);
    } catch (e) {
      if (load !== this.catalogLoad || this.wasDisposed) return;
      this.catalog = [];
      this.rootInput.disabled = true;
      this.catalogStatus.textContent = "unreachable";
      this.message(
        `could not read ${base} (${e}). The directory needs an index.json ` +
          "or a browsable listing, and must send Access-Control-Allow-Origin.",
        6000,
      );
    }
  }

  /** The newest run of a root. */
  private openRoot(root: string) {
    if (!root) return;
    const entry = newestForRoot(this.catalog, root);
    if (entry === undefined) {
      this.message(`no split results for root ${root} in this catalog.`, 4000);
      return;
    }
    // Both `input` and `change` reach here for one pick; once is enough.
    if (this.result?.name === entry.file) return;
    void this.openFile(entry.file);
  }

  private syncRunSelect() {
    removeChildren(this.runSelect);
    const result = this.result;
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

  // ---- opening a result ------------------------------------------------------

  /** ONE request: the file. Only names of the split kind are fetched. */
  private async openFile(name: string) {
    if (
      !SPLIT_RESULT_FILE_PATTERN.test(name) &&
      !this.catalog.some((e) => e.file === name)
    ) {
      this.message(`"${name}" is not a split result file name.`, 5000);
      return;
    }
    const load = ++this.fileLoad;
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
    }
  }

  /**
   * Show a parsed result. Everything that opens one comes through here, so
   * a result that never was a file (one computed in this browser, later)
   * can be shown the same way.
   */
  openResult(result: SplitResult) {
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

  private closeResult() {
    if (this.result === undefined && !this.state.file) return;
    this.fileLoad++;
    this.result = undefined;
    this.page = 0;
    this.state.file = "";
    this.state.site = "";
    this.state.catalogUrl = "";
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
    void this.session.loadDecisions();
  }

  // ---- filters ---------------------------------------------------------------

  private makeFilterRow(): HTMLElement {
    const row = document.createElement("div");
    row.classList.add("neuroglancer-twig-capture-filters");

    const scoreWrap = document.createElement("label");
    scoreWrap.textContent = "score ≥";
    scoreWrap.title =
      "Keep sites whose score is at least this. The score is the " +
      "probability that the two sides should be separate. Sites with no " +
      "score are shown only at 0.";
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
      "Filter on the latest verdict recorded in CAVE for each site.",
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
        ["file", "file order"],
      ],
      (v) => {
        this.state.sortKey = v as SplitSortKey;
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
  }

  /** May verdicts be written for the open file? Buttons and filter follow. */
  private allowed(result: SplitResult): boolean {
    return this.session.refusal(result) === undefined;
  }

  private filtered(result: SplitResult): SplitSite[] {
    return filterAndSortSites(
      result.sites,
      {
        minScore: this.state.minScore,
        review: this.state.review,
        sortKey: this.state.sortKey,
      },
      // With no verdicts to filter on, "reviewed" would hide every row.
      this.allowed(result),
      (site) => this.session.verdict(result.src, site.id)?.tag,
    );
  }

  // ---- rendering -------------------------------------------------------------

  private render() {
    const result = this.result;
    // Keep the scroll position across a rebuild of the SAME list: every
    // verdict re-renders, and losing one's place two hundred rows down is
    // what makes a review tool unusable.
    const listName = result === undefined ? "" : `${result.name}|${this.page}`;
    const keptScrollTop =
      listName !== "" && listName === this.lastRendered
        ? this.listEl.scrollTop
        : 0;
    this.lastRendered = listName;
    removeChildren(this.summary);
    removeChildren(this.listEl);
    this.reviewSelect.disabled = result !== undefined && !this.allowed(result);
    this.reviewSelect.title = this.reviewSelect.disabled
      ? "Verdicts are not recorded for this layer or file, so there is " +
        "nothing to filter on."
      : "";

    if (result === undefined) {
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

    const rows = this.filtered(result);
    const pages = Math.max(1, Math.ceil(rows.length / PAGE));
    if (this.page >= pages) this.page = pages - 1;
    const shown = rows.slice(this.page * PAGE, (this.page + 1) * PAGE);
    this.renderSummary(result);
    this.countEl.textContent =
      `${rows.length} of ${result.sites.length} site(s)` +
      (pages > 1 ? ` · page ${this.page + 1} of ${pages}` : "");

    if (rows.length === 0) {
      const hint = document.createElement("div");
      hint.classList.add("neuroglancer-twig-capture-hint");
      hint.textContent =
        result.sites.length === 0
          ? "This run suggested no sites."
          : "No site passes the filters.";
      this.listEl.appendChild(hint);
    }
    const allowed = this.allowed(result);
    shown.forEach((site, i) => {
      this.listEl.appendChild(
        this.makeRow(result, site, this.page * PAGE + i + 1, allowed),
      );
    });
    if (pages > 1) {
      const pager = document.createElement("div");
      pager.classList.add("neuroglancer-twig-capture-actions");
      pager.classList.add("neuroglancer-twig-splitter-pager");
      const go = (delta: number) => {
        this.page += delta;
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
    void this.maybeSweep(result, shown);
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
              "its sites are anchored on supervoxels and are still valid."
            : "The neuron's root today.",
      );
    }
    if (today !== undefined) {
      const mark = this.session.proofreadMark(today);
      if (mark !== undefined) {
        chip(
          proofreadText(mark, this.session.layerDatastack()),
          "From the dataset's proofreading tables in CAVE, read now.",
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
    if (this.session.foreign(result)) {
      chip(
        "another dataset",
        `This result is for ${result.dataset}, but the layer is ` +
          `${this.session.layerDatastack()}. Rows only navigate: nothing ` +
          "is looked up, placed in the multicut tool or recorded.",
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
    const cut = status.separated !== undefined || status.unrecorded || executed;
    if (status.verdict !== undefined) {
      row.classList.add("neuroglancer-twig-capture-row-done");
    }

    const main = document.createElement("div");
    main.classList.add("neuroglancer-twig-capture-main");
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
        `Stage ${stage.toUpperCase()} score ${fmt(value, 3)} (high = more likely a false merge).`,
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
        "The latest verdict recorded in CAVE.",
        "neuroglancer-twig-capture-tag",
        `neuroglancer-twig-splitter-verdict-${status.verdict.tag}`,
      );
    } else if (status.separated !== undefined) {
      add(
        "already separated",
        "The two sides are different cells today.",
        "neuroglancer-twig-capture-tag",
        "neuroglancer-twig-splitter-verdict-split_executed",
      );
    }
    if (status.armed) {
      add(
        "in multicut",
        "This site's points are in the multicut tool: red is side A, blue " +
          "side B. Submit the cut there.",
        "neuroglancer-twig-capture-tag",
        "neuroglancer-twig-splitter-armed",
      );
    }
    row.appendChild(main);

    const metaline = document.createElement("div");
    metaline.classList.add("neuroglancer-twig-capture-metaline");
    const meta = document.createElement("span");
    meta.classList.add("neuroglancer-twig-capture-meta");
    const size = smallerSideText(site);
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
    if (allowed) {
      const actions = document.createElement("div");
      actions.classList.add("neuroglancer-twig-capture-actions");
      const record =
        status.unrecorded || (status.separated !== undefined && !executed);
      const split = this.button(
        status.posting ? "…" : record ? "Record split" : "Split",
        record
          ? "Record in CAVE that this site was split. It is already cut; " +
              "nothing in the segmentation changes."
          : executed
            ? "This split is already recorded."
            : "Go there and put the two sides into the multicut tool. " +
              "Nothing is cut until you submit it there; a cut that " +
              "separates the two sides is then recorded as a split.",
        () => void this.goTo(result, site, true),
      );
      split.disabled = status.posting || (executed && !status.unrecorded);
      actions.appendChild(split);
      for (const [verdict, label, help] of [
        ["split_rejected", "Not a split", "Record that this is one cell here."],
        ["split_unsure", "Unsure", "Record that this needs a second opinion."],
      ] as const) {
        const b = this.button(
          status.posting ? "…" : label,
          cut
            ? "This site is already cut, so there is no split decision " +
                "left to record."
            : `${help} Writes a row to twig_capture_decisions in CAVE, ` +
                "attributed to you. It does not change the segmentation.",
          () => void this.session.recordVerdict(result, site, verdict),
        );
        b.disabled = status.posting || cut;
        actions.appendChild(b);
      }
      metaline.appendChild(actions);
    }
    row.appendChild(metaline);
    row.addEventListener("click", () => void this.goTo(result, site, false));
    return row;
  }

  // ---- acting on a row -------------------------------------------------------

  /**
   * Go to a site and arm it. From a row click, or the Split button, which
   * first records a cut that is already made (see TwigSplitterSession.split).
   */
  private async goTo(result: SplitResult, site: SplitSite, viaButton: boolean) {
    this.state.site = site.id;
    // The reviewer just clicked this row: it is on screen already.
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
    if (viaButton) await this.session.split(result, site);
    else await this.session.arm(result, site);
  }

  // ---- today's roots for the rows on screen ----------------------------------

  /**
   * Label rows that are already separated: resolve the representative
   * supervoxels of the rows on this page, at most 200 lookups, eight at a
   * time. Each supervoxel is asked once per file and roots epoch. Progress
   * is patched into one line; the list is rebuilt once, at the end.
   */
  private async maybeSweep(result: SplitResult, shown: readonly SplitSite[]) {
    if (
      this.sweeping ||
      !this.session.hasGraph() ||
      this.session.foreign(result)
    ) {
      return;
    }
    const key = `${result.name}|${this.session.rootsEpoch}`;
    if (this.swept.key !== key) this.swept = { key, svs: new Set() };
    const swept = this.swept;
    const todo = shown.filter(
      (s) =>
        !swept.svs.has(s.side_a.point.supervoxel_id) ||
        !swept.svs.has(s.side_b.point.supervoxel_id),
    );
    if (todo.length === 0) return;
    const page = this.page;
    this.sweeping = true;
    try {
      const finished = await this.session.sweep(
        result,
        todo,
        () =>
          !this.wasDisposed &&
          this.result === result &&
          this.page === page &&
          this.swept === swept,
        (done, total) => {
          if (this.wasDisposed) return;
          this.checkEl.textContent = `checking roots ${done}/${total}`;
        },
      );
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
        // Once, with every root in hand. If the page changed meanwhile this
        // also starts the sweep for the rows now showing.
        this.render();
      }
    }
  }
}
