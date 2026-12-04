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
 * The swap list of the Twig Splitter tab, shown in place of the split list
 * when the catalogue holds swap files. Controls and rows only: verdicts and
 * the swap on screen are in TwigSwapSession.
 *
 * Blinded: rows are in the file's order and show an id and the object the
 * cut is on.
 */

import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import { flyToNm } from "#src/layer/segmentation/twig_layer.js";
import { runPool } from "#src/layer/segmentation/twig_pool.js";
import type { TwigSplitterState } from "#src/layer/segmentation/twig_splitter_state.js";
import type { SwapVerdict } from "#src/layer/segmentation/twig_swap_decisions.js";
import {
  SWAP_TAGS,
  SWAP_VERDICT_LABELS,
  swapKey,
} from "#src/layer/segmentation/twig_swap_decisions.js";
import type {
  SwapCatalogEntry,
  SwapResult,
  SwapSite,
} from "#src/layer/segmentation/twig_swap_result.js";
import {
  parseSwapResult,
  shortSwapId,
  swapReviewFilter,
} from "#src/layer/segmentation/twig_swap_result.js";
import type { TwigSwapSession } from "#src/layer/segmentation/twig_swap_session.js";
import { removeChildren } from "#src/util/dom.js";

const VERDICT_HELP: Record<SwapVerdict, string> = {
  swap_correct: "Record that this swap is right.",
  swap_wrong_cut:
    "Record that the two ends belong together and the cut is wrong.",
  swap_wrong: "Record that this swap is wrong.",
  swap_unsure: "Record that this needs a second opinion.",
};

const FILES_AT_ONCE = 6;
const PAGE = 100;

/** What the pane needs of the tab it is in. */
export interface SwapPaneHost {
  layer: SegmentationUserLayer;
  state: TwigSplitterState;
  session: TwigSwapSession;
  button(label: string, title: string, onClick: () => void): HTMLButtonElement;
  message(text: string, ms?: number): void;
  publish(): void;
  /** The catalogue's directory, with a trailing slash. */
  base(): string;
  catalogUrl(): string;
  /** "next after ruling", shared with the split list. */
  nextLabel: HTMLElement;
  nextAfterRuling(): boolean;
}

interface Row {
  result: SwapResult;
  site: SwapSite;
}

export class SwapPane {
  element = document.createElement("div");
  active = false;

  private entries: SwapCatalogEntry[] = [];
  private results: SwapResult[] = [];
  /** `results` is every file's, for All. */
  private all = false;
  /** Bumped per open; an older fetch that returns late is dropped. */
  private load = 0;
  private fetching = "";
  private page = 0;
  private current: Row | undefined;
  private scrollTo = false;
  private lastRendered = "";

  private fileSelect = document.createElement("select");
  private reviewSelect = document.createElement("select");
  private fileCount = document.createElement("span");
  private countEl = document.createElement("span");
  private summary = document.createElement("div");
  private listEl = document.createElement("div");
  private nav = document.createElement("div");
  private prevFile: HTMLButtonElement;
  private nextFile: HTMLButtonElement;

  constructor(private host: SwapPaneHost) {
    const { element, fileSelect, reviewSelect, nav } = this;
    element.style.display = "contents";

    const files = document.createElement("div");
    files.classList.add("neuroglancer-twig-capture-controls");
    fileSelect.classList.add("neuroglancer-twig-capture-select");
    fileSelect.title = "Swap files of this directory.";
    fileSelect.addEventListener("change", () => {
      if (fileSelect.value) void this.open(fileSelect.value);
    });
    files.append(
      fileSelect,
      host.button(
        "All",
        "List the swaps of every file in this directory together.",
        () => void this.showAll(),
      ),
    );

    nav.classList.add("neuroglancer-twig-capture-controls");
    this.prevFile = host.button("‹ File", "The file before this one.", () =>
      this.stepFile(-1),
    );
    this.nextFile = host.button("File ›", "The next file of the list.", () =>
      this.stepFile(1),
    );
    this.fileCount.classList.add("neuroglancer-twig-capture-status");
    nav.append(this.prevFile, this.nextFile, this.fileCount);

    const filters = document.createElement("div");
    filters.classList.add("neuroglancer-twig-capture-filters");
    const wrap = document.createElement("label");
    wrap.textContent = "review";
    wrap.title = "Filter by each swap's latest verdict in CAVE.";
    for (const [value, text] of [
      ["none", "not reviewed"],
      ["any", "any"],
      ["done", "reviewed"],
    ]) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = text;
      reviewSelect.appendChild(option);
    }
    reviewSelect.addEventListener("change", () => {
      host.state.review = swapReviewFilter(reviewSelect.value);
      this.page = 0;
      host.publish();
      this.render();
    });
    wrap.appendChild(reviewSelect);
    filters.appendChild(wrap);

    this.summary.classList.add(
      "neuroglancer-twig-capture-summary",
      "neuroglancer-twig-splitter-summary",
    );
    const countRow = document.createElement("div");
    countRow.classList.add("neuroglancer-twig-capture-countrow");
    this.countEl.classList.add("neuroglancer-twig-capture-count");
    countRow.appendChild(this.countEl);
    this.listEl.classList.add("neuroglancer-twig-capture-list");
    element.append(files, nav, this.summary, filters, countRow, this.listEl);
  }

  // ---- files -----------------------------------------------------------------

  activate() {
    this.active = true;
    this.element.style.display = "contents";
    this.nav.appendChild(this.host.nextLabel);
  }

  deactivate() {
    this.active = false;
    this.element.style.display = "none";
    this.load++;
    this.fetching = "";
    this.results = [];
    this.all = false;
    this.current = undefined;
    this.host.session.clear();
    this.render();
  }

  /** The panel hides: the swap on screen stays, what is on its way does not. */
  dispose() {
    this.active = false;
    this.load++;
  }

  has(file: string): boolean {
    return this.entries.some((e) => e.file === file);
  }

  /** Take the catalogue, and open what the state names unless it is open. */
  setEntries(entries: SwapCatalogEntry[]) {
    this.entries = entries;
    removeChildren(this.fileSelect);
    for (const value of ["", ...entries.map((e) => e.file)]) {
      const option = document.createElement("option");
      const entry = entries.find((e) => e.file === value);
      option.value = value;
      option.textContent =
        value.replace(/^swap_|\.json$/g, "") +
        (entry?.site_count !== undefined ? `  (${entry.site_count})` : "");
      this.fileSelect.appendChild(option);
    }
    this.sync();
    this.render();
  }

  /** The state changed outside this pane, or the catalogue arrived. */
  sync() {
    const { state } = this.host;
    if (state.file) {
      if (this.has(state.file) && state.file !== this.openName()) {
        void this.open(state.file);
      }
    } else if (state.all && !this.all) {
      void this.showAll();
    }
  }

  /** The one file listed; "" for none or All. */
  private openName(): string {
    return this.all ? "" : (this.results[0]?.name ?? "");
  }

  private fileIndex(): number {
    const name = this.openName();
    return this.entries.findIndex((e) => e.file === name);
  }

  private stepFile(delta: number) {
    const i = this.fileIndex();
    const entry = this.entries[i < 0 ? 0 : i + delta];
    if (entry !== undefined) void this.open(entry.file);
  }

  private async fetchFile(name: string): Promise<SwapResult> {
    const response = await fetch(this.host.base() + name);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return parseSwapResult(name, await response.text());
  }

  async open(name: string) {
    if (!this.has(name)) {
      this.host.message(`"${name}" is not in this directory.`);
      return;
    }
    if (name === this.fetching) return;
    const load = ++this.load;
    this.fetching = name;
    try {
      const result = await this.fetchFile(name);
      if (load !== this.load) return;
      this.list([result], false);
    } catch (e) {
      if (load !== this.load) return;
      this.host.message(`could not open ${name}: ${e}`, 6000);
      return;
    } finally {
      if (load === this.load) this.fetching = "";
    }
    await this.goToFirst(load);
  }

  async showAll() {
    const { entries, host } = this;
    if (entries.length === 0) return;
    const load = ++this.load;
    this.fetching = "";
    let failed = 0;
    let done = 0;
    const loaded = await runPool(entries, FILES_AT_ONCE, async ({ file }) => {
      if (load !== this.load) return undefined;
      try {
        return await this.fetchFile(file);
      } catch {
        failed++;
        return undefined;
      } finally {
        if (load === this.load) {
          this.countEl.textContent = `loading ${++done} of ${entries.length} files`;
        }
      }
    });
    if (load !== this.load) return;
    if (failed > 0) host.message(`${failed} swap file(s) could not be read.`);
    this.list(
      loaded.filter((x) => x !== undefined),
      true,
    );
    await this.goToFirst(load);
  }

  private list(results: SwapResult[], all: boolean) {
    const { state, message } = this.host;
    this.results = results;
    this.all = all;
    this.page = 0;
    this.current = undefined;
    state.all = all;
    state.file = all ? "" : results[0].name;
    // A link must say where the results are.
    state.catalogUrl = this.host.catalogUrl();
    if (!this.rows(false).some((row) => row.site.id === state.site)) {
      state.site = "";
    }
    this.host.publish();
    this.render();
    for (const { name, dropped } of results) {
      if (dropped.count === 0) continue;
      message(
        `${dropped.count} swap(s) of ${name} could not be used ` +
          `(${dropped.reasons.join("; ")}).`,
        8000,
      );
    }
  }

  /** The swap a link names, or the first still to be judged. */
  private async goToFirst(load: number) {
    const { session, state } = this.host;
    await session.loadDecisions();
    // Not if the reviewer has opened something else or clicked a row.
    if (load !== this.load || this.current !== undefined) return;
    const named = this.rows(false).filter((r) => r.site.id === state.site);
    const onScreen = named.find(
      (r) => swapKey(r.result.src, r.site.id) === session.shown,
    );
    if (onScreen !== undefined) {
      // The panel was hidden and shown again: the view stays.
      this.mark(onScreen);
      return;
    }
    const row = named[0] ?? this.rows()[0];
    if (row === undefined) this.render();
    else this.goTo(row);
  }

  // ---- rows ------------------------------------------------------------------

  private rows(filtered = true): Row[] {
    const { session, state } = this.host;
    const review = swapReviewFilter(state.review);
    return this.results.flatMap((result) => {
      const allowed = session.refusal(result) === undefined;
      return result.sites
        .filter((site) => {
          if (!filtered || !allowed || review === "any") return true;
          const judged = session.verdict(result, site) !== undefined;
          return judged === (review === "done");
        })
        .map((site) => ({ result, site }));
    });
  }

  private mark(row: Row) {
    this.current = row;
    const i = this.rows().findIndex((r) => r.site === row.site);
    if (i >= 0) this.page = Math.floor(i / PAGE);
    this.scrollTo = true;
    this.render();
  }

  private goTo(row: Row) {
    const { host } = this;
    host.state.site = row.site.id;
    host.publish();
    this.mark(row);
    if (!flyToNm(host.layer, row.site.center_nm)) {
      host.message(
        "the viewer's coordinate space is not in metres; cannot navigate.",
        4000,
      );
    }
    void host.session.show(row.result, row.site);
  }

  /** The next swap of the list still to be judged. */
  private after(row: Row): Row | undefined {
    const { session } = this.host;
    const rows = this.rows();
    const i = rows.findIndex((r) => r.site === row.site);
    return rows
      .slice(i + 1)
      .find(
        (r) =>
          session.verdict(r.result, r.site) === undefined &&
          !session.isPosting(r.result, r.site),
      );
  }

  private async rule(row: Row, verdict: SwapVerdict) {
    const { host } = this;
    // Taken before the verdict, which may filter this row out.
    const next = this.after(row);
    const { current, load } = this;
    // A swap not on screen is shown first; the next press records it.
    if (host.session.shown !== swapKey(row.result.src, row.site.id)) {
      this.goTo(row);
      return;
    }
    if (!(await host.session.record(row.result, row.site, verdict))) return;
    // The reviewer may have gone elsewhere, or hidden the panel.
    if (!this.active || load !== this.load || this.current !== current) return;
    if (!host.nextAfterRuling()) return;
    if (next === undefined) {
      host.message("that was the last swap of this list.", 3000);
      return;
    }
    this.goTo(next);
  }

  // ---- rendering -------------------------------------------------------------

  render() {
    const { listEl, host, results } = this;
    const { session, state } = host;
    const i = this.fileIndex();
    const n = this.entries.length;
    this.fileSelect.value = this.openName();
    this.reviewSelect.value = swapReviewFilter(state.review);
    this.fileCount.textContent = i < 0 ? `${n} files` : `file ${i + 1} of ${n}`;
    this.prevFile.disabled = i <= 0;
    this.nextFile.disabled = n === 0 || i === n - 1;

    const rows = this.rows();
    const pages = Math.max(1, Math.ceil(rows.length / PAGE));
    this.page = Math.min(this.page, pages - 1);
    const listName = `${this.openName()}|${this.all}|${this.page}`;
    const scrollTop = listName === this.lastRendered ? listEl.scrollTop : 0;
    this.lastRendered = listName;
    this.renderSummary();
    removeChildren(listEl);
    const total = results.reduce((sum, r) => sum + r.sites.length, 0);
    this.countEl.textContent =
      results.length === 0
        ? ""
        : `${rows.length} of ${total} swap(s)` +
          (pages > 1 ? ` · page ${this.page + 1} of ${pages}` : "");
    for (const row of rows.slice(this.page * PAGE, (this.page + 1) * PAGE)) {
      listEl.appendChild(
        this.makeRow(row, session.refusal(row.result) === undefined),
      );
    }
    if (pages > 1) {
      const pager = document.createElement("div");
      pager.classList.add(
        "neuroglancer-twig-capture-actions",
        "neuroglancer-twig-splitter-pager",
      );
      const go = (delta: number) => {
        this.page += delta;
        listEl.scrollTop = 0;
        this.render();
      };
      const prev = host.button("‹ Previous", "", () => go(-1));
      prev.disabled = this.page === 0;
      const next = host.button("Next ›", "", () => go(1));
      next.disabled = this.page >= pages - 1;
      pager.append(prev, next);
      listEl.appendChild(pager);
    }
    listEl.scrollTop = scrollTop;
    if (this.scrollTo) {
      this.scrollTo = false;
      listEl
        .querySelector(".neuroglancer-twig-capture-row-shared")
        ?.scrollIntoView({ block: "nearest" });
    }
  }

  private renderSummary() {
    removeChildren(this.summary);
    for (const result of this.results) {
      const refusal = this.host.session.refusal(result);
      const { dropped } = result;
      if (dropped.count > 0) {
        this.warn(`${dropped.count} unusable`, dropped.reasons.join("\n"));
      }
      if (refusal !== undefined) {
        this.warn("no verdicts", `Verdicts are off: ${refusal}.`);
      }
    }
  }

  private warn(text: string, title: string) {
    const el = document.createElement("span");
    el.classList.add(
      "neuroglancer-twig-capture-tag",
      "neuroglancer-twig-capture-tag-warn",
    );
    el.textContent = text;
    el.title = title;
    this.summary.appendChild(el);
  }

  private makeRow(row: Row, allowed: boolean): HTMLElement {
    const { session } = this.host;
    const { result, site } = row;
    const verdict = session.verdict(result, site);
    const posting = session.isPosting(result, site);
    const el = document.createElement("div");
    el.classList.add("neuroglancer-twig-capture-row");
    el.title = [
      `swap ${site.id}`,
      `object 1: ${site.object_1}`,
      `object 2: ${site.object_2}`,
    ].join("\n");
    if (this.current?.site === site) {
      el.classList.add("neuroglancer-twig-capture-row-shared");
    }
    if (verdict !== undefined) {
      el.classList.add("neuroglancer-twig-capture-row-done");
    }
    const main = document.createElement("div");
    main.classList.add("neuroglancer-twig-capture-main");
    const add = (text: string, ...classes: string[]) => {
      const span = document.createElement("span");
      span.classList.add(...classes);
      span.textContent = text;
      main.appendChild(span);
    };
    add(shortSwapId(site.id), "neuroglancer-twig-capture-id");
    add(
      `cut on object ${site.cutObject}`,
      "neuroglancer-twig-capture-tag",
      "neuroglancer-twig-selector-split",
    );
    if (posting) {
      add("…", "neuroglancer-twig-capture-tag");
    } else if (verdict !== undefined) {
      add(SWAP_VERDICT_LABELS[verdict.tag], "neuroglancer-twig-capture-tag");
    }
    el.appendChild(main);
    if (allowed) {
      const actions = document.createElement("div");
      actions.classList.add("neuroglancer-twig-capture-actions");
      for (const tag of SWAP_TAGS) {
        const b = this.host.button(
          posting ? "…" : SWAP_VERDICT_LABELS[tag],
          VERDICT_HELP[tag],
          () => void this.rule(row, tag),
        );
        b.disabled = posting;
        actions.appendChild(b);
      }
      el.appendChild(actions);
    }
    el.addEventListener("click", () => this.goTo(row));
    return el;
  }
}
