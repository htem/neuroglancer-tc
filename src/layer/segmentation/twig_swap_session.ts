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
 * Swap review: what must outlive the tab. The verdict cache and writer, and
 * the swap on screen.
 *
 * IT NEVER EDITS THE SEGMENTATION. It reads roots, selects and colours
 * segments, draws points, shows the piece an option takes off in a helper
 * layer on the watershed and, on a press, writes one row in CAVE after
 * splitWriteRefusal. Nothing is put into the multicut tool.
 */

import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import {
  DecisionStore,
  decisionsAllowed,
} from "#src/layer/segmentation/twig_capture_decisions.js";
import { datasetForUrls } from "#src/layer/segmentation/twig_inference/datasets.js";
import {
  caveServer,
  showOnly,
  sourceUrls,
} from "#src/layer/segmentation/twig_layer.js";
import { splitWriteRefusal } from "#src/layer/segmentation/twig_splitter_decisions.js";
import type {
  SplitterConnection,
  SplitterGraph,
} from "#src/layer/segmentation/twig_splitter_prefill.js";
import { multicutInUse } from "#src/layer/segmentation/twig_splitter_prefill.js";
import type {
  OptionRuling,
  SwapChoice,
  SwapDecision,
} from "#src/layer/segmentation/twig_swap_decisions.js";
import {
  fetchSwapDecisions,
  foldSwapDecision,
  optionRuling,
  postSwapDecision,
  siteReviewed,
  swapKey,
} from "#src/layer/segmentation/twig_swap_decisions.js";
import type { SwapMarkLayer } from "#src/layer/segmentation/twig_swap_marks.js";
import type {
  SwapOption,
  SwapResult,
  SwapSite,
} from "#src/layer/segmentation/twig_swap_result.js";
import {
  SITE_FIELD_NM,
  offcutOf,
  siteField3d,
  swapMarks,
} from "#src/layer/segmentation/twig_swap_result.js";
import type { SwapViewLike } from "#src/layer/segmentation/twig_swap_view.js";
import { SwapView } from "#src/layer/segmentation/twig_swap_view.js";
import { StatusMessage } from "#src/status.js";
import { RefCounted } from "#src/util/disposable.js";
import { NullarySignal } from "#src/util/signal.js";

/** The verdicts are read again on opening a file once they are this old. */
const DECISIONS_MAX_AGE_MS = 30_000;

type TimedGraph = SplitterGraph & {
  getRoot?(id: bigint, timestamp?: number): Promise<bigint>;
};

export class TwigSwapSession extends RefCounted {
  changed = new NullarySignal();
  /** swapKey of the site on screen; "" when none is. */
  shown = "";
  /** The id of the option on screen; "" for the site as it is. */
  shownOption = "";
  /** The roots selected for the swap on screen; undefined until they are. */
  private selected: bigint[] | undefined;
  /** Show options done: the joined objects in one colour, pieces grey. */
  after = false;
  /** What is painted now, to paint again when AFTER flips. */
  private painted:
    | { roots: (bigint | undefined)[]; option?: SwapOption }
    | undefined;

  private shows = 0;
  private decisionStore: DecisionStore | undefined;
  private decisionsFor = "";
  private decisions = new Map<string, SwapDecision>();
  private decisionsAt = 0;
  private loading: Promise<void> | undefined;
  /** This session's own rows, kept over a read that started before them. */
  private ownPosts: { at: number; row: SwapDecision }[] = [];
  private posting = new Set<string>();

  constructor(
    public layer: SegmentationUserLayer,
    private marks: Pick<SwapMarkLayer, "draw" | "clear">,
    private notify: (text: string, ms: number) => void = (text, ms) => {
      StatusMessage.showTemporaryMessage(`Twig Splitter: ${text}`, ms);
    },
    private view: SwapViewLike = new SwapView(layer),
  ) {
    super();
  }

  protected makeStore(server: string, datastack: string): DecisionStore {
    return new DecisionStore(server, datastack);
  }

  private layerDatastack(): string | undefined {
    return datasetForUrls(sourceUrls(this.layer))?.datastack;
  }

  // ---- verdicts --------------------------------------------------------------

  /** Why a verdict on this file cannot be written; undefined when it can. */
  refusal(result: SwapResult): string | undefined {
    return splitWriteRefusal({
      urls: sourceUrls(this.layer),
      server: caveServer(this.layer),
      layerDatastack: this.layerDatastack(),
      fileDataset: result.dataset,
    });
  }

  private store(): DecisionStore | undefined {
    const server = caveServer(this.layer);
    const datastack = this.layerDatastack();
    if (server === undefined || datastack === undefined) return undefined;
    const key = `${server}|${datastack}`;
    if (this.decisionStore === undefined || key !== this.decisionsFor) {
      this.decisionStore = this.makeStore(server, datastack);
      this.decisionsFor = key;
      this.decisions = new Map();
      this.decisionsAt = 0;
      this.loading = undefined;
      this.ownPosts = [];
    }
    return this.decisionStore;
  }

  /** Every swap verdict of the datastack: one query, cached. Never rejects. */
  async loadDecisions(force = false): Promise<void> {
    if (!decisionsAllowed(sourceUrls(this.layer))) return;
    const store = this.store();
    if (store === undefined) return;
    if (!force && Date.now() - this.decisionsAt < DECISIONS_MAX_AGE_MS) return;
    if (this.loading !== undefined) return this.loading;
    const key = this.decisionsFor;
    const started = Date.now();
    const loading = (async () => {
      try {
        const found = await fetchSwapDecisions(store);
        if (this.decisionsFor !== key || this.wasDisposed) return;
        this.ownPosts = this.ownPosts.filter((p) => p.at >= started);
        for (const { row } of this.ownPosts) foldSwapDecision(found, row);
        this.decisions = found;
        this.decisionsAt = Date.now();
        this.changed.dispatch();
      } catch (e) {
        this.notify(`could not read decisions: ${e}`, 5000);
      }
    })();
    this.loading = loading;
    try {
      await loading;
    } finally {
      if (this.loading === loading) this.loading = undefined;
    }
  }

  /** The latest row on the whole site, if any. */
  verdict(result: SwapResult, site: SwapSite): SwapDecision | undefined {
    return this.decisions.get(swapKey(result.src, site.id));
  }

  /** How one option stands: its own ruling, or a later one on the site. */
  ruling(
    result: SwapResult,
    site: SwapSite,
    option: SwapOption,
  ): OptionRuling | undefined {
    return optionRuling(this.decisions, result.src, site.id, option.id);
  }

  /** A site row, or a ruling on every option. */
  reviewed(result: SwapResult, site: SwapSite): boolean {
    return siteReviewed(this.decisions, result.src, site);
  }

  isPosting(result: SwapResult, site: SwapSite): boolean {
    return this.posting.has(swapKey(result.src, site.id));
  }

  /**
   * Write one verdict. One post at a time per site. An option is recorded
   * only while it is the one on screen.
   */
  async record(
    result: SwapResult,
    site: SwapSite,
    choice: SwapChoice,
  ): Promise<boolean> {
    const refusal = this.refusal(result);
    if (refusal !== undefined) {
      this.notify(`nothing was written: ${refusal}.`, 6000);
      return false;
    }
    const store = this.store();
    const key = swapKey(result.src, site.id);
    if (store === undefined || this.posting.has(key)) return false;
    const forStore = this.decisionsFor;
    this.posting.add(key);
    this.changed.dispatch();
    try {
      // The roots on screen, asked again now: the row records what was seen.
      const [root1, root2] = await this.rootsOf(site);
      if (root1 === undefined || root2 === undefined) {
        this.notify(
          "could not look up the two objects; nothing was written.",
          7000,
        );
        return false;
      }
      // Only what is on screen is recorded.
      if (this.shown !== key || this.selected === undefined) {
        this.notify(
          "the two objects are not shown; nothing was written.",
          6000,
        );
        return false;
      }
      if ("option" in choice && this.shownOption !== choice.option.id) {
        this.notify("that option is not shown; nothing was written.", 6000);
        return false;
      }
      if (this.selected[0] !== root1 || this.selected[1] !== root2) {
        this.selected = [root1, root2];
        showOnly(this.layer, [...new Set(this.selected)]);
        this.notify("the objects were edited since; look again.", 7000);
        return false;
      }
      const row = await postSwapDecision(store, result.src, site, choice, {
        obj1: String(root1),
        obj2: String(root2),
      });
      if (this.decisionsFor === forStore) {
        this.ownPosts.push({ at: Date.now(), row });
        foldSwapDecision(this.decisions, row);
      }
      return true;
    } catch (e) {
      this.notify(`decision NOT saved: ${e}`, 7000);
      return false;
    } finally {
      this.posting.delete(key);
      this.changed.dispatch();
    }
  }

  // ---- the swap on screen ----------------------------------------------------

  private graph(): TimedGraph | undefined {
    return this.layer.displayState?.segmentationGroupState.value.graph.value as
      | TimedGraph
      | undefined;
  }

  /** The object's root in the state the layer shows. */
  private async rootOf(sv: string): Promise<bigint | undefined> {
    const graph = this.graph();
    const connection = this.layer.graphConnection.value as
      | SplitterConnection
      | undefined;
    const timestamp = connection?.segmentsState?.timestamp?.value;
    try {
      if (timestamp === undefined && graph?.getRootQuiet !== undefined) {
        return await graph.getRootQuiet(BigInt(sv));
      }
      return await graph?.getRoot?.(BigInt(sv), timestamp);
    } catch {
      return undefined;
    }
  }

  /**
   * Today's roots of the two objects, through a point on each. An object no
   * option has a point on is taken as the file's id.
   */
  private rootsOf(site: SwapSite): Promise<(bigint | undefined)[]> {
    const anchors = [site.anchor_1, site.anchor_2];
    const files = [site.object_1, site.object_2];
    return Promise.all(
      anchors.map((p, i) =>
        p === undefined ? BigInt(files[i]) : this.rootOf(p.supervoxel_id),
      ),
    );
  }

  /**
   * Select only the two objects, in their colours, and frame the site; with
   * an option, draw its points and colour the piece it takes off. The
   * objects are found from a supervoxel on each; a layer without a graph
   * takes the file's ids.
   */
  async show(
    result: SwapResult,
    site: SwapSite,
    option?: SwapOption,
  ): Promise<boolean> {
    const show = ++this.shows;
    this.shown = swapKey(result.src, site.id);
    this.shownOption = option?.id ?? "";
    this.selected = undefined;
    this.painted = undefined;
    this.marks.clear();
    this.view.showPieces({ off1: [], off2: [] });
    const datastack = this.layerDatastack();
    if (datastack !== undefined && result.dataset !== datastack) {
      this.notify(
        `this result is for ${result.dataset}, but the layer is ${datastack}.`,
        6000,
      );
      return false;
    }
    this.view.zoom(SITE_FIELD_NM, siteField3d(site, option));
    if (option !== undefined && !this.marks.draw(swapMarks(option))) {
      this.notify("the points could not be drawn on this layer.", 5000);
    }
    const graph = this.graph();
    const multicut = graph?.state?.multicutState;
    const inMulticut = () =>
      multicut !== undefined &&
      (multicutInUse(multicut) || multicut.focusSegment.value !== undefined);
    const busy = () =>
      this.notify(
        "a multicut is in progress. Clear it to see the two objects.",
        6000,
      );
    if (inMulticut()) {
      busy();
      return false;
    }
    let roots: (bigint | undefined)[];
    if (graph?.getRoot === undefined) {
      roots = [BigInt(site.object_1), BigInt(site.object_2)];
    } else {
      roots = await this.rootsOf(site);
      if (show !== this.shows || this.wasDisposed) return false;
    }
    if (inMulticut()) {
      busy();
      return false;
    }
    const known = roots.filter((r) => r !== undefined);
    if (known.length < 2) {
      this.notify("the two objects could not be looked up.", 6000);
      if (known.length === 0) return false;
    } else if (known[0] === known[1]) {
      this.notify(`the two objects are one cell now (${known[0]}).`, 6000);
    }
    showOnly(this.layer, [...new Set(known)]);
    if (known.length === 2) this.selected = known;
    this.view.sections(true);
    this.painted = { roots, option };
    this.paint();
    return true;
  }

  /** Flip between the site as it is and the shown option done. */
  setAfter(on: boolean) {
    if (this.after === on) return;
    this.after = on;
    this.paint();
    this.changed.dispatch();
  }

  private paint() {
    const p = this.painted;
    if (p === undefined) return;
    const { roots, option } = p;
    const after = this.after && option !== undefined;
    this.view.colorObjects(
      roots[0],
      roots[1],
      after && option.join !== undefined,
    );
    const pieces = { off1: offcutOf(option, 1), off2: offcutOf(option, 2) };
    if (!this.view.showPieces(pieces, after)) {
      this.notify("the piece cannot be shown on this layer.", 5000);
    }
  }

  /** The swap list is up: no segment shows until a site does. */
  listShown(on: boolean) {
    this.view.hideUnselected(on);
  }

  /** Nothing of this mode is on screen any more. */
  clear() {
    this.shows++;
    this.shown = "";
    this.shownOption = "";
    this.selected = undefined;
    this.painted = undefined;
    this.marks.clear();
    this.view.clear();
    this.view.hideUnselected(false);
  }
}
