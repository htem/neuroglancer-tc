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
 * Twig Selector: pick segments, run Twig Capture's merge model on them in
 * this browser, and hand the results to the Twig Capture tab.
 *
 * Everything runs locally: data is read straight from the dataset's public
 * volumes and the chunkedgraph (with the layer's own CAVE credentials), the
 * model runs on the GPU (WebGPU) or CPU (WASM), and results and the model are
 * cached in IndexedDB. Verdicts on these results go to the same CAVE
 * decisions table as any other Twig Capture result (src=browser_<root>_...).
 *
 * The queue and the running job live on TwigSelectorState, owned by the
 * layer, so a run continues while the side panel is closed.
 */

import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import { DecisionStore } from "#src/layer/segmentation/twig_capture_decisions.js";
import {
  caveOutageText,
  isCaveOutage,
  retryThroughCaveOutage,
} from "#src/layer/segmentation/twig_cave_retry.js";
import { releaseFocusAfterUse } from "#src/layer/segmentation/twig_focus.js";
import { cpuWorkerCount } from "#src/layer/segmentation/twig_inference/cpu_worker.js";
import "#src/layer/segmentation/twig_inference/compare_results.js";
import type { TwigDataset } from "#src/layer/segmentation/twig_inference/datasets.js";
import {
  DEFAULT_MODEL_URL,
  DEFAULT_SPLIT_MODEL_URL,
  LARGE_MERGE_L2,
  NO_L2_LIMIT,
  TWIG_PARAMS,
  datasetForUrls,
} from "#src/layer/segmentation/twig_inference/datasets.js";
import {
  buildReport,
  copyText,
  errorText,
  logEvent,
} from "#src/layer/segmentation/twig_inference/diagnostics.js";
import type { Backend } from "#src/layer/segmentation/twig_inference/model.js";
import {
  F16_STORAGE,
  MergeModel,
  putLocalModel,
  webgpuAvailable,
} from "#src/layer/segmentation/twig_inference/model.js";
import type {
  GraphAccess,
  Progress,
  RunOptions,
} from "#src/layer/segmentation/twig_inference/pipeline.js";
import {
  DatasetContext,
  getLeavesL2,
  neuronSize,
  runTwigCapture,
} from "#src/layer/segmentation/twig_inference/pipeline.js";
import type { SplitModelFiles } from "#src/layer/segmentation/twig_inference/split/model_files.js";
import { loadSplitModelFiles } from "#src/layer/segmentation/twig_inference/split/model_files.js";
import type { SplitScan } from "#src/layer/segmentation/twig_inference/split/plan.js";
import {
  SPLIT_DEFAULTS,
  splitPlan,
  splitSatisfies,
} from "#src/layer/segmentation/twig_inference/split/plan.js";
import { runTwigSplitter } from "#src/layer/segmentation/twig_inference/split/run.js";
import { addSynapseCounts } from "#src/layer/segmentation/twig_inference/synapses.js";
import type { LocalResultJson } from "#src/layer/segmentation/twig_local_results.js";
import { isChained } from "#src/layer/segmentation/twig_local_results.js";
import { StatusMessage } from "#src/status.js";
import { removeChildren } from "#src/util/dom.js";
import { NullarySignal } from "#src/util/signal.js";
import { Tab } from "#src/widget/tab_view.js";

/** The models a neuron can be run with, each from its own button. */
export type RunModel = "merge" | "split";
const RUN_MODELS: readonly RunModel[] = ["merge", "split"];

const SETTINGS_KEY = "neuroglancer-twig-selector-settings";

export interface SelectorSettings {
  /**
   * Choose max regions, candidate size and sites/pair per neuron from its
   * size and the device (autoPlan); the fields below are then ignored.
   */
  auto: boolean;
  level: number;
  chainThreshold: number;
  maxRegions: number;
  maxSites: number;
  /** Largest candidate proposed, in L2 nodes (default no limit; cluster runner: 20). */
  maxCandidateL2: number;
  /** 2: saved after partners were uncapped (see loadSettings). */
  l2LimitVersion?: number;
  /** 2: saved after the split scan grew to the offline one (see loadSettings). */
  splitScanVersion?: number;
  /** contact_gap_voxels: 0 (touching only), 1 (default) or 2. */
  contactGap: number;
  /** The WebGPU network's storage precision: "f32" (default) or "f16". */
  gpuPrecision: "f32" | "f16";
  /** Stop scoring a pair's sites at the first with p >= EARLY_STOP_P. */
  earlyStop: boolean;
  /** Search only the regions at end points of the L2 skeleton. */
  endPointsOnly: boolean;
  backend: Backend;
  modelUrl: string;
  splitModelUrl: string;
  /** The split scan; ignored on a CPU while `auto` is on (splitPlan). */
  splitNodes: number;
  splitCuts: number;
  splitTiles: number;
  splitTiledNodes: number;
}

const DEFAULT_SETTINGS: SelectorSettings = {
  auto: true,
  level: 1,
  chainThreshold: 0.75,
  maxRegions: 200,
  maxSites: 8,
  maxCandidateL2: NO_L2_LIMIT,
  l2LimitVersion: 2,
  splitScanVersion: 2,
  contactGap: TWIG_PARAMS.contactGap,
  gpuPrecision: "f32",
  earlyStop: false,
  endPointsOnly: false,
  backend: "auto",
  modelUrl: DEFAULT_MODEL_URL,
  splitModelUrl: DEFAULT_SPLIT_MODEL_URL,
  splitNodes: SPLIT_DEFAULTS.nodes,
  splitCuts: SPLIT_DEFAULTS.cutsPerWindow,
  splitTiles: SPLIT_DEFAULTS.tiles,
  splitTiledNodes: SPLIT_DEFAULTS.tiledNodes,
};

function loadSettings(): SelectorSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (raw) {
      const saved = JSON.parse(raw);
      // Settings saved before partners were uncapped carry the old default
      // (20); lift it once, or those users would never see large partners.
      if (saved.l2LimitVersion !== 2) {
        saved.maxCandidateL2 = NO_L2_LIMIT;
        saved.l2LimitVersion = 2;
      }
      // Settings saved before the split scan grew carry the old default
      // (30 nodes, tiles at 10); lift it once, keeping a scan someone chose.
      if (saved.splitScanVersion !== 2) {
        if (saved.splitNodes === 30) saved.splitNodes = SPLIT_DEFAULTS.nodes;
        if (saved.splitTiledNodes === 10)
          saved.splitTiledNodes = SPLIT_DEFAULTS.tiledNodes;
        saved.splitScanVersion = 2;
      }
      // Level always starts at 1: a deeper search is chosen per session,
      // never carried over to the next visit.
      return { ...DEFAULT_SETTINGS, ...saved, level: 1 };
    }
  } catch {
    // private window / blocked storage
  }
  return { ...DEFAULT_SETTINGS };
}

type ItemStatus = "queued" | "running" | "done" | "failed" | "cancelled";

/** The split run of a queued neuron. */
interface SplitItem {
  status: ItemStatus;
  progress?: Progress;
  error?: string;
  errorDetail?: string;
}

interface QueueItem {
  root: string;
  /** The split model's run of this neuron; the other fields are merge's. */
  split: SplitItem;
  status: ItemStatus;
  progress?: Progress;
  error?: string;
  resultName?: string;
  /** Message and stack of a failure, for the copied report. */
  errorDetail?: string;
  /** The neuron's size, measured when queued (see neuronSize). */
  size?: { l2: number; regions: number; endRegions?: number };
  /** Set when the root was replaced by its latest version before running. */
  updatedFrom?: string;
  /** Share of the old root's L2 nodes now in the new root (below 1: split). */
  updatedShare?: number;
}

/** The options one neuron runs with, and what that costs. */
export interface RunPlan {
  maxRegions: number;
  maxCandidateL2: number;
  maxSites: number;
  /** Rough wall time in minutes on this device. */
  minutes: number;
}

/** The early-stop threshold: the high (confident) threshold. */
const EARLY_STOP_P = 0.9;

/** Region budget per level when chosen automatically. */
const AUTO_REGIONS_GPU = 300;
const AUTO_REGIONS_CPU = 3;
/** Measured on an Apple M-series laptop (BRIEF.md): seconds per region. */
const SEC_PER_REGION_GPU = 25;
/** With one CPU worker; the workers share the patches evenly. */
const SEC_PER_REGION_ONE_CPU = 600;
const SEC_PER_REGION_CPU =
  SEC_PER_REGION_ONE_CPU /
  cpuWorkerCount(
    globalThis.navigator?.hardwareConcurrency,
    (globalThis.navigator as any)?.deviceMemory,
  );

/**
 * Options from the neuron's size. Partners are never size-limited: those
 * above LARGE_MERGE_L2 are tagged "large merge" in Twig Capture instead,
 * because the model was trained on smaller ones. Every region is
 * searched up to a budget, above which regions are spread over the neuron.
 * On CPU the budget and sites/pair are cut hard: ~10 min per region on
 * one core.
 */
export function autoPlan(
  size: { l2: number; regions: number; endRegions?: number },
  gpu: boolean,
  endPointsOnly = false,
): RunPlan {
  const maxRegions = Math.max(
    1,
    Math.min(
      regionCount(size, endPointsOnly),
      gpu ? AUTO_REGIONS_GPU : AUTO_REGIONS_CPU,
    ),
  );
  return {
    maxRegions,
    maxCandidateL2: NO_L2_LIMIT,
    maxSites: gpu ? 8 : 1,
    minutes:
      (maxRegions * (gpu ? SEC_PER_REGION_GPU : SEC_PER_REGION_CPU)) / 60,
  };
}

/** Regions a run would search with no cap: all, or those at end points. */
export function regionCount(
  size: { regions: number; endRegions?: number },
  endPointsOnly: boolean,
) {
  return endPointsOnly ? (size.endRegions ?? size.regions) : size.regions;
}

const contexts = new Map<string, DatasetContext>();

export class TwigSelectorState {
  items: QueueItem[] = [];
  settings = loadSettings();
  changed = new NullarySignal();
  private running = false;
  private abort: AbortController | undefined;
  private model: { key: string; model: MergeModel } | undefined;
  private splitModel:
    | { key: string; model: MergeModel; files: SplitModelFiles }
    | undefined;

  constructor(private layer: SegmentationUserLayer) {}

  private gpuProbe: Promise<boolean> | undefined;
  /** Will the model run on the GPU with the current device setting? */
  willUseGpu(): Promise<boolean> {
    const b = this.settings.backend;
    if (b === "wasm") return Promise.resolve(false);
    if (b === "webgpu" || b === "webgpu-ort") return Promise.resolve(true);
    return (this.gpuProbe ??= webgpuAvailable());
  }
  /** Last known answer of willUseGpu, for drawing the plan synchronously. */
  gpuKnown: boolean | undefined;

  /** The options this neuron will run with (auto from its size, or the fields). */
  planFor(item: QueueItem): RunPlan | undefined {
    const st = this.settings;
    const gpu = this.gpuKnown ?? true;
    if (st.auto)
      return item.size ? autoPlan(item.size, gpu, st.endPointsOnly) : undefined;
    const regions = Math.min(
      item.size ? regionCount(item.size, st.endPointsOnly) : st.maxRegions,
      st.maxRegions,
    );
    return {
      maxRegions: st.maxRegions,
      maxCandidateL2: st.maxCandidateL2 ?? NO_L2_LIMIT,
      maxSites: st.maxSites,
      minutes: (regions * (gpu ? SEC_PER_REGION_GPU : SEC_PER_REGION_CPU)) / 60,
    };
  }

  /**
   * The root's latest version. A root is a version, not an identity: any
   * edit retires it. Unchanged roots cost one is_latest_roots call. For a
   * retired one, an even sample of its L2 nodes (which still resolve) is
   * mapped to today's roots and the most common wins -- the version that
   * carries most of the neuron, also after a split.
   */
  async latestRoot(
    root: string,
  ): Promise<{ root: string; share: number } | undefined> {
    const graph = this.graph();
    if (!graph) return undefined;
    const r = await graph.fetchGraph("/is_latest_roots?int64_as_str=1", {
      method: "POST",
      body: JSON.stringify({ node_ids: [root] }),
    });
    const latest = (await r.json())?.is_latest?.[0];
    if (latest) return { root, share: 1 };
    const leaves = await getLeavesL2(graph, root);
    if (!leaves.length) return undefined;
    const n = Math.min(40, leaves.length);
    const sample = Array.from(
      { length: n },
      (_, i) => leaves[Math.floor((i * leaves.length) / n)],
    );
    const counts = new Map<string, number>();
    await Promise.all(
      sample.map(async (id) => {
        try {
          const rr = await graph.fetchGraph(`/node/${id}/root?int64_as_str=1`);
          const now = String((await rr.json()).root_id);
          counts.set(now, (counts.get(now) ?? 0) + 1);
        } catch {
          // one failed lookup only thins the sample
        }
      }),
    );
    let best: string | undefined;
    let bestN = 0;
    for (const [k, v] of counts) {
      if (v > bestN) {
        best = k;
        bestN = v;
      }
    }
    return best ? { root: best, share: bestN / n } : undefined;
  }

  /** Replace a queued root by its latest version (see latestRoot). */
  private async updateRoot(item: QueueItem) {
    const now = await this.latestRoot(item.root);
    if (!now || now.root === item.root) return;
    logEvent(
      "info",
      `root ${item.root} is outdated; using ${now.root} (${Math.round(now.share * 100)}% of its L2 nodes)`,
    );
    if (this.items.some((i) => i !== item && i.root === now.root)) {
      // Another queued root is already this neuron as it is now.
      if (!this.isBusy(item)) {
        this.items = this.items.filter((i) => i !== item);
        this.changed.dispatch();
      }
      return;
    }
    item.updatedFrom = item.updatedFrom ?? item.root;
    item.updatedShare = now.share;
    item.root = now.root;
    item.size = undefined;
    if (item.split.status === "queued" && this.cachedSplit(item.root))
      item.split.status = "done";
    // A result cached for the new root may already exist.
    const hit = this.cached(item.root);
    if (hit && item.status === "queued") {
      item.status = "done";
      item.resultName = hit.name;
    }
    this.changed.dispatch();
  }

  /** Measure a queued neuron (L2 nodes, regions) in the background. */
  measure(item: QueueItem) {
    const graph = this.graph();
    const ds = this.dataset();
    if (!graph || !ds || item.size) return;
    void this.willUseGpu().then((g) => {
      this.gpuKnown = g;
      this.changed.dispatch();
    });
    this.updateRoot(item)
      .catch(() => undefined)
      .then(() => neuronSize(graph, item.root, ds.supervoxelResolution))
      .then(
        (size) => {
          item.size = size;
          this.changed.dispatch();
        },
        () => {
          // Sizing is advisory: the run measures again and reports failures.
        },
      );
  }

  /** The backend the loaded model actually runs on (after any fallback). */
  get backendUsed() {
    return this.model?.model.backend;
  }

  get isRunning() {
    return this.running;
  }

  dataset(): TwigDataset | undefined {
    return datasetForUrls(this.layer.dataSources.map((d) => d.spec.url));
  }

  /** CAVE server origin of this layer's graphene source. */
  private caveServer(): string | undefined {
    for (const ds of this.layer.dataSources) {
      const m = /https?:\/\/[^/\s]+/.exec(ds.spec?.url ?? "");
      if (m !== null) return m[0];
    }
    return undefined;
  }

  graph(): GraphAccess | undefined {
    const g = this.layer.displayState.segmentationGroupState.value.graph
      .value as any;
    return g && typeof g.fetchGraph === "function"
      ? (g as GraphAccess)
      : undefined;
  }

  saveSettings() {
    // A level change can make a finished item's result too shallow: queue it
    // again (or mark it done if a deep-enough result already exists).
    for (const item of this.items) {
      if (item.split.status === "done" || item.split.status === "queued")
        item.split.status = this.cachedSplit(item.root, item)
          ? "done"
          : "queued";
      if (item.status !== "done" && item.status !== "queued") continue;
      const hit = this.cached(item.root);
      item.status = hit ? "done" : "queued";
      item.resultName = hit?.name;
    }
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(this.settings));
    } catch {
      // ignore
    }
    this.changed.dispatch();
  }

  add(roots: string[]) {
    let added = 0;
    for (const root of roots) {
      if (!/^\d+$/.test(root) || root === "0") continue;
      if (this.items.some((i) => i.root === root)) continue;
      // Already computed in this browser at this level or deeper: show it as
      // done rather than queueing work Run would skip anyway.
      const hit = this.cached(root);
      const split: SplitItem = {
        status: this.cachedSplit(root) ? "done" : "queued",
      };
      const item: QueueItem = hit
        ? { root, split, status: "done", resultName: hit.name }
        : { root, split, status: "queued" };
      this.items.push(item);
      this.measure(item);
      added++;
    }
    this.changed.dispatch();
    return added;
  }

  remove(root: string) {
    const item = this.items.find((i) => i.root === root);
    if (item !== undefined && this.isBusy(item)) return;
    this.items = this.items.filter((i) => i.root !== root);
    this.changed.dispatch();
  }

  clearFinished() {
    this.items = this.items.filter(
      (i) =>
        this.isBusy(i) ||
        RUN_MODELS.every((m) => this.isPending(i, m)) ||
        RUN_MODELS.some((m) => this.isActive(m) && this.isPending(i, m)),
    );
    this.changed.dispatch();
  }

  /**
   * The newest result this browser holds for a root in this dataset, if it
   * went at least as deep as the level now set (a level-1 result does not
   * answer a level-2 request; a level-2 result contains level 1).
   */
  cached(root: string, plan?: RunPlan) {
    const r = this.layer.localTwigResults.forRoot(
      root,
      this.dataset()?.datastack,
    );
    if (r === undefined) return undefined;
    const x = r as any;
    const st = this.settings;
    // In auto mode before the neuron is measured there is no plan: hold the
    // result to the auto budget instead of the (ignored) manual fields.
    const want =
      plan ??
      (st.auto
        ? { maxRegions: AUTO_REGIONS_GPU, maxCandidateL2: NO_L2_LIMIT }
        : {
            maxRegions: st.maxRegions,
            maxCandidateL2: st.maxCandidateL2 ?? NO_L2_LIMIT,
          });
    // The result must have looked at least as far as the settings now ask:
    // as deep a level, as large a partner, and every region unless it was
    // capped at or above today's cap.
    if ((x.level ?? 1) < st.level) return undefined;
    // Made by another model: a new model means new predictions.
    if (x.local_model !== undefined && x.local_model !== st.modelUrl) {
      return undefined;
    }
    if ((x.filters?.max_candidate_l2_nodes ?? 20) < want.maxCandidateL2) {
      return undefined;
    }
    // Made with early stop on or off when the setting is the other.
    if ((x.early_stop_p ?? null) !== (st.earlyStop ? EARLY_STOP_P : null))
      return undefined;
    // Searched end points only, when the settings now ask for every region.
    if (x.end_points_only && !st.endPointsOnly) return undefined;
    // Scored at another GPU precision.
    if (
      (x.model_precision ?? "f32") !== st.gpuPrecision &&
      x.benchmark?.device === "webgpu"
    )
      return undefined;
    // Searched with another contact gap: a different candidate set.
    if ((x.contact_gap_voxels ?? 0) !== st.contactGap) return undefined;
    if (
      st.contactGap > 0 &&
      (x.contact_gap_mode ?? "all") !== TWIG_PARAMS.contactGapMode
    )
      return undefined;
    const searched = x.binned_regions_searched;
    const total = x.binned_regions_total;
    if (
      typeof searched === "number" &&
      typeof total === "number" &&
      searched < total &&
      searched < want.maxRegions
    ) {
      return undefined;
    }
    return r;
  }

  cachedAnyLevel(root: string) {
    return this.layer.localTwigResults.forRoot(root, this.dataset()?.datastack);
  }

  stop() {
    this.next = [];
    this.abort?.abort();
  }

  /** Is this neuron still to be run with the model? */
  isPending(item: QueueItem, model: RunModel) {
    return (model === "merge" ? item : item.split).status === "queued";
  }
  /** Is the model running, or to run when the other one is through? */
  isActive(model: RunModel) {
    return (
      this.runningModel === model || this.next.some((n) => n.model === model)
    );
  }
  /** Is the model the one running now? */
  isRunningModel(model: RunModel) {
    return this.runningModel === model;
  }
  /** Does this neuron's row have anything to say about a split run? */
  showsSplit(item: QueueItem) {
    return (
      item.split.status !== "queued" ||
      this.isActive("split") ||
      this.splitToOpen(item) !== undefined
    );
  }
  isBusy(item: QueueItem) {
    return item.status === "running" || item.split.status === "running";
  }

  /** The scan a split run of this neuron makes, and what that costs. */
  splitPlanFor(item?: QueueItem): SplitScan & { minutes: number } {
    const st = this.settings;
    return splitPlan(
      {
        nodes: st.splitNodes,
        cutsPerWindow: st.splitCuts,
        tiles: st.splitTiles,
        tiledNodes: st.splitTiledNodes,
        sites: SPLIT_DEFAULTS.sites,
      },
      item?.size?.l2,
      this.gpuKnown ?? true,
      st.auto,
    );
  }

  /** The newest split result that covers what a run would now scan. */
  cachedSplit(root: string, item?: QueueItem) {
    const st = this.settings;
    const plan = this.splitPlanFor(item);
    return this.layer.localSplitResults
      .forRoot(root, this.dataset()?.datastack)
      .find((r) => splitSatisfies(r, plan, st.splitModelUrl, st.gpuPrecision));
  }

  /** A split result to open: the matching one, else any, else so far. */
  splitToOpen(item: QueueItem) {
    return (
      this.cachedSplit(item.root, item) ??
      this.layer.localSplitResults.forRoot(
        item.root,
        this.dataset()?.datastack,
        true,
      )[0]
    );
  }

  /** Show these neurons' split results in the Twig Splitter tab. */
  openSplits(items: QueueItem[]) {
    const names = items
      .map((i) => this.splitToOpen(i)?.name)
      .filter((n): n is string => n !== undefined);
    if (names.length === 0) return;
    const store = this.layer.localSplitResults;
    store.pendingOpen = names;
    store.changed.dispatch();
    this.showTab("twigSplitter");
  }

  /** The merge model on this neuron. */
  private async runMerge(
    item: QueueItem,
    dataset: TwigDataset,
    graph: GraphAccess,
    signal: AbortSignal,
    force: boolean,
  ) {
    if (item.status === "running" || item.status === "done") {
      if (!force || item.status === "running") return;
    }
    if (item.status !== "queued" && !force) return;
    // This neuron's options: from its size (auto), else the fields.
    let plan: RunPlan | undefined;
    try {
      // CAVE being down says nothing about the neuron: wait and ask again.
      plan = await retryThroughCaveOutage(
        async () => {
          // Always run on the neuron as it is NOW.
          await this.updateRoot(item);
          // Dropped as a duplicate of another queued neuron.
          if (!this.items.includes(item)) return undefined;
          if (!this.settings.auto) return this.planFor(item)!;
          const ds = this.dataset()!;
          item.size ??= await neuronSize(
            graph,
            item.root,
            ds.supervoxelResolution,
          );
          const gpu = await this.willUseGpu();
          this.gpuKnown = gpu;
          return autoPlan(item.size, gpu, this.settings.endPointsOnly);
        },
        {
          signal,
          onWait: (seconds, attempt, of, e) => {
            item.status = "running";
            item.progress = {
              phase: `CAVE is not answering; trying again in ${seconds} s (${attempt}/${of})`,
              done: 0,
              total: 0,
              patches: 0,
              found: 0,
            };
            logEvent("warn", `root ${item.root}: CAVE not answering`, e);
            this.changed.dispatch();
          },
        },
      );
      if (plan === undefined) return;
    } catch (e) {
      if ((e as any)?.name === "AbortError") {
        item.status = "cancelled";
        this.changed.dispatch();
        return;
      }
      item.status = "failed";
      item.error = isCaveOutage(e)
        ? caveOutageText(e)
        : `could not measure the neuron: ${String((e as any)?.message ?? e)}`;
      item.errorDetail = errorText(e);
      logEvent("error", `root ${item.root}: sizing failed`, e);
      this.changed.dispatch();
      return;
    }
    const cached = this.cached(item.root, plan);
    if (cached && !force) {
      item.status = "done";
      item.resultName = cached.name;
      return;
    }
    item.status = "running";
    item.error = undefined;
    item.progress = {
      phase: "starting",
      done: 0,
      total: 0,
      patches: 0,
      found: 0,
    };
    this.changed.dispatch();
    try {
      const st = this.settings;
      const key = `${st.modelUrl}|${st.backend}|${st.gpuPrecision}`;
      if (this.model?.key !== key) {
        await this.model?.model.release();
        this.model = undefined;
        const model = await MergeModel.create(
          st.modelUrl,
          st.backend,
          (msg) => {
            item.progress = { ...item.progress!, phase: msg };
            this.changed.dispatch();
          },
          undefined,
          st.gpuPrecision === "f16" ? { precision: F16_STORAGE } : {},
        );
        this.model = { key, model };
      }
      const ctx = this.context(dataset);
      const result = await runTwigCapture(
        item.root,
        graph,
        ctx,
        this.model.model,
        {
          level: st.level,
          chainThreshold: st.chainThreshold,
          maxRegions: plan.maxRegions,
          endPointsOnly: st.endPointsOnly,
          maxSites: plan.maxSites,
          maxCandidateL2: plan.maxCandidateL2,
          contactGap: st.contactGap,
          earlyStopP: st.earlyStop ? EARLY_STOP_P : undefined,
          modelUrl: st.modelUrl,
          onPartial: (partial) => {
            this.layer.localTwigResults.setPartial(partial);
          },
        },
        (p) => {
          item.progress = p;
          this.changed.dispatch();
        },
        signal,
      );
      // Synapses on each partner, for the "N syn" tag and the synapse
      // sort. Best effort: a result without them is still a result.
      const server = this.caveServer();
      if (server !== undefined && result.candidates.length > 0) {
        item.progress = { ...item.progress!, phase: "counting synapses" };
        this.changed.dispatch();
        try {
          await addSynapseCounts(
            result,
            new DecisionStore(server, dataset.datastack),
            dataset.synapseTable,
            signal,
          );
        } catch (e) {
          if ((e as any)?.name === "AbortError") throw e;
          logEvent("warn", `root ${item.root}: synapse counts failed`, e);
        }
      }
      item.status = "done";
      item.resultName = result.name;
      this.layer.localTwigResults.add(result, false);
    } catch (e) {
      // What was found before a stop or a failure stays reviewable,
      // marked stopped so it never passes for a finished result.
      const sofar = this.partial(item.root);
      if (sofar !== undefined) {
        this.layer.localTwigResults.setPartial({ ...sofar, stopped: true });
      }
      if ((e as any)?.name === "AbortError") {
        item.status = "cancelled";
      } else {
        item.status = "failed";
        item.error = isCaveOutage(e)
          ? caveOutageText(e)
          : String((e as any)?.message ?? e);
        item.errorDetail = errorText(e);
        logEvent("error", `root ${item.root} failed`, e);
      }
    }
    this.changed.dispatch();
  }

  /** The split model on this neuron. Only reads: no edit is ever sent. */
  private async runSplit(
    item: QueueItem,
    dataset: TwigDataset,
    graph: GraphAccess,
    signal: AbortSignal,
    force: boolean,
  ) {
    const split = item.split;
    if (split.status !== "queued") return;
    const st = this.settings;
    try {
      this.gpuKnown = await this.willUseGpu();
      await retryThroughCaveOutage(
        async () => {
          // Always run on the neuron as it is NOW.
          await this.updateRoot(item);
          if (!this.items.includes(item)) return;
          item.size ??= await neuronSize(
            graph,
            item.root,
            dataset.supervoxelResolution,
          );
        },
        {
          signal,
          onWait: (seconds, attempt, of, e) => {
            split.status = "running";
            split.progress = {
              phase: `CAVE is not answering; trying again in ${seconds} s (${attempt}/${of})`,
              done: 0,
              total: 0,
              patches: 0,
              found: 0,
            };
            logEvent("warn", `root ${item.root}: CAVE not answering`, e);
            this.changed.dispatch();
          },
        },
      );
      // Dropped as a duplicate of another queued neuron.
      if (!this.items.includes(item)) return;
    } catch (e) {
      if ((e as any)?.name === "AbortError") {
        split.status = "cancelled";
      } else {
        split.status = "failed";
        split.error = isCaveOutage(e)
          ? caveOutageText(e)
          : `could not measure the neuron: ${String((e as any)?.message ?? e)}`;
        split.errorDetail = errorText(e);
        logEvent("error", `root ${item.root}: sizing failed (split)`, e);
      }
      this.changed.dispatch();
      return;
    }
    const plan = this.splitPlanFor(item);
    if (!force && this.cachedSplit(item.root, item)) {
      split.status = "done";
      this.changed.dispatch();
      return;
    }
    split.status = "running";
    split.error = undefined;
    const progress = (p: Progress) => {
      split.progress = p;
      this.changed.dispatch();
    };
    const starting: Progress = {
      phase: "split: starting",
      done: 0,
      total: 0,
      patches: 0,
      found: 0,
    };
    progress(starting);
    let last: string | undefined;
    const store = this.layer.localSplitResults;
    try {
      if (!st.splitModelUrl)
        throw new Error(
          "no split model is served yet: paste its URL in the settings",
        );
      const key = `${st.splitModelUrl}|${st.backend}|${st.gpuPrecision}`;
      if (this.splitModel?.key !== key) {
        await this.splitModel?.model.release();
        this.splitModel = undefined;
        const say = (msg: string) => progress({ ...starting, phase: msg });
        const files = await loadSplitModelFiles(st.splitModelUrl, say);
        const model = await MergeModel.create(
          st.splitModelUrl,
          st.backend,
          say,
          undefined,
          st.gpuPrecision === "f16" ? { precision: F16_STORAGE } : {},
        );
        this.splitModel = { key, model, files };
      }
      signal.throwIfAborted();
      const result = await runTwigSplitter(
        item.root,
        graph,
        this.context(dataset),
        this.splitModel.model,
        this.splitModel.files,
        {
          ...plan,
          modelUrl: st.splitModelUrl,
          requestedRoot: item.updatedFrom,
          onPartial: (partial) => {
            last = partial.name;
            store.setPartial(partial);
          },
        },
        progress,
        signal,
      );
      store.add(result);
      split.status = "done";
    } catch (e) {
      const sofar = last === undefined ? undefined : store.get(last);
      if (sofar !== undefined) store.setPartial({ ...sofar, stopped: true });
      if ((e as any)?.name === "AbortError") {
        split.status = "cancelled";
      } else {
        split.status = "failed";
        split.error = isCaveOutage(e)
          ? caveOutageText(e)
          : String((e as any)?.message ?? e);
        split.errorDetail = errorText(e);
        logEvent("error", `root ${item.root} failed (split)`, e);
      }
    }
    this.changed.dispatch();
  }

  /** The dataset's readers and caches, shared by merge and split runs. */
  private context(dataset: TwigDataset): DatasetContext {
    let ctx = contexts.get(dataset.key);
    if (!ctx) {
      ctx = new DatasetContext(dataset);
      contexts.set(dataset.key, ctx);
    }
    return ctx;
  }

  /** The model running now, and the runs asked for meanwhile. */
  private runningModel: RunModel | undefined;
  private next: { model: RunModel; force: boolean }[] = [];

  /**
   * Run every queued item with one model; `force` re-runs roots that already
   * have a result. While another run is going on, this one follows it.
   */
  async run(model: RunModel, force = false) {
    if (this.running) {
      // The same model's run picks up new neurons by itself.
      if (this.runningModel === model && !force) return;
      const waiting = this.next.find((n) => n.model === model);
      if (waiting !== undefined) waiting.force ||= force;
      else this.next.push({ model, force });
      this.changed.dispatch();
      return;
    }
    const dataset = this.dataset();
    const graph = this.graph();
    if (!dataset || !graph) {
      StatusMessage.showTemporaryMessage(
        "Twig Selector: this layer is not a BANC, FANC, Aedes or CRANTb graphene layer.",
        5000,
      );
      return;
    }
    this.running = true;
    this.abort = new AbortController();
    const signal = this.abort.signal;
    this.next.push({ model, force });
    try {
      for (;;) {
        const now = signal.aborted ? undefined : this.next.shift();
        if (now === undefined) break;
        this.runningModel = now.model;
        this.changed.dispatch();
        // The live queue, not a snapshot: updateRoot, remove and
        // clearFinished replace this.items, and neurons queued during the
        // run must be picked up. Each item is visited once per run.
        const visited = new Set<QueueItem>();
        for (;;) {
          const item = this.items.find((i) => !visited.has(i));
          if (item === undefined || signal.aborted) break;
          visited.add(item);
          if (now.model === "merge")
            await this.runMerge(item, dataset, graph, signal, now.force);
          else await this.runSplit(item, dataset, graph, signal, now.force);
        }
      }
    } finally {
      this.running = false;
      this.runningModel = undefined;
      this.next = [];
      this.abort = undefined;
      this.changed.dispatch();
    }
  }

  /**
   * For measuring and for checking a change (README, "Checking a change"):
   * run one root with the current settings and return its result with every
   * site's unrounded p (`site_scores`). Nothing is saved or shown, no
   * decision is written, and the root is used as given. From the console:
   * `await viewer.layerManager.getLayerByName("seg").layer.twigSelector.checkRun("<root>")`,
   * then `twigCaptureCheck.compare(before, after)`.
   */
  async checkRun(
    root: string,
    over: Partial<
      Pick<RunOptions, "maxRegions" | "maxSites" | "level" | "contactGap">
    > & { signal?: AbortSignal } = {},
  ): Promise<LocalResultJson> {
    const dataset = this.dataset();
    const graph = this.graph();
    if (!dataset || !graph) throw new Error("not a Twig Capture dataset");
    if (this.running) throw new Error("a run is going on");
    this.running = true;
    try {
      const st = this.settings;
      const key = `${st.modelUrl}|${st.backend}|${st.gpuPrecision}`;
      if (this.model?.key !== key) {
        await this.model?.model.release();
        this.model = undefined;
        const model = await MergeModel.create(
          st.modelUrl,
          st.backend,
          undefined,
          undefined,
          st.gpuPrecision === "f16" ? { precision: F16_STORAGE } : {},
        );
        this.model = { key, model };
      }
      let ctx = contexts.get(dataset.key);
      if (!ctx) {
        ctx = new DatasetContext(dataset);
        contexts.set(dataset.key, ctx);
      }
      return await runTwigCapture(
        root,
        graph,
        ctx,
        this.model.model,
        {
          level: over.level ?? st.level,
          chainThreshold: st.chainThreshold,
          maxRegions: over.maxRegions ?? AUTO_REGIONS_GPU,
          endPointsOnly: st.endPointsOnly,
          maxSites: over.maxSites ?? 8,
          maxCandidateL2: NO_L2_LIMIT,
          contactGap: over.contactGap ?? st.contactGap,
          earlyStopP: st.earlyStop ? EARLY_STOP_P : undefined,
          modelUrl: st.modelUrl,
          recordScores: true,
        },
        () => {},
        over.signal ?? new AbortController().signal,
      );
    } finally {
      this.running = false;
    }
  }

  /**
   * Alt+T / Shift+T: queue these roots and run. A run already going picks them up (it
   * walks the live queue); roots with a result at this level are shown done.
   */
  async predictFromHotkey(roots: string[], key = "Alt+T") {
    const ds = this.dataset();
    if (!ds) {
      StatusMessage.showTemporaryMessage(
        `Twig Capture: ${key} works on a BANC, Aedes or CRANTb graphene layer.`,
        4000,
      );
      return;
    }
    const wanted = roots.filter((r) => /^\d+$/.test(r) && r !== "0");
    if (wanted.length === 0) {
      StatusMessage.showTemporaryMessage(
        key === "Alt+T"
          ? "Twig Capture: point at a neuron (or show some) and press Alt+T."
          : `Twig Capture: show some neurons, then press ${key}.`,
        4000,
      );
      return;
    }
    const added = this.add(wanted);
    this.showSelectorTab();
    const allCached = wanted.every((r) => this.cached(r) !== undefined);
    const who = wanted.length === 1 ? wanted[0] : `${wanted.length} neurons`;
    StatusMessage.showTemporaryMessage(
      `Twig Capture: ${who} ` +
        (allCached
          ? "already predicted in this browser: Open in Twig Capture."
          : added
            ? `queued for merge prediction${this.isRunning ? " (running)" : ""}.`
            : "already listed."),
      4000,
    );
    if (!this.isActive("merge")) await this.run("merge");
  }

  private showSelectorTab() {
    const panels = this.layer.panels.panels;
    const panel =
      panels.find((p) => p.tabs.includes("twigSelector")) ?? panels[0];
    panel.selectedTab.value = "twigSelector";
  }

  /** Finished roots ticked for "Open ticked together". */
  ticked = new Set<string>();

  /**
   * Show several roots' results in the Twig Capture tab as ONE list, so
   * their candidates can be filtered, staged and merged together.
   */
  openTogether(roots: string[]) {
    const names = roots
      .map((r) => (this.cached(r) ?? this.cachedAnyLevel(r))?.name)
      .filter((n): n is string => n !== undefined);
    if (names.length === 0) return;
    if (names.length === 1) {
      this.open(roots[0]);
      return;
    }
    const store = this.layer.localTwigResults;
    store.pendingCombined = names;
    store.changed.dispatch();
    this.showCaptureTab();
  }

  private showCaptureTab() {
    this.showTab("twigCapture");
  }

  private showTab(name: string) {
    // The side panel owns which tab is shown: pick the panel that holds the
    // tab (the selected-layer panel unless it was pinned elsewhere).
    const panels = this.layer.panels.panels;
    const panel = panels.find((p) => p.tabs.includes(name)) ?? panels[0];
    panel.selectedTab.value = name;
  }

  /** Show a root's chained result in the Twig Linkage tab. */
  openLinkage(root: string) {
    const r =
      this.cached(root) ?? this.cachedAnyLevel(root) ?? this.partial(root);
    if (!r) return;
    const store = this.layer.localTwigResults;
    store.pendingLinkage = r.name;
    store.changed.dispatch();
    this.showTab("twigLinkage");
  }

  /** The suggestions so far of a root's run in progress, if any. */
  partial(root: string) {
    const r = this.layer.localTwigResults.forRoot(
      root,
      this.dataset()?.datastack,
      true,
    );
    return r?.partial === true ? r : undefined;
  }

  /** Show a root's result in the Twig Capture tab (so far, while running). */
  open(root: string) {
    const r =
      this.cached(root) ?? this.cachedAnyLevel(root) ?? this.partial(root);
    if (!r) return;
    const store = this.layer.localTwigResults;
    store.pendingOpen = r.name;
    store.changed.dispatch();
    this.showCaptureTab();
  }
}

export class TwigSelectorTab extends Tab {
  private list = document.createElement("div");
  private header = document.createElement("div");
  private runButtons = {
    merge: document.createElement("button"),
    split: document.createElement("button"),
  };
  private rerunButtons = {
    merge: document.createElement("button"),
    split: document.createElement("button"),
  };
  private stopButton = document.createElement("button");
  private togetherButton = document.createElement("button");
  private splitsButton = document.createElement("button");

  constructor(public layer: SegmentationUserLayer) {
    super();
    const state = layer.twigSelector;
    const { element } = this;
    element.classList.add("neuroglancer-twig-capture-tab");
    element.classList.add("neuroglancer-twig-selector-tab");
    releaseFocusAfterUse(element);

    this.header.classList.add("neuroglancer-twig-capture-summary");
    element.appendChild(this.header);

    // Add objects.
    const addRow = document.createElement("div");
    addRow.classList.add("neuroglancer-twig-capture-controls");
    const addVisible = document.createElement("button");
    addVisible.classList.add("neuroglancer-twig-capture-merge");
    addVisible.textContent = "Add visible segments";
    addVisible.title =
      "Queue every segment shown in this layer. Double-click segments in the " +
      "3D or slice view, or pick them in the Seg. tab, first.";
    addVisible.addEventListener("click", () => {
      const group = layer.displayState.segmentationGroupState.value;
      const ids = [...group.visibleSegments.keys()].map(String);
      const n = state.add(ids);
      if (n === 0) {
        StatusMessage.showTemporaryMessage(
          ids.length
            ? "Twig Selector: those segments are already queued."
            : "Twig Selector: no segments are visible in this layer.",
          3000,
        );
      }
    });
    addRow.appendChild(addVisible);
    const input = document.createElement("input");
    input.type = "text";
    input.placeholder = "root id(s)";
    input.size = 22;
    input.title = "Paste one or more root ids, separated by spaces or commas.";
    const addTyped = () => {
      state.add(input.value.split(/[\s,;]+/).filter(Boolean));
      input.value = "";
    };
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") addTyped();
    });
    addRow.appendChild(input);
    const addButton = document.createElement("button");
    addButton.classList.add("neuroglancer-twig-capture-merge");
    addButton.textContent = "Add";
    addButton.addEventListener("click", addTyped);
    addRow.appendChild(addButton);
    element.appendChild(addRow);

    element.appendChild(this.makeSettings());
    element.appendChild(this.makeMergeModel());
    element.appendChild(this.makeSplitModel());

    // What applies to both models.
    const runRow = document.createElement("div");
    runRow.classList.add("neuroglancer-twig-capture-controls");
    this.stopButton.classList.add("neuroglancer-twig-capture-merge");
    this.stopButton.textContent = "Stop";
    this.stopButton.title =
      "Stop the run. Finished neurons keep their results.";
    this.stopButton.addEventListener("click", () => state.stop());
    runRow.appendChild(this.stopButton);
    const clear = document.createElement("button");
    clear.classList.add("neuroglancer-twig-capture-merge");
    clear.textContent = "Clear finished";
    clear.addEventListener("click", () => state.clearFinished());
    runRow.appendChild(clear);
    this.togetherButton.classList.add("neuroglancer-twig-capture-merge");
    this.togetherButton.title =
      "Open the ticked neurons' suggestions in Twig Capture as one list, so " +
      "Stage all and Merge staged cover them all.";
    this.togetherButton.addEventListener("click", () =>
      state.openTogether(
        state.items.map((i) => i.root).filter((r) => state.ticked.has(r)),
      ),
    );
    runRow.appendChild(this.togetherButton);
    this.splitsButton.classList.add("neuroglancer-twig-capture-merge");
    this.splitsButton.title =
      "Open the ticked neurons' split suggestions in Twig Splitter. Its run " +
      "menu switches between the neurons.";
    this.splitsButton.addEventListener("click", () =>
      state.openSplits(state.items.filter((i) => state.ticked.has(i.root))),
    );
    runRow.appendChild(this.splitsButton);
    const diag = document.createElement("button");
    diag.classList.add("neuroglancer-twig-capture-merge");
    diag.textContent = "Copy diagnostics";
    diag.title =
      "Copy a report of this browser's GPU/CPU support, the settings and " +
      "the recent run log. It holds no login tokens.";
    diag.addEventListener("click", () => void this.copyReport("diagnostics"));
    runRow.appendChild(diag);
    element.appendChild(runRow);

    this.list.classList.add("neuroglancer-twig-capture-list");
    element.appendChild(this.list);

    this.registerDisposer(state.changed.add(() => this.render()));
    this.registerDisposer(
      layer.localTwigResults.changed.add(() => this.render()),
    );
    this.registerDisposer(
      layer.localSplitResults.changed.add(() => this.render()),
    );
    void webgpuAvailable().then((gpu) => {
      this.gpu = gpu;
      if (!this.wasDisposed) this.render();
    });
    this.render();
  }

  private gpu: boolean | undefined;

  private async copyReport(title: string, item?: QueueItem) {
    const state = this.layer.twigSelector;
    const ds = state.dataset();
    const report = await buildReport({
      title,
      error: [
        item?.errorDetail ?? item?.error,
        item?.split.errorDetail ?? item?.split.error,
      ]
        .filter((e) => e !== undefined)
        .join("\n\n"),
      run: {
        dataset: ds?.datastack,
        root: item?.root,
        progress: item?.progress,
        splitProgress: item?.split.progress,
        backendUsed: state.backendUsed,
        settings: state.settings,
        queue: state.items.map((i) => `${i.root}:${i.status}`),
      },
    });
    if (await copyText(report)) {
      StatusMessage.showTemporaryMessage(
        "Twig Selector: report copied. Paste it into a message to the Twig Capture team.",
        5000,
      );
    }
  }

  /** A labelled control, for the rows below. */
  private labelled(
    row: HTMLElement,
    label: string,
    el: HTMLElement,
    title: string,
  ) {
    const wrap = document.createElement("label");
    wrap.title = title;
    wrap.appendChild(document.createTextNode(label + " "));
    wrap.appendChild(el);
    row.appendChild(wrap);
    return wrap;
  }

  /** "Run merge model" / "Run split model" and the re-run beside it. */
  private makeRunRow(model: RunModel, title: string) {
    const state = this.layer.twigSelector;
    const row = document.createElement("div");
    row.classList.add("neuroglancer-twig-capture-controls");
    const run = this.runButtons[model];
    row.classList.add(`neuroglancer-twig-selector-${model}`);
    run.classList.add("neuroglancer-twig-capture-merge");
    run.title = title;
    run.addEventListener("click", () => void state.run(model));
    row.appendChild(run);
    const rerun = this.rerunButtons[model];
    rerun.classList.add("neuroglancer-twig-capture-merge");
    rerun.textContent = "Re-run all";
    rerun.title = `Run the ${model} model again on every listed object, replacing its results cached in this browser.`;
    rerun.addEventListener("click", () => {
      for (const i of state.items) {
        if (!state.isBusy(i))
          (model === "merge" ? i : i.split).status = "queued";
      }
      void state.run(model, true);
    });
    row.appendChild(rerun);
    return row;
  }

  /** The merge model: its address and its run button. */
  private makeMergeModel() {
    const state = this.layer.twigSelector;
    const st = state.settings;
    const box = document.createElement("div");
    const row = document.createElement("div");
    row.classList.add("neuroglancer-twig-capture-filters");
    const model = document.createElement("input");
    model.type = "text";
    model.value = st.modelUrl;
    model.size = 24;
    model.addEventListener("change", () => {
      st.modelUrl = model.value.trim() || DEFAULT_MODEL_URL;
      model.value = st.modelUrl;
      state.saveSettings();
    });
    this.labelled(
      row,
      "merge model",
      model,
      "URL of the ONNX model. Downloaded once and cached in this browser.",
    ).classList.add("neuroglancer-twig-selector-merge");
    const file = document.createElement("input");
    file.type = "file";
    file.accept = ".onnx";
    file.style.display = "none";
    file.addEventListener("change", async () => {
      const f = file.files?.[0];
      if (!f) return;
      st.modelUrl = await putLocalModel(f);
      model.value = st.modelUrl;
      state.saveSettings();
    });
    const pick = document.createElement("button");
    pick.classList.add("neuroglancer-twig-capture-merge");
    pick.textContent = "…";
    pick.title = "Use an .onnx model file from this computer.";
    pick.addEventListener("click", () => file.click());
    row.appendChild(pick);
    row.appendChild(file);
    box.appendChild(row);
    box.appendChild(
      this.makeRunRow(
        "merge",
        "Suggest pieces to add to each queued neuron. Results open in Twig Capture.",
      ),
    );
    return box;
  }

  /** The split model: its address, its scan and its run button. */
  private makeSplitModel() {
    const state = this.layer.twigSelector;
    const st = state.settings;
    const box = document.createElement("div");
    const row = document.createElement("div");
    row.classList.add("neuroglancer-twig-capture-filters");
    const url = document.createElement("input");
    url.type = "text";
    url.size = 24;
    url.value = st.splitModelUrl;
    url.addEventListener("change", () => {
      st.splitModelUrl = url.value.trim() || DEFAULT_SPLIT_MODEL_URL;
      url.value = st.splitModelUrl;
      state.saveSettings();
    });
    this.labelled(
      row,
      "split model",
      url,
      "URL of the split model's ONNX file. The files stage_a.json and " +
        "fusion.json are read from the same folder.",
    ).classList.add("neuroglancer-twig-selector-split");
    box.appendChild(row);
    const scan = document.createElement("div");
    scan.classList.add("neuroglancer-twig-capture-filters");
    const number = (
      label: string,
      title: string,
      key: "splitNodes" | "splitCuts" | "splitTiles" | "splitTiledNodes",
      min: number,
      max: number,
    ) => {
      const el = document.createElement("input");
      el.type = "number";
      el.min = String(min);
      el.max = String(max);
      el.value = String(st[key]);
      el.style.width = "4em";
      el.addEventListener("change", () => {
        const v = Math.round(Number(el.value));
        if (el.value !== "" && v >= min && v <= max) st[key] = v;
        el.value = String(st[key]);
        state.saveSettings();
      });
      this.labelled(scan, label, el, title);
    };
    number(
      "nodes",
      "Places scanned in each neuron, most suspicious first. Each one takes " +
        "a few seconds on a GPU.",
      "splitNodes",
      1,
      500,
    );
    number(
      "cuts/window",
      "Candidate cuts the model scores in each window.",
      "splitCuts",
      1,
      50,
    );
    number(
      "tiles",
      "Extra windows over the rest of a place's chunk. 0 scans one window " +
        "at each place.",
      "splitTiles",
      0,
      30,
    );
    number(
      "tiled nodes",
      "How many of the first places get the extra windows.",
      "splitTiledNodes",
      0,
      500,
    );
    box.appendChild(scan);
    box.appendChild(
      this.makeRunRow(
        "split",
        "Suggest where two cells may be wrongly joined in each queued neuron. " +
          "Results open in Twig Splitter.",
      ),
    );
    return box;
  }

  private makeSettings() {
    const state = this.layer.twigSelector;
    const st = state.settings;
    const row = document.createElement("div");
    row.classList.add("neuroglancer-twig-capture-filters");
    const field = (label: string, el: HTMLElement, title: string) => {
      const wrap = document.createElement("label");
      wrap.title = title;
      wrap.appendChild(document.createTextNode(label + " "));
      wrap.appendChild(el);
      row.appendChild(wrap);
    };
    const num = (
      value: number,
      min: number,
      max: number,
      step: number,
      set: (v: number) => void,
    ) => {
      const el = document.createElement("input");
      el.type = "number";
      el.min = String(min);
      el.max = String(max);
      el.step = String(step);
      el.value = String(value);
      el.style.width = "4.5em";
      el.addEventListener("change", () => {
        const v = Number(el.value);
        if (Number.isFinite(v) && v >= min && v <= max) {
          set(v);
          state.saveSettings();
        } else el.value = String(value);
      });
      return el;
    };
    field(
      "Level",
      num(st.level, 1, 4, 1, (v) => (st.level = Math.round(v))),
      "1 suggests merges onto the selected object; 2 also onto the level-1 " +
        "suggestions at or above chain p, and so on.",
    );
    field(
      "chain p ≥",
      num(st.chainThreshold, 0.05, 1, 0.05, (v) => (st.chainThreshold = v)),
      "Level 2+: suggestions at least this confident are treated as merged " +
        "before searching around them.",
    );
    const auto = document.createElement("input");
    auto.type = "checkbox";
    auto.checked = st.auto;
    field(
      "auto",
      auto,
      "Choose max regions, partner size and sites/pair for each neuron from " +
        "its size and your device. Each queued neuron shows its plan; untick " +
        "to set them by hand.",
    );
    const manual: (HTMLInputElement | HTMLSelectElement)[] = [];
    const applyAuto = () => {
      for (const el of manual) {
        el.disabled = st.auto;
        el.title = st.auto ? "Set per neuron while auto is ticked." : "";
      }
    };
    auto.addEventListener("change", () => {
      st.auto = auto.checked;
      applyAuto();
      state.saveSettings();
    });
    const regionsEl = num(
      st.maxRegions,
      1,
      100000,
      50,
      (v) => (st.maxRegions = Math.round(v)),
    );
    manual.push(regionsEl);
    field(
      "max regions",
      regionsEl,
      "Search windows per level, each 6.4 x 6.4 um; most neurons need " +
        "30-200. Regions at end points of the L2 skeleton are searched " +
        "first, then the rest, spread over the neuron; on CPU use 1-3.",
    );
    const endsEl = document.createElement("input");
    endsEl.type = "checkbox";
    endsEl.checked = st.endPointsOnly;
    endsEl.addEventListener("change", () => {
      st.endPointsOnly = endsEl.checked;
      state.saveSettings();
    });
    field(
      "end points only",
      endsEl,
      "Search only the regions where a twig of the L2 skeleton ends " +
        "(branches under 2 um are ignored).",
    );
    field(
      "candidate L2 ≤",
      (() => {
        const el = num(
          st.maxCandidateL2 ?? NO_L2_LIMIT,
          1,
          1000000,
          10,
          (v) => (st.maxCandidateL2 = Math.round(v)),
        );
        manual.push(el);
        return el;
      })(),
      "Largest partner proposed, in L2 nodes; no limit by default " +
        `(${NO_L2_LIMIT}). Partners above ${LARGE_MERGE_L2} L2 are tagged ` +
        "'large merge' in Twig Capture, to check before merging.",
    );
    const sites = document.createElement("select");
    for (const [v, label] of [
      [8, "8 (as cluster)"],
      [1, "1 (faster)"],
    ] as const) {
      const o = document.createElement("option");
      o.value = String(v);
      o.textContent = label;
      sites.appendChild(o);
    }
    sites.value = String(st.maxSites);
    manual.push(sites);
    sites.addEventListener("change", () => {
      st.maxSites = Number(sites.value);
      state.saveSettings();
    });
    field(
      "sites/pair",
      sites,
      "Contact sites scored per pair, largest first. 1 is several times " +
        "less work than 8, but can miss a merge whose best site is not the " +
        "largest.",
    );
    const gapSel = document.createElement("select");
    for (const [v, label] of [
      [0, "0 (touching only)"],
      [1, "1 voxel (default)"],
      [2, "2 voxels"],
    ] as const) {
      const o = document.createElement("option");
      o.value = String(v);
      o.textContent = label;
      gapSel.appendChild(o);
    }
    gapSel.value = String(st.contactGap);
    gapSel.addEventListener("change", () => {
      st.contactGap = Number(gapSel.value);
      state.saveSettings();
    });
    field(
      "contact gap",
      gapSel,
      "Pieces up to this many voxels apart count as touching. Merges across " +
        'a gap are tagged "gap" in Twig Capture and are less reliable than ' +
        "touching ones.",
    );
    const early = document.createElement("input");
    early.type = "checkbox";
    early.checked = st.earlyStop;
    early.addEventListener("change", () => {
      st.earlyStop = early.checked;
      state.saveSettings();
    });
    field(
      "stop at first confident site",
      early,
      `Once a pair has a site with p >= ${EARLY_STOP_P}, skip its other sites. ` +
        "Fewer patches, but such rows' p is a lower bound.",
    );
    const precSel = document.createElement("select");
    for (const [v, label] of [
      ["f32", "f32 (exact)"],
      ["f16", "f16 (faster)"],
    ] as const) {
      const o = document.createElement("option");
      o.value = v;
      o.textContent = label;
      precSel.appendChild(o);
    }
    precSel.value = st.gpuPrecision;
    precSel.addEventListener("change", () => {
      st.gpuPrecision = precSel.value as "f32" | "f16";
      state.saveSettings();
    });
    field(
      "GPU precision",
      precSel,
      "f16 is about 1.4x faster, with p within ~1e-4 of f32. Needs a GPU " +
        "with shader-f16; otherwise f32 is used.",
    );
    const backend = document.createElement("select");
    for (const [v, label] of [
      ["auto", "auto"],
      ["webgpu", "GPU (WebGPU)"],
      ["webgpu-ort", "GPU (ONNX Runtime)"],
      ["wasm", "CPU"],
    ] as const) {
      const o = document.createElement("option");
      o.value = v;
      o.textContent = label;
      backend.appendChild(o);
    }
    backend.value = st.backend;
    backend.addEventListener("change", () => {
      st.backend = backend.value as Backend;
      void state.willUseGpu().then((g) => {
        state.gpuKnown = g;
        state.changed.dispatch();
      });
      state.saveSettings();
    });
    field(
      "device",
      backend,
      "auto uses the GPU when the browser offers WebGPU, else the CPU, " +
        "which is much slower. GPU (ONNX Runtime) is the slower previous " +
        "GPU path.",
    );
    applyAuto();
    return row;
  }

  /** "14 L2 · merge ~2 min · split ~1 min", for what is still to be run. */
  private planLine(item: QueueItem) {
    const state = this.layer.twigSelector;
    if (!item.size) return undefined;
    const minutes = (m: number) => `~${Math.max(1, Math.round(m))} min`;
    const { l2 } = item.size;
    const ends = state.settings.endPointsOnly;
    const regions = regionCount(item.size, ends);
    const text = [`${l2} L2`];
    const plans: string[] = [];
    const plan = state.planFor(item);
    if (plan && state.isPending(item, "merge")) {
      text.push(`merge ${minutes(plan.minutes)}`);
      plans.push(
        `Merge: ${Math.min(regions, plan.maxRegions)} of ${regions} ` +
          `${ends ? "end-point regions" : "regions"}, ` +
          `${plan.maxSites} site(s) per pair, partners of ` +
          (plan.maxCandidateL2 >= NO_L2_LIMIT
            ? "any size."
            : `up to ${plan.maxCandidateL2} L2.`),
      );
    }
    if (state.isPending(item, "split")) {
      const scan = state.splitPlanFor(item);
      text.push(`split ${minutes(scan.minutes)}`);
      plans.push(
        `Split: ${scan.nodes} of ${l2} L2 scanned, ${scan.cutsPerWindow} cuts per window` +
          (scan.tiles && scan.tiledNodes
            ? `, ${scan.tiles} tiles at ${scan.tiledNodes}.`
            : "."),
      );
    }
    if (plans.length === 0) return undefined;
    const line = document.createElement("div");
    line.classList.add("neuroglancer-twig-capture-hint");
    line.textContent = text.join(" · ");
    line.title = plans.join("\n");
    return line;
  }

  /** The split run's state on a neuron's row. */
  private splitStatus(item: QueueItem) {
    const state = this.layer.twigSelector;
    const tag = document.createElement("span");
    tag.classList.add("neuroglancer-twig-capture-tag");
    tag.classList.add("neuroglancer-twig-selector-split");
    const p = item.split.progress;
    const result = state.splitToOpen(item);
    if (item.split.status === "running" && p) {
      tag.textContent =
        `${p.phase}${p.total ? ` ${p.done}/${p.total}` : ""} · ${p.patches} patches · ${p.found} at p > 0.5` +
        (p.msPerPatch ? ` · model ${p.msPerPatch} ms/patch` : "");
    } else if (item.split.status === "failed") {
      tag.classList.add("neuroglancer-twig-capture-tag-warn");
      tag.textContent = "split failed";
      tag.title = item.split.error ?? "";
    } else if (result !== undefined) {
      const counts = result.counts as Record<string, number> | undefined;
      const bad = counts?.windows_failed ?? 0;
      tag.textContent =
        `${result.sites.length} split site(s)` +
        (result.stopped ? " · stopped" : "") +
        (bad ? ` · ${bad} of ${counts?.windows} windows failed` : "");
      if (bad) tag.classList.add("neuroglancer-twig-capture-tag-warn");
      tag.title = `${result.name}\n${result.timestamp}`;
    } else {
      tag.textContent = `split ${item.split.status}`;
    }
    return tag;
  }

  private render() {
    const state = this.layer.twigSelector;
    const ds = state.dataset();
    removeChildren(this.header);
    const line = document.createElement("div");
    line.textContent = ds
      ? `${ds.label} (${ds.datastack}) · ${this.gpu === undefined ? "" : this.gpu ? "GPU available" : "no GPU: runs on CPU"}`
      : "Not a BANC, Aedes or CRANTb graphene layer: in-browser Twig Capture is unavailable.";
    line.title = ds?.note ?? "";
    this.header.appendChild(line);
    for (const model of RUN_MODELS) {
      const queued = state.items.filter((i) =>
        state.isPending(i, model),
      ).length;
      const run = this.runButtons[model];
      run.textContent = state.isRunningModel(model)
        ? `Running ${model} model`
        : state.isActive(model)
          ? `${model === "merge" ? "Merge" : "Split"} model runs next`
          : `Run ${model} model${queued ? ` (${queued})` : ""}`;
      run.disabled = !ds || state.isActive(model) || queued === 0;
      this.rerunButtons[model].disabled =
        !ds || state.isActive(model) || state.items.length === 0;
    }
    this.stopButton.style.display = state.isRunning ? "" : "none";
    const withResult = state.items.filter(
      (i) => state.cached(i.root) ?? state.cachedAnyLevel(i.root),
    );
    const withSplit = state.items.filter(
      (i) => state.splitToOpen(i) !== undefined,
    );
    const tickable = state.items.filter(
      (i) => withResult.includes(i) || withSplit.includes(i),
    );
    for (const r of [...state.ticked]) {
      if (!tickable.some((i) => i.root === r)) state.ticked.delete(r);
    }
    const nSplits = withSplit.filter((i) => state.ticked.has(i.root)).length;
    this.splitsButton.textContent = `Open ticked splits (${nSplits})`;
    this.splitsButton.disabled = nSplits < 2;
    this.splitsButton.style.display = withSplit.length >= 2 ? "" : "none";
    const nTicked = withResult.filter((i) => state.ticked.has(i.root)).length;
    this.togetherButton.textContent = `Open ticked together (${nTicked})`;
    this.togetherButton.disabled = nTicked < 2;
    this.togetherButton.style.display = withResult.length >= 2 ? "" : "none";

    removeChildren(this.list);
    for (const item of state.items) {
      const row = document.createElement("div");
      row.classList.add("neuroglancer-twig-capture-row");
      const main = document.createElement("div");
      main.classList.add("neuroglancer-twig-capture-main");
      if (tickable.includes(item)) {
        const tick = document.createElement("input");
        tick.type = "checkbox";
        tick.checked = state.ticked.has(item.root);
        tick.title = withSplit.includes(item)
          ? "Include when the ticked neurons are opened."
          : 'Include in "Open ticked together"';
        tick.addEventListener("change", () => {
          if (tick.checked) state.ticked.add(item.root);
          else state.ticked.delete(item.root);
          this.render();
        });
        main.appendChild(tick);
      }
      const id = document.createElement("span");
      id.classList.add("neuroglancer-twig-capture-id");
      id.textContent = item.root;
      const showsSplit = state.showsSplit(item);
      if (showsSplit) {
        // two statuses: the id keeps its width and they wrap below it
        main.style.flexWrap = "wrap";
        id.style.flex = "1 0 auto";
      }
      main.appendChild(id);
      // Any result for this root, even one shallower than the level now set.
      const cached = state.cached(item.root) ?? state.cachedAnyLevel(item.root);
      const status = document.createElement("span");
      status.classList.add("neuroglancer-twig-capture-tag");
      if (cached) status.classList.add("neuroglancer-twig-selector-merge");
      const p = item.progress;
      if (item.status === "running" && p) {
        status.textContent =
          `${p.phase}${p.total ? ` ${p.done}/${p.total}` : ""} · ${p.patches} patches · ${p.found} found` +
          (p.msPerPatch ? ` · model ${p.msPerPatch} ms/patch` : "");
      } else if (item.status === "failed") {
        status.classList.add("neuroglancer-twig-capture-tag-warn");
        status.textContent = "failed";
        status.title = item.error ?? "";
      } else if (cached) {
        const lv = (cached as any).level ?? 1;
        status.textContent =
          `${cached.candidates.length} suggestion(s)` +
          (lv > 1 || item.status === "queued" ? ` · level ${lv}` : "");
        status.title = `${cached.name}\n${cached.timestamp ?? ""}`;
      } else {
        status.textContent =
          showsSplit && item.status === "queued" && !state.isActive("merge")
            ? "merge not run"
            : item.status;
      }
      main.appendChild(status);
      if (showsSplit) main.appendChild(this.splitStatus(item));
      row.appendChild(main);
      // Regions that failed even after retries (usually the connection):
      // the result is incomplete, and nothing else on the row says so.
      const failedRegions = (cached as any)?.benchmark?.region_errors ?? 0;
      if (failedRegions > 0) {
        const warn = document.createElement("div");
        warn.classList.add("neuroglancer-twig-capture-hint");
        warn.style.color = "#f88";
        const searched = (cached as any)?.binned_regions_searched;
        warn.textContent =
          `${failedRegions}` +
          (typeof searched === "number" ? ` of ${searched}` : "") +
          " region(s) failed, so this result is incomplete. ";
        warn.title =
          "The commonest cause is a dropped connection while reading image " +
          "chunks. Copy diagnostics has the details.";
        if (item.status === "done") {
          const again = document.createElement("button");
          again.textContent = "Re-run";
          again.title =
            "Queue this neuron again. The new result replaces this one.";
          again.addEventListener("click", (e) => {
            e.stopPropagation();
            item.status = "queued";
            state.changed.dispatch();
            void state.run("merge");
          });
          warn.appendChild(again);
        }
        row.appendChild(warn);
      }
      if (item.updatedFrom) {
        const upd = document.createElement("div");
        upd.classList.add("neuroglancer-twig-capture-hint");
        upd.textContent =
          `updated from outdated root ${item.updatedFrom}` +
          (item.updatedShare !== undefined && item.updatedShare < 0.95
            ? ` (split since: this version holds ${Math.round(item.updatedShare * 100)}% of it)`
            : "");
        row.appendChild(upd);
      }
      // Its size and about how long a run takes; the plan is in the tooltip.
      const line = this.planLine(item);
      if (line !== undefined) row.appendChild(line);
      const actions = document.createElement("div");
      actions.classList.add("neuroglancer-twig-capture-actions");
      const splitResult = state.splitToOpen(item);
      if (splitResult !== undefined) {
        const open = document.createElement("button");
        open.classList.add("neuroglancer-twig-capture-merge");
        open.classList.add("neuroglancer-twig-selector-split");
        open.textContent = splitResult.partial
          ? "Open splits so far"
          : "Open in Twig Splitter";
        open.addEventListener("click", () => state.openSplits([item]));
        actions.appendChild(open);
      }
      if (cached) {
        const open = document.createElement("button");
        open.classList.add("neuroglancer-twig-capture-merge");
        open.classList.add("neuroglancer-twig-selector-merge");
        open.textContent = "Open in Twig Capture";
        open.addEventListener("click", () => state.open(item.root));
        actions.appendChild(open);
        if (isChained(cached)) {
          const link = document.createElement("button");
          link.classList.add("neuroglancer-twig-capture-merge");
          link.classList.add("neuroglancer-twig-selector-merge");
          link.textContent = "Open in Twig Linkage";
          link.addEventListener("click", () => state.openLinkage(item.root));
          actions.appendChild(link);
        }
      } else if (state.partial(item.root) !== undefined) {
        // Review can start while the neuron is still running: this opens
        // what has been found so far, and Refresh in Twig Capture adds the
        // rest as it comes.
        const open = document.createElement("button");
        open.classList.add("neuroglancer-twig-capture-merge");
        open.classList.add("neuroglancer-twig-selector-merge");
        open.textContent = "Open so far";
        open.title =
          "Open the suggestions found so far in Twig Capture. Press Refresh " +
          "there to add later ones.";
        open.addEventListener("click", () => state.open(item.root));
        actions.appendChild(open);
      }
      if (item.status === "failed" || item.split.status === "failed") {
        const rep = document.createElement("button");
        rep.classList.add("neuroglancer-twig-capture-merge");
        rep.textContent = "Copy report";
        rep.title =
          "Copy the error, this machine's GPU/CPU details and the run log.";
        rep.addEventListener(
          "click",
          () => void this.copyReport(`root ${item.root} failed`, item),
        );
        actions.appendChild(rep);
      }
      if (!state.isBusy(item)) {
        const rm = document.createElement("button");
        rm.classList.add("neuroglancer-twig-capture-merge");
        rm.textContent = "×";
        rm.title = "Remove from the list. Its cached result is kept.";
        rm.addEventListener("click", () => state.remove(item.root));
        actions.appendChild(rm);
      }
      row.appendChild(actions);
      if (item.status === "failed" && item.error) {
        const err = document.createElement("div");
        err.classList.add("neuroglancer-twig-capture-hint");
        err.textContent = item.error;
        row.appendChild(err);
      }
      if (item.split.status === "failed" && item.split.error) {
        const err = document.createElement("div");
        err.classList.add("neuroglancer-twig-capture-hint");
        err.textContent = item.split.error;
        row.appendChild(err);
      }
      this.list.appendChild(row);
    }
  }
}
