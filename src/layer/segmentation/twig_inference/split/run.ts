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
 * In-browser split suggestions for one neuron: stage A over its L2 graph,
 * windows at the best nodes, candidate cuts, the split model, and a result
 * in the contract the Twig Splitter tab reads (twig_capture_inference/
 * SPLITTER.md). The port of twigcapture scripts/splitter/suggest.py; see
 * twig_capture_inference/SPLITTER_BROWSER.md.
 *
 * It only reads. No edit, undo or decision row is ever sent from here.
 */

import { gridOf } from "#src/layer/segmentation/twig_inference/datasets.js";
import { logEvent } from "#src/layer/segmentation/twig_inference/diagnostics.js";
import type { MergeModel } from "#src/layer/segmentation/twig_inference/model.js";
import type {
  DatasetContext,
  GraphAccess,
  Progress,
} from "#src/layer/segmentation/twig_inference/pipeline.js";
import {
  PARTIAL_EVERY_MS,
  PhaseTimer,
  Timeline,
  getL2Attributes,
  getLeavesL2,
  pool,
  stamp,
} from "#src/layer/segmentation/twig_inference/pipeline.js";
import type { HostStats } from "#src/layer/segmentation/twig_inference/precomputed_reader.js";
import { hostStats } from "#src/layer/segmentation/twig_inference/precomputed_reader.js";
import {
  fusedKeep,
  fusionFeatures,
  headLogits,
} from "#src/layer/segmentation/twig_inference/split/fusion.js";
import type { SplitGraph } from "#src/layer/segmentation/twig_inference/split/graph_requests.js";
import {
  chunkOfL2,
  splitGraph,
} from "#src/layer/segmentation/twig_inference/split/graph_requests.js";
import type { SplitModelFiles } from "#src/layer/segmentation/twig_inference/split/model_files.js";
import {
  roundHalfEven,
  roundTo,
} from "#src/layer/segmentation/twig_inference/split/numeric.js";
import type { SplitScan } from "#src/layer/segmentation/twig_inference/split/plan.js";
import type {
  ChunkGrid,
  Vec3,
} from "#src/layer/segmentation/twig_inference/split/region_graph.js";
import type {
  CutPatch,
  ScanContext,
} from "#src/layer/segmentation/twig_inference/split/scan.js";
import {
  MIN_VOX,
  scanNode,
} from "#src/layer/segmentation/twig_inference/split/scan.js";
import { packedPatch } from "#src/layer/segmentation/twig_inference/split/sites.js";
import {
  L2_ATTRIBUTES,
  L2_COLUMNS,
  edgeIndices,
  l2Table,
  rankNodes,
} from "#src/layer/segmentation/twig_inference/split/stage_a.js";
import { WINDOW } from "#src/layer/segmentation/twig_inference/split/windows.js";
import type { LocalSplitJson } from "#src/layer/segmentation/twig_local_results.js";

export interface SplitOptions extends SplitScan {
  modelUrl: string;
  requestedRoot?: string;
  onPartial?: (partial: LocalSplitJson) => void;
  /** Scored cuts the scan may run ahead by; for tests. */
  maxWaiting?: number;
}

/** Larger neurons are refused, as by the cluster runner. */
const MAX_L2_NODES = 60000;
/**
 * Nodes scanned at once. Each holds a chunk of supervoxels while it is
 * tiled (up to 67 MB), and asks the chunkedgraph for little at a time.
 */
const NODES_AT_ONCE = 3;
/** Cuts given to the model together: both mask orders make 16 patches. */
const BATCH = 8;
/** Cuts waiting for the model before the scan is held back. */
const MAX_WAITING = 256;
/** Bits per axis of the chunk in a layer 2 id, for every dataset here. */
const L2_CODE = { bits: [10, 10, 10] as Vec3, layerBits: 8 };

const EM_SHAPE: Vec3 = [128, 128, 18];

interface Entry {
  cut: CutPatch;
  node: number;
  nodeRank: number;
  /** Voxels of the object on both sides: the least clipped window wins. */
  size: number;
  /** Order in which the cluster runner would list it, for ties. */
  order: number;
  /** p(keep) in each mask order, once scored. */
  keep?: [number, number];
}

/** Supervoxels by L2 node, kept for the run: windows share chunks. */
function remembered(g: SplitGraph): SplitGraph {
  const known = new Map<string, Promise<bigint[]>>();
  return {
    ...g,
    supervoxels(l2) {
      let p = known.get(l2);
      if (p === undefined) {
        known.set(l2, (p = g.supervoxels(l2)));
        p.catch(() => known.delete(l2));
      }
      return p;
    },
  };
}

/** L2 nodes by chunk. Throws if the ids do not decode to where nodes are. */
export function nodesByChunk(
  nodes: readonly string[],
  F: Float64Array,
  svRes: Vec3,
  grid: ChunkGrid,
): Map<string, string[]> {
  const out = new Map<string, string[]>();
  let seen = 0;
  let wrong = 0;
  nodes.forEach((id, k) => {
    const chunk = chunkOfL2(id, L2_CODE);
    const list = out.get(chunk);
    if (list === undefined) out.set(chunk, [id]);
    else list.push(id);
    const at = [4, 5, 6].map((c) => F[k * L2_COLUMNS + c]);
    if (!at.every(Number.isFinite)) return;
    seen++;
    const from = at.map((v, d) =>
      Math.floor((v / svRes[d] - grid.offset[d]) / grid.size[d]),
    );
    if (from.join(",") !== chunk) wrong++;
  });
  if (wrong > 0.05 * seen)
    throw new Error(
      `${wrong} of ${seen} L2 nodes are not in the chunk their id names: ` +
        "this dataset's graphChunk is wrong",
    );
  return out;
}

export async function runTwigSplitter(
  root: string,
  access: GraphAccess,
  ctx: DatasetContext,
  model: MergeModel,
  files: SplitModelFiles,
  opts: SplitOptions,
  onProgress: (p: Progress) => void,
  signal: AbortSignal,
): Promise<LocalSplitJson> {
  const ds = ctx.dataset;
  const { emPerSv } = gridOf(ds);
  const svRes = ds.supervoxelResolution as Vec3;
  const t0 = performance.now();
  const started = new Date();
  const name = `browser_split_${root}_${stamp(started)}.json`;
  const timer = new PhaseTimer();
  const tl = new Timeline();
  const hostsBefore = new Map(
    [...hostStats].map(([k, v]) => [k, { ...v }] as [string, HostStats]),
  );
  const prog: Progress = {
    phase: "split: L2 graph",
    done: 0,
    total: 0,
    patches: 0,
    found: 0,
  };
  const report = () => onProgress({ ...prog });
  // What stopped the scoring half, if anything: the scan stops on it too.
  let failed: unknown;
  let scoringFailed = false;
  const check = () => {
    if (signal.aborted) throw new DOMException("cancelled", "AbortError");
    if (scoringFailed) throw failed;
  };
  report();
  // As a merge run: label indices of earlier runs are not needed again.
  ctx.sv.resetIds();
  await Promise.all([ctx.sv.init(), ctx.em.init()]);
  const graph = remembered(splitGraph(access, signal));
  const grid: ChunkGrid = {
    size: [ds.graphChunk[0] / 2, ds.graphChunk[1] / 2, ds.graphChunk[2]],
    offset: ctx.sv.scale.voxel_offset,
  };

  // Stage A.
  const nodes = await timer.time("l2_graph", () => getLeavesL2(access, root));
  check();
  if (nodes.length > MAX_L2_NODES)
    throw new Error(
      `${nodes.length} L2 nodes: over the limit of ${MAX_L2_NODES} for a split run`,
    );
  const edges = await timer.time("l2_graph", () => graph.l2Edges(root));
  check();
  const attrs = await timer.time("l2_graph", () =>
    getL2Attributes(access, nodes, L2_ATTRIBUTES),
  );
  check();
  const F = l2Table(nodes, attrs);
  const { ranked, p: stageAP } = timer.sync("stage_a", () =>
    rankNodes(F, edgeIndices(nodes, edges), files.stageA),
  );
  const top = ranked.slice(0, opts.nodes);
  const l2ByChunk = nodesByChunk(nodes, F, svRes, grid);

  const emLo = (centreNm: readonly number[]) =>
    centreNm.map(
      (v, d) =>
        roundHalfEven(v / ds.emResolution[d]) -
        (d < 2 ? 16 * emPerSv : EM_SHAPE[2] / 2),
    );
  const emOff = ctx.em.scale.voxel_offset;
  const emSize = ctx.em.scale.size;
  const c: ScanContext = {
    root,
    graph,
    grid,
    svRes,
    graphFactor: [2, 2, 1],
    l2ByChunk,
    cutout: async (lo, shape) => ({
      lab: (await ctx.sv.cutout(lo, shape, signal)) as Uint32Array,
      shape,
      lo,
      ids: ctx.sv.idTable.ids,
    }),
    emInside: (centreNm) =>
      emLo(centreNm).every(
        (v, d) => v >= emOff[d] && v + EM_SHAPE[d] <= emOff[d] + emSize[d],
      ),
    timer,
    check,
  };

  // One entry per distinct cut. The same cut patched in the windows of
  // several nodes keeps the patch whose window holds most of the object.
  const entries = new Map<string, Entry>();
  const counts = {
    l2_nodes: nodes.length,
    nodes_ranked: ranked.length,
    nodes_scanned: 0,
    windows: 0,
    windows_failed: 0,
    candidates: 0,
    cuts_scored: 0,
  };
  const failures = new Map<string, number>();
  const doc = (partial: boolean): LocalSplitJson => {
    const scored = [...entries.values()]
      .filter((e) => e.keep !== undefined)
      .map((e) => ({ e, p: 1 - (e.keep![0] + e.keep![1]) / 2 }))
      .sort((a, b) => b.p - a.p || a.e.order - b.e.order);
    counts.cuts_scored = scored.length;
    const sites = scored.slice(0, opts.sites).map(({ e, p }) => {
      const { cut } = e.cut;
      const a = stageAP[e.node];
      return {
        id: e.cut.id,
        side_a: e.cut.side_a,
        side_b: e.cut.side_b,
        score: roundTo(p, 4),
        stages: { a: a >= 0 ? roundTo(a, 4) : null, b: null, c: roundTo(p, 4) },
        p_merge: roundTo(1 - p, 4),
        p_merge_orders: e.keep!.map((v) => roundTo(v, 4)),
        stage_a_rank: e.nodeRank + 1,
        gen_score: cut.score,
        gen_rank: e.cut.genRank + 1,
        n_cand: e.cut.nCand,
        l2_id: nodes[e.node],
        center_nm: e.cut.centreNm,
        ctr_voxels: e.cut.centreNm.map((v, d) =>
          Math.floor(v / ds.emResolution[d]),
        ),
        smaller_side: null,
        cut: {
          area_nm2: cut.area,
          mean_affinity: Number.isNaN(cut.meanAff)
            ? null
            : roundTo(cut.meanAff, 4),
          flat_frac: roundTo(cut.flatFrac, 4),
        },
        flags: { undo_like: null, two_nuclei: null },
      };
    });
    return {
      name,
      mode: "split",
      contract: 1,
      ...(partial ? { partial: true } : {}),
      dataset: ds.datastack,
      root_id: root,
      requested_root_id: opts.requestedRoot ?? root,
      root_was_resolved: (opts.requestedRoot ?? root) !== root,
      timestamp: new Date().toISOString(),
      score_kind: "stage_c",
      models: {
        stage_a: { name: files.stageA.name, sha256: files.stageA.sha256 },
        stage_b: null,
        stage_c: {
          name: files.fusion.name,
          sha256: files.fusion.checkpoint_sha256,
        },
        geometry_head: {
          name: "geometry head",
          sha256: files.fusion.head_sha256,
        },
      },
      params: {
        source: "browser",
        top_k: opts.nodes,
        cuts_per_window: opts.cutsPerWindow,
        window_voxels: WINDOW,
        sv_res_nm: svRes,
        min_vox: MIN_VOX,
        tiles_per_node: opts.tiles,
        tiled_nodes: opts.tiledNodes,
        sites: opts.sites,
        stage_b: "not built",
        model_url: opts.modelUrl,
        model_precision: model.precision,
        em_source: ds.emUrl,
        supervoxel_source: ds.supervoxelUrl,
      },
      counts: { ...counts, sites: sites.length },
      benchmark: {
        total_seconds: roundTo((performance.now() - t0) / 1000, 1),
        phases_seconds: timer.seconds(),
        patches_scored: prog.patches,
        model_ms_per_patch: prog.patches
          ? roundTo((timer.ms.model ?? 0) / prog.patches, 1)
          : null,
        model_runtime: model.runtime,
        device: model.backend,
        failures: Object.fromEntries(failures),
        ...(partial ? {} : { timeline: tl.summary(hostStats, hostsBefore) }),
      },
      sites,
    };
  };

  // Scoring runs behind the scan, oldest first.
  let waiting: Entry[] = [];
  let scanDone = false;
  let wake: (() => void) | undefined;
  const room: (() => void)[] = [];
  let lastPartial = performance.now();
  const scoreBatch = async (batch: Entry[]) => {
    const ems = await timer.time("em_fetch", () =>
      tl.around("em", () =>
        Promise.all(
          batch.map(
            (e) =>
              ctx.em.cutout(
                emLo(e.cut.centreNm),
                EM_SHAPE,
                signal,
              ) as Promise<Uint8Array>,
          ),
        ),
      ),
    );
    check();
    const patches = batch.flatMap((e, i) =>
      [false, true].map((swapped) =>
        packedPatch(ems[i], e.cut.patch.mask, swapped),
      ),
    );
    const z = await timer.time("model", () =>
      tl.around("gpu", () => model.logitsPacked(patches, signal)),
    );
    prog.patches += patches.length;
    prog.msPerPatch = roundTo(timer.ms.model / prog.patches, 1);
    batch.forEach((e, i) => {
      const { cut, patch, genRank, nCand } = e.cut;
      const head = headLogits(
        files.fusion,
        fusionFeatures(files.fusion, {
          ...cut,
          genRank,
          nCand,
          nTarget: patch.nTarget,
          nOther: patch.nOther,
        }),
      );
      e.keep = [fusedKeep(z, 4 * i, head), fusedKeep(z, 4 * i + 2, head)];
    });
    prog.found = [...entries.values()].filter(
      (e) => e.keep !== undefined && e.keep[0] + e.keep[1] < 1,
    ).length;
    report();
    const now = performance.now();
    if (opts.onPartial !== undefined && now - lastPartial >= PARTIAL_EVERY_MS) {
      lastPartial = now;
      opts.onPartial(doc(true));
    }
  };
  const score = async () => {
    for (;;) {
      // A cut whose patch was replaced by a less clipped one is not scored.
      waiting = waiting.filter((e) => entries.get(e.cut.id) === e);
      const batch = waiting.splice(0, BATCH);
      if (batch.length && !(batch.length < BATCH && !scanDone)) {
        for (const f of room.splice(0)) f();
        await scoreBatch(batch);
        check();
        continue;
      }
      waiting.unshift(...batch);
      if (scanDone) return;
      await new Promise<void>((resolve) => (wake = resolve));
      check();
    }
  };
  const nudge = () => {
    wake?.();
    wake = undefined;
  };
  const onAbort = () => {
    nudge();
    for (const f of room.splice(0)) f();
  };
  signal.addEventListener("abort", onAbort);

  prog.phase = "split: scanning nodes";
  prog.total = top.length;
  report();
  const scan = async () => {
    try {
      await pool(
        top.map((node, nodeRank) => ({ node, nodeRank })),
        NODES_AT_ONCE,
        async ({ node, nodeRank }) => {
          check();
          while (
            waiting.length > (opts.maxWaiting ?? MAX_WAITING) &&
            !signal.aborted &&
            !scoringFailed
          )
            await new Promise<void>((r) => room.push(r));
          check();
          const centre = [0, 1, 2].map((d) =>
            roundHalfEven(F[node * L2_COLUMNS + 4 + d] / svRes[d]),
          ) as unknown as Vec3;
          const windows = await tl.around("search", () =>
            scanNode(
              c,
              nodes[node],
              centre,
              opts.cutsPerWindow,
              nodeRank < opts.tiledNodes ? opts.tiles : 0,
            ),
          );
          let k = 0;
          for (const w of windows) {
            counts.windows++;
            counts.candidates += w.nCand;
            if (w.failed !== undefined) {
              counts.windows_failed++;
              failures.set(w.failed, (failures.get(w.failed) ?? 0) + 1);
              logEvent("warn", `split window at ${nodes[node]}: ${w.failed}`);
            }
            for (const cut of w.cuts) {
              const e: Entry = {
                cut,
                node,
                nodeRank,
                size: cut.cut.volS + cut.cut.volR,
                order: nodeRank * 1e6 + k++,
              };
              const old = entries.get(cut.id);
              if (
                old !== undefined &&
                (old.size > e.size ||
                  (old.size === e.size && old.order < e.order))
              )
                continue;
              entries.set(cut.id, e);
              waiting.push(e);
              ctx.em.prefetch(emLo(cut.centreNm), EM_SHAPE);
            }
          }
          counts.nodes_scanned++;
          prog.done++;
          report();
          nudge();
        },
      );
    } finally {
      scanDone = true;
      nudge();
    }
  };
  // If either half fails, the other must not go on behind the next run.
  const scoring = score();
  const scanning = scan();
  scoring.catch((e) => {
    failed = e;
    scoringFailed = true;
    for (const f of room.splice(0)) f();
  });
  try {
    await Promise.all([scanning, scoring]);
  } catch (e) {
    await Promise.allSettled([scanning, scoring]);
    throw failed ?? e;
  } finally {
    signal.removeEventListener("abort", onAbort);
  }
  check();
  return doc(false);
}
