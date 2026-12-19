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

// Which models a run uses on a queued neuron. The merge run must not know
// the split model exists unless it was asked for.

import { beforeEach, describe, expect, it, vi } from "vitest";
import { runTwigCapture } from "#src/layer/segmentation/twig_inference/pipeline.js";
import { runTwigSplitter } from "#src/layer/segmentation/twig_inference/split/run.js";
import {
  LocalSplitResults,
  LocalTwigResults,
} from "#src/layer/segmentation/twig_local_results.js";
import { TwigSelectorState } from "#src/layer/segmentation/twig_selector_tab.js";

vi.mock(
  "#src/layer/segmentation/twig_inference/pipeline.js",
  async (original) => ({
    ...(await original<object>()),
    neuronSize: vi.fn(async () => ({ l2: 400, regions: 40 })),
    runTwigCapture: vi.fn(async (root: string) => ({
      name: `browser_${root}_x.json`,
      root_id: root,
      dataset: "brain_and_nerve_cord",
      candidates: [],
      level: 1,
      contact_gap_voxels: 1,
      contact_gap_mode: "nontouching",
      filters: { max_candidate_l2_nodes: 1_000_000 },
    })),
  }),
);
vi.mock("#src/layer/segmentation/twig_inference/split/run.js", () => ({
  runTwigSplitter: vi.fn(async (root: string, ...a: any[]) => ({
    name: `browser_split_${root}_x.json`,
    mode: "split",
    root_id: root,
    dataset: "brain_and_nerve_cord",
    timestamp: "2026-12-02T00:00:00Z",
    sites: [],
    params: {
      model_url: a[4].modelUrl,
      top_k: a[4].nodes,
      cuts_per_window: a[4].cutsPerWindow,
      tiles_per_node: a[4].tiles,
      tiled_nodes: a[4].tiledNodes,
      sites: a[4].sites,
    },
    counts: { nodes_scanned: a[4].nodes, nodes_ranked: 400 },
  })),
}));
vi.mock("#src/layer/segmentation/twig_inference/split/model_files.js", () => ({
  loadSplitModelFiles: vi.fn(async () => ({})),
}));
vi.mock(
  "#src/layer/segmentation/twig_inference/model.js",
  async (original) => ({
    ...(await original<object>()),
    webgpuAvailable: async () => true,
    MergeModel: {
      create: vi.fn(async () => ({ backend: "webgpu", release() {} })),
    },
  }),
);

const ROOT = "720575941637445053";

function setup() {
  const layer: any = {
    dataSources: [
      {
        spec: {
          url: "graphene://middleauth+https://cave.fanc-fly.com/segmentation/table/wclee_fly_cns_001",
        },
      },
    ],
    localTwigResults: new LocalTwigResults(),
    localSplitResults: new LocalSplitResults(),
    displayState: {
      segmentationGroupState: {
        value: {
          graph: {
            value: {
              info: {},
              fetchGraph: async () => new Response('{"is_latest": [true]}'),
            },
          },
        },
      },
    },
    panels: {
      panels: [
        {
          tabs: ["twigSelector", "twigSplitter"],
          selectedTab: { value: "twigSelector" },
        },
      ],
    },
  };
  const state = new TwigSelectorState(layer);
  state.settings.splitModelUrl = "https://x/m/split.onnx";
  return { layer, state };
}

describe("models of a Twig Selector run", () => {
  beforeEach(() => {
    localStorage.clear();
    vi.mocked(runTwigCapture).mockClear();
    vi.mocked(runTwigSplitter).mockClear();
  });

  it("runs only the merge model from its button", async () => {
    const { layer, state } = setup();
    state.add([ROOT]);
    await state.run("merge");
    expect(runTwigCapture).toHaveBeenCalledTimes(1);
    expect(runTwigSplitter).not.toHaveBeenCalled();
    expect(state.items[0].status).toBe("done");
    expect(state.isPending(state.items[0], "merge")).toBe(false);
    expect(layer.localSplitResults.results).toEqual([]);
  });

  it("runs only the split model, and keeps its result apart", async () => {
    const { layer, state } = setup();
    state.add([ROOT]);
    await state.run("split");
    expect(runTwigCapture).not.toHaveBeenCalled();
    expect(runTwigSplitter).toHaveBeenCalledTimes(1);
    expect(vi.mocked(runTwigSplitter).mock.calls[0][5]).toMatchObject({
      nodes: 40,
      cutsPerWindow: 20,
      tiles: 6,
      tiledNodes: 15,
    });
    expect(layer.localTwigResults.results).toEqual([]);
    expect(layer.localSplitResults.results.length).toBe(1);
    // Done: not run again, and a deeper scan is.
    await state.run("split");
    expect(runTwigSplitter).toHaveBeenCalledTimes(1);
    state.settings.splitNodes = 60;
    state.saveSettings();
    expect(state.isPending(state.items[0], "split")).toBe(true);
    await state.run("split");
    expect(runTwigSplitter).toHaveBeenCalledTimes(2);
    state.openSplits(state.items);
    expect(layer.localSplitResults.pendingOpen).toEqual([
      `browser_split_${ROOT}_x.json`,
    ]);
    expect(layer.panels.panels[0].selectedTab.value).toBe("twigSplitter");
  });

  it("lifts a saved split scan at the old default once, and keeps a chosen one", () => {
    const key = "neuroglancer-twig-selector-settings";
    localStorage.setItem(
      key,
      JSON.stringify({ splitNodes: 30, splitTiledNodes: 10 }),
    );
    expect(setup().state.settings).toMatchObject({
      splitNodes: 40,
      splitTiledNodes: 15,
    });
    localStorage.setItem(
      key,
      JSON.stringify({ splitNodes: 60, splitTiledNodes: 10 }),
    );
    expect(setup().state.settings).toMatchObject({
      splitNodes: 60,
      splitTiledNodes: 15,
    });
    localStorage.setItem(
      key,
      JSON.stringify({
        splitNodes: 30,
        splitTiledNodes: 10,
        splitScanVersion: 2,
      }),
    );
    expect(setup().state.settings).toMatchObject({
      splitNodes: 30,
      splitTiledNodes: 10,
    });
  });

  it("runs the other model after the one running, also if that fails", async () => {
    const { state } = setup();
    let fail!: (e: Error) => void;
    vi.mocked(runTwigCapture).mockImplementationOnce(
      () => new Promise((_, no) => (fail = no)),
    );
    state.add([ROOT]);
    const all = state.run("merge");
    await vi.waitFor(() => expect(runTwigCapture).toHaveBeenCalled());
    await state.run("split");
    await state.run("split"); // pressed twice: once is enough
    expect(state.isRunningModel("merge")).toBe(true);
    expect(state.isActive("split")).toBe(true);
    expect(runTwigSplitter).not.toHaveBeenCalled();
    fail(new Error("no"));
    await all;
    expect(state.items[0].status).toBe("failed");
    expect(state.items[0].split.status).toBe("done");
    expect(runTwigSplitter).toHaveBeenCalledTimes(1);
    expect(state.isRunning || state.isActive("split")).toBe(false);
  });

  it("Stop also drops the run that was to follow", async () => {
    const { state } = setup();
    vi.mocked(runTwigCapture).mockImplementationOnce(
      (...a: any[]) =>
        new Promise((_, no) =>
          (a[6] as AbortSignal).addEventListener("abort", () =>
            no(new DOMException("x", "AbortError")),
          ),
        ),
    );
    state.add([ROOT]);
    const all = state.run("merge");
    await vi.waitFor(() => expect(runTwigCapture).toHaveBeenCalled());
    await state.run("split");
    state.stop();
    await all;
    expect(runTwigSplitter).not.toHaveBeenCalled();
    expect(state.items[0].split.status).toBe("queued");
  });

  it("clears a neuron one model has finished, and keeps an untouched one", async () => {
    const { state } = setup();
    state.add([ROOT]);
    await state.run("split");
    state.add(["720575941637445054"]);
    state.clearFinished();
    expect(state.items.map((i) => i.root)).toEqual(["720575941637445054"]);
  });

  it("says what is missing when no split model is set", async () => {
    const { state } = setup();
    state.settings.splitModelUrl = "";
    state.add([ROOT]);
    await state.run("split");
    expect(state.items[0].split.status).toBe("failed");
    expect(state.items[0].split.error).toMatch(/paste its URL/);
  });
});
