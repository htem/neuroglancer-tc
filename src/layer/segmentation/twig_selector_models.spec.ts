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

  it("runs only the merge model unless asked otherwise", async () => {
    const { layer, state } = setup();
    expect(state.settings.models).toBe("merge");
    state.add([ROOT]);
    await state.run();
    expect(runTwigCapture).toHaveBeenCalledTimes(1);
    expect(runTwigSplitter).not.toHaveBeenCalled();
    expect(state.items[0].status).toBe("done");
    expect(state.isPending(state.items[0])).toBe(false);
    expect(layer.localSplitResults.results).toEqual([]);
  });

  it("runs only the split model, and keeps its result apart", async () => {
    const { layer, state } = setup();
    state.settings.models = "split";
    state.add([ROOT]);
    await state.run();
    expect(runTwigCapture).not.toHaveBeenCalled();
    expect(runTwigSplitter).toHaveBeenCalledTimes(1);
    expect(vi.mocked(runTwigSplitter).mock.calls[0][5]).toMatchObject({
      nodes: 30,
      cutsPerWindow: 20,
      tiles: 6,
      tiledNodes: 10,
    });
    expect(layer.localTwigResults.results).toEqual([]);
    expect(layer.localSplitResults.results.length).toBe(1);
    // Done: not run again, and a deeper scan is.
    await state.run();
    expect(runTwigSplitter).toHaveBeenCalledTimes(1);
    state.settings.splitNodes = 60;
    state.saveSettings();
    expect(state.isPending(state.items[0])).toBe(true);
    await state.run();
    expect(runTwigSplitter).toHaveBeenCalledTimes(2);
    state.openSplits(state.items);
    expect(layer.localSplitResults.pendingOpen).toEqual([
      `browser_split_${ROOT}_x.json`,
    ]);
    expect(layer.panels.panels[0].selectedTab.value).toBe("twigSplitter");
  });

  it("runs both, the split model even after the merge run failed", async () => {
    const { state } = setup();
    state.settings.models = "both";
    vi.mocked(runTwigCapture).mockRejectedValueOnce(new Error("no"));
    state.add([ROOT]);
    await state.run();
    expect(state.items[0].status).toBe("failed");
    expect(state.items[0].split.status).toBe("done");
  });

  it("says what is missing when no split model is set", async () => {
    const { state } = setup();
    state.settings.models = "split";
    state.settings.splitModelUrl = "";
    state.add([ROOT]);
    await state.run();
    expect(state.items[0].split.status).toBe("failed");
    expect(state.items[0].split.error).toMatch(/paste its URL/);
  });

  it("remembers the choice in this browser", () => {
    const { state } = setup();
    state.settings.models = "both";
    state.saveSettings();
    expect(setup().state.settings.models).toBe("both");
  });
});
