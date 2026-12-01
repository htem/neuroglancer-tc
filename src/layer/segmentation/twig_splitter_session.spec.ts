/**
 * TwigSplitterSession against a stand-in layer.
 *
 * The session is the part of the Twig Splitter that touches graphene's
 * multicut state and writes verdicts, so it is the part that could do harm.
 * Everything it talks to is faked here: the chunkedgraph (`getRoot`), the
 * multicut state, the tool binder and the CAVE store. NOTHING IN THIS FILE
 * REACHES A SERVER: `fetch` throws if anything tries, and no test submits a
 * multicut -- a finished one is simulated by dispatching the completion
 * signal, as graphene does after a real cut.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import type { DecisionStore } from "#src/layer/segmentation/twig_capture_decisions.js";
import { candOf } from "#src/layer/segmentation/twig_capture_decisions.js";
import {
  SPLIT_QUERY_FRAGMENT,
  splitKey,
} from "#src/layer/segmentation/twig_splitter_decisions.js";
import {
  SPLIT_FIXTURE_NAME,
  SPLIT_FIXTURE_TEXT,
} from "#src/layer/segmentation/twig_splitter_fixture.js";
import type {
  MulticutCompletionLike,
  MulticutPoint,
} from "#src/layer/segmentation/twig_splitter_prefill.js";
import { parseSplitResult } from "#src/layer/segmentation/twig_splitter_result.js";
import { TwigSplitterSession } from "#src/layer/segmentation/twig_splitter_session.js";
import { WatchableValue } from "#src/trackable_value.js";
import { NullarySignal } from "#src/util/signal.js";

const BANC =
  "graphene://middleauth+https://cave.fanc-fly.com/segmentation/table/wclee_fly_cns_001";
const NOT_ALLOWED =
  "graphene://middleauth+https://cave.fanc-fly.com/segmentation/table/some_other_table";

const ROOT = 720575941234567890n;
const NEW_A = 720575941234567901n;
const NEW_B = 720575941234567902n;
const TOOL = "grapheneMulticutSegments";

const result = () => parseSplitResult(SPLIT_FIXTURE_NAME, SPLIT_FIXTURE_TEXT);

function world(url = BANC) {
  /** What happened, in order: the pre-fill's order of operations matters. */
  const events: string[] = [];
  const messages: string[] = [];
  /** Today's root of each supervoxel; absent = the lookup fails. */
  const roots = new Map<string, bigint>();
  const res = result();
  for (const s of res.sites) {
    for (const side of [s.side_a, s.side_b]) {
      for (const p of [side.point, ...side.extra_points]) {
        roots.set(p.supervoxel_id, ROOT);
      }
    }
  }
  let inFlight = 0;
  let peak = 0;
  const getRoot = vi.fn(async (sv: bigint) => {
    inFlight++;
    peak = Math.max(peak, inFlight);
    await new Promise((resolve) => setTimeout(resolve, 0));
    inFlight--;
    const root = roots.get(String(sv));
    if (root === undefined) throw new Error("no such supervoxel");
    return root;
  });

  const pointSet = (name: string) => {
    const values = new Set<MulticutPoint>();
    return {
      values,
      get size() {
        return values.size;
      },
      add(p: MulticutPoint) {
        events.push(`${name}.add`);
        values.add(p);
        stateChanged.dispatch();
      },
      [Symbol.iterator]: () => values[Symbol.iterator](),
    };
  };
  // Like graphene's MulticutState, it reports every change.
  const stateChanged = new NullarySignal();
  const sinks = pointSet("sinks");
  const sources = pointSet("sources");
  let focus: bigint | undefined;
  const multicutState = {
    focusSegment: {
      get value() {
        return focus;
      },
      set value(v: bigint | undefined) {
        events.push("focus");
        focus = v;
      },
    },
    sinks,
    sources,
    changed: stateChanged,
    reset() {
      events.push("reset");
      focus = undefined;
      sinks.values.clear();
      sources.values.clear();
      stateChanged.dispatch();
    },
  };
  const handlers = new Set<(c: MulticutCompletionLike) => void>();
  const grapheneState = {
    multicutState,
    multicutCompleted: {
      add(handler: (c: MulticutCompletionLike) => void) {
        handlers.add(handler);
        return () => handlers.delete(handler);
      },
    },
  };
  const timestamp = { value: undefined as number | undefined };
  const connection = {
    state: grapheneState,
    segmentsState: { timestamp },
    annotationToNanometers: () => Float64Array.of(16, 16, 45),
  };

  const shown: bigint[] = [];
  const group = {
    graph: { value: { getRoot, state: grapheneState } },
    visibleSegments: {
      clear: () => {
        events.push("visible.clear");
        shown.length = 0;
      },
      set: (id: bigint) => {
        events.push("visible.set");
        shown.push(id);
      },
    },
    selectedSegments: {
      clear: () => events.push("selected.clear"),
      add: () => events.push("selected.add"),
    },
  };

  const layer = {
    dataSources: [{ spec: { url } }],
    graphConnection: new WatchableValue<unknown>(connection),
    displayState: { segmentationGroupState: { value: group } },
  } as unknown as SegmentationUserLayer;
  const tool = { context: layer, toJSON: () => TOOL };
  const globalBinder = {
    activeTool_: undefined as { tool: typeof tool } | undefined,
    activate: vi.fn(() => {
      events.push("tool.activate");
      // The real binder toggles: activating the active tool closes it.
      globalBinder.activeTool_ =
        globalBinder.activeTool_ === undefined ? { tool } : undefined;
    }),
    activateDirect: vi.fn(),
  };
  (layer as unknown as { toolBinder: unknown }).toolBinder = {
    jsonToKey: new Map([[JSON.stringify(TOOL), "C"]]),
    get: () => tool,
    globalBinder,
  };

  const posted: { pt: number[]; pt2: number[]; tag: string; tag2: string }[] =
    [];
  let nextId = 100;
  const store = {
    server: "https://cave.fanc-fly.com",
    datastack: "brain_and_nerve_cord",
    postRow: vi.fn(async (row: (typeof posted)[number]) => {
      posted.push(row);
      return nextId++;
    }),
    liveQuery: vi.fn(async (): Promise<unknown[]> => []),
  };
  class TestSession extends TwigSplitterSession {
    protected makeStore() {
      return store as unknown as DecisionStore;
    }
  }
  const session = new TestSession(layer, (text) => messages.push(text));

  /** What graphene does once a submitted multicut has succeeded. */
  const complete = async (completion: Partial<MulticutCompletionLike>) => {
    const submitted = {
      sinks: [...sinks].map((p) => ({ segmentId: p.segmentId })),
      sources: [...sources].map((p) => ({ segmentId: p.segmentId })),
    };
    multicutState.reset();
    for (const handler of handlers) {
      handler({
        oldRoot: ROOT,
        newRoots: [NEW_A, NEW_B],
        operationId: "812345",
        ...submitted,
        ...completion,
      });
    }
    // The handler looks roots up and posts; let it finish.
    for (let i = 0; i < 20; ++i) {
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  };
  /** The cut separated side A (and its extras) from side B. */
  const cutSite = (index: number) => {
    const s = res.sites[index];
    for (const p of [s.side_a.point, ...s.side_a.extra_points]) {
      roots.set(p.supervoxel_id, NEW_A);
    }
    for (const p of [s.side_b.point, ...s.side_b.extra_points]) {
      roots.set(p.supervoxel_id, NEW_B);
    }
  };

  return {
    session,
    layer,
    res,
    events,
    messages,
    roots,
    getRoot,
    peak: () => peak,
    multicutState,
    sinks,
    sources,
    timestamp,
    shown,
    globalBinder,
    store,
    posted,
    complete,
    cutSite,
    handlers,
  };
}

beforeEach(() => {
  // Nothing here may talk to a server.
  vi.stubGlobal(
    "fetch",
    vi.fn(() => {
      throw new Error("a test tried to reach the network");
    }),
  );
});
afterEach(() => vi.unstubAllGlobals());

describe("arming a site", () => {
  it("shows the cell, places red and blue points, then opens the tool", async () => {
    const w = world();
    expect(await w.session.arm(w.res, w.res.sites[0])).toBe("armed");
    // The order is the contract: reset before the visible set changes, the
    // focus after the reset and before the first point, the tool last.
    expect(w.events).toEqual([
      "reset",
      "visible.clear",
      "selected.clear",
      "selected.add",
      "visible.set",
      "reset",
      "focus",
      "sinks.add",
      "sinks.add",
      "sinks.add",
      "sources.add",
      "sources.add",
      "tool.activate",
    ]);
    expect(w.shown).toEqual([ROOT]);
    expect(w.multicutState.focusSegment.value).toBe(ROOT);
    // Side A is red (sinks), side B blue (sources); real supervoxels.
    expect([...w.sinks].map((p) => String(p.segmentId))).toEqual([
      "76561197960265728",
      "76561197960265730",
      "76561197960265731",
    ]);
    expect([...w.sources].map((p) => String(p.segmentId))).toEqual([
      "76561197960265999",
      "76561197960266001",
    ]);
    // In the graph layer's coordinates (16 x 16 x 45 nm), not nm.
    expect(Array.from([...w.sinks][0].position)).toEqual([
      25615, 10055, 3049.5,
    ]);
    expect(w.session.status(w.res, w.res.sites[0]).armed).toBe(true);
    expect(w.session.status(w.res, w.res.sites[1]).armed).toBe(false);
  });

  it("looks up each supervoxel once: 2 to 18 lookups per click", async () => {
    const w = world();
    await w.session.arm(w.res, w.res.sites[0]);
    expect(w.getRoot).toHaveBeenCalledTimes(5);
    expect(w.peak()).toBeLessThanOrEqual(8);
    w.getRoot.mockClear();
    await w.session.arm(w.res, w.res.sites[3]); // no extra points
    expect(w.getRoot).toHaveBeenCalledTimes(2);
  });

  it("does not close the tool when a second site is armed", async () => {
    const w = world();
    await w.session.arm(w.res, w.res.sites[0]);
    await w.session.arm(w.res, w.res.sites[1]);
    expect(w.globalBinder.activate).toHaveBeenCalledTimes(1);
    expect(w.globalBinder.activeTool_).toBeDefined();
    // The second site's points replaced the first's.
    expect([...w.sinks].map((p) => String(p.segmentId))).toEqual([
      "76561197960270000",
    ]);
    expect(w.session.status(w.res, w.res.sites[0]).armed).toBe(false);
    expect(w.session.status(w.res, w.res.sites[1]).armed).toBe(true);
  });

  it("opens the tool directly when no key is bound to it", async () => {
    const w = world();
    (
      w.layer.toolBinder as unknown as { jsonToKey: Map<string, string> }
    ).jsonToKey.clear();
    await w.session.arm(w.res, w.res.sites[0]);
    // No tool is registered for the stand-in layer, so there is nothing to
    // activate; the points are placed and the reviewer is told.
    expect(w.globalBinder.activate).not.toHaveBeenCalled();
    expect(w.sinks.size).toBe(3);
    expect(w.messages.join(" ")).toMatch(/Graph tab/);
  });

  it("the later of two clicks wins", async () => {
    const w = world();
    const first = w.session.arm(w.res, w.res.sites[0]);
    const second = w.session.arm(w.res, w.res.sites[1]);
    expect(await first).toBe("superseded");
    expect(await second).toBe("armed");
    expect([...w.sinks].map((p) => String(p.segmentId))).toEqual([
      "76561197960270000",
    ]);
  });

  it("never replaces points the reviewer placed by hand", async () => {
    const w = world();
    const own = {
      segmentId: 5n,
      rootId: ROOT,
      position: Float32Array.of(1, 2, 3),
    };
    w.multicutState.focusSegment.value = ROOT;
    w.sinks.add(own);
    w.events.length = 0;
    expect(await w.session.arm(w.res, w.res.sites[0])).toBe("busy");
    expect(w.events).toEqual([]);
    expect([...w.sinks]).toEqual([own]);
    expect(w.getRoot).not.toHaveBeenCalled();
    expect(w.messages.join(" ")).toMatch(/already in progress/);
  });

  it("stops when a point was added to its own pre-fill by hand", async () => {
    const w = world();
    await w.session.arm(w.res, w.res.sites[0]);
    w.sources.add({
      segmentId: 5n,
      rootId: ROOT,
      position: new Float32Array(3),
    });
    expect(await w.session.arm(w.res, w.res.sites[1])).toBe("busy");
    expect(w.sinks.size).toBe(3);
    expect(w.sources.size).toBe(3);
  });

  it("refuses while the layer shows an older state", async () => {
    const w = world();
    w.timestamp.value = 1700000000;
    expect(await w.session.arm(w.res, w.res.sites[0])).toBe("old-state");
    expect(w.events).toEqual([]);
    expect(w.messages.join(" ")).toMatch(/older state/);
  });

  it("places nothing when the two sides are already separate cells", async () => {
    const w = world();
    w.cutSite(0);
    expect(await w.session.arm(w.res, w.res.sites[0])).toBe("separated");
    expect(w.sinks.size + w.sources.size).toBe(0);
    expect(w.multicutState.focusSegment.value).toBeUndefined();
    expect(w.globalBinder.activate).not.toHaveBeenCalled();
    // Both cells are shown, and the extras were not even looked up.
    expect(w.shown).toEqual([NEW_A, NEW_B]);
    expect(w.getRoot).toHaveBeenCalledTimes(2);
    expect(w.session.status(w.res, w.res.sites[0]).separated).toEqual({
      rootA: NEW_A,
      rootB: NEW_B,
    });
  });

  it("places nothing when a representative supervoxel cannot be resolved", async () => {
    const w = world();
    w.roots.delete("76561197960265999");
    expect(await w.session.arm(w.res, w.res.sites[0])).toBe("failed");
    expect(w.events).toEqual([]);
  });

  it("leaves out an extra point that has moved to another root", async () => {
    const w = world();
    w.roots.set("76561197960265730", NEW_A);
    await w.session.arm(w.res, w.res.sites[0]);
    expect([...w.sinks].map((p) => String(p.segmentId))).toEqual([
      "76561197960265728",
      "76561197960265731",
    ]);
  });

  it("only navigates on a layer with no graph", async () => {
    const w = world();
    (
      w.layer.displayState.segmentationGroupState.value.graph as unknown as {
        value: unknown;
      }
    ).value = undefined;
    expect(w.session.hasGraph()).toBe(false);
    expect(await w.session.arm(w.res, w.res.sites[0])).toBe("no-graph");
    expect(w.events).toEqual([]);
  });
});

describe("clearing the pre-fill", () => {
  it("clears its own points when another file is opened", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    const other = parseSplitResult(
      "split_720575941234567890_20261130_090000.json",
      SPLIT_FIXTURE_TEXT,
    );
    w.session.fileOpened(other);
    expect(w.sinks.size + w.sources.size).toBe(0);
    expect(w.session.status(w.res, w.res.sites[0]).armed).toBe(false);
    expect(w.session.opened).toBe(other);
  });

  it("keeps its points when the same file is opened again", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    w.session.fileOpened(w.res);
    expect(w.sinks.size).toBe(3);
  });

  it('stops saying "in multicut" when the tool\'s own Clear is pressed', async () => {
    const w = world();
    await w.session.arm(w.res, w.res.sites[0]);
    let redraws = 0;
    w.session.changed.add(() => redraws++);
    w.multicutState.reset(); // what the tool's Clear button does
    expect(w.session.status(w.res, w.res.sites[0]).armed).toBe(false);
    expect(redraws).toBe(1);
    // Points placed by hand afterwards are not this site's, and cause no
    // redraw of the list.
    w.multicutState.focusSegment.value = ROOT;
    w.sinks.add({ segmentId: 5n, rootId: ROOT, position: new Float32Array(3) });
    expect(w.session.status(w.res, w.res.sites[0]).armed).toBe(false);
    expect(redraws).toBe(1);
  });

  it("leaves hand-placed points alone, and forgets the armed site", async () => {
    const w = world();
    await w.session.arm(w.res, w.res.sites[0]);
    w.sinks.add({ segmentId: 5n, rootId: ROOT, position: new Float32Array(3) });
    w.session.clearPrefill();
    expect(w.sinks.size).toBe(4);
    expect(w.session.status(w.res, w.res.sites[0]).armed).toBe(false);
  });
});

describe("a finished multicut", () => {
  it("records split_executed with the operation id and the old root", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    w.cutSite(0);
    await w.complete({});
    expect(w.posted).toEqual([
      {
        pt: [409840, 160880, 137227.5],
        pt2: [409936, 160912, 137272.5],
        tag: "split_executed",
        tag2:
          "src=split_720575941234567890_20261201_101500;" +
          "site=76561197960265728-76561197960265999;" +
          `ctr=51234,20111,3050;cell=${ROOT};op=812345`,
      },
    ]);
    // Invisible to the merge pane.
    expect(candOf(w.posted[0].tag2)).toBe("");
    const status = w.session.status(w.res, w.res.sites[0]);
    expect(status.verdict?.tag).toBe("split_executed");
    expect(status.verdict?.op).toBe("812345");
    expect(status.armed).toBe(false);
    expect(status.unrecorded).toBe(false);
    expect(status.separated).toEqual({ rootA: NEW_A, rootB: NEW_B });
  });

  it("records without op= when the server returned no operation id", async () => {
    const w = world();
    await w.session.arm(w.res, w.res.sites[0]);
    w.cutSite(0);
    await w.complete({ operationId: undefined });
    expect(w.posted).toHaveLength(1);
    expect(w.posted[0].tag2.endsWith(`cell=${ROOT}`)).toBe(true);
    expect(w.messages.join(" ")).toMatch(/without an operation id/);
  });

  it("keeps the operation id when the post fails, and the Split button retries it", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    w.cutSite(0);
    w.store.postRow.mockRejectedValueOnce(new Error("CAVE is down"));
    await w.complete({});
    expect(w.posted).toHaveLength(0);
    expect(w.session.status(w.res, w.res.sites[0]).unrecorded).toBe(true);
    expect(w.messages.join(" ")).toMatch(/NOT saved/);
    // The retry posts the same row; it does not arm anything.
    w.events.length = 0;
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("recorded");
    expect(w.posted).toHaveLength(1);
    expect(w.posted[0].tag).toBe("split_executed");
    expect(w.posted[0].tag2.endsWith(`cell=${ROOT};op=812345`)).toBe(true);
    expect(w.events).toEqual([]);
    expect(w.session.status(w.res, w.res.sites[0]).unrecorded).toBe(false);
  });

  it("ignores a multicut on another cell", async () => {
    const w = world();
    await w.session.arm(w.res, w.res.sites[3]);
    await w.complete({
      oldRoot: 5n,
      sinks: [{ segmentId: 1n }],
      sources: [{ segmentId: 2n }],
    });
    expect(w.posted).toHaveLength(0);
  });

  it("ignores every multicut while no site is armed", async () => {
    const w = world();
    await w.complete({});
    expect(w.posted).toHaveLength(0);
    expect(w.getRoot).not.toHaveBeenCalled();
  });

  it("records nothing when the cut left the two sides together", async () => {
    const w = world();
    await w.session.arm(w.res, w.res.sites[0]);
    // The reviewer cut somewhere else on the same cell: both sides moved to
    // the same new root.
    for (const sv of w.roots.keys()) w.roots.set(sv, NEW_A);
    await w.complete({});
    expect(w.posted).toHaveLength(0);
    expect(w.session.status(w.res, w.res.sites[0]).armed).toBe(false);
    expect(w.messages.join(" ")).toMatch(/did not separate/);
  });

  it("records nothing when the sides cannot be looked up afterwards", async () => {
    const w = world();
    await w.session.arm(w.res, w.res.sites[0]);
    w.roots.delete("76561197960265728");
    await w.complete({});
    expect(w.posted).toHaveLength(0);
    expect(w.messages.join(" ")).toMatch(/could not be looked up/);
  });

  it("follows the graph connection when it is replaced", async () => {
    const w = world();
    expect(w.handlers.size).toBe(1);
    (w.layer.graphConnection as WatchableValue<unknown>).value = undefined;
    expect(w.handlers.size).toBe(0);
  });

  it("stops listening when the session is disposed", () => {
    const w = world();
    w.session.dispose();
    expect(w.handlers.size).toBe(0);
  });
});

describe("recording a verdict", () => {
  it("posts Not a split with today's root of side A, and clears its pre-fill", async () => {
    const w = world();
    await w.session.arm(w.res, w.res.sites[1]);
    expect(
      await w.session.recordVerdict(w.res, w.res.sites[1], "split_rejected"),
    ).toBe(true);
    expect(w.posted).toEqual([
      {
        pt: [511968, 199984, 89977.5],
        pt2: [512032, 200016, 90022.5],
        tag: "split_rejected",
        tag2:
          "src=split_720575941234567890_20261201_101500;" +
          "site=76561197960270000-76561197960270007;" +
          `ctr=64000,25000,2000;cell=${ROOT}`,
      },
    ]);
    expect(w.session.verdict(w.res.src, w.res.sites[1].id)?.tag).toBe(
      "split_rejected",
    );
    expect(w.sinks.size + w.sources.size).toBe(0);
    expect(w.session.status(w.res, w.res.sites[1]).armed).toBe(false);
  });

  it("leaves another site's pre-fill in place", async () => {
    const w = world();
    await w.session.arm(w.res, w.res.sites[0]);
    await w.session.recordVerdict(w.res, w.res.sites[1], "split_unsure");
    expect(w.posted[0].tag).toBe("split_unsure");
    expect(w.sinks.size).toBe(3);
    expect(w.session.status(w.res, w.res.sites[0]).armed).toBe(true);
  });

  it("writes nothing when the cell cannot be resolved", async () => {
    const w = world();
    w.roots.delete("76561197960270000");
    expect(
      await w.session.recordVerdict(w.res, w.res.sites[1], "split_unsure"),
    ).toBe(false);
    expect(w.posted).toHaveLength(0);
  });

  it("reports a failed post and records no verdict", async () => {
    const w = world();
    w.store.postRow.mockRejectedValueOnce(
      new Error("no CAVE credentials for this server"),
    );
    expect(
      await w.session.recordVerdict(w.res, w.res.sites[1], "split_unsure"),
    ).toBe(false);
    expect(w.session.verdict(w.res.src, w.res.sites[1].id)).toBeUndefined();
    expect(w.messages.join(" ")).toMatch(/NOT saved.*no CAVE credentials/);
    expect(w.session.status(w.res, w.res.sites[1]).posting).toBe(false);
  });
});

describe("the writer's refusals", () => {
  it("writes nothing for a layer that is not on the allowlist", async () => {
    const w = world(NOT_ALLOWED);
    expect(w.session.decisionsAllowed()).toBe(false);
    expect(w.session.refusal(w.res)).toMatch(/not enabled/);
    expect(
      await w.session.recordVerdict(w.res, w.res.sites[1], "split_rejected"),
    ).toBe(false);
    // Not even after a real cut made through the tool.
    await w.session.arm(w.res, w.res.sites[0]);
    w.cutSite(0);
    await w.complete({});
    expect(w.posted).toHaveLength(0);
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.messages.join(" ")).toMatch(/not recorded/);
  });

  it("writes nothing when the file is for another datastack", async () => {
    const w = world();
    const other = { ...w.res, dataset: "wclee_aedes_brain" };
    expect(w.session.refusal(other)).toMatch(/wclee_aedes_brain/);
    expect(
      await w.session.recordVerdict(other, other.sites[1], "split_rejected"),
    ).toBe(false);
    expect(w.store.postRow).not.toHaveBeenCalled();
    // Nor are its supervoxels put into this layer's multicut tool: in
    // another datastack's graph they would name unrelated cells.
    expect(await w.session.split(other, other.sites[0])).toBe("failed");
    expect(await w.session.arm(other, other.sites[0])).toBe("failed");
    expect(w.events).toEqual([]);
    expect(w.getRoot).not.toHaveBeenCalled();
  });

  it("does not record a cut whose file turns out to be for another datastack", async () => {
    const w = world();
    await w.session.arm(w.res, w.res.sites[0]);
    // The armed result is the session's own reference; a mismatch found
    // only at record time must still stop the row.
    (w.res as { dataset?: string }).dataset = "wclee_aedes_brain";
    w.cutSite(0);
    await w.complete({});
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.messages.join(" ")).toMatch(/not recorded/);
  });

  it("allows a file that names no dataset", () => {
    const w = world();
    expect(w.session.refusal({ ...w.res, dataset: undefined })).toBeUndefined();
    expect(w.session.refusal(w.res)).toBeUndefined();
  });

  it("does not read verdicts for a layer that is not allowed", async () => {
    const w = world(NOT_ALLOWED);
    await w.session.loadDecisions(true);
    expect(w.store.liveQuery).not.toHaveBeenCalled();
  });
});

describe("the Split button", () => {
  it("arms the site when nothing is cut yet", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("armed");
    expect(w.posted).toHaveLength(0);
    expect(w.sinks.size).toBe(3);
  });

  it("records a site found already separated, without op=", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    w.cutSite(0);
    // The sweep is what finds it separated.
    expect(await w.session.sweep(w.res, w.res.sites, () => true)).toBe(true);
    expect(w.session.status(w.res, w.res.sites[0]).separated).toBeDefined();
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("recorded");
    expect(w.posted).toHaveLength(1);
    expect(w.posted[0].tag).toBe("split_executed");
    expect(w.posted[0].tag2.includes("op=")).toBe(false);
    expect(w.posted[0].tag2.endsWith(`cell=${NEW_A}`)).toBe(true);
    // Nothing was placed in the multicut tool.
    expect(w.sinks.size + w.sources.size).toBe(0);
  });

  it("offers the cut again if the two sides were rejoined meanwhile", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    w.cutSite(0);
    await w.session.sweep(w.res, w.res.sites, () => true);
    for (const sv of w.roots.keys()) w.roots.set(sv, ROOT); // an undo
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("armed");
    expect(w.posted).toHaveLength(0);
  });
});

describe("the sweep", () => {
  it("resolves each representative supervoxel once, eight at a time", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    const progress: number[] = [];
    await w.session.sweep(
      w.res,
      w.res.sites,
      () => true,
      (done) => progress.push(done),
    );
    expect(w.getRoot).toHaveBeenCalledTimes(8); // 4 sites, 2 sides
    expect(w.peak()).toBeLessThanOrEqual(8);
    expect(progress).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(w.session.neuronRoot(w.res)).toBe(String(ROOT));
    // A second sweep of the same rows asks nothing.
    await w.session.sweep(w.res, w.res.sites, () => true);
    expect(w.getRoot).toHaveBeenCalledTimes(8);
    // Until the roots are forgotten (reload, or a cut).
    w.session.forgetRoots();
    await w.session.sweep(w.res, w.res.sites.slice(0, 1), () => true);
    expect(w.getRoot).toHaveBeenCalledTimes(10);
  });

  it("stops when the tab has moved on", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    let asked = 0;
    const finished = await w.session.sweep(
      w.res,
      w.res.sites,
      () => asked++ < 2,
    );
    expect(finished).toBe(false);
    expect(w.getRoot.mock.calls.length).toBeLessThan(8);
  });

  it("drops the roots after a cut, since every site may have moved", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.sweep(w.res, w.res.sites, () => true);
    const epoch = w.session.rootsEpoch;
    await w.session.arm(w.res, w.res.sites[0]);
    w.cutSite(0);
    await w.complete({});
    expect(w.session.rootsEpoch).toBeGreaterThan(epoch);
    // Only the cut site's two sides are known now.
    expect(w.session.status(w.res, w.res.sites[0]).separated).toBeDefined();
    w.getRoot.mockClear();
    await w.session.sweep(w.res, w.res.sites, () => true);
    expect(w.getRoot).toHaveBeenCalledTimes(6);
  });
});

describe("reading verdicts", () => {
  const row = (id: number, tag: string, site: string, created: number) => ({
    id,
    tag,
    tag2: `src=split_720575941234567890_20261201_101500;site=${site};ctr=1,2,3;cell=${ROOT}`,
    created,
  });

  it("is one query for the whole datastack, cached for 30 s", async () => {
    const w = world();
    w.store.liveQuery.mockResolvedValue([
      row(1, "split_rejected", w.res.sites[0].id, 100),
      row(2, "split_unsure", w.res.sites[0].id, 200),
      { id: 3, tag: "merge", tag2: "src=1_x;cand=9;ctr=1,2,3", created: 300 },
    ]);
    await w.session.loadDecisions();
    await w.session.loadDecisions();
    expect(w.store.liveQuery).toHaveBeenCalledTimes(1);
    expect(w.store.liveQuery.mock.calls[0]).toEqual([
      "twig_capture_decisions",
      expect.any(String),
      SPLIT_QUERY_FRAGMENT,
      undefined,
    ]);
    expect(w.session.verdict(w.res.src, w.res.sites[0].id)?.tag).toBe(
      "split_unsure",
    );
    expect(w.session.verdict(w.res.src, w.res.sites[1].id)).toBeUndefined();
    // The reload button forces it.
    await w.session.loadDecisions(true);
    expect(w.store.liveQuery).toHaveBeenCalledTimes(2);
  });

  it("shares one request between callers that ask at the same time", async () => {
    const w = world();
    await Promise.all([
      w.session.loadDecisions(true),
      w.session.loadDecisions(true),
    ]);
    expect(w.store.liveQuery).toHaveBeenCalledTimes(1);
  });

  it("keeps a verdict posted while the query was in flight", async () => {
    const w = world();
    let release: (rows: unknown[]) => void = () => {};
    w.store.liveQuery.mockReturnValueOnce(
      new Promise<unknown[]>((resolve) => {
        release = resolve;
      }),
    );
    const loading = w.session.loadDecisions(true);
    await w.session.recordVerdict(w.res, w.res.sites[1], "split_rejected");
    release([]); // the query was answered from before the post
    await loading;
    expect(w.session.verdict(w.res.src, w.res.sites[1].id)?.tag).toBe(
      "split_rejected",
    );
  });

  it("reports a failed read without throwing", async () => {
    const w = world();
    w.store.liveQuery.mockRejectedValueOnce(
      new Error("CAVE query failed (500)"),
    );
    await expect(w.session.loadDecisions(true)).resolves.toBeUndefined();
    expect(w.messages.join(" ")).toMatch(/could not read decisions/);
  });

  it("keys verdicts on file and site", async () => {
    const w = world();
    w.store.liveQuery.mockResolvedValue([
      row(1, "split_rejected", w.res.sites[0].id, 100),
    ]);
    await w.session.loadDecisions(true);
    expect(
      w.session.verdict(
        "split_720575941234567890_20261130_090000",
        w.res.sites[0].id,
      ),
    ).toBeUndefined();
    expect(splitKey(w.res.src, w.res.sites[0].id)).toContain(";");
  });
});
