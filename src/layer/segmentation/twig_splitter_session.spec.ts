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
import type { TwigEdit } from "#src/layer/segmentation/twig_layer.js";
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
import { NullarySignal, Signal } from "#src/util/signal.js";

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
  const multicutSubmitting = new WatchableValue<boolean>(false);
  const grapheneState = {
    multicutState,
    multicutSubmitting,
    multicutCompleted: {
      add(handler: (c: MulticutCompletionLike) => void) {
        handlers.add(handler);
        return () => handlers.delete(handler);
      },
    },
  };
  const timestamp = { value: undefined as number | undefined };
  /** The chunkedgraph's edges, as the server writes them. */
  const subgraph = { nodes: [] as string[][], affinities: [] as number[] };
  const fetchGraph = vi.fn(
    async (_path: string) =>
      new Response(
        JSON.stringify({
          ...subgraph,
          areas: subgraph.affinities.map(() => 1),
        }),
      ),
  );
  const graphServer = {
    undoOperation: vi.fn(
      async (): Promise<{
        newRoots: bigint[];
        operationId: string | undefined;
      }> => ({ newRoots: [ROOT], operationId: "812346" }),
    ),
  };
  const connection = {
    state: grapheneState,
    segmentsState: { timestamp },
    annotationToNanometers: () => Float64Array.of(16, 16, 45),
    // The server makes the cut of site 0 and the tool reports it.
    submitMulticut: vi.fn(async (): Promise<boolean> => {
      cutSite(0);
      await complete({});
      return true;
    }),
  };

  const shown: bigint[] = [];
  const group = {
    graph: {
      value: { getRoot, state: grapheneState, graphServer, fetchGraph },
    },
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

  const twigEdits = new Signal<(edit: TwigEdit) => void>();
  const edits: TwigEdit[] = [];
  twigEdits.add((e) => edits.push(e));
  const layer = {
    dataSources: [{ spec: { url } }],
    twigEdits,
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
    deactivate_: vi.fn(() => {
      globalBinder.activeTool_ = undefined;
    }),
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

  const settle = async () => {
    for (let i = 0; i < 20; ++i) {
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  };
  /**
   * What graphene's submitMulticut does, in its order: copy the points and
   * read the focus, raise the flag and wait for the server; then, on
   * success, empty the state and report the completion; and lower the flag
   * last, whatever happened. Returns the two ways the wait can end.
   */
  const submit = () => {
    const submitted = {
      sinks: [...sinks].map((p) => ({ segmentId: p.segmentId })),
      sources: [...sources].map((p) => ({ segmentId: p.segmentId })),
    };
    const oldRoot = focus ?? ROOT;
    multicutSubmitting.value = true;
    return {
      succeed: async (completion: Partial<MulticutCompletionLike> = {}) => {
        multicutState.reset();
        for (const handler of handlers) {
          handler({
            oldRoot,
            newRoots: [NEW_A, NEW_B],
            operationId: "812345",
            ...submitted,
            ...completion,
          });
        }
        multicutSubmitting.value = false;
        // The handler looks roots up and posts; let it finish.
        await settle();
      },
      fail: async () => {
        multicutSubmitting.value = false;
        await settle();
      },
    };
  };
  /** A submitted multicut that the server answers at once. */
  const complete = (completion: Partial<MulticutCompletionLike>) =>
    submit().succeed({ oldRoot: ROOT, ...completion });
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
    twigEdits,
    edits,
    connection,
    graphServer,
    subgraph,
    fetchGraph,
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
    submit,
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
    expect(w.messages.join(" ")).toMatch(/already holds points/);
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

  it("stops an arm still looking roots up when another file is opened", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    const other = parseSplitResult(
      "split_720575941234567890_20261130_090000.json",
      SPLIT_FIXTURE_TEXT,
    );
    const arming = w.session.arm(w.res, w.res.sites[0]);
    w.session.fileOpened(other);
    expect(await arming).toBe("superseded");
    // Nothing of the file no longer shown went into the tool.
    expect(w.sinks.size + w.sources.size).toBe(0);
    expect(w.globalBinder.activate).not.toHaveBeenCalled();
    expect(w.session.status(w.res, w.res.sites[0]).armed).toBe(false);
  });

  it("stops an arm still looking roots up as soon as another file is asked for", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    const arming = w.session.arm(w.res, w.res.sites[0]);
    // What the tab does the moment another file is picked, long before
    // that file has arrived and fileOpened is called.
    w.session.clearPrefill();
    w.session.cancelPendingArm();
    expect(await arming).toBe("superseded");
    expect(w.sinks.size + w.sources.size).toBe(0);
    expect(w.events).toEqual([]);
    expect(w.session.status(w.res, w.res.sites[0]).armed).toBe(false);
  });

  it("stops an arm still looking roots up when the file is closed", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    const arming = w.session.arm(w.res, w.res.sites[0]);
    w.session.fileClosed();
    expect(await arming).toBe("superseded");
    expect(w.sinks.size + w.sources.size).toBe(0);
  });

  it("lets an arm finish when the same file is opened again", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    const arming = w.session.arm(w.res, w.res.sites[0]);
    w.session.fileOpened(w.res); // the tab was rebuilt
    expect(await arming).toBe("armed");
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

  it("keeps a submitted cut's site while the server has not answered", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    const cut = w.submit(); // the reviewer pressed Enter; the server is busy
    // Meanwhile another row is clicked. Its points must not replace the
    // submitted ones, or the completion would be taken for the new site.
    w.events.length = 0;
    expect(await w.session.arm(w.res, w.res.sites[1])).toBe("busy");
    expect(w.events).toEqual([]);
    expect(w.getRoot).toHaveBeenCalledTimes(5); // none for the second click
    expect(w.sinks.size).toBe(3);
    expect(w.messages.join(" ")).toMatch(/being submitted/);
    expect(w.session.status(w.res, w.res.sites[0]).armed).toBe(true);
    // The Split button is the same click.
    expect(await w.session.split(w.res, w.res.sites[1])).toBe("busy");
    w.cutSite(0);
    await cut.succeed();
    expect(w.posted).toHaveLength(1);
    expect(w.posted[0].tag).toBe("split_executed");
    expect(w.posted[0].tag2).toContain(`site=${w.res.sites[0].id};`);
    expect(w.posted[0].tag2.endsWith(`cell=${ROOT};op=812345`)).toBe(true);
    expect(w.messages.join(" ")).not.toMatch(/did not separate/);
    // And the next click arms as usual.
    expect(await w.session.arm(w.res, w.res.sites[1])).toBe("armed");
  });

  it("stops an arm whose lookups return after a cut was submitted", async () => {
    const w = world();
    await w.session.arm(w.res, w.res.sites[0]);
    const arming = w.session.arm(w.res, w.res.sites[1]);
    const cut = w.submit(); // Enter, while site 1 is still being looked up
    expect(await arming).toBe("busy");
    expect(w.sinks.size).toBe(3); // site 0's, untouched
    w.cutSite(0);
    await cut.succeed();
    expect(w.posted).toHaveLength(1);
    expect(w.posted[0].tag2).toContain(`site=${w.res.sites[0].id};`);
  });

  it("records a submitted cut even if another file is opened meanwhile", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    const cut = w.submit();
    const other = parseSplitResult(
      "split_720575941234567890_20261130_090000.json",
      SPLIT_FIXTURE_TEXT,
    );
    w.session.fileOpened(other);
    // The submitted points are not pulled from under the tool.
    expect(w.sinks.size).toBe(3);
    w.cutSite(0);
    await cut.succeed();
    expect(w.posted).toHaveLength(1);
    expect(w.posted[0].tag2).toContain(
      "src=split_720575941234567890_20261201_101500;",
    );
    expect(w.posted[0].tag2.endsWith("op=812345")).toBe(true);
  });

  it("clears a pre-fill it was asked to clear once a failed submit is over", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    const cut = w.submit();
    w.session.fileClosed();
    expect(w.sinks.size).toBe(3);
    let redraws = 0;
    w.session.changed.add(() => redraws++);
    await cut.fail(); // the server refused; the tool leaves its points
    expect(w.sinks.size + w.sources.size).toBe(0);
    expect(w.multicutState.focusSegment.value).toBeUndefined();
    expect(redraws).toBeGreaterThan(0);
    expect(w.posted).toHaveLength(0);
    // Nothing is armed any more: a later cut on that cell is not ours.
    for (const sv of w.roots.keys()) w.roots.set(sv, NEW_A);
    await w.complete({});
    expect(w.posted).toHaveLength(0);
    expect(w.messages.join(" ")).not.toMatch(/did not separate/);
  });

  it("keeps its pre-fill after a failed submit nobody asked to clear", async () => {
    const w = world();
    await w.session.arm(w.res, w.res.sites[0]);
    await w.submit().fail();
    expect(w.sinks.size).toBe(3);
    expect(w.session.status(w.res, w.res.sites[0]).armed).toBe(true);
  });

  it("does not take a cut's operation id for sides that were apart before it", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    // Another proofreader separates the two sides; this tab has not seen
    // it. The reviewer then cuts somewhere else on the root still shown.
    const s = w.res.sites[0];
    w.roots.set(s.side_a.point.supervoxel_id, 900n);
    w.roots.set(s.side_b.point.supervoxel_id, 901n);
    await w.complete({ newRoots: [50n, 51n], operationId: "777" });
    expect(w.posted).toHaveLength(0);
    expect(w.session.status(w.res, s).unrecorded).toBe(false);
    expect(w.messages.join(" ")).toMatch(/already separate cells before/);
    // The row still learns that the site is cut.
    expect(w.session.status(w.res, s).separated).toEqual({
      rootA: 900n,
      rootB: 901n,
    });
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

  it("keeps the operation id when the sides cannot be looked up afterwards, and Record split checks again", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    const site = w.res.sites[0];
    await w.session.arm(w.res, site);
    w.cutSite(0);
    w.roots.delete("76561197960265728"); // the lookup after the cut fails
    await w.complete({});
    expect(w.posted).toHaveLength(0);
    expect(w.messages.join(" ")).toMatch(/could not be looked up/);
    // Held, with its id: the row offers Record split.
    expect(w.session.status(w.res, site).unrecorded).toBe(true);
    // It can then not be recorded as merely "found" separated, without id,
    // nor judged "Not a split".
    expect(await w.session.recordFound(w.res, site)).toBe("not-recorded");
    expect(await w.session.recordVerdict(w.res, site, "split_rejected")).toBe(
      false,
    );
    // Still failing: still held, nothing written.
    expect(await w.session.split(w.res, site)).toBe("not-recorded");
    expect(w.session.status(w.res, site).unrecorded).toBe(true);
    expect(w.posted).toHaveLength(0);
    // The server answers again: both sides are on the roots that cut made.
    w.roots.set("76561197960265728", NEW_A);
    w.events.length = 0;
    expect(await w.session.split(w.res, site)).toBe("recorded");
    expect(w.posted).toHaveLength(1);
    expect(w.posted[0].tag).toBe("split_executed");
    expect(w.posted[0].tag2.endsWith(`cell=${ROOT};op=812345`)).toBe(true);
    expect(w.posted[0].tag2).not.toMatch(/found=/);
    expect(w.events).toEqual([]); // nothing armed, nothing placed
    expect(w.session.status(w.res, site).unrecorded).toBe(false);
  });

  it("does not record a cut it could not check when it turns out not to have separated the sides", async () => {
    // The cut was elsewhere on the cell: the sides are still together.
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    w.roots.delete("76561197960265728");
    await w.complete({});
    w.roots.set("76561197960265728", ROOT);
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("not-recorded");
    expect(w.session.status(w.res, w.res.sites[0]).unrecorded).toBe(false);
    expect(w.messages.join(" ")).toMatch(/did not separate/);
    // The sides are apart, but not on that cut's roots: its id is not used.
    const v = world();
    v.session.fileOpened(v.res);
    await v.session.arm(v.res, v.res.sites[0]);
    v.cutSite(0);
    v.roots.delete("76561197960265728");
    await v.complete({});
    v.roots.set("76561197960265728", 555n); // edited again since
    expect(await v.session.split(v.res, v.res.sites[0])).toBe("not-recorded");
    expect(v.session.status(v.res, v.res.sites[0]).unrecorded).toBe(false);
    expect(v.messages.join(" ")).toMatch(/cannot be shown/);
    expect(w.posted).toHaveLength(0);
    expect(v.posted).toHaveLength(0);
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

describe("points left in the multicut tool", () => {
  it("replaces a pre-fill restored from a link after a reload", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    const s = w.res.sites[0];
    const point = (sv: string) => ({
      segmentId: BigInt(sv),
      rootId: ROOT,
      position: Float32Array.of(0, 0, 0),
    });
    // Not placed by this session: plain points on the site's supervoxels.
    w.sinks.add(point(s.side_a.point.supervoxel_id));
    w.sources.add(point(s.side_b.point.supervoxel_id));
    expect(await w.session.arm(w.res, w.res.sites[0])).toBe("armed");
  });

  it("is not stopped by a focus segment without points", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    w.multicutState.focusSegment.value = 720575941599999999n;
    expect(await w.session.arm(w.res, w.res.sites[0])).toBe("armed");
  });

  it("Clear points empties the tool, also points placed by hand", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    w.sinks.add({
      segmentId: 5n,
      rootId: ROOT,
      position: Float32Array.of(0, 0, 0),
    });
    expect(await w.session.arm(w.res, w.res.sites[0])).toBe("busy");
    w.session.clearPoints();
    expect(w.sinks.size).toBe(0);
    expect(await w.session.arm(w.res, w.res.sites[0])).toBe("armed");
  });

  it("Clear points leaves a cut being submitted alone", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    const pending = w.submit();
    w.session.clearPoints();
    expect(w.sinks.size).toBe(3);
    await pending.fail();
  });
});

describe("undoing a cut", () => {
  async function cutOne() {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    w.cutSite(0);
    await w.complete({});
    return w;
  }
  const rejoin = (w: Awaited<ReturnType<typeof cutOne>>) => {
    for (const sv of w.roots.keys()) w.roots.set(sv, ROOT);
  };

  it("offers nothing before a cut is made here", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    expect(w.session.lastCut).toBeUndefined();
    expect(await w.session.undoLastCut()).toBe(false);
    expect(w.graphServer.undoOperation).not.toHaveBeenCalled();
  });

  it("undoes the operation once and shows the cell whole", async () => {
    const w = await cutOne();
    expect(w.session.lastCut?.op).toBe("812345");
    w.graphServer.undoOperation.mockImplementationOnce(async () => {
      rejoin(w);
      return { newRoots: [ROOT], operationId: "812346" };
    });
    const posts = w.posted.length;
    expect(await w.session.undoLastCut()).toBe(true);
    expect(w.graphServer.undoOperation.mock.calls[0]).toContain("812345");
    expect(w.shown).toEqual([ROOT]);
    expect(w.session.status(w.res, w.res.sites[0]).joined).toBe(true);
    expect(w.session.lastCut).toBeUndefined();
    expect(w.posted).toHaveLength(posts);
  });

  it("keeps the cut when the undo fails", async () => {
    const w = await cutOne();
    w.graphServer.undoOperation.mockRejectedValueOnce(new Error("503"));
    expect(await w.session.undoLastCut()).toBe(false);
    expect(w.session.lastCut?.op).toBe("812345");
    expect(w.messages.join()).toContain("undo failed");
  });

  it("believes the graph when the reply was lost", async () => {
    const w = await cutOne();
    w.graphServer.undoOperation.mockImplementationOnce(async () => {
      rejoin(w);
      throw new Error("timed out");
    });
    expect(await w.session.undoLastCut()).toBe(true);
    expect(w.session.lastCut).toBeUndefined();
  });

  it("never reaches past a newer cut, even one without an operation id", async () => {
    const w = await cutOne();
    await w.complete({ operationId: undefined });
    expect(w.session.lastCut).toBeUndefined();
    expect(await w.session.undoLastCut()).toBe(false);
    expect(w.graphServer.undoOperation).not.toHaveBeenCalled();
  });

  it("leaves nothing of an undone cut to record", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    w.cutSite(0);
    w.store.postRow.mockRejectedValueOnce(new Error("503"));
    await w.complete({});
    expect(w.session.status(w.res, w.res.sites[0]).unrecorded).toBe(true);
    w.graphServer.undoOperation.mockImplementationOnce(async () => {
      rejoin(w);
      return { newRoots: [ROOT], operationId: "812346" };
    });
    expect(await w.session.undoLastCut()).toBe(true);
    expect(w.session.status(w.res, w.res.sites[0]).unrecorded).toBe(false);
  });

  it("does not record a kept cut that is no longer there", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    w.cutSite(0);
    w.store.postRow.mockRejectedValueOnce(new Error("503"));
    await w.complete({});
    const calls = w.store.postRow.mock.calls.length;
    rejoin(w); // undone somewhere else
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("not-recorded");
    expect(w.store.postRow).toHaveBeenCalledTimes(calls);
    expect(w.session.status(w.res, w.res.sites[0]).unrecorded).toBe(false);
  });

  it("does not undo while a cut is being submitted", async () => {
    const w = await cutOne();
    const pending = w.submit();
    expect(await w.session.undoLastCut()).toBe(false);
    expect(w.graphServer.undoOperation).not.toHaveBeenCalled();
    await pending.fail();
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

  it("writes nothing when a side cannot be resolved", async () => {
    for (const sv of ["76561197960270000", "76561197960270007"]) {
      const w = world();
      w.roots.delete(sv);
      expect(
        await w.session.recordVerdict(w.res, w.res.sites[1], "split_unsure"),
      ).toBe(false);
      expect(w.posted).toHaveLength(0);
    }
  });

  it("writes nothing for a site that is cut today, whatever the row showed", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    // The page was swept while the site was still one cell...
    await w.session.sweep(w.res, w.res.sites, () => true);
    expect(w.session.status(w.res, w.res.sites[0]).separated).toBeUndefined();
    // ...and then cut by someone else. This tab's row still offers the
    // buttons; a split_rejected row now would outlive split_executed.
    w.cutSite(0);
    w.getRoot.mockClear();
    for (const verdict of ["split_rejected", "split_unsure"] as const) {
      expect(
        await w.session.recordVerdict(w.res, w.res.sites[0], verdict),
      ).toBe(false);
    }
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.getRoot).toHaveBeenCalledTimes(4); // both sides, each time
    expect(w.messages.join(" ")).toMatch(/already separate cells/);
    // The row knows now.
    expect(w.session.status(w.res, w.res.sites[0]).separated).toEqual({
      rootA: NEW_A,
      rootB: NEW_B,
    });
  });

  it("writes nothing over a split it has recorded or still has to record", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    w.cutSite(0);
    w.store.postRow.mockRejectedValueOnce(new Error("CAVE is down"));
    await w.complete({});
    expect(w.session.status(w.res, w.res.sites[0]).unrecorded).toBe(true);
    // A cut still to be recorded comes first, whatever the graph says.
    w.getRoot.mockClear();
    expect(
      await w.session.recordVerdict(w.res, w.res.sites[0], "split_rejected"),
    ).toBe(false);
    expect(w.getRoot).not.toHaveBeenCalled();
    expect(w.messages.join(" ")).toMatch(/still to be recorded/);
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("recorded");
    // Recorded, and the sides are apart: the graph says cut.
    expect(
      await w.session.recordVerdict(w.res, w.res.sites[0], "split_rejected"),
    ).toBe(false);
    expect(w.posted.map((r) => r.tag)).toEqual(["split_executed"]);
    expect(w.messages.join(" ")).toMatch(/already separate cells/);
  });

  it("lets a site be judged again once its cut has been undone", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    const site = w.res.sites[0];
    await w.session.arm(w.res, site);
    w.cutSite(0);
    await w.complete({});
    expect(w.session.verdict(w.res.src, site.id)?.tag).toBe("split_executed");
    expect(w.session.status(w.res, site).joined).toBe(false);
    // The cut is undone in the graph: both sides are one cell again. The
    // latest verdict still says split_executed; the graph is what counts.
    for (const sv of w.roots.keys()) w.roots.set(sv, 777n);
    expect(await w.session.recordVerdict(w.res, site, "split_rejected")).toBe(
      true,
    );
    expect(w.posted.map((r) => r.tag)).toEqual([
      "split_executed",
      "split_rejected",
    ]);
    expect(w.posted[1].tag2.endsWith("cell=777")).toBe(true);
    expect(w.session.verdict(w.res.src, site.id)?.tag).toBe("split_rejected");
    // The row is told the sides are joined, which is what enables it.
    expect(w.session.status(w.res, site).joined).toBe(true);
    expect(w.session.status(w.res, site).separated).toBeUndefined();
  });

  it("looks again when a cut lands while it was looking the sides up", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    const site = w.res.sites[0];
    await w.session.arm(w.res, site);
    // The click first, with answers from before the cut still on their way
    // when the cut comes back.
    const stale = async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
      return ROOT;
    };
    w.getRoot.mockImplementationOnce(stale).mockImplementationOnce(stale);
    const verdict = w.session.recordVerdict(w.res, site, "split_rejected");
    w.cutSite(0);
    await w.submit().succeed();
    expect(await verdict).toBe(false);
    // One row, the split: no "Not a split" after it, and it was not
    // dropped for a post in flight.
    expect(w.posted.map((r) => r.tag)).toEqual(["split_executed"]);
    expect(w.session.verdict(w.res.src, site.id)?.tag).toBe("split_executed");
    expect(w.session.status(w.res, site).unrecorded).toBe(false);
  });

  it("writes nothing when the site's cut is submitted while it was looking the sides up", async () => {
    const w = world();
    const site = w.res.sites[0];
    await w.session.arm(w.res, site);
    const verdict = w.session.recordVerdict(w.res, site, "split_rejected");
    const cut = w.submit(); // Enter in the tool, before the lookups return
    expect(await verdict).toBe(false);
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.messages.join(" ")).toMatch(/being submitted/);
    w.cutSite(0);
    await cut.succeed();
    expect(w.posted.map((r) => r.tag)).toEqual(["split_executed"]);
  });

  it("posts the split after a verdict still in flight, so the split is the latest", async () => {
    const w = world();
    const site = w.res.sites[0];
    await w.session.arm(w.res, site);
    // CAVE is slow to take the Not a split row.
    let release = () => {};
    w.store.postRow.mockImplementationOnce(async (row) => {
      await new Promise<void>((resolve) => (release = resolve));
      w.posted.push(row);
      return 99;
    });
    const verdict = w.session.recordVerdict(w.res, site, "split_rejected");
    for (let i = 0; i < 5; ++i) {
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    expect(w.store.postRow).toHaveBeenCalledTimes(1);
    // Meanwhile the reviewer submits the cut after all, and it succeeds.
    w.cutSite(0);
    await w.submit().succeed();
    // The split's row waits its turn: it is neither sent alongside nor
    // dropped.
    expect(w.store.postRow).toHaveBeenCalledTimes(1);
    expect(w.session.status(w.res, site).unrecorded).toBe(true);
    release();
    expect(await verdict).toBe(true);
    for (let i = 0; i < 20; ++i) {
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    expect(w.posted.map((r) => r.tag)).toEqual([
      "split_rejected",
      "split_executed",
    ]);
    expect(w.posted[1].tag2.endsWith(`cell=${ROOT};op=812345`)).toBe(true);
    expect(w.session.verdict(w.res.src, site.id)?.tag).toBe("split_executed");
    expect(w.session.status(w.res, site).unrecorded).toBe(false);
    expect(w.session.status(w.res, site).posting).toBe(false);
    expect(w.messages.join(" ")).not.toMatch(/NOT saved/);
  });

  it("writes nothing for a site whose cut is being submitted", async () => {
    const w = world();
    await w.session.arm(w.res, w.res.sites[0]);
    const cut = w.submit();
    expect(
      await w.session.recordVerdict(w.res, w.res.sites[0], "split_rejected"),
    ).toBe(false);
    expect(w.store.postRow).not.toHaveBeenCalled();
    // Another site is its own matter, and the submitted points stay.
    expect(
      await w.session.recordVerdict(w.res, w.res.sites[1], "split_unsure"),
    ).toBe(true);
    expect(w.sinks.size).toBe(3);
    w.cutSite(0);
    await cut.succeed();
    expect(w.posted.map((r) => r.tag)).toEqual([
      "split_unsure",
      "split_executed",
    ]);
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

  it("treats a file that names no dataset as it does a foreign one", async () => {
    const w = world();
    expect(w.session.refusal(w.res)).toBeUndefined();
    expect(w.session.foreign(w.res)).toBe(false);
    // BANC, Aedes and FANC share a CAVE server and build supervoxel ids the
    // same way: without a dataset nothing says these ids are this layer's.
    const nameless = { ...w.res, dataset: undefined };
    expect(w.session.refusal(nameless)).toMatch(/names no dataset/);
    expect(w.session.foreign(nameless)).toBe(true);
    expect(
      await w.session.recordVerdict(
        nameless,
        nameless.sites[1],
        "split_rejected",
      ),
    ).toBe(false);
    expect(await w.session.arm(nameless, nameless.sites[0])).toBe("failed");
    expect(await w.session.split(nameless, nameless.sites[0])).toBe("failed");
    expect(await w.session.sweep(nameless, nameless.sites, () => true)).toBe(
      "stopped",
    );
    expect(w.events).toEqual([]);
    expect(w.getRoot).not.toHaveBeenCalled();
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.messages.join(" ")).toMatch(/names no dataset/);
  });

  it("does not read verdicts for a layer that is not allowed", async () => {
    const w = world(NOT_ALLOWED);
    await w.session.loadDecisions(true);
    expect(w.store.liveQuery).not.toHaveBeenCalled();
  });
});

describe("the Split button", () => {
  it("places the points and submits the cut in one press", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("submitted");
    expect(w.connection.submitMulticut).toHaveBeenCalledTimes(1);
    expect(w.globalBinder.deactivate_).toHaveBeenCalledTimes(1);
    // Posted once, by the completion.
    expect(w.posted.map((p) => p.tag)).toEqual(["split_executed"]);
  });

  it("keeps the points in the tool when the cut fails", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    const site = w.res.sites[0];
    w.connection.submitMulticut.mockResolvedValueOnce(false);
    expect(await w.session.split(w.res, site)).toBe("not-submitted");
    w.connection.submitMulticut.mockRejectedValueOnce(
      new Error("[409] Split failed: busy"),
    );
    expect(await w.session.split(w.res, site)).toBe("not-submitted");
    expect(w.sinks.size).toBe(3);
    expect(w.globalBinder.deactivate_).not.toHaveBeenCalled();
    expect(w.session.status(w.res, site).armed).toBe(true);
  });

  it("a cut whose reply was lost is seen in the graph, not called failed", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    w.connection.submitMulticut.mockImplementationOnce(async () => {
      w.cutSite(0);
      throw new Error("timed out");
    });
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("not-submitted");
    expect(w.session.status(w.res, w.res.sites[0]).separated).toBeDefined();
    expect(w.messages.join()).toContain("ARE cut");
    expect(w.posted).toHaveLength(0);
  });

  it("does not submit twice while the server is asked", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    const pending = w.submit();
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("not-submitted");
    expect(w.connection.submitMulticut).not.toHaveBeenCalled();
    await pending.fail();
  });

  it("does not cut when the layer shows an older state", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    w.timestamp.value = 5;
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("not-submitted");
    expect(w.connection.submitMulticut).not.toHaveBeenCalled();
  });

  it("a row click only shows the sides", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    expect(w.connection.submitMulticut).not.toHaveBeenCalled();
  });

  it("records nothing for a site found already separated", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    w.cutSite(0);
    // The sweep is what finds it separated.
    expect(await w.session.sweep(w.res, w.res.sites, () => true)).toBe("done");
    expect(w.session.status(w.res, w.res.sites[0]).separated).toBeDefined();
    // This path writes split_executed only for a multicut this session saw
    // succeed, with its operation id. This cut was made elsewhere: split()
    // only shows it. Recording it is recordFound, on its own button.
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("separated");
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.shown).toEqual([NEW_A, NEW_B]);
    // Nothing was placed in the multicut tool.
    expect(w.sinks.size + w.sources.size).toBe(0);
  });

  it("offers the cut again if the two sides were rejoined meanwhile", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    w.cutSite(0);
    await w.session.sweep(w.res, w.res.sites, () => true);
    for (const sv of w.roots.keys()) w.roots.set(sv, ROOT); // an undo
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("submitted");
  });

  it("says elsewhere when the server cut something else", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    w.connection.submitMulticut.mockImplementationOnce(async () => {
      await w.complete({}); // the two sides are still one cell
      return true;
    });
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("elsewhere");
    expect(w.posted).toHaveLength(0);
    // The newest cut is the one Undo offers, and it is this one.
    expect(w.session.lastCut?.op).toBe("812345");
  });

  it("holds a site whose cut was not answered until the graph is read", async () => {
    // The waits of minutes, 100 times faster.
    const real = globalThis.setTimeout;
    const spy = vi
      .spyOn(globalThis, "setTimeout")
      .mockImplementation(((fn: () => void, ms = 0) =>
        real(fn, ms >= 1000 ? ms / 100 : ms)) as typeof setTimeout);
    const wait = (ms: number) =>
      new Promise((resolve) => real(resolve, ms / 100 + 60));
    try {
      const w = world();
      w.session.fileOpened(w.res);
      const site = w.res.sites[0];
      w.connection.submitMulticut.mockRejectedValueOnce(
        new DOMException("signal timed out", "TimeoutError"),
      );
      expect(await w.session.split(w.res, site)).toBe("not-submitted");
      expect(w.session.status(w.res, site).posting).toBe(true);
      // Neither a second cut nor a ruling, nor an undo of an older cut.
      expect(await w.session.split(w.res, site)).toBe("not-submitted");
      expect(w.connection.submitMulticut).toHaveBeenCalledTimes(1);
      expect(await w.session.recordVerdict(w.res, site, "split_rejected")).toBe(
        false,
      );
      expect(w.posted).toHaveLength(0);
      // The server made it after all, 100 s in.
      await wait(15000);
      expect(w.session.status(w.res, site).posting).toBe(true);
      w.cutSite(0);
      // Waited for, not timed: a busy machine can be slow to look again.
      for (let i = 0; i < 60 && w.session.status(w.res, site).posting; ++i) {
        await wait(5000);
      }
      expect(w.session.status(w.res, site).posting).toBe(false);
      expect(w.session.status(w.res, site).separated).toBeDefined();
      expect(w.messages.join()).toContain("ARE cut");
      // Its operation id is unknown: nothing to undo.
      expect(w.session.lastCut).toBeUndefined();
    } finally {
      spy.mockRestore();
    }
  });

  it("labels both sides whole when the cut took off labelled points only", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    const site = w.res.sites[0];
    const more = "76561197960265777"; // in no list of the file
    const a = site.side_a.point.supervoxel_id;
    const b = site.side_b.point.supervoxel_id;
    w.subgraph.nodes.push([a, more], [a, b]);
    w.subgraph.affinities.push(0.9, 0.1);
    const sent: string[][] = [];
    const points = () => [...w.sinks].map((p) => String(p.segmentId));
    w.connection.submitMulticut
      .mockImplementationOnce(async () => {
        sent.push(points());
        throw new Error(
          "[400] Split failed: Split cut off only the labeled points on the " +
            "Sink side.",
        );
      })
      .mockImplementationOnce(async () => {
        sent.push(points());
        w.cutSite(0);
        await w.complete({});
        return true;
      });
    expect(await w.session.split(w.res, site)).toBe("submitted");
    expect(sent).toHaveLength(2);
    expect(sent[0]).not.toContain(more);
    expect(sent[1]).toContain(more);
    expect(w.fetchGraph.mock.calls[0][0]).toMatch(
      new RegExp(`^/node/${ROOT}/subgraph\\?int64_as_str=1&bounds=`),
    );
  });

  it("does not try again for any other refusal", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    w.connection.submitMulticut.mockRejectedValueOnce(
      new Error("[400] Split failed: Failed to find a cut"),
    );
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("not-submitted");
    expect(w.connection.submitMulticut).toHaveBeenCalledTimes(1);
  });

  it("lets the reviewer go on when the server refused the cut", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    w.connection.submitMulticut.mockRejectedValueOnce(
      new Error("[400] Split failed: no cut found"),
    );
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("not-submitted");
    expect(w.session.status(w.res, w.res.sites[0]).posting).toBe(false);
  });
});

describe("recording a site found already separated", () => {
  const executedRow = (
    id: number,
    site: string,
    created: number,
    tag = "split_executed",
    more = ";op=812345",
  ) => ({
    id,
    tag,
    tag2: `src=split_720575941234567890_20261201_101500;site=${site};ctr=1,2,3;cell=${ROOT}${more}`,
    created,
  });

  /** A file whose first site was cut by someone else, and swept. */
  const found = async (url?: string) => {
    const w = world(url);
    w.session.fileOpened(w.res);
    w.cutSite(0);
    await w.session.sweep(w.res, w.res.sites, () => true);
    expect(w.session.status(w.res, w.res.sites[0]).separated).toBeDefined();
    w.getRoot.mockClear();
    return w;
  };

  it("is never written without the click", async () => {
    const w = await found();
    await w.session.loadDecisions(true);
    // Shown, armed (which shows the two cells) and the Split path: no row.
    await w.session.arm(w.res, w.res.sites[0]);
    await w.session.split(w.res, w.res.sites[0]);
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.session.status(w.res, w.res.sites[0]).splitRecorded).toBe(false);
  });

  it("posts split_executed once, marked found=separated, after reading and looking up afresh", async () => {
    const w = await found();
    // The cache is young: the click must read CAVE again all the same.
    await w.session.loadDecisions();
    expect(w.store.liveQuery).toHaveBeenCalledTimes(1);
    expect(await w.session.recordFound(w.res, w.res.sites[0])).toBe("recorded");
    expect(w.store.liveQuery).toHaveBeenCalledTimes(2);
    expect(w.getRoot).toHaveBeenCalledTimes(2); // both sides, again
    expect(w.posted).toHaveLength(1);
    const [row] = w.posted;
    expect(row.tag).toBe("split_executed");
    // cell= is side A's root today; the root before the cut is not known.
    expect(row.tag2).toMatch(
      new RegExp(
        `;site=${w.res.sites[0].id};.*;cell=${NEW_A};found=separated$`,
      ),
    );
    expect(row.tag2.includes("op=")).toBe(false);
    expect(candOf(row.tag2)).toBe("");
    expect(row.pt).toEqual(
      w.res.sites[0].side_a.point.coordinate_nm.slice(0, 3),
    );
    const status = w.session.status(w.res, w.res.sites[0]);
    expect(status.verdict).toMatchObject({
      tag: "split_executed",
      found: "separated",
    });
    expect(status.verdict?.op).toBeUndefined();
    expect(status.splitRecorded).toBe(true);
    expect(status.posting).toBe(false);
    // Nothing was put into the multicut tool, and nothing else was touched.
    expect(w.sinks.size + w.sources.size).toBe(0);
    // A second click finds the row, even if CAVE does not return it yet.
    expect(await w.session.recordFound(w.res, w.res.sites[0])).toBe(
      "already-recorded",
    );
    expect(w.posted).toHaveLength(1);
    expect(w.messages.join(" ")).toMatch(/already recorded/);
  });

  it("posts once for two clicks at the same moment", async () => {
    const w = await found();
    const first = w.session.recordFound(w.res, w.res.sites[0]);
    expect(w.session.status(w.res, w.res.sites[0]).posting).toBe(true);
    const second = w.session.recordFound(w.res, w.res.sites[0]);
    expect(await second).toBe("not-recorded");
    expect(await first).toBe("recorded");
    expect(w.store.postRow).toHaveBeenCalledTimes(1);
    expect(w.posted[0].tag2).toMatch(/;found=separated$/);
  });

  it("waits out a read already on its way and reads again", async () => {
    const w = await found();
    let release: (rows: unknown[]) => void = () => {};
    w.store.liveQuery.mockReturnValueOnce(
      new Promise<unknown[]>((resolve) => {
        release = resolve;
      }),
    );
    const loading = w.session.loadDecisions(true);
    const click = w.session.recordFound(w.res, w.res.sites[0]);
    // That read was asked before the click; someone records the split
    // while it is in flight, so only the next read shows it.
    w.store.liveQuery.mockResolvedValueOnce([
      executedRow(7, w.res.sites[0].id, 500),
    ]);
    release([]);
    await loading;
    expect(await click).toBe("already-recorded");
    expect(w.store.liveQuery).toHaveBeenCalledTimes(2);
    expect(w.store.postRow).not.toHaveBeenCalled();
  });

  it("writes nothing when the fresh read shows a split already recorded", async () => {
    const w = await found();
    // Read once, when nothing was recorded: this is what the row showed.
    await w.session.loadDecisions(true);
    expect(w.session.verdict(w.res.src, w.res.sites[0].id)).toBeUndefined();
    // Since then the reviewer who made the cut recorded it, with its op.
    w.store.liveQuery.mockResolvedValue([
      executedRow(7, w.res.sites[0].id, 500),
    ]);
    expect(await w.session.recordFound(w.res, w.res.sites[0])).toBe(
      "already-recorded",
    );
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.getRoot).not.toHaveBeenCalled();
    // The row now shows that record instead, operation id and all.
    expect(w.session.verdict(w.res.src, w.res.sites[0].id)).toMatchObject({
      tag: "split_executed",
      op: "812345",
    });
    expect(w.messages.join(" ")).toMatch(/already recorded/);
  });

  it("writes nothing over an executed row that is not the latest, nor a found one", async () => {
    for (const rows of [
      // cut and recorded, then a later verdict on top of it
      (site: string) => [
        executedRow(7, site, 500),
        executedRow(8, site, 600, "split_rejected", ""),
      ],
      // recorded as found by someone else
      (site: string) => [
        executedRow(9, site, 500, "split_executed", ";found=separated"),
      ],
    ]) {
      const w = await found();
      w.store.liveQuery.mockResolvedValue(rows(w.res.sites[0].id));
      expect(await w.session.recordFound(w.res, w.res.sites[0])).toBe(
        "already-recorded",
      );
      expect(w.store.postRow).not.toHaveBeenCalled();
      expect(w.session.status(w.res, w.res.sites[0]).splitRecorded).toBe(true);
    }
  });

  it("is not stopped by another site's or another file's executed row", async () => {
    const w = await found();
    w.store.liveQuery.mockResolvedValue([
      executedRow(7, w.res.sites[1].id, 500),
      {
        ...executedRow(8, w.res.sites[0].id, 500),
        tag2: `src=split_720575941234567890_20261130_090000;site=${w.res.sites[0].id};ctr=1,2,3;cell=${ROOT};op=5`,
      },
      // A verdict that is not a split: recording the split now replaces it.
      executedRow(9, w.res.sites[0].id, 400, "split_unsure", ""),
    ]);
    expect(await w.session.recordFound(w.res, w.res.sites[0])).toBe("recorded");
    expect(w.posted).toHaveLength(1);
    expect(w.session.verdict(w.res.src, w.res.sites[0].id)?.found).toBe(
      "separated",
    );
  });

  it("writes nothing when the two sides turn out to be one cell again", async () => {
    const w = await found();
    for (const sv of w.roots.keys()) w.roots.set(sv, ROOT); // an undo
    expect(await w.session.recordFound(w.res, w.res.sites[0])).toBe("joined");
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.getRoot).toHaveBeenCalledTimes(2);
    expect(w.messages.join(" ")).toMatch(/one cell again/);
    // The row knows now, and offers the cut again.
    const status = w.session.status(w.res, w.res.sites[0]);
    expect(status.separated).toBeUndefined();
    expect(status.posting).toBe(false);
  });

  it("writes nothing when the verdicts cannot be read, or a side not looked up", async () => {
    const w = await found();
    w.store.liveQuery.mockRejectedValueOnce(new Error("CAVE is down"));
    expect(await w.session.recordFound(w.res, w.res.sites[0])).toBe(
      "not-recorded",
    );
    expect(w.getRoot).not.toHaveBeenCalled();
    expect(w.messages.join(" ")).toMatch(/could not read the decisions/);
    w.roots.delete(w.res.sites[0].side_b.point.supervoxel_id);
    expect(await w.session.recordFound(w.res, w.res.sites[0])).toBe(
      "not-recorded",
    );
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.session.status(w.res, w.res.sites[0]).posting).toBe(false);
  });

  it("refuses while this site's cut is being submitted", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    const cut = w.submit();
    // The server has made the cut but its answer is not here yet: the two
    // sides already look separated to anyone who asks.
    w.cutSite(0);
    expect(await w.session.recordFound(w.res, w.res.sites[0])).toBe(
      "not-recorded",
    );
    expect(w.store.liveQuery).not.toHaveBeenCalled();
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.messages.join(" ")).toMatch(/being submitted/);
    await cut.succeed();
    // One row, the cut's own, with its operation id and no marker.
    expect(w.posted).toHaveLength(1);
    expect(w.posted[0].tag2).toMatch(/;op=812345$/);
    expect(await w.session.recordFound(w.res, w.res.sites[0])).toBe(
      "already-recorded",
    );
    expect(w.posted).toHaveLength(1);
  });

  it("refuses while a cut made here is still to be recorded, and leaves it its operation id", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    w.cutSite(0);
    w.store.postRow.mockRejectedValueOnce(new Error("CAVE is down"));
    await w.complete({});
    expect(w.session.status(w.res, w.res.sites[0]).unrecorded).toBe(true);
    expect(await w.session.recordFound(w.res, w.res.sites[0])).toBe(
      "not-recorded",
    );
    expect(w.store.liveQuery).not.toHaveBeenCalled();
    expect(w.posted).toHaveLength(0);
    expect(w.messages.join(" ")).toMatch(/still to be recorded/);
    expect(await w.session.split(w.res, w.res.sites[0])).toBe("recorded");
    expect(w.posted.map((r) => r.tag2.replace(/^.*;cell=\d+/, ""))).toEqual([
      ";op=812345",
    ]);
  });

  it("writes nothing where a verdict may not be written", async () => {
    const w = await found(NOT_ALLOWED);
    expect(await w.session.recordFound(w.res, w.res.sites[0])).toBe(
      "not-recorded",
    );
    const v = await found();
    const other = { ...v.res, dataset: "wclee_aedes_brain" };
    expect(await v.session.recordFound(other, other.sites[0])).toBe(
      "not-recorded",
    );
    for (const x of [w, v]) {
      expect(x.store.liveQuery).not.toHaveBeenCalled();
      expect(x.store.postRow).not.toHaveBeenCalled();
      expect(x.getRoot).not.toHaveBeenCalled();
    }
  });

  it("clears a pre-fill left on the site once it is recorded", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.arm(w.res, w.res.sites[0]);
    expect(w.sinks.size).toBe(3);
    w.cutSite(0); // by someone else, while the points sat in the tool
    expect(await w.session.recordFound(w.res, w.res.sites[0])).toBe("recorded");
    expect(w.sinks.size + w.sources.size).toBe(0);
    expect(w.session.status(w.res, w.res.sites[0]).armed).toBe(false);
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
    expect(finished).toBe("stopped");
    expect(w.getRoot.mock.calls.length).toBeLessThan(8);
  });

  it("stops at the first lookup that fails, and keeps what it had", async () => {
    const w = world();
    // 60 sites, 120 supervoxels; the server answers three and then fails.
    const base = w.res.sites[3];
    const sites = Array.from({ length: 60 }, (_x, i) => ({
      ...base,
      id: `s${i}`,
      side_a: { ...base.side_a, point: { ...base.side_a.point } },
      side_b: { ...base.side_b, point: { ...base.side_b.point } },
    }));
    sites.forEach((s, i) => {
      s.side_a.point.supervoxel_id = String(1000 + 2 * i);
      s.side_b.point.supervoxel_id = String(1001 + 2 * i);
    });
    for (const sv of [1000, 1001, 1002]) w.roots.set(String(sv), ROOT);
    const res = { ...w.res, sites };
    w.session.fileOpened(res);
    expect(await w.session.sweep(res, sites, () => true)).toBe("failed");
    // Those already on their way are let finish (eight at a time, and one
    // more for each that was answered); the other hundred are not asked.
    expect(w.getRoot.mock.calls.length).toBeLessThanOrEqual(11);
    expect(w.session.status(res, sites[0]).joined).toBe(true);
    expect(w.messages).toEqual([]);
  });

  it("uses the graph's quiet lookup where it has one", async () => {
    const w = world();
    const quiet = vi.fn(async (sv: bigint) => {
      const root = w.roots.get(String(sv));
      if (root === undefined) throw new Error("HTTP 500");
      return root;
    });
    (
      w.layer.displayState!.segmentationGroupState.value.graph
        .value as unknown as { getRootQuiet: typeof quiet }
    ).getRootQuiet = quiet;
    w.session.fileOpened(w.res);
    await w.session.sweep(w.res, w.res.sites, () => true);
    await w.session.arm(w.res, w.res.sites[0]);
    await w.session.recordVerdict(w.res, w.res.sites[1], "split_unsure");
    w.cutSite(2);
    await w.session.recordFound(w.res, w.res.sites[2]);
    // getRoot puts up a status message per call: never from here.
    expect(w.getRoot).not.toHaveBeenCalled();
    expect(quiet.mock.calls.length).toBeGreaterThan(8);
    expect(w.posted.map((r) => r.tag)).toEqual([
      "split_unsure",
      "split_executed",
    ]);
  });

  it("drops the roots after a cut made by hand on a cell of the open file", async () => {
    const w = world();
    w.session.fileOpened(w.res);
    await w.session.sweep(w.res, w.res.sites, () => true);
    let changes = 0;
    w.session.changed.add(() => changes++);
    // A cut of some other cell: the rows' roots are as good as before.
    let epoch = w.session.rootsEpoch;
    await w.complete({ oldRoot: 5n, newRoots: [6n, 7n] });
    expect(w.session.rootsEpoch).toBe(epoch);
    expect(changes).toBe(1); // for Undo cut, which is about this cut now
    // No site is armed, and the reviewer cuts the file's neuron by hand in
    // the multicut tool: every row's root is out of date.
    w.cutSite(1);
    await w.complete({});
    expect(w.session.rootsEpoch).toBeGreaterThan(epoch);
    expect(changes).toBeGreaterThan(0);
    expect(w.posted).toHaveLength(0);
    // Swept again, the rows show it.
    await w.session.sweep(w.res, w.res.sites, () => true);
    expect(w.session.status(w.res, w.res.sites[1]).separated).toBeDefined();
    // While a site IS armed, a cut that lands on one of the new roots.
    await w.session.arm(w.res, w.res.sites[0]);
    epoch = w.session.rootsEpoch;
    for (const handler of w.handlers) {
      handler({ oldRoot: NEW_A, newRoots: [8n, 9n], operationId: "1" });
    }
    expect(w.session.rootsEpoch).toBeGreaterThan(epoch);
    // Not the armed site's cut: it stays armed, and nothing is recorded.
    expect(w.session.status(w.res, w.res.sites[0]).armed).toBe(true);
    expect(w.posted).toHaveLength(0);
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

describe("the proofread label", () => {
  it("asks again after a failed query once the reviewer reloads", async () => {
    const w = world();
    const wait = async () => {
      for (let i = 0; i < 10; ++i) {
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
    };
    w.store.liveQuery.mockRejectedValue(new Error("HTTP 401"));
    expect(w.session.proofreadMark(String(ROOT))).toBeUndefined();
    await wait();
    const asked = w.store.liveQuery.mock.calls.length;
    expect(asked).toBeGreaterThan(0);
    // Not on every render after a failure...
    w.session.proofreadMark(String(ROOT));
    w.session.proofreadMark(String(NEW_A));
    await wait();
    expect(w.store.liveQuery.mock.calls.length).toBe(asked);
    // ...but the failure is not for the life of the layer.
    w.store.liveQuery.mockResolvedValue([]);
    w.session.retryProofread();
    w.session.proofreadMark(String(ROOT));
    await wait();
    expect(w.store.liveQuery.mock.calls.length).toBeGreaterThan(asked);
    expect(w.messages).toEqual([]);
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

describe("edits in the other Twig pane", () => {
  it("tells Twig Capture about every finished multicut, with its roots", async () => {
    const w = world();
    await w.complete({});
    expect(w.edits).toEqual([{ by: "splitter", roots: [ROOT, NEW_A, NEW_B] }]);
  });

  it("tells Twig Capture when a cut is undone", async () => {
    const w = world();
    expect(await w.session.arm(w.res, w.res.sites[0])).toBe("armed");
    await w.complete({});
    w.edits.length = 0;
    await w.session.undoLastCut();
    expect(w.edits.map((e) => e.by)).toEqual(["splitter"]);
  });

  it("looks its roots up again after a merge in Twig Capture", () => {
    const w = world();
    const epoch = w.session.rootsEpoch;
    let changed = 0;
    w.session.changed.add(() => changed++);
    w.twigEdits.dispatch({ by: "capture", roots: [ROOT] });
    expect(w.session.rootsEpoch).toBeGreaterThan(epoch);
    expect(changed).toBe(1);
  });

  it("ignores its own edits", () => {
    const w = world();
    const epoch = w.session.rootsEpoch;
    w.twigEdits.dispatch({ by: "splitter", roots: [] });
    expect(w.session.rootsEpoch).toBe(epoch);
  });
});
