/**
 * Swap review: files, rows, and the real tab with both real sessions
 * against a stand-in layer. Nothing reaches a server, and every way of
 * editing the graph is a spy that must stay unused.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import type { DecisionStore } from "#src/layer/segmentation/twig_capture_decisions.js";
import {
  DecisionStore as RealStore,
  foldRows,
} from "#src/layer/segmentation/twig_capture_decisions.js";
import {
  REVIEW_RESULT_FILE_PATTERN,
  SPLIT_RESULT_FILE_PATTERN,
  listedFile,
} from "#src/layer/segmentation/twig_catalog.js";
import { LocalSplitResults } from "#src/layer/segmentation/twig_local_results.js";
import {
  SPLIT_QUERY_FRAGMENT,
  executedSplitKeys,
  foldSplitRows,
} from "#src/layer/segmentation/twig_splitter_decisions.js";
import {
  SPLIT_FIXTURE_NAME,
  SPLIT_FIXTURE_TEXT,
} from "#src/layer/segmentation/twig_splitter_fixture.js";
import {
  parseSplitResult,
  splitCatalogEntries,
} from "#src/layer/segmentation/twig_splitter_result.js";
import { TwigSplitterSession } from "#src/layer/segmentation/twig_splitter_session.js";
import { TwigSplitterState } from "#src/layer/segmentation/twig_splitter_state.js";
import { TwigSplitterTab } from "#src/layer/segmentation/twig_splitter_tab.js";
import {
  SWAP_QUERY_FRAGMENT,
  SWAP_TAGS,
  buildSwapTag2,
  foldSwapRows,
  swapDecisionOf,
  swapKey,
} from "#src/layer/segmentation/twig_swap_decisions.js";
import {
  markAnnotations,
  parseSwapResult,
  shortSwapId,
  swapCatalogEntries,
  swapMarks,
} from "#src/layer/segmentation/twig_swap_result.js";
import { TwigSwapSession } from "#src/layer/segmentation/twig_swap_session.js";
import { WatchableValue } from "#src/trackable_value.js";
import { NullarySignal } from "#src/util/signal.js";

const EXAMPLE = path.resolve(
  import.meta.dirname,
  "../../../testdata/twig_swap",
);
const NAME = "swap_brain_and_nerve_cord_20261203.json";
const OTHER = "swap_brain_and_nerve_cord_20261202.json";
const TEXT = readFileSync(path.join(EXAMPLE, NAME), "utf8");
const INDEX = readFileSync(path.join(EXAMPLE, "index.json"), "utf8");
const CATALOG = "https://example.org/twigcapture_banc/swap/";
const BANC =
  "graphene://middleauth+https://cave.fanc-fly.com/segmentation/table/wclee_fly_cns_001";
const SRC = NAME.replace(".json", "");
const IDS = [
  "76561197960265729-76561197960265739",
  "76561197960275729-76561197960275739",
  "76561197960285729-76561197960285739",
];
/** As written from the stand-in layer, whose roots are the file's + 1000. */
const TAG2 =
  `src=${SRC};site=${IDS[0]};kind=swap;cut=1` +
  ";keep=76561197960265730;off=76561197960265731" +
  ";obj1=720575941234568891;obj2=720575941234568893" +
  ";file1=720575941234567891;file2=720575941234567893";

type Json = any;
/** The example, changed. */
const file = (edit: (d: Json) => void = () => {}) => {
  const d = JSON.parse(TEXT);
  edit(d);
  return JSON.stringify(d);
};
const bad = (edit: (site: Json) => void) =>
  parseSwapResult(
    NAME,
    file((d) => edit(d.sites[0])),
  );

describe("swap files", () => {
  it("reads the example, ids as text and in the file's order", () => {
    const r = parseSwapResult(NAME, TEXT);
    expect(r.src).toBe(SRC);
    expect(r.sites.map((s) => s.id)).toEqual(IDS);
    expect(r.sites.map((s) => s.cutObject)).toEqual([1, 2, 2]);
    expect(r.dropped.count).toBe(0);
    const s = r.sites[0];
    // Above 2^53, where a JS number would be another id.
    expect(String(Number(s.object_1))).not.toBe(s.object_1);
    expect(s.object_1).toBe("720575941234567891");
    expect(s.point_1.supervoxel_id).toBe("76561197960265729");
    expect(s.cuts).toEqual([
      {
        keep: {
          nm: [409872, 161208, 137250],
          supervoxel_id: "76561197960265730",
        },
        off: {
          nm: [409872, 161288, 137295],
          supervoxel_id: "76561197960265731",
        },
      },
    ]);
  });

  it.each([
    ["another mode", (d: Json) => (d.mode = "split")],
    ["another contract", (d: Json) => (d.contract = 2)],
    ["no contract", (d: Json) => delete d.contract],
    ["no dataset", (d: Json) => delete d.dataset],
    ["no sites", (d: Json) => delete d.sites],
  ])("refuses a file with %s", (_what, edit) => {
    expect(() => parseSwapResult(NAME, file(edit))).toThrow();
  });

  it("refuses text that is not JSON", () => {
    expect(() => parseSwapResult(NAME, TEXT.slice(0, 200))).toThrow();
  });

  it.each<[string, (s: Json) => void, RegExp]>([
    ["a numeric object", (s) => (s.object_1 = 5), /number/],
    [
      "a numeric supervoxel",
      (s) => (s.join.point_2.supervoxel_id = 76561197960265728),
      /number/,
    ],
    [
      "a numeric id in a list",
      (s) => (s.cuts[0].off_supervoxel_ids = [12]),
      /number/,
    ],
    ["no join", (s) => delete s.join, /join point 1/],
    ["no cuts", (s) => (s.cuts = []), /no cuts/],
    ["a cut on object 3", (s) => (s.cuts[0].object = 3), /which object/],
    ["no keep point", (s) => delete s.cuts[0].keep, /keep point/],
    ["no centre", (s) => delete s.center_nm, /center_nm/],
    ["a bad id", (s) => (s.id = "a;b=c"), /malformed id/],
    ["one object twice", (s) => (s.object_2 = s.object_1), /same/],
    [
      "cuts on both objects",
      (s) => s.cuts.push({ ...s.cuts[0], object: 2 }),
      /both objects/,
    ],
    ["a repeated id", (s) => (s.id = IDS[1]), /id used twice/],
  ])("drops a site with %s and keeps the others", (_what, edit, reason) => {
    const r = bad(edit);
    expect(r.sites).toHaveLength(2);
    expect(r.dropped.count).toBe(1);
    expect(r.dropped.reasons[0]).toMatch(reason);
  });

  it("carries no field it does not know", () => {
    const r = bad((s) => Object.assign(s, { score: 0.91, rank: 1 }));
    expect(JSON.stringify(r)).not.toMatch(/score|rank|0\.91/);
  });

  it("takes swap files only from a catalogue", () => {
    const results = [
      ...JSON.parse(INDEX).results,
      { file: "split_1_20261201_101500.json", mode: "split", root_id: "1" },
      { file: "swap_../x_20261203.json", mode: "swap" },
      { file: OTHER, mode: "split", root_id: "1" },
    ];
    expect(swapCatalogEntries(results).map((e) => e.file)).toEqual([NAME]);
    expect(splitCatalogEntries(JSON.parse(INDEX).results)).toEqual([]);
  });

  it("recognises names in a listing; split names as before", () => {
    const of = (name: string) => listedFile(name, REVIEW_RESULT_FILE_PATTERN);
    expect(of(NAME)?.timestamp).toBe("2026-12-03");
    expect(of("swap_x_20261203_101500.json")?.timestamp).toBe(
      "2026-12-03T10:15:00",
    );
    for (const name of [
      SPLIT_FIXTURE_NAME,
      "split_a_20261201_101500.json",
      "split_1_20261201.json",
      "720575941234567890_20261201_101500.json",
    ]) {
      expect(of(name)).toEqual(listedFile(name, SPLIT_RESULT_FILE_PATTERN));
    }
  });

  it("places the points in the source's own coordinates", () => {
    const marks = swapMarks(parseSwapResult(NAME, TEXT).sites[0]);
    const drawn = markAnnotations(marks, [16e-9, 16e-9, 45e-9]);
    expect(drawn.join.map((a: Json) => Array.from(a.point))).toEqual([
      [25613, 10055.5, 3050],
      [25621, 10055.5, 3050],
    ]);
    expect(drawn.cuts).toHaveLength(3);
    const line = drawn.cuts[2] as Json;
    expect(Array.from(line.pointA)).toEqual([25617, 10075.5, 3050]);
    expect(Array.from(line.pointB)).toEqual([25617, 10080.5, 3051]);
  });

  it("shortens an id to its end", () => {
    expect(shortSwapId(IDS[0])).toBe("…60265739");
    expect(shortSwapId("s1")).toBe("s1");
  });
});

// ---- the three families of rows ----------------------------------------------

const swapRow = (id: number, tag: string, tag2 = TAG2, created = id): Json => ({
  id,
  tag,
  tag2,
  created,
  pt_root_id: "720575941234567891",
  pt2_root_id: "720575941234567893",
});
const SPLIT_ID = "76561197960265728-76561197960265999";
const SPLIT_SRC = SPLIT_FIXTURE_NAME.replace(".json", "");
const splitRow = (id: number, tag: string): Json => ({
  id,
  tag,
  tag2: `src=${SPLIT_SRC};site=${SPLIT_ID};ctr=1,2,3;cell=720575941234567890`,
  created: id,
});

describe("decision rows", () => {
  const site = () => parseSwapResult(NAME, TEXT).sites[0];

  it("records the roots shown, and the file's only when they differ", () => {
    const s = site();
    const same = { obj1: s.object_1, obj2: s.object_2 };
    expect(buildSwapTag2(SRC, s, same)).toBe(
      `src=${SRC};site=${IDS[0]};kind=swap;cut=1` +
        ";keep=76561197960265730;off=76561197960265731" +
        ";obj1=720575941234567891;obj2=720575941234567893",
    );
    // One differs: both of the file's are written.
    const moved = { ...same, obj2: "18446744073709551614" };
    expect(buildSwapTag2(SRC, s, moved)).toBe(
      `src=${SRC};site=${IDS[0]};kind=swap;cut=1` +
        ";keep=76561197960265730;off=76561197960265731" +
        ";obj1=720575941234567891;obj2=18446744073709551614" +
        ";file1=720575941234567891;file2=720575941234567893",
    );
    expect(() => buildSwapTag2(SRC, s, { ...same, obj1: "" })).toThrow();
  });

  it("names every cut's supervoxels, in the file's order", () => {
    const r = parseSwapResult(
      NAME,
      file((d) => {
        const extra = JSON.parse(JSON.stringify(d.sites[0].cuts[0]));
        extra.keep.supervoxel_id = "18446744073709551601";
        extra.off.supervoxel_id = "18446744073709551602";
        d.sites[0].cuts.push(extra);
      }),
    );
    const s = r.sites[0];
    const tag2 = buildSwapTag2(SRC, s, { obj1: s.object_1, obj2: s.object_2 });
    expect(tag2).toContain(
      ";keep=76561197960265730,18446744073709551601" +
        ";off=76561197960265731,18446744073709551602;",
    );
    expect(swapDecisionOf({ id: 1, tag: "swap_wrong", tag2 })?.site).toBe(
      IDS[0],
    );
  });

  it("is no longer than the longest row a realistic file gives", () => {
    const s = site();
    const long = "a".repeat(80);
    const max = "18446744073709551615";
    s.cuts = Array.from({ length: 3 }, () => ({
      keep: { nm: [0, 0, 0], supervoxel_id: max },
      off: { nm: [0, 0, 0], supervoxel_id: max },
    }));
    s.object_1 = max;
    s.object_2 = "18446744073709551614";
    const tag2 = buildSwapTag2(
      `swap_${"b".repeat(40)}_20261203_101500`,
      {
        ...s,
        id: long,
      },
      { obj1: "1", obj2: "2" },
    );
    expect(tag2.length).toBeLessThan(500);
  });

  it("Twig Capture reads no swap row", () => {
    const rows = SWAP_TAGS.map((tag, i) => swapRow(i + 1, tag));
    expect(foldRows(rows, "720575941234567891").size).toBe(0);
  });

  it("split and swap verdicts never mix, whatever their src and site", () => {
    const sameSite = `src=${SPLIT_SRC};site=${SPLIT_ID};kind=swap;cut=1;obj1=1;obj2=2`;
    const rows = [
      splitRow(1, "split_executed"),
      swapRow(2, "swap_wrong", sameSite),
      // A swap tag on a split tag2, and the reverse.
      { ...splitRow(3, "split_unsure"), tag: "swap_correct" },
      { ...splitRow(4, "split_unsure"), tag: "other" },
    ];
    expect([...foldSplitRows(rows).values()].map((d) => d.id)).toEqual([1]);
    expect(executedSplitKeys(rows).size).toBe(1);
    expect([...foldSwapRows(rows).values()].map((d) => d.id)).toEqual([2]);
    expect(SPLIT_QUERY_FRAGMENT).not.toContain("swap");
    expect(SWAP_QUERY_FRAGMENT).not.toContain("split_");
  });

  it("the latest row per src and site stands, by id on a tie", () => {
    const rows = [
      swapRow(7, "swap_unsure", TAG2, 50),
      swapRow(9, "swap_correct", TAG2, 50),
      swapRow(8, "swap_wrong", TAG2, 50),
      swapRow(10, "swap_wrong", TAG2.replace(SRC, "swap_other"), 99),
      swapRow(11, "swap_wrong", `${TAG2};cand=1`, 99),
      swapRow(12, "swap_wrong", TAG2.replace("kind=swap;", ""), 99),
    ];
    const folded = foldSwapRows(rows);
    expect(folded.size).toBe(2);
    expect(folded.get(swapKey(SRC, IDS[0]))?.tag).toBe("swap_correct");
  });
});

// ---- the tab -------------------------------------------------------------------

const settle = async () => {
  for (let i = 0; i < 12; ++i) await new Promise((r) => setTimeout(r, 0));
};

const NO_SITE_FILE = JSON.stringify({ ...JSON.parse(TEXT), sites: [] });
let files: Map<string, string>;

function world(options: { state?: object; url?: string; rows?: Json[] } = {}) {
  const url = options.url ?? BANC;
  const messages: string[] = [];
  /** Every call that could change the graph or the multicut tool. */
  const edits: Record<string, ReturnType<typeof vi.fn>> = {};
  const spy = (name: string) => (edits[name] = vi.fn());
  const emptySet = (name: string) => ({
    size: 0,
    add: spy(`${name}.add`),
    [Symbol.iterator]: () => [][Symbol.iterator](),
  });
  const multicutState = {
    focusSegment: { value: undefined as bigint | undefined },
    sinks: emptySet("sinks"),
    sources: emptySet("sources"),
    changed: new NullarySignal(),
    reset: spy("multicut.reset"),
  };
  const grapheneState = {
    multicutState,
    multicutSubmitting: new WatchableValue(false),
    multicutCompleted: new NullarySignal(),
  };
  const roots = new Map<string, bigint>();
  for (const s of parseSwapResult(NAME, TEXT).sites) {
    roots.set(s.point_1.supervoxel_id, BigInt(s.object_1) + 1000n);
    roots.set(s.point_2.supervoxel_id, BigInt(s.object_2) + 1000n);
  }
  const getRoot = vi.fn(async (sv: bigint) => {
    const root = roots.get(String(sv));
    if (root === undefined) throw new Error("no such supervoxel");
    return root;
  });
  const graph = {
    getRoot,
    getRootQuiet: getRoot,
    state: grapheneState,
    fetchGraph: spy("fetchGraph"),
    merge: spy("graph.merge"),
    split: spy("graph.split"),
    graphServer: {
      undoOperation: spy("undoOperation"),
      mergeSegments: spy("mergeSegments"),
      mergeSegmentsWithOperation: spy("mergeSegmentsWithOperation"),
      splitSegments: spy("splitSegments"),
      splitSegmentsWithOperation: spy("splitSegmentsWithOperation"),
    },
  };
  const connection = {
    state: grapheneState,
    segmentsState: { timestamp: { value: undefined } },
    annotationToNanometers: () => Float64Array.of(16, 16, 45),
    submitMulticut: spy("submitMulticut"),
    submitMerge: spy("submitMerge"),
    bulkMerge: spy("bulkMerge"),
  };
  const shown: bigint[] = [];
  const position = new Float32Array(3);
  const state = new TwigSplitterState();
  state.restoreState({ catalogUrl: CATALOG, ...options.state });
  const layer = {
    dataSources: [{ spec: { url } }],
    twigSplitter: state,
    localSplitResults: new LocalSplitResults(),
    graphConnection: new WatchableValue<unknown>(connection),
    displayState: {
      segmentationGroupState: {
        value: {
          graph: { value: graph },
          visibleSegments: {
            clear: () => (shown.length = 0),
            set: (id: bigint) => shown.push(id),
          },
          selectedSegments: { clear: () => {}, add: () => {} },
        },
      },
    },
    toolBinder: {
      jsonToKey: new Map(),
      get: () => undefined,
      globalBinder: {
        activate: spy("tool.activate"),
        activateDirect: spy("tool.activateDirect"),
        deactivate_: () => {},
      },
    },
    manager: {
      root: {
        coordinateSpace: {
          value: {
            valid: true,
            rank: 3,
            scales: [4e-9, 4e-9, 45e-9],
            units: ["m", "m", "m"],
          },
        },
        globalPosition: { value: position, changed: { dispatch: () => {} } },
      },
    },
  } as unknown as SegmentationUserLayer;

  /** The decisions table: both families, whatever was asked for. */
  const table: Json[] = [...(options.rows ?? [])];
  const posted: Json[] = [];
  const store = {
    server: "https://cave.fanc-fly.com",
    datastack: "brain_and_nerve_cord",
    postRow: vi.fn(async (row: Json) => {
      posted.push(row);
      table.push({ ...row, id: 1000 + posted.length, created: Date.now() });
      return 1000 + posted.length;
    }),
    liveQuery: vi.fn(async () => table),
  };
  const marks = { draw: vi.fn((_marks: Json) => true), clear: vi.fn() };
  class Splitter extends TwigSplitterSession {
    protected makeStore() {
      return store as unknown as DecisionStore;
    }
  }
  class Swap extends TwigSwapSession {
    protected makeStore() {
      return store as unknown as DecisionStore;
    }
  }
  const notify = (text: string) => messages.push(text);
  const l = layer as unknown as Json;
  l.twigSplitterSession = new Splitter(layer, notify);
  l.twigSwapSession = new Swap(layer, marks, notify);
  const open = () => {
    const tab = new TwigSplitterTab(layer);
    document.body.appendChild(tab.element);
    return tab;
  };
  const tab = open();
  const rows = (t = tab) =>
    Array.from(
      t.element.querySelectorAll<HTMLElement>(".neuroglancer-twig-capture-row"),
    );
  const button = (row: HTMLElement, label: string) =>
    Array.from(row.querySelectorAll<HTMLButtonElement>("button")).find(
      (b) => b.textContent === label,
    )!;
  const marked = (t = tab) =>
    rows(t).findIndex((r) =>
      r.classList.contains("neuroglancer-twig-capture-row-shared"),
    );
  const review = (value: string) => {
    const select = Array.from(tab.element.querySelectorAll("select")).find(
      (s) => s.options.length === 3 && s.options[2].value === "done",
    )!;
    select.value = value;
    select.dispatchEvent(new Event("change"));
  };
  const noEdits = () => {
    for (const [name, f] of Object.entries(edits)) {
      expect(f, name).not.toHaveBeenCalled();
    }
  };
  return {
    tab,
    open,
    layer,
    state,
    session: l.twigSwapSession as Swap,
    splitter: l.twigSplitterSession as Splitter,
    messages,
    multicutState,
    roots,
    getRoot,
    shown,
    position,
    store,
    posted,
    table,
    marks,
    rows,
    button,
    marked,
    review,
    noEdits,
  };
}

beforeEach(() => {
  localStorage.clear();
  Element.prototype.scrollIntoView = vi.fn();
  files = new Map([
    ["index.json", INDEX],
    [NAME, TEXT],
  ]);
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      expect(init?.method ?? "GET").toBe("GET");
      const text = files.get(String(url).slice(CATALOG.length));
      return text === undefined
        ? new Response("not found", { status: 404 })
        : new Response(text);
    }),
  );
});
afterEach(() => {
  vi.unstubAllGlobals();
  document.body.innerHTML = "";
});

const opened = { state: { file: NAME } };

describe("the swap list", () => {
  it("opens a file: selects the two objects, flies there, draws the points", async () => {
    const w = world(opened);
    await settle();
    expect(w.rows()).toHaveLength(3);
    expect(w.marked()).toBe(0);
    // Today's roots of the join supervoxels.
    expect(w.shown).toEqual([720575941234568891n, 720575941234568893n]);
    expect(Array.from(w.position)).toEqual([102468, 40222, 3050]);
    expect(w.marks.draw).toHaveBeenCalledTimes(1);
    expect(w.marks.draw.mock.calls[0][0]).toEqual(
      swapMarks(parseSwapResult(NAME, TEXT).sites[0]),
    );
    expect(w.posted).toEqual([]);
    expect(w.getRoot).toHaveBeenCalledTimes(2);
    w.noEdits();
    w.tab.dispose();
  });

  it("rows show the short id, the cut's object and four verdicts", async () => {
    const w = world(opened);
    await settle();
    expect(
      w
        .rows()
        .map((r) =>
          Array.from(r.querySelectorAll("span, button")).map(
            (e) => e.textContent,
          ),
        ),
    ).toEqual(
      [
        ["…60265739", "cut on object 1"],
        ["…60275739", "cut on object 2"],
        ["…60285739", "cut on object 2"],
      ].map((x) => [...x, "Swap", "Join, wrong cut", "Not a swap", "Unsure"]),
    );
    w.tab.dispose();
  });

  it("shows no score and keeps the file's order, whatever is in the file", async () => {
    files.set(
      NAME,
      file((d) => {
        d.model = "leakmodel";
        d.sites.forEach((s: Json, i: number) => {
          s.score = 0.1234 + i;
          s.rank = 77 - i;
          s.p_merge = 0.9876 - i;
        });
      }),
    );
    files.set(
      "index.json",
      JSON.stringify({
        results: [
          {
            file: NAME,
            mode: "swap",
            max_score: 0.4321,
            score_kind: "leakkind",
          },
        ],
      }),
    );
    const w = world({ state: { file: NAME, sortKey: "score", minScore: 0.9 } });
    await settle();
    expect(w.rows()).toHaveLength(3);
    // The split list's own parts are hidden, and hold nothing of the file.
    const html = w.tab.element.innerHTML;
    expect(html).not.toMatch(/0\.12|1\.12|0\.98|0\.43|\b7[567]\b|leak/);
    const visible = Array.from(w.tab.element.children).filter(
      (e) => (e as HTMLElement).style.display !== "none",
    );
    for (const e of visible) {
      for (const s of e.querySelectorAll("label, option")) {
        if (s.closest('[style*="none"]')) continue;
        expect(s.textContent).not.toMatch(/score/);
      }
    }
    expect(w.rows().map((r) => r.title.split("\n")[0])).toEqual(
      IDS.map((id) => `swap ${id}`),
    );
    w.tab.dispose();
  });

  it("writes exactly one row per press, ids as text, and goes on", async () => {
    const w = world(opened);
    await settle();
    expect(w.posted).toEqual([]);
    w.button(w.rows()[0], "Join, wrong cut").click();
    await settle();
    expect(w.posted).toEqual([
      {
        pt: [409808, 160888, 137250],
        pt2: [409936, 160888, 137250],
        tag: "swap_wrong_cut",
        tag2: TAG2,
      },
    ]);
    expect(w.posted[0].tag2).not.toContain("cand=");
    // The row left the "not reviewed" list, and the next is on screen.
    expect(w.rows()).toHaveLength(2);
    expect(w.state.site).toBe(IDS[1]);
    expect(w.marked()).toBe(0);
    expect(w.shown).toEqual([720575941234568895n, 720575941234568897n]);
    for (const label of ["Swap", "Not a swap"]) {
      w.button(w.rows()[0], label).click();
      await settle();
    }
    expect(w.posted.map((r) => r.tag)).toEqual([
      "swap_wrong_cut",
      "swap_correct",
      "swap_wrong",
    ]);
    expect(w.rows()).toHaveLength(0);
    w.noEdits();
    w.tab.dispose();
  });

  it("one post per site: a double press writes once", async () => {
    const w = world(opened);
    await settle();
    const b = w.button(w.rows()[0], "Unsure");
    b.click();
    b.click();
    await settle();
    expect(w.posted.map((r) => r.tag)).toEqual(["swap_unsure"]);
    w.tab.dispose();
  });

  it("refuses a ruling when the objects cannot be looked up", async () => {
    const w = world(opened);
    await settle();
    w.roots.clear();
    w.button(w.rows()[0], "Swap").click();
    await settle();
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.messages.join()).toContain("could not look up the two objects");
    expect(w.state.site).toBe(IDS[0]);
    w.tab.dispose();
  });

  it("an edit since the swap was shown: nothing written, the new roots shown", async () => {
    const w = world(opened);
    await settle();
    const r = parseSwapResult(NAME, TEXT);
    w.roots.set(r.sites[0].point_1.supervoxel_id, BigInt(r.sites[0].object_1));
    w.roots.set(r.sites[0].point_2.supervoxel_id, BigInt(r.sites[0].object_2));
    w.button(w.rows()[0], "Not a swap").click();
    await settle();
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.messages).toContain("the objects were edited since; look again.");
    expect(w.shown).toEqual([720575941234567891n, 720575941234567893n]);
    expect(w.state.site).toBe(IDS[0]);
    // The next press records what is now on screen, without the file's.
    w.button(w.rows()[0], "Not a swap").click();
    await settle();
    expect(w.posted[0].tag2).toBe(
      `src=${SRC};site=${IDS[0]};kind=swap;cut=1` +
        ";keep=76561197960265730;off=76561197960265731" +
        ";obj1=720575941234567891;obj2=720575941234567893",
    );
    w.tab.dispose();
  });

  it("a press on a swap not on screen shows it and writes nothing", async () => {
    const w = world(opened);
    await settle();
    w.button(w.rows()[2], "Swap").click();
    await settle();
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.state.site).toBe(IDS[2]);
    expect(w.shown).toEqual([720575941234568891n, 720575941234568899n]);
    w.button(w.rows()[2], "Swap").click();
    await settle();
    expect(w.posted.map((p) => p.tag2.split(";")[1])).toEqual([
      `site=${IDS[2]}`,
    ]);
    w.tab.dispose();
  });

  it("a swap whose objects could not be selected is not recorded", async () => {
    const w = world();
    const r = parseSwapResult(NAME, TEXT);
    w.multicutState.focusSegment.value = 5n;
    await w.session.show(r, r.sites[0]);
    w.multicutState.focusSegment.value = undefined;
    expect(await w.session.record(r, r.sites[0], "swap_wrong")).toBe(false);
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.messages.join()).toContain("not shown");
    w.tab.dispose();
  });

  it("a verdict that was not saved stays on screen", async () => {
    const w = world(opened);
    await settle();
    w.store.postRow.mockRejectedValueOnce(new Error("no"));
    w.button(w.rows()[0], "Swap").click();
    await settle();
    expect(w.rows()).toHaveLength(3);
    expect(w.state.site).toBe(IDS[0]);
    expect(w.messages.join()).toContain("NOT saved");
    w.tab.dispose();
  });

  it("restores verdicts on a reload, the latest standing", async () => {
    const w = world({
      state: { file: NAME, review: "any" },
      rows: [swapRow(1, "swap_correct"), swapRow(2, "swap_wrong")],
    });
    await settle();
    const chip = (i: number) =>
      w.rows()[i].querySelectorAll(".neuroglancer-twig-capture-tag")[1]
        ?.textContent;
    expect([0, 1, 2].map(chip)).toEqual(["Not a swap", undefined, undefined]);
    w.review("done");
    expect(w.rows()).toHaveLength(1);
    w.review("none");
    expect(w.rows()).toHaveLength(2);
    // Another reviewer rules; the reload button reads it.
    w.table.push(swapRow(3, "swap_unsure", TAG2.replace(IDS[0], IDS[1])));
    Array.from(w.tab.element.querySelectorAll("button"))
      .find((b) => b.textContent === "↻")!
      .click();
    await settle();
    expect(w.rows()).toHaveLength(1);
    // A fresh page, from the link alone.
    const link = w.state.toJSON() as object;
    const again = world({ state: link, rows: w.table });
    await settle();
    expect(again.rows()).toHaveLength(1);
    w.tab.dispose();
    again.tab.dispose();
  });

  it("the tab built again after the panel was hidden leaves the view alone", async () => {
    const w = world(opened);
    await settle();
    w.rows()[2].click();
    await settle();
    w.tab.dispose();
    const draws = w.marks.draw.mock.calls.length;
    w.position.fill(5);
    const tab = w.open();
    await settle();
    expect(w.marked(tab)).toBe(2);
    expect(Array.from(w.position)).toEqual([5, 5, 5]);
    expect(w.marks.draw).toHaveBeenCalledTimes(draws);
    tab.dispose();
  });

  it("All lists every file in the catalogue's order", async () => {
    files.set(
      OTHER,
      file((d) => d.sites.reverse()),
    );
    files.set(
      "index.json",
      JSON.stringify({ results: [{ file: NAME }, { file: OTHER }] }),
    );
    const w = world({ state: { all: true } });
    await settle();
    const ids = w.rows().map((r) => r.title.split("\n")[0].slice(5));
    expect(ids).toEqual([...IDS, ...[...IDS].reverse()]);
    expect(w.state.toJSON()).toMatchObject({ all: true });
    // A verdict belongs to its file: the same id in the other is untouched.
    w.rows()[3].click();
    await settle();
    w.button(w.rows()[3], "Swap").click();
    await settle();
    expect(w.posted[0].tag2).toContain(`src=${OTHER.slice(0, -5)};`);
    expect(w.rows()).toHaveLength(5);
    expect(w.marked()).toBe(3);
    w.tab.dispose();
  });

  it("steps through the files", async () => {
    files.set(OTHER, NO_SITE_FILE);
    files.set(
      "index.json",
      JSON.stringify({ results: [{ file: OTHER }, { file: NAME }] }),
    );
    const w = world();
    await settle();
    expect(w.rows()).toHaveLength(0);
    const next = Array.from(w.tab.element.querySelectorAll("button")).find(
      (b) => b.textContent === "File ›",
    )!;
    next.click();
    await settle();
    expect(w.state.file).toBe(OTHER);
    next.click();
    await settle();
    expect(w.state.file).toBe(NAME);
    expect(w.rows()).toHaveLength(3);
    expect(next.disabled).toBe(true);
    w.tab.dispose();
  });

  it.each([
    ["a layer off the allow-list", { url: BANC.replace("wclee_", "x_") }, ""],
    ["another dataset's file", {}, "aedes"],
  ])("refuses to write for %s", async (_what, options, dataset) => {
    if (dataset)
      files.set(
        NAME,
        file((d) => (d.dataset = dataset)),
      );
    const w = world({ ...opened, ...options });
    await settle();
    expect(w.rows()).toHaveLength(3);
    expect(w.rows()[0].querySelector("button")).toBeNull();
    const r = parseSwapResult(NAME, files.get(NAME)!);
    // The writer asks again, whatever the buttons do.
    expect(await w.session.record(r, r.sites[0], "swap_correct")).toBe(false);
    expect(w.store.postRow).not.toHaveBeenCalled();
    if (dataset) {
      expect(w.getRoot).not.toHaveBeenCalled();
      expect(w.marks.draw).not.toHaveBeenCalled();
      expect(w.shown).toEqual([]);
    }
    w.tab.dispose();
  });

  it("leaves a multicut in progress as it is", async () => {
    const w = world();
    w.multicutState.focusSegment.value = 5n;
    const r = parseSwapResult(NAME, TEXT);
    await w.session.show(r, r.sites[0]);
    expect(w.shown).toEqual([]);
    expect(w.messages.join()).toContain("multicut is in progress");
    w.noEdits();
    w.tab.dispose();
  });

  it("a failed lookup leaves the view; one root is shown once", async () => {
    const w = world();
    const r = parseSwapResult(NAME, TEXT);
    w.shown.push(1n);
    w.roots.clear();
    await w.session.show(r, r.sites[0]);
    expect(w.shown).toEqual([1n]);
    w.roots.set(r.sites[0].point_1.supervoxel_id, 9n);
    w.roots.set(r.sites[0].point_2.supervoxel_id, 9n);
    await w.session.show(r, r.sites[0]);
    expect(w.shown).toEqual([9n]);
    w.tab.dispose();
  });

  it("a split list ignores swap rows, and is whole again after swaps", async () => {
    const same = `src=${SPLIT_SRC};site=${SPLIT_ID};kind=swap;cut=1;obj1=1;obj2=2`;
    const w = world({ ...opened, rows: [swapRow(1, "swap_correct", same)] });
    await settle();
    const split = parseSplitResult(SPLIT_FIXTURE_NAME, SPLIT_FIXTURE_TEXT);
    w.tab.openResult(split);
    await settle();
    expect(w.rows()).toHaveLength(4);
    expect(w.splitter.verdict(SPLIT_SRC, SPLIT_ID)).toBeUndefined();
    expect(w.tab.element.textContent).toContain("4 of 4 site(s)");
    // The points went with the swap list.
    expect(w.marks.clear).toHaveBeenCalled();
    expect(w.session.shown).toBe("");
    w.tab.dispose();
  });

  it("a swap list ignores split rows on its own site", async () => {
    const row = { ...splitRow(1, "split_rejected"), tag2: TAG2 };
    const w = world({ ...opened, rows: [row] });
    await settle();
    expect(w.rows()).toHaveLength(3);
    w.tab.dispose();
  });

  it("goes through the real writer unchanged", async () => {
    const post = vi.fn(
      async (_url: string, _init: RequestInit) => new Response("[7]"),
    );
    vi.stubGlobal("fetch", post);
    const store = new RealStore("https://s", "brain_and_nerve_cord");
    const shown = { obj1: "720575941234568891", obj2: "720575941234568893" };
    (store as unknown as Json).token = { tokenType: "B", accessToken: "t" };
    const { postSwapDecision } = await import(
      "#src/layer/segmentation/twig_swap_decisions.js"
    );
    const r = parseSwapResult(NAME, TEXT);
    await postSwapDecision(store, r.src, r.sites[0], "swap_correct", shown);
    expect(post).toHaveBeenCalledTimes(1);
    expect(JSON.parse(post.mock.calls[0][1].body as string)).toEqual({
      annotations: [
        {
          pt: { position: [409808, 160888, 137250] },
          pt2: { position: [409936, 160888, 137250] },
          tag: "swap_correct",
          tag2: TAG2,
        },
      ],
    });
  });
});
