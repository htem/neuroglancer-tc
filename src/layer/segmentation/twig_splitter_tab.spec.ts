/**
 * The Twig Splitter tab, rendered in jsdom against a stand-in session.
 *
 * Not a substitute for looking at it in a viewer, but it pins down what a
 * click does: a row click navigates and arms, a verdict button records and
 * does NOT also arm, no button keeps the keyboard, and the verdict buttons
 * are absent where a verdict may not be written. Nothing reaches a server:
 * `fetch` serves the fixture from memory.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import { scrubNonFinite } from "#src/layer/segmentation/twig_catalog.js";
import { LocalSplitResults } from "#src/layer/segmentation/twig_local_results.js";
import type { SplitDecision } from "#src/layer/segmentation/twig_splitter_decisions.js";
import {
  SPLIT_FIXTURE_INDEX_TEXT,
  SPLIT_FIXTURE_NAME,
  SPLIT_FIXTURE_TEXT,
} from "#src/layer/segmentation/twig_splitter_fixture.js";
import type {
  SplitResult,
  SplitSite,
} from "#src/layer/segmentation/twig_splitter_result.js";
import { parseSplitResult } from "#src/layer/segmentation/twig_splitter_result.js";
import type {
  SiteStatus,
  SweepOutcome,
} from "#src/layer/segmentation/twig_splitter_session.js";
import { TwigSplitterState } from "#src/layer/segmentation/twig_splitter_state.js";
import { TwigSplitterTab } from "#src/layer/segmentation/twig_splitter_tab.js";
import { NullarySignal } from "#src/util/signal.js";

const CATALOG = "https://example.org/twigcapture_banc/split/";
/** The "next after ruling" box. */
function nextBox(t: { tab: TwigSplitterTab }): HTMLInputElement {
  return t.tab.element.querySelector<HTMLInputElement>(
    ".neuroglancer-twig-capture-next-option input",
  )!;
}

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

function setup(options: { refusal?: string; state?: object } = {}) {
  const verdicts = new Map<string, SplitDecision>();
  const statuses = new Map<string, Partial<SiteStatus>>();
  const session = {
    changed: new NullarySignal(),
    opened: undefined as SplitResult | undefined,
    rootsEpoch: 0,
    wasDisposed: false,
    clearPrefill: vi.fn(),
    cancelPendingArm: vi.fn(),
    retryProofread: vi.fn(),
    fileOpened: vi.fn((r: SplitResult) => {
      session.opened = r;
    }),
    fileClosed: vi.fn(() => {
      session.opened = undefined;
    }),
    loadDecisions: vi.fn(async () => {}),
    forgetRoots: vi.fn(),
    refusal: vi.fn((): string | undefined => options.refusal),
    decisionsAllowed: vi.fn(() => true),
    layerDatastack: vi.fn(() => "brain_and_nerve_cord"),
    hasGraph: vi.fn(() => false),
    foreign: vi.fn(() => false),
    foreignReason: vi.fn((): string | undefined => undefined),
    sweep: vi.fn(async (): Promise<SweepOutcome> => "done"),
    neuronRoot: vi.fn((): string | undefined => undefined),
    proofreadMark: vi.fn(() => undefined),
    verdict: vi.fn((_src: string, site: string) => verdicts.get(site)),
    status: vi.fn(
      (_r: SplitResult, site: SplitSite): SiteStatus => ({
        verdict: verdicts.get(site.id),
        splitRecorded: verdicts.get(site.id)?.tag === "split_executed",
        posting: false,
        separated: undefined,
        joined: false,
        unrecorded: false,
        armed: false,
        ...statuses.get(site.id),
      }),
    ),
    arm: vi.fn(async () => "armed" as const),
    split: vi.fn(async (): Promise<string> => "armed"),
    recordVerdict: vi.fn(async () => true),
    recordFound: vi.fn(async () => "recorded" as const),
    clearPoints: vi.fn(),
  };
  const state = new TwigSplitterState();
  state.restoreState({ catalogUrl: CATALOG, ...options.state });
  const position = new Float32Array(3);
  const moved = vi.fn();
  const layer = {
    dataSources: [
      {
        spec: {
          url: "graphene://middleauth+https://cave.fanc-fly.com/segmentation/table/wclee_fly_cns_001",
        },
      },
    ],
    twigSplitter: state,
    twigSplitterSession: session,
    localSplitResults: new LocalSplitResults(),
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
        globalPosition: { value: position, changed: { dispatch: moved } },
      },
    },
  } as unknown as SegmentationUserLayer;
  const tab = new TwigSplitterTab(layer);
  document.body.appendChild(tab.element);
  const rows = () =>
    Array.from(
      tab.element.querySelectorAll<HTMLElement>(
        ".neuroglancer-twig-capture-row",
      ),
    );
  const buttons = (row: HTMLElement) =>
    Array.from(row.querySelectorAll<HTMLButtonElement>("button"));
  return {
    tab,
    layer,
    session,
    state,
    verdicts,
    statuses,
    position,
    moved,
    rows,
    buttons,
  };
}

const scrolled = vi.fn();

beforeEach(() => {
  localStorage.clear();
  scrolled.mockClear();
  // jsdom lays nothing out and has no scrollIntoView.
  Element.prototype.scrollIntoView = scrolled;
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      const u = String(url);
      if (u === CATALOG + "index.json") {
        return new Response(SPLIT_FIXTURE_INDEX_TEXT);
      }
      if (u === CATALOG + SPLIT_FIXTURE_NAME) {
        return new Response(SPLIT_FIXTURE_TEXT);
      }
      return new Response("not found", { status: 404 });
    }),
  );
});
afterEach(() => {
  vi.unstubAllGlobals();
  document.body.innerHTML = "";
  // Any key but Enter ends an Enter guard a test left behind (twig_focus).
  window.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
});

const fixture = () => parseSplitResult(SPLIT_FIXTURE_NAME, SPLIT_FIXTURE_TEXT);

describe("TwigSplitterTab", () => {
  it("lists the catalog's split results and nothing of another mode", async () => {
    const t = setup();
    await tick();
    await tick();
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(fetch).toHaveBeenCalledWith(CATALOG + "index.json", {});
    expect(t.tab.element.textContent).toContain("2 file(s)");
    const options = Array.from(
      t.tab.element.querySelectorAll("datalist option"),
    );
    expect(options.map((o) => o.getAttribute("value"))).toEqual([
      "720575941234567890",
    ]);
    t.tab.dispose();
  });

  it("opens the file a link names, with one request, and marks its site", async () => {
    const t = setup({
      state: {
        file: SPLIT_FIXTURE_NAME,
        site: "76561197960270000-76561197960270007",
        review: "any",
      },
    });
    for (let i = 0; i < 6; ++i) await tick();
    expect(fetch).toHaveBeenCalledTimes(2);
    expect(t.rows()).toHaveLength(4);
    const marked = t
      .rows()
      .filter((r) =>
        r.classList.contains("neuroglancer-twig-capture-row-shared"),
      );
    expect(marked).toHaveLength(1);
    expect(marked[0].textContent).toContain("0.61");
    // Scrolled to once, however many times the list is rebuilt after.
    t.session.changed.dispatch();
    await tick();
    await tick();
    expect(scrolled).toHaveBeenCalledTimes(1);
    // A link never arms anything.
    expect(t.session.arm).not.toHaveBeenCalled();
    expect(t.session.split).not.toHaveBeenCalled();
    expect(t.session.loadDecisions).toHaveBeenCalledTimes(1);
    t.tab.dispose();
  });

  it("shows sites best first, with score, size, cut and flags", () => {
    const t = setup();
    t.tab.openResult(fixture());
    const rows = t.rows();
    expect(rows).toHaveLength(4);
    expect(rows.map((r) => r.textContent!.match(/\d\.\d\d|–/)![0])).toEqual([
      "0.93",
      "0.61",
      "0.18",
      "–",
    ]);
    expect(rows[0].textContent).toContain("smaller side 0.21 µm³ in window");
    expect(rows[0].textContent).toContain("cut 0.08 µm²");
    expect(rows[0].textContent).toContain("affinity 0.12");
    expect(rows[1].textContent).toContain("smaller side 912 L2");
    expect(rows[1].textContent).toContain("two nuclei");
    // No affinity for a cut with no chunkedgraph edge: left out, not "n/a".
    expect(rows[1].textContent).not.toContain("affinity");
    expect(rows[3].textContent).toContain("undo-like");
    // The details are in the tooltip, not on the row.
    expect(rows[0].title).toContain("160032475051786497");
    expect(rows[0].textContent).not.toContain("160032475051786497");
    expect(t.tab.element.textContent).toContain("4 of 4 site(s)");
    expect(t.tab.element.textContent).toContain("split_pilot_ep4");
    expect(t.state.file).toBe(SPLIT_FIXTURE_NAME);
    expect(t.state.catalogUrl).toBe(CATALOG);
    t.tab.dispose();
  });

  it("defaults to sites not yet reviewed", () => {
    const t = setup();
    const res = fixture();
    t.verdicts.set(res.sites[0].id, {
      id: 1,
      tag: "split_rejected",
      src: res.src,
      site: res.sites[0].id,
      cell: "1",
      tag2: "",
      created: 1,
    });
    t.tab.openResult(res);
    expect(t.state.review).toBe("none");
    expect(t.rows()).toHaveLength(3);
    expect(t.tab.element.textContent).toContain("3 of 4 site(s)");
    t.tab.dispose();
  });

  it("a row click navigates and arms the site, once", async () => {
    const t = setup();
    const res = fixture();
    t.tab.openResult(res);
    t.rows()[0].click();
    await tick();
    expect(Array.from(t.position)).toEqual([102468, 40222, 3050]);
    expect(t.moved).toHaveBeenCalledTimes(1);
    expect(t.session.arm).toHaveBeenCalledTimes(1);
    expect(t.session.arm).toHaveBeenCalledWith(res, res.sites[0]);
    expect(t.session.recordVerdict).not.toHaveBeenCalled();
    expect(t.state.site).toBe(res.sites[0].id);
    expect(
      t.rows()[0].classList.contains("neuroglancer-twig-capture-row-shared"),
    ).toBe(true);
    t.tab.dispose();
  });

  it("a verdict button records and, without next after ruling, stays", async () => {
    const t = setup();
    nextBox(t).click();
    const res = fixture();
    t.tab.openResult(res);
    const [split, notASplit, unsure] = t.buttons(t.rows()[1]);
    expect([split, notASplit, unsure].map((b) => b.textContent)).toEqual([
      "Split",
      "Not a split",
      "Unsure",
    ]);
    notASplit.click();
    unsure.click();
    await tick();
    expect(t.session.recordVerdict.mock.calls).toEqual([
      [res, res.sites[1], "split_rejected"],
      [res, res.sites[1], "split_unsure"],
    ]);
    expect(t.session.arm).not.toHaveBeenCalled();
    expect(t.session.split).not.toHaveBeenCalled();
    expect(t.moved).not.toHaveBeenCalled();
    t.tab.dispose();
  });

  it("All neurons lists every cell's suggestions, best first", async () => {
    const other = "720575949999999999";
    const second = JSON.parse(
      SPLIT_FIXTURE_TEXT.replace(/-?\b(NaN|Infinity)\b/g, "null"),
    );
    second.root_id = other;
    second.sites = second.sites.slice(0, 1);
    second.sites[0].id = "11-12";
    second.sites[0].score = 0.999;
    const files = new Map([
      ["split_720575941234567890_20261201_101500.json", SPLIT_FIXTURE_TEXT],
      [`split_${other}_20261201_101500.json`, JSON.stringify(second)],
    ]);
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        const name = String(url).slice(CATALOG.length);
        if (name === "index.json") {
          return new Response(
            JSON.stringify({
              results: [...files.keys()].map((file) => ({
                file,
                mode: "split",
                root_id: file.split("_")[1],
                timestamp: "2026-12-01T10:15:00",
              })),
            }),
          );
        }
        const text = files.get(name);
        return text === undefined
          ? new Response("", { status: 404 })
          : new Response(text);
      }),
    );
    const t = setup();
    for (let i = 0; i < 5; ++i) await tick();
    const all = Array.from(
      t.tab.element.querySelectorAll<HTMLButtonElement>("button"),
    ).find((b) => b.textContent === "All neurons")!;
    expect(all.disabled).toBe(false);
    all.click();
    for (let i = 0; i < 10; ++i) await tick();
    expect(t.tab.element.textContent).toContain("of 2 neurons");
    expect(t.rows()[0].textContent).toContain("…999999");
    // A reload of this page reads the same directory and opens this list.
    expect(t.state.toJSON()).toMatchObject({ catalogUrl: CATALOG, all: true });
    const again = setup({ state: t.state.toJSON() });
    for (let i = 0; i < 15; ++i) await tick();
    expect(again.tab.element.textContent).toContain("of 2 neurons");
    again.tab.dispose();
    // A row acts on its own cell, and a ruling goes on down this list.
    const buttons = t.buttons(t.rows()[0]);
    buttons.find((b) => b.textContent === "Not a split")!.click();
    await tick();
    await tick();
    const [result, site] = t.session.recordVerdict.mock.calls[0] as unknown as [
      SplitResult,
      { id: string },
    ];
    expect(result.root_id).toBe(other);
    expect(site.id).toBe("11-12");
    expect(t.session.arm).toHaveBeenCalledTimes(1);
    // Neuron opens that cell alone, and is only on this list.
    const neuron = () =>
      t.buttons(t.rows()[0]).find((b) => b.textContent === "Neuron");
    neuron()!.click();
    expect(neuron()).toBeUndefined();
    expect(t.state.toJSON()).not.toHaveProperty("all");
    expect(t.tab.element.textContent).not.toContain("of 2 neurons");
    t.tab.dispose();
  });

  it("Cell opens the first cell of the list at its first suggestion", async () => {
    const t = setup();
    for (let i = 0; i < 5; ++i) await tick(); // the catalog
    const next = Array.from(
      t.tab.element.querySelectorAll<HTMLButtonElement>("button"),
    ).find((b) => b.textContent === "Cell ›")!;
    next.click();
    for (let i = 0; i < 5; ++i) await tick();
    expect(t.session.arm).toHaveBeenCalledTimes(1);
    expect(t.session.split).not.toHaveBeenCalled();
    expect(t.tab.element.textContent).toContain("cell 1 of ");
    t.tab.dispose();
  });

  it("a verdict goes on to the next suggestion to judge", async () => {
    const t = setup();
    const res = fixture();
    t.tab.openResult(res);
    t.buttons(t.rows()[0])[1].click();
    await tick();
    expect(t.session.recordVerdict).toHaveBeenCalledTimes(1);
    expect(t.session.arm).toHaveBeenCalledWith(res, res.sites[1]);
    expect(t.session.split).not.toHaveBeenCalled();
    t.tab.dispose();
  });

  it("a cut goes on only when it was made", async () => {
    const t = setup();
    const res = fixture();
    t.tab.openResult(res);
    t.session.split.mockResolvedValueOnce("not-submitted");
    t.buttons(t.rows()[0])[0].click();
    await tick();
    expect(t.session.arm).not.toHaveBeenCalled();
    t.session.split.mockResolvedValueOnce("submitted");
    t.buttons(t.rows()[0])[0].click();
    await tick();
    expect(t.session.arm).toHaveBeenCalledWith(res, res.sites[1]);
    t.tab.dispose();
  });

  it("the Split button goes through the session", async () => {
    const t = setup();
    const res = fixture();
    t.tab.openResult(res);
    t.buttons(t.rows()[0])[0].click();
    await tick();
    expect(t.session.split).toHaveBeenCalledWith(res, res.sites[0]);
    expect(t.session.arm).not.toHaveBeenCalled();
    expect(t.moved).toHaveBeenCalledTimes(1);
    t.tab.dispose();
  });

  it("no button keeps the keyboard after its click", () => {
    const t = setup();
    t.tab.openResult(fixture());
    // Looked up afresh each time: a click may rebuild the list.
    const all = () => [
      ...t.buttons(t.rows()[0]),
      ...Array.from(
        t.tab.element.querySelectorAll<HTMLButtonElement>(
          ".neuroglancer-twig-capture-controls button:not(:disabled)",
        ),
      ),
    ];
    const count = all().length;
    // Split, Not a split, Unsure, Connect, reload, Clear points
    expect(count).toBe(6);
    for (let i = 0; i < count; ++i) {
      const button = all()[i];
      button.focus();
      expect(document.activeElement).toBe(button);
      button.click();
      expect(document.activeElement).not.toBe(button);
    }
    t.tab.dispose();
  });

  it("has no verdict buttons where a verdict may not be written", async () => {
    const t = setup({ refusal: "decisions are not enabled" });
    const res = fixture();
    t.tab.openResult(res);
    expect(t.rows()).toHaveLength(4); // the review filter is skipped
    expect(
      t.tab.element.querySelectorAll(".neuroglancer-twig-capture-row button"),
    ).toHaveLength(0);
    // The row still navigates and arms.
    t.rows()[0].click();
    await tick();
    expect(t.session.arm).toHaveBeenCalledTimes(1);
    t.tab.dispose();
  });

  it("offers Record split on a site found already cut, and only on its click records it", async () => {
    const t = setup();
    const res = fixture();
    t.statuses.set(res.sites[0].id, { separated: { rootA: 1n, rootB: 2n } });
    t.tab.openResult(res);
    const [split, notASplit, unsure] = t.buttons(t.rows()[0]);
    expect(split.textContent).toBe("Record split");
    expect(split.disabled).toBe(false);
    expect(split.title).toMatch(/found already separated/);
    expect(notASplit.disabled).toBe(true);
    expect(unsure.disabled).toBe(true);
    expect(t.rows()[0].textContent).toContain("already separated");
    // Drawing the row, and clicking it, record nothing.
    expect(t.session.recordFound).not.toHaveBeenCalled();
    t.rows()[0].click();
    await tick();
    expect(t.session.arm).toHaveBeenCalledTimes(1);
    expect(t.session.recordFound).not.toHaveBeenCalled();
    // The button records through the session, which checks it all again,
    // and does not also arm, navigate, or take the retry path.
    t.moved.mockClear();
    t.buttons(t.rows()[0])[0].click();
    await tick();
    expect(t.session.recordFound).toHaveBeenCalledTimes(1);
    expect(t.session.recordFound).toHaveBeenCalledWith(res, res.sites[0]);
    expect(t.session.arm).toHaveBeenCalledTimes(1);
    expect(t.session.split).not.toHaveBeenCalled();
    expect(t.moved).not.toHaveBeenCalled();
    t.tab.dispose();
  });

  it("offers no record on a separated site that has a split recorded", () => {
    const t = setup({ state: { review: "any" } });
    const res = fixture();
    const first = () => t.buttons(t.rows()[0]);
    t.statuses.set(res.sites[0].id, { separated: { rootA: 1n, rootB: 2n } });
    // The latest verdict is the split, cut here or found.
    for (const more of [{ op: "812345" }, { found: "separated" as const }]) {
      t.verdicts.set(res.sites[0].id, {
        id: 1,
        tag: "split_executed",
        src: res.src,
        site: res.sites[0].id,
        cell: "5",
        tag2: "",
        created: 1,
        ...more,
      });
      t.tab.openResult(res);
      expect(first()[0].textContent).toBe("Split");
      expect(first().map((b) => b.disabled)).toEqual([true, true, true]);
    }
    // A found split says so on hover, where one cut here shows its op.
    expect(t.rows()[0].title).toMatch(/found already separated/);
    // An executed row under a later verdict: still nothing to record.
    t.verdicts.delete(res.sites[0].id);
    t.statuses.set(res.sites[0].id, {
      separated: { rootA: 1n, rootB: 2n },
      splitRecorded: true,
    });
    t.tab.openResult(res);
    expect(first()[0].textContent).toBe("Split");
    expect(first().map((b) => b.disabled)).toEqual([true, true, true]);
    expect(t.session.recordFound).not.toHaveBeenCalled();
    t.tab.dispose();
  });

  it("lets a recorded split whose sides are one cell again be judged and cut again", () => {
    const t = setup({ state: { review: "any" } });
    const res = fixture();
    const first = () => t.buttons(t.rows()[0]);
    t.verdicts.set(res.sites[0].id, {
      id: 1,
      tag: "split_executed",
      src: res.src,
      site: res.sites[0].id,
      cell: "5",
      op: "812345",
      tag2: "",
      created: 1,
    });
    // Recorded as split, sides not looked up yet: nothing is offered.
    t.tab.openResult(res);
    expect(first().map((b) => b.disabled)).toEqual([true, true, true]);
    // Looked up, and on one root: the cut was undone.
    t.statuses.set(res.sites[0].id, { joined: true });
    t.tab.openResult(res);
    expect(first().map((b) => b.textContent)).toEqual([
      "Split",
      "Not a split",
      "Unsure",
    ]);
    expect(first().map((b) => b.disabled)).toEqual([false, false, false]);
    expect(t.rows()[0].textContent).toContain("one cell again");
    first()[1].click();
    expect(t.session.recordVerdict).toHaveBeenCalledWith(
      expect.anything(),
      res.sites[0],
      "split_rejected",
    );
    t.tab.dispose();
  });

  it("offers Record split only for a cut made here whose record failed", () => {
    const t = setup();
    const res = fixture();
    t.statuses.set(res.sites[0].id, {
      separated: { rootA: 1n, rootB: 2n },
      unrecorded: true,
    });
    t.tab.openResult(res);
    const [split, notASplit, unsure] = t.buttons(t.rows()[0]);
    expect(split.textContent).toBe("Record split");
    expect(split.disabled).toBe(false);
    expect(notASplit.disabled).toBe(true);
    expect(unsure.disabled).toBe(true);
    expect(t.rows()[0].textContent).toContain("cut, not recorded");
    t.tab.dispose();
  });

  it("says so when a file names no dataset, and only navigates", () => {
    const t = setup({ refusal: "this result names no dataset" });
    t.session.foreign.mockReturnValue(true);
    t.session.foreignReason.mockReturnValue(
      "this result names no dataset, so it cannot be matched to the layer",
    );
    t.session.hasGraph.mockReturnValue(true);
    t.tab.openResult({ ...fixture(), dataset: undefined });
    expect(t.tab.element.textContent).toContain("no dataset");
    expect(
      t.tab.element.querySelectorAll(".neuroglancer-twig-capture-row button"),
    ).toHaveLength(0);
    expect(t.session.sweep).not.toHaveBeenCalled();
    t.tab.dispose();
  });

  it("shows a pending post and blocks a second one", () => {
    const t = setup();
    const res = fixture();
    t.statuses.set(res.sites[0].id, { posting: true });
    t.tab.openResult(res);
    for (const b of t.buttons(t.rows()[0])) {
      expect(b.disabled).toBe(true);
      expect(b.textContent).toBe("…");
    }
    t.tab.dispose();
  });

  it("applies the score filter and remembers it in the link", () => {
    const t = setup();
    t.tab.openResult(fixture());
    const input = t.tab.element.querySelector<HTMLInputElement>(
      'input[type="number"]',
    )!;
    input.value = "0.5";
    input.dispatchEvent(new Event("change", { bubbles: true }));
    expect(t.rows()).toHaveLength(2);
    expect(t.state.toJSON()).toMatchObject({ minScore: 0.5 });
    t.tab.dispose();
  });

  it("re-renders when the session reports a change, coalesced", async () => {
    const t = setup();
    const res = fixture();
    t.tab.openResult(res);
    t.session.status.mockClear();
    t.statuses.set(res.sites[0].id, { armed: true });
    t.session.changed.dispatch();
    t.session.changed.dispatch();
    t.session.changed.dispatch();
    await tick();
    expect(t.session.status).toHaveBeenCalledTimes(4); // one rebuild, 4 rows
    expect(t.rows()[0].textContent).toContain("in multicut");
    t.tab.dispose();
  });

  it("shows a file kept by the session without fetching it again", async () => {
    const res = fixture();
    const t = setup();
    t.tab.openResult(res);
    t.tab.dispose();
    document.body.innerHTML = "";
    vi.mocked(fetch).mockClear();
    // The panel was hidden and shown: a new tab on the same layer.
    const again = new TwigSplitterTab(t.layer);
    expect(
      again.element.querySelectorAll(".neuroglancer-twig-capture-row"),
    ).toHaveLength(4);
    await tick();
    await tick();
    const fetched = vi.mocked(fetch).mock.calls.map((c) => String(c[0]));
    expect(fetched).toEqual([CATALOG + "index.json"]);
    again.dispose();
  });

  it("sweeps the page's roots once per epoch, not once per render", async () => {
    const t = setup();
    t.session.hasGraph.mockReturnValue(true);
    const res = fixture();
    t.tab.openResult(res);
    for (let i = 0; i < 4; ++i) await tick();
    expect(t.session.sweep).toHaveBeenCalledTimes(1);
    t.session.changed.dispatch();
    for (let i = 0; i < 4; ++i) await tick();
    expect(t.session.sweep).toHaveBeenCalledTimes(1);
    // A cut drops the roots: the next render sweeps again.
    t.session.rootsEpoch++;
    t.session.changed.dispatch();
    for (let i = 0; i < 4; ++i) await tick();
    expect(t.session.sweep).toHaveBeenCalledTimes(2);
    t.tab.dispose();
  });

  /** A result with `n` sites, s0 the best. */
  const many = (n: number) => {
    const res = fixture();
    const base = res.sites[0];
    res.sites = Array.from({ length: n }, (_x, i) => ({
      ...base,
      id: `s${i}`,
      index: i,
      score: 1 - i / 1000,
    }));
    return res;
  };
  const marked = (t: ReturnType<typeof setup>) =>
    t
      .rows()
      .filter((r) =>
        r.classList.contains("neuroglancer-twig-capture-row-shared"),
      );

  it("turns to the page of the site a link names", async () => {
    const res = many(150);
    const t = setup({ state: { file: res.name, site: "s120", review: "any" } });
    t.tab.openResult(res);
    await tick();
    expect(t.tab.element.textContent).toContain("page 2 of 2");
    expect(t.rows()).toHaveLength(50);
    expect(marked(t)).toHaveLength(1);
    expect(marked(t)[0].textContent).toMatch(/^121/); // its rank
    expect(scrolled).toHaveBeenCalledTimes(1);
    // The reviewer then pages back, and stays there across re-renders.
    const prev = Array.from(
      t.tab.element.querySelectorAll<HTMLButtonElement>(
        ".neuroglancer-twig-splitter-pager button",
      ),
    )[0];
    prev.click();
    t.session.changed.dispatch();
    await tick();
    expect(t.tab.element.textContent).toContain("page 1 of 2");
    expect(scrolled).toHaveBeenCalledTimes(1);
    t.tab.dispose();
  });

  it("follows the named site when the verdicts move it to another page", async () => {
    const res = many(450);
    const t = setup({ state: { file: res.name, site: "s220" } }); // not reviewed
    // The verdicts arrive after the first render, as they do from CAVE.
    let arrive: () => void = () => {};
    t.session.loadDecisions.mockReturnValueOnce(
      new Promise<void>((resolve) => {
        arrive = resolve;
      }),
    );
    t.tab.openResult(res);
    await tick();
    expect(t.tab.element.textContent).toContain("page 3 of 5");
    expect(marked(t)).toHaveLength(1);
    expect(scrolled).toHaveBeenCalledTimes(1);
    // Sites 0 to 149 turn out to be reviewed and leave the list: the named
    // one is now row 71, on page 1, while the tab still shows page 3.
    for (let i = 0; i < 150; ++i) {
      t.verdicts.set(`s${i}`, {
        id: i,
        tag: "split_rejected",
        src: res.src,
        site: `s${i}`,
        cell: "1",
        tag2: "",
        created: 1,
      });
    }
    arrive();
    t.session.changed.dispatch();
    await tick();
    await tick();
    expect(t.tab.element.textContent).toContain("300 of 450 site(s)");
    expect(t.tab.element.textContent).toContain("page 1 of 3");
    expect(marked(t)).toHaveLength(1);
    expect(marked(t)[0].textContent).toMatch(/^71/);
    expect(scrolled).toHaveBeenCalledTimes(2); // it moved, so once more
    // From here the page is the reviewer's: a later change of the list
    // does not pull it back.
    for (let i = 150; i < 220; ++i) {
      t.verdicts.set(`s${i}`, { ...t.verdicts.get("s0")!, site: `s${i}` });
    }
    t.session.changed.dispatch();
    await tick();
    await tick();
    expect(scrolled).toHaveBeenCalledTimes(2);
    t.tab.dispose();
  });

  it("shows the row last clicked again when the panel is rebuilt", async () => {
    const res = many(150);
    const t = setup({ state: { review: "any" } });
    t.tab.openResult(res);
    t.state.site = "s130"; // clicked on page 2 before the panel was hidden
    t.tab.dispose();
    document.body.innerHTML = "";
    const again = new TwigSplitterTab(t.layer);
    document.body.appendChild(again.element);
    expect(again.element.textContent).toContain("page 2 of 2");
    expect(
      again.element.querySelectorAll(".neuroglancer-twig-capture-row-shared"),
    ).toHaveLength(1);
    again.dispose();
  });

  it("does not restart a sweep that stops short for the session's own reasons", async () => {
    const t = setup();
    t.session.hasGraph.mockReturnValue(true);
    // What the real session answers once it is disposed with its layer,
    // while this tab is still on screen: "not finished", at once.
    let calls = 0;
    t.session.sweep.mockImplementation(async () => {
      if (++calls >= 200) t.tab.dispose(); // the old behaviour, cut short
      return "stopped";
    });
    t.tab.openResult(fixture());
    for (let i = 0; i < 4; ++i) await tick();
    expect(calls).toBe(1);
    // Not on later renders either...
    t.session.changed.dispatch();
    for (let i = 0; i < 4; ++i) await tick();
    expect(calls).toBe(1);
    // ...until the roots are dropped (a reload, a cut).
    t.session.rootsEpoch++;
    t.session.changed.dispatch();
    for (let i = 0; i < 4; ++i) await tick();
    expect(calls).toBe(2);
    t.tab.dispose();
  });

  it("stops asking after a lookup fails, per page, and says so in one line", async () => {
    const t = setup();
    t.session.hasGraph.mockReturnValue(true);
    t.session.sweep.mockResolvedValue("failed");
    const res = many(150);
    t.tab.openResult(res);
    for (let i = 0; i < 4; ++i) await tick();
    expect(t.session.sweep).toHaveBeenCalledTimes(1);
    expect(t.tab.element.textContent).toContain("could not be looked up");
    // Not again on later renders of this page...
    t.session.changed.dispatch();
    for (let i = 0; i < 4; ++i) await tick();
    expect(t.session.sweep).toHaveBeenCalledTimes(1);
    // ...but the next page is asked (it stops at ITS first failure), and
    // the line about the first page goes.
    t.session.sweep.mockResolvedValue("done");
    Array.from(t.tab.element.querySelectorAll("button"))
      .find((b) => b.textContent === "Next ›")!
      .click();
    for (let i = 0; i < 4; ++i) await tick();
    expect(t.session.sweep).toHaveBeenCalledTimes(2);
    expect(t.tab.element.textContent).not.toContain("could not be looked up");
    t.tab.dispose();
  });

  it("the reload button asks for the proofread marks again", async () => {
    const t = setup();
    for (let i = 0; i < 4; ++i) await tick();
    t.tab.element
      .querySelector<HTMLButtonElement>('button[title^="Re-read"]')!
      .click();
    expect(t.session.retryProofread).toHaveBeenCalledTimes(1);
    expect(t.session.forgetRoots).toHaveBeenCalledTimes(1);
    t.tab.dispose();
  });

  it("does not sweep for a session that is already disposed", async () => {
    const t = setup();
    t.session.hasGraph.mockReturnValue(true);
    t.session.wasDisposed = true;
    t.tab.openResult(fixture());
    for (let i = 0; i < 4; ++i) await tick();
    expect(t.session.sweep).not.toHaveBeenCalled();
    t.tab.dispose();
  });

  it("drops the armed site at once when another root is picked, and swallows the Enter after", async () => {
    const t = setup();
    for (let i = 0; i < 4; ++i) await tick(); // the catalog
    const res = fixture();
    t.tab.openResult({
      ...res,
      name: "split_720575941234567890_20261130_090000.json",
    });
    t.session.clearPrefill.mockClear();
    vi.mocked(fetch).mockClear();
    const input = t.tab.element.querySelector<HTMLInputElement>(
      'input[placeholder="type a root id…"]',
    )!;
    // What the viewer does with Enter while the multicut tool is open.
    const submits: string[] = [];
    const panel = document.createElement("div");
    document.body.appendChild(panel);
    panel.addEventListener("keydown", (e) => submits.push(e.key));
    const enter = () =>
      panel.dispatchEvent(
        new KeyboardEvent("keydown", {
          key: "Enter",
          bubbles: true,
          cancelable: true,
        }),
      );

    input.focus();
    input.value = "720575941234567890"; // pasted: its newest run is another file
    input.dispatchEvent(new Event("input", { bubbles: true }));
    // Synchronously: before the file has even been asked for, the multicut
    // tool no longer holds the old site's points, and the box has let go.
    expect(t.session.clearPrefill).toHaveBeenCalledTimes(1);
    // And a row click still looking its roots up will place nothing: it
    // is stopped now, not when the file arrives.
    expect(t.session.cancelPendingArm).toHaveBeenCalledTimes(1);
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(t.session.fileOpened).toHaveBeenCalledTimes(1); // the first file only
    expect(document.activeElement).not.toBe(input);
    enter(); // out of habit
    expect(submits).toEqual([]);
    panel.dispatchEvent(new Event("pointerdown", { bubbles: true }));
    enter(); // after looking and clicking, Enter is the reviewer's again
    expect(submits).toEqual(["Enter"]);
    // The browser tells of one pick up to three times: the blur fires
    // `change`, and an Enter may follow. The file is asked for once.
    input.dispatchEvent(new Event("change", { bubbles: true }));
    input.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
    );
    expect(fetch).toHaveBeenCalledTimes(1);
    expect(t.session.clearPrefill).toHaveBeenCalledTimes(1);
    t.tab.dispose();
  });

  it("swallows the Enter after a root already open is typed again", async () => {
    const t = setup();
    for (let i = 0; i < 4; ++i) await tick();
    t.tab.openResult(fixture()); // the newest run of its root
    t.session.clearPrefill.mockClear();
    const input = t.tab.element.querySelector<HTMLInputElement>(
      'input[placeholder="type a root id…"]',
    )!;
    const submits: string[] = [];
    const panel = document.createElement("div");
    document.body.appendChild(panel);
    panel.addEventListener("keydown", (e) => submits.push(e.key));
    input.focus();
    input.value = "720575941234567890";
    input.dispatchEvent(new Event("input", { bubbles: true }));
    // Same file: nothing is reopened and the armed site stays...
    expect(t.session.clearPrefill).not.toHaveBeenCalled();
    // ...so the Enter that follows must not reach the multicut tool.
    panel.dispatchEvent(
      new KeyboardEvent("keydown", {
        key: "Enter",
        bubbles: true,
        cancelable: true,
      }),
    );
    expect(submits).toEqual([]);
    t.tab.dispose();
  });

  describe("results made in this browser", () => {
    const local = (root: string, stamp: string) => ({
      ...JSON.parse(scrubNonFinite(SPLIT_FIXTURE_TEXT)),
      name: `browser_split_${root}_${stamp}.json`,
      root_id: root,
    });

    it("opens what the Twig Selector asked for, and lists them together", async () => {
      const { layer, session, tab, state } = setup();
      const a = local("720575941637445053", "20261202_100000");
      const b = local("720575941485361523", "20261202_100100");
      const store = layer.localSplitResults;
      store.add(a);
      store.add(b);
      store.pendingOpen = [b.name, a.name];
      store.changed.dispatch();
      await tick();
      await tick();
      expect(store.pendingOpen).toBeUndefined();
      expect(session.opened?.name).toBe(b.name);
      expect(session.opened?.dataset).toBe("brain_and_nerve_cord");
      expect(state.file).toBe(b.name);
      const select = Array.from(tab.element.querySelectorAll("select")).find(
        (s) => Array.from(s.options).some((o) => o.value === a.name),
      )!;
      expect(Array.from(select.options).map((o) => o.value)).toEqual([
        b.name,
        a.name,
      ]);
      session.clearPrefill.mockClear();
      select.value = a.name;
      select.dispatchEvent(new Event("change"));
      // The old file's armed site goes before anything else happens.
      expect(session.clearPrefill).toHaveBeenCalled();
      expect(session.cancelPendingArm).toHaveBeenCalled();
      await tick();
      expect(session.opened?.name).toBe(a.name);
    });

    it("never fetches one that a link names but this browser lacks", async () => {
      const name = "browser_split_720575941637445053_20261202_100000.json";
      const { session } = setup({ state: { file: name } });
      await tick();
      await tick();
      expect(session.opened).toBeUndefined();
      for (const [url] of vi.mocked(fetch).mock.calls)
        expect(String(url)).not.toContain("browser_split");
    });
  });
});
