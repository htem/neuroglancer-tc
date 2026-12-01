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
import type { SiteStatus } from "#src/layer/segmentation/twig_splitter_session.js";
import { TwigSplitterState } from "#src/layer/segmentation/twig_splitter_state.js";
import { TwigSplitterTab } from "#src/layer/segmentation/twig_splitter_tab.js";
import { NullarySignal } from "#src/util/signal.js";

const CATALOG = "https://example.org/twigcapture_banc/split/";
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

function setup(options: { refusal?: string; state?: object } = {}) {
  const verdicts = new Map<string, SplitDecision>();
  const statuses = new Map<string, Partial<SiteStatus>>();
  const session = {
    changed: new NullarySignal(),
    opened: undefined as SplitResult | undefined,
    rootsEpoch: 0,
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
    sweep: vi.fn(async () => true),
    neuronRoot: vi.fn((): string | undefined => undefined),
    proofreadMark: vi.fn(() => undefined),
    verdict: vi.fn((_src: string, site: string) => verdicts.get(site)),
    status: vi.fn(
      (_r: SplitResult, site: SplitSite): SiteStatus => ({
        verdict: verdicts.get(site.id),
        posting: false,
        separated: undefined,
        unrecorded: false,
        armed: false,
        ...statuses.get(site.id),
      }),
    ),
    arm: vi.fn(async () => "armed" as const),
    split: vi.fn(async () => "armed" as const),
    recordVerdict: vi.fn(async () => true),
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

  it("a verdict button records and does not also arm or navigate", async () => {
    const t = setup();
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

  it("the Split button goes through the session, which never cuts", async () => {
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
          ".neuroglancer-twig-capture-controls button",
        ),
      ),
    ];
    const count = all().length;
    expect(count).toBe(5); // Split, Not a split, Unsure, Connect, reload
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

  it("offers only Record split on a site that is already cut", () => {
    const t = setup();
    const res = fixture();
    t.statuses.set(res.sites[0].id, { separated: { rootA: 1n, rootB: 2n } });
    t.tab.openResult(res);
    const [split, notASplit, unsure] = t.buttons(t.rows()[0]);
    expect(split.textContent).toBe("Record split");
    expect(split.disabled).toBe(false);
    expect(notASplit.disabled).toBe(true);
    expect(unsure.disabled).toBe(true);
    expect(t.rows()[0].textContent).toContain("already separated");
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
});
