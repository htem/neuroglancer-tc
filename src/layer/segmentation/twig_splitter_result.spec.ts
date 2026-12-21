/**
 * Twig Splitter result files: what the parser accepts, what it drops and
 * why, and how the list is filtered and ordered.
 *
 * The rejections matter more than the happy path. A site's points go into a
 * real multicut, so a site whose id was rounded on the way in, or whose two
 * sides share a supervoxel, must never reach a row.
 */
import { describe, expect, it } from "vitest";
import {
  SPLIT_FIXTURE_INDEX_TEXT,
  SPLIT_FIXTURE_NAME,
  SPLIT_FIXTURE_TEXT,
} from "#src/layer/segmentation/twig_splitter_fixture.js";
import type {
  SplitFilters,
  SplitSite,
} from "#src/layer/segmentation/twig_splitter_result.js";
import {
  filterAndSortSites,
  newestByRoot,
  newestForRoot,
  parseSplitResult,
  parseSplitResultObject,
  separated,
  separatedText,
  sideSynapses,
  smallerSide,
  smallerSideText,
  splitCatalogEntries,
} from "#src/layer/segmentation/twig_splitter_result.js";

const fixture = () => parseSplitResult(SPLIT_FIXTURE_NAME, SPLIT_FIXTURE_TEXT);

/** A minimal valid site, to break one field at a time. */
function rawSite(overrides: Record<string, unknown> = {}) {
  return {
    id: "1-2",
    score: 0.5,
    center_nm: [100, 200, 300],
    side_a: { point: { supervoxel_id: "1", coordinate_nm: [96, 200, 300] } },
    side_b: { point: { supervoxel_id: "2", coordinate_nm: [104, 200, 300] } },
    ...overrides,
  };
}

function parseSites(sites: unknown[]) {
  return parseSplitResultObject("split_9_20261201_000000.json", {
    mode: "split",
    contract: 1,
    sites,
  });
}

describe("parseSplitResult: the fixture", () => {
  it("reads the header, keeping ids as strings", () => {
    const r = fixture();
    expect(r.name).toBe(SPLIT_FIXTURE_NAME);
    expect(r.src).toBe("split_720575941234567890_20261201_101500");
    expect(r.contract).toBe(1);
    expect(r.dataset).toBe("brain_and_nerve_cord");
    expect(r.root_id).toBe("720575941234567890");
    expect(r.requested_root_id).toBe("720575941234567001");
    expect(r.root_was_resolved).toBe(true);
    expect(r.score_kind).toBe("stage_c");
    expect(r.models?.stage_c?.name).toBe("split_pilot_ep4");
    expect(r.models?.stage_b).toBeNull();
    expect(r.counts?.l2_nodes).toBe(1840);
    expect(r.benchmark?.total_seconds).toBe(212.4);
    expect(r.sites).toHaveLength(4);
    expect(r.dropped).toEqual({ count: 0, reasons: [] });
  });

  it("keeps header and site fields it does not know", () => {
    const r = fixture();
    expect(r.extra).toEqual({ writer_version: "0.1-fixture" });
    expect(r.sites[0].extra).toEqual({ ctr_voxels: [51234, 20111, 3050] });
  });

  it("reads a site: sides, points and extra points", () => {
    const s = fixture().sites[0];
    expect(s.id).toBe("76561197960265728-76561197960265999");
    expect(s.score).toBe(0.93);
    expect(s.center_nm).toEqual([409872, 160888, 137250]);
    expect(s.side_a.point).toEqual({
      supervoxel_id: "76561197960265728",
      coordinate_nm: [409840, 160880, 137227.5],
    });
    expect(s.side_a.extra_points.map((p) => p.supervoxel_id)).toEqual([
      "76561197960265730",
      "76561197960265731",
    ]);
    expect(s.side_b.extra_points).toHaveLength(1);
    expect(s.side_a.supervoxel_ids_truncated).toBe(true);
    expect(s.side_b.supervoxel_ids).toEqual([]);
    expect(s.stages).toEqual({ a: 0.71, b: null, c: 0.93 });
    expect(s.p_merge_orders).toEqual([0.05, 0.09]);
    expect(s.l2_id).toBe("160032475051786497");
    expect(s.flags).toEqual({ undo_like: false, two_nuclei: null });
    expect(s.index).toBe(0);
  });

  it("reads bare NaN and Infinity as null, and leaves absent fields null", () => {
    const [, second, third] = fixture().sites;
    expect(second.cut.mean_affinity).toBeNull();
    expect(second.cut.flat_frac).toBe(0.31);
    expect(third.gen_score).toBeNull();
    expect(third.score).toBeNull();
    expect(third.side_a.n_l2).toBeNull();
    expect(third.l2_id).toBeNull();
    expect(third.p_merge_orders).toBeNull();
    expect(fixture().sites[3].flags).toEqual({});
  });

  it("does not scrub NaN inside a string", () => {
    const r = parseSplitResult(
      "split_9_20261201_000000.json",
      '{"mode":"split","contract":1,"note":"x: NaN, Infinity","sites":[],' +
        '"params":{"a":NaN,"b":[NaN,-Infinity]}}',
    );
    expect(r.extra.note).toBe("x: NaN, Infinity");
    expect(r.params).toEqual({ a: null, b: [null, null] });
  });
});

describe("parseSplitResult: what is not a split result", () => {
  it("rejects a file of another mode, or with none", () => {
    expect(() =>
      parseSplitResultObject("a.json", { mode: "merge", sites: [] }),
    ).toThrow(/not a split result/);
    expect(() => parseSplitResultObject("a.json", { sites: [] })).toThrow(
      /not a split result/,
    );
    // A merge result file, which has candidates and no mode.
    expect(() =>
      parseSplitResultObject("1_20261201_000000.json", {
        root_id: "1",
        candidates: [],
      }),
    ).toThrow(/not a split result/);
  });

  it("rejects a split file without a sites array", () => {
    expect(() => parseSplitResultObject("a.json", { mode: "split" })).toThrow(
      /no "sites" array/,
    );
    expect(() =>
      parseSplitResultObject("a.json", { mode: "split", sites: {} }),
    ).toThrow(/no "sites" array/);
  });

  it("rejects a contract newer than it knows", () => {
    expect(() =>
      parseSplitResultObject("a.json", {
        mode: "split",
        contract: 2,
        sites: [],
      }),
    ).toThrow(/newer/);
  });

  it("rejects junk without crashing on it", () => {
    for (const junk of [null, undefined, 3, "split", []]) {
      expect(() => parseSplitResultObject("a.json", junk)).toThrow();
    }
  });

  it("accepts an empty sites array", () => {
    expect(parseSites([]).sites).toEqual([]);
  });
});

describe("parseSplitResult: sites that are dropped and counted", () => {
  const dropped = (site: unknown) => {
    const r = parseSites([rawSite(), site]);
    expect(r.sites.map((s) => s.id)).toEqual(["1-2"]);
    expect(r.dropped.count).toBe(1);
    return r.dropped.reasons[0];
  };

  it("keeps the minimal valid site", () => {
    const r = parseSites([rawSite()]);
    expect(r.sites).toHaveLength(1);
    expect(r.dropped.count).toBe(0);
  });

  it("drops a site with no id, a numeric id or a malformed id", () => {
    expect(dropped(rawSite({ id: undefined }))).toMatch(/id/);
    // 76561197960265728 as a JSON number is already another integer.
    expect(dropped(rawSite({ id: 76561197960265730 }))).toMatch(/number/);
    expect(dropped(rawSite({ id: "a;b" }))).toMatch(/id/);
    expect(dropped(rawSite({ id: "a=b" }))).toMatch(/id/);
    expect(dropped(rawSite({ id: "x".repeat(81) }))).toMatch(/id/);
  });

  it("drops a site with no score key, but keeps a null score", () => {
    const { score: _score, ...noScore } = rawSite({ id: "3-4" });
    expect(dropped(noScore)).toMatch(/no score/);
    const r = parseSites([rawSite({ score: null })]);
    expect(r.sites[0].score).toBeNull();
  });

  it("drops a site with no centre", () => {
    expect(dropped(rawSite({ id: "3-4", center_nm: undefined }))).toMatch(
      /center_nm/,
    );
    expect(dropped(rawSite({ id: "3-4", center_nm: [1, 2] }))).toMatch(
      /center_nm/,
    );
    expect(dropped(rawSite({ id: "3-4", center_nm: [1, null, 3] }))).toMatch(
      /center_nm/,
    );
  });

  it("drops a site missing a side or a side's point", () => {
    expect(dropped(rawSite({ id: "3-4", side_b: undefined }))).toMatch(
      /side_b/,
    );
    expect(dropped(rawSite({ id: "3-4", side_a: { point: null } }))).toMatch(
      /side_a/,
    );
    expect(
      dropped(
        rawSite({
          id: "3-4",
          side_a: { point: { supervoxel_id: "1", coordinate_nm: [1, 2] } },
        }),
      ),
    ).toMatch(/coordinate/);
  });

  it("drops a site whose supervoxel id is a number", () => {
    expect(
      dropped(
        rawSite({
          id: "3-4",
          side_a: {
            point: {
              supervoxel_id: 76561197960265730,
              coordinate_nm: [1, 2, 3],
            },
          },
        }),
      ),
    ).toMatch(/number/);
  });

  it("drops a site with a supervoxel on both sides", () => {
    expect(
      dropped(
        rawSite({
          id: "3-4",
          side_b: { point: { supervoxel_id: "1", coordinate_nm: [1, 2, 3] } },
        }),
      ),
    ).toMatch(/both sides/);
    // ...including through an extra point.
    expect(
      dropped(
        rawSite({
          id: "3-4",
          side_b: {
            point: { supervoxel_id: "2", coordinate_nm: [1, 2, 3] },
            extra_points: [{ supervoxel_id: "1", coordinate_nm: [1, 2, 3] }],
          },
        }),
      ),
    ).toMatch(/both sides/);
  });

  it("drops the second site of a repeated id", () => {
    expect(dropped(rawSite())).toMatch(/twice/);
  });

  it("keeps at most a few reasons however many sites are dropped", () => {
    const r = parseSites(Array.from({ length: 30 }, () => ({ id: 1 })));
    expect(r.dropped.count).toBe(30);
    expect(r.dropped.reasons.length).toBeLessThanOrEqual(5);
  });
});

describe("parseSplitResult: extra points", () => {
  const extras = (list: unknown) =>
    parseSites([
      rawSite({
        side_a: {
          point: { supervoxel_id: "1", coordinate_nm: [1, 2, 3] },
          extra_points: list,
        },
      }),
    ]).sites[0].side_a.extra_points;

  it("uses at most 8", () => {
    const many = Array.from({ length: 12 }, (_, i) => ({
      supervoxel_id: String(100 + i),
      coordinate_nm: [i, i, i],
    }));
    expect(extras(many)).toHaveLength(8);
  });

  it("leaves out a repeated or malformed one without losing the site", () => {
    expect(
      extras([
        { supervoxel_id: "1", coordinate_nm: [1, 2, 3] }, // the side's own
        { supervoxel_id: "5", coordinate_nm: [1, 2, 3] },
        { supervoxel_id: "5", coordinate_nm: [4, 5, 6] }, // repeated
        { supervoxel_id: 6, coordinate_nm: [1, 2, 3] }, // numeric id
        { supervoxel_id: "7" }, // no coordinate
        "junk",
      ]).map((p) => p.supervoxel_id),
    ).toEqual(["5"]);
    expect(extras("junk")).toEqual([]);
  });
});

describe("splitCatalogEntries", () => {
  const index = JSON.parse(SPLIT_FIXTURE_INDEX_TEXT);

  it("keeps split entries and drops entries of another mode", () => {
    const entries = splitCatalogEntries(index.results);
    expect(entries.map((e) => e.file)).toEqual([
      "split_720575941234567890_20261201_101500.json",
      "split_720575941234567890_20261130_090000.json",
    ]);
    expect(entries[0].site_count).toBe(4);
    expect(entries[0].max_score).toBe(0.93);
    expect(entries[1].max_score).toBeNull();
  });

  it("drops entries with a numeric root or an unsafe file name", () => {
    expect(
      splitCatalogEntries([
        { mode: "split", file: "split_1_20261201_000000.json", root_id: 1 },
        { mode: "split", file: "../x.json", root_id: "1" },
        { mode: "split", file: "a=b.json", root_id: "1" },
        { mode: "split", file: "x.txt", root_id: "1" },
        { mode: "split", root_id: "1" },
        null,
        "junk",
      ]),
    ).toEqual([]);
  });

  it("opens the newest run of a root", () => {
    const entries = splitCatalogEntries(index.results);
    expect(newestForRoot(entries, "720575941234567890")?.file).toBe(
      "split_720575941234567890_20261201_101500.json",
    );
    expect(
      newestForRoot([...entries].reverse(), "720575941234567890")?.file,
    ).toBe("split_720575941234567890_20261201_101500.json");
    expect(newestForRoot(entries, "1")).toBeUndefined();
  });

  it("finds the newest run of every root in one pass, as newestForRoot does", () => {
    // Several roots, runs in no order, ties and missing timestamps.
    const entries = splitCatalogEntries(
      [
        ["7", "2026-12-01T10:00:00"],
        ["5", "2026-11-30T09:00:00"],
        ["7", "2026-12-02T08:00:00"],
        ["5", undefined],
        ["9", undefined],
        ["7", "2026-12-02T08:00:00"], // a tie: the first listed wins
        ["9", undefined],
        ["5", "2026-11-29T09:00:00"],
      ].map(([root, timestamp], i) => ({
        file: `split_${root}_2026120${i}_000000.json`,
        mode: "split",
        root_id: root,
        ...(timestamp ? { timestamp } : {}),
      })),
    );
    expect(entries).toHaveLength(8);
    const newest = newestByRoot(entries);
    expect([...newest.keys()]).toEqual(["7", "5", "9"]); // first seen
    for (const root of ["7", "5", "9"]) {
      expect(newest.get(root)).toBe(newestForRoot(entries, root));
    }
    expect(newest.get("7")?.file).toBe("split_7_20261202_000000.json");
    expect(newest.get("9")?.file).toBe("split_9_20261204_000000.json");
    expect(newestByRoot([]).size).toBe(0);
  });
});

describe("smaller side", () => {
  const sites = fixture().sites;

  it("follows the file's own call when it makes one", () => {
    expect(smallerSide(sites[1])).toBe(sites[1].side_a);
    expect(smallerSideText(sites[1])).toBe("912 L2");
  });

  it("otherwise takes the side with less volume, and says in window", () => {
    expect(smallerSide(sites[0])).toBe(sites[0].side_b);
    expect(smallerSideText(sites[0])).toBe("0.21 µm³ in window");
  });

  it("says nothing when nothing is known", () => {
    const bare = parseSites([rawSite()]).sites[0];
    expect(smallerSide(bare)).toBeUndefined();
    expect(smallerSideText(bare)).toBe("");
  });
});

describe("filterAndSortSites", () => {
  const sites = fixture().sites;
  const [high, mid, unscored, low] = sites;
  const base: SplitFilters = { minScore: 0, review: "any", sortKey: "score" };
  const verdicts = new Map<SplitSite, string>([
    [high, "split_executed"],
    [low, "split_rejected"],
  ]);
  const verdictOf = (s: SplitSite) => verdicts.get(s);
  const ids = (rows: SplitSite[]) => rows.map((s) => sites.indexOf(s));

  it("sorts by score, best first, null scores last", () => {
    expect(filterAndSortSites(sites, base, true, verdictOf)).toEqual([
      high,
      mid,
      low,
      unscored,
    ]);
  });

  it("does not reorder its input", () => {
    const before = [...sites];
    filterAndSortSites(sites, base, true, verdictOf);
    expect(sites).toEqual(before);
  });

  it("applies the minimum score; a null score passes only at 0", () => {
    expect(
      ids(
        filterAndSortSites(sites, { ...base, minScore: 0.5 }, true, verdictOf),
      ),
    ).toEqual([0, 1]);
    expect(
      ids(filterAndSortSites(sites, { ...base, minScore: 0 }, true, verdictOf)),
    ).toContain(2);
  });

  it("filters on review state", () => {
    const run = (review: SplitFilters["review"]) =>
      ids(filterAndSortSites(sites, { ...base, review }, true, verdictOf));
    expect(run("none")).toEqual([1, 2]);
    expect(run("done")).toEqual([0, 3]);
    expect(run("split_executed")).toEqual([0]);
    expect(run("split_rejected")).toEqual([3]);
    expect(run("split_unsure")).toEqual([]);
    expect(run("any")).toEqual([0, 1, 3, 2]);
  });

  it("skips the review filter when decisions are not allowed", () => {
    for (const review of ["none", "done", "split_unsure"] as const) {
      expect(
        filterAndSortSites(sites, { ...base, review }, false, verdictOf),
      ).toHaveLength(4);
    }
  });

  it("sorts by the smaller side, larger first, L2 counts above volumes", () => {
    expect(
      ids(
        filterAndSortSites(
          sites,
          { ...base, sortKey: "size" },
          true,
          verdictOf,
        ),
      ),
    ).toEqual([1, 3, 0, 2]);
  });

  it("keeps file order when asked", () => {
    expect(
      ids(
        filterAndSortSites(
          sites,
          { ...base, sortKey: "file" },
          true,
          verdictOf,
        ),
      ),
    ).toEqual([0, 1, 2, 3]);
  });
});

describe("what a cut separates: size and synapses", () => {
  const side = (sv: string, extra: Record<string, unknown>) => ({
    point: { supervoxel_id: sv, coordinate_nm: [1, 2, 3] },
    ...extra,
  });
  const site = (
    id: string,
    a: Record<string, unknown>,
    b: Record<string, unknown>,
    score = 0.5,
  ) => rawSite({ id, score, side_a: side("1", a), side_b: side("2", b) });
  const r = parseSites([
    // smaller side b: 10 L2, 3 + 4 synapses
    site(
      "1-2",
      { n_l2: 500, n_pre: 90, n_post: 300 },
      { n_l2: 10, n_pre: 3, n_post: 4 },
    ),
    // smaller side a: 40 L2, 50 synapses (post only)
    site("3-4", { n_l2: 40, n_post: 50 }, { n_l2: 900, n_pre: 1 }),
    // an older result: no synapse counts
    site("5-6", { n_l2: 200 }, { n_l2: 900 }),
  ]);
  const [small, mid, old] = r.sites;

  it("reads n_pre and n_post per side, null when absent", () => {
    expect(small.side_b.n_pre).toBe(3);
    expect(small.side_b.n_post).toBe(4);
    expect(old.side_a.n_pre).toBeNull();
    expect(old.side_a.n_post).toBeNull();
  });

  it("sums a side's synapses; null only when neither was counted", () => {
    expect(sideSynapses(small.side_b)).toBe(7);
    expect(sideSynapses(mid.side_a)).toBe(50);
    expect(sideSynapses(old.side_a)).toBeNull();
  });

  it("measures the smaller side", () => {
    expect(separated(small)).toEqual({ l2: 10, syn: 7 });
    expect(separated(mid)).toEqual({ l2: 40, syn: 50 });
    expect(separated(old)).toEqual({ l2: 200, syn: null });
  });

  it("writes size then synapses, and size alone for an older result", () => {
    expect(separatedText(small)).toBe("10 L2 · 7 syn");
    expect(separatedText(old)).toBe("200 L2");
  });

  const base: SplitFilters = { minScore: 0, review: "any", sortKey: "score" };
  const run = (f: Partial<SplitFilters>) =>
    filterAndSortSites(r.sites, { ...base, ...f }, true, () => undefined).map(
      (s) => s.id,
    );

  it("sorts by synapses cut off, most first, uncounted last", () => {
    expect(run({ sortKey: "synapses" })).toEqual(["3-4", "1-2", "5-6"]);
  });

  it("sorts by size of the smaller side", () => {
    expect(run({ sortKey: "size" })).toEqual(["5-6", "3-4", "1-2"]);
  });

  it("filters on a range of the separated piece's size", () => {
    expect(run({ l2Min: 20 })).toEqual(["3-4", "5-6"]);
    expect(run({ l2Max: 50 })).toEqual(["1-2", "3-4"]);
    expect(run({ l2Min: 20, l2Max: 50 })).toEqual(["3-4"]);
  });

  it("filters on synapses; an uncounted site fails a minimum only", () => {
    expect(run({ synMin: 10 })).toEqual(["3-4"]);
    expect(run({ synMax: 10 })).toEqual(["1-2", "5-6"]);
  });

  it("with no ranges, filters nothing out", () => {
    expect(
      run({ l2Min: null, l2Max: null, synMin: null, synMax: null }),
    ).toHaveLength(3);
  });
});
