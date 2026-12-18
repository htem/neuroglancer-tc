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
  optionRuling,
  siteReviewed,
  swapDecisionOf,
  swapKey,
} from "#src/layer/segmentation/twig_swap_decisions.js";
import { siteSummary } from "#src/layer/segmentation/twig_swap_pane.js";
import {
  SITE_FIELD_3D_MAX_NM,
  SITE_FIELD_3D_MIN_NM,
  markAnnotations,
  offcut,
  offcutOf,
  optionLabels,
  parseSwapResult,
  shortSwapId,
  siteField3d,
  swapCatalogEntries,
  swapMarks,
  zoomFor,
} from "#src/layer/segmentation/twig_swap_result.js";
import { TwigSwapSession } from "#src/layer/segmentation/twig_swap_session.js";
import {
  SWAP_PIECE_LAYER,
  SwapView,
  swapPieceSpec,
} from "#src/layer/segmentation/twig_swap_view.js";
import { WatchableValue } from "#src/trackable_value.js";
import { Uint64Map } from "#src/uint64_map.js";
import { NullarySignal } from "#src/util/signal.js";

const EXAMPLE = path.resolve(
  import.meta.dirname,
  "../../../testdata/twig_swap",
);
const NAME = "swap_brain_and_nerve_cord_20261203.json";
const OTHER = "swap_brain_and_nerve_cord_20261202.json";
const TEXT = readFileSync(path.join(EXAMPLE, NAME), "utf8");
/** Contract 2: sites with several options. */
const NAME2 = "swap_brain_and_nerve_cord_20261205.json";
const TEXT2 = readFileSync(path.join(EXAMPLE, NAME2), "utf8");
const SRC2 = NAME2.replace(".json", "");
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
/** A pick of the one option of the first site, as written now. */
const CHOICE_TAG2 =
  `src=${SRC};site=${IDS[0]};kind=swap;opt=1;opt_kind=swap;cut=1` +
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
    // One option per site, the swap.
    expect(r.sites.map((s) => optionLabels(s))).toEqual([
      ["Cut magenta off blue, then join"],
      ["Cut orange off green, then join"],
      ["Cut orange off green, then join"],
    ]);
    expect(r.dropped.count).toBe(0);
    const s = r.sites[0];
    // Above 2^53, where a JS number would be another id.
    expect(String(Number(s.object_1))).not.toBe(s.object_1);
    expect(s.object_1).toBe("720575941234567891");
    const o = s.options[0];
    expect(o.id).toBe("1");
    expect(o.join?.point_1.supervoxel_id).toBe("76561197960265729");
    expect(s.anchor_1?.supervoxel_id).toBe("76561197960265729");
    expect(s.anchor_2?.supervoxel_id).toBe("76561197960265739");
    expect(o.cuts).toEqual([
      {
        object: 1,
        keep: {
          nm: [409872, 161208, 137250],
          supervoxel_id: "76561197960265730",
        },
        off: {
          nm: [409872, 161288, 137295],
          supervoxel_id: "76561197960265731",
        },
        offSupervoxels: ["76561197960265731"],
      },
    ]);
  });

  it.each([
    ["another mode", (d: Json) => (d.mode = "split")],
    ["another contract", (d: Json) => (d.contract = 3)],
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
    const marks = swapMarks(parseSwapResult(NAME, TEXT).sites[0].options[0]);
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

  it("reads contract 2: options in the file's order, labelled by what they do", () => {
    const r = parseSwapResult(NAME2, TEXT2);
    expect(r.dropped.count).toBe(0);
    const [s, t] = r.sites;
    expect(s.options.map((o) => o.id)).toEqual([
      "k3",
      "q7",
      "a1",
      "m2",
      "z9",
      "b5",
    ]);
    expect(optionLabels(s)).toEqual([
      "Cut orange off green, then join",
      "Join blue and green",
      "Cut magenta off blue and orange off green, then join",
      "Cut magenta off blue",
      "Cut magenta off blue, then join (a)",
      "Cut magenta off blue, then join (b)",
    ]);
    expect(s.options[3].join).toBeUndefined();
    // Every supervoxel taken off, once, in the file's order.
    expect(offcut(s.options[2])).toEqual([
      "76561197960295731",
      "76561197960295732",
      "76561197960295741",
    ]);
    expect(offcut(s.options[1])).toEqual([]);
    expect(offcut(undefined)).toEqual([]);
    expect(swapMarks(s.options[3])).toEqual({
      join: [],
      cuts: [{ keep: [409872, 161208, 137250], off: [409872, 161288, 137295] }],
    });
    // A site whose only option is a cut on object 2: no point on object 1.
    expect(t.anchor_1).toBeUndefined();
    expect(t.anchor_2?.supervoxel_id).toBe("76561197960305740");
  });

  it.each<[string, (s: Json) => void, RegExp]>([
    ["no options", (s) => (s.options = []), /no options/],
    ["an unknown kind", (s) => (s.options[0].kind = "glue"), /kind/],
    [
      "a merge with a cut",
      (s) => s.options[1].cuts.push(s.options[0].cuts[0]),
      /fit "merge"/,
    ],
    [
      "a split with a join",
      (s) => (s.options[3].join = s.options[0].join),
      /split with a join/,
    ],
    [
      "a swap without a join",
      (s) => (s.options[0].join = null),
      /join point 1/,
    ],
    [
      "a one-sided cut called two-sided",
      (s) => s.options[2].cuts.pop(),
      /fit "swap_two_sided"/,
    ],
    ["an option id twice", (s) => (s.options[1].id = "k3"), /used twice/],
    ["a bad option id", (s) => (s.options[1].id = "a;b"), /malformed/],
    [
      "a numeric offcut id",
      (s) => (s.options[0].cuts[0].off_supervoxel_ids = [7]),
      /number/,
    ],
  ])("drops a contract 2 site with %s", (_what, edit, reason) => {
    const d = JSON.parse(TEXT2);
    edit(d.sites[0]);
    const r = parseSwapResult(NAME2, JSON.stringify(d));
    expect(r.sites.map((x) => x.id)).toEqual(["c2site02"]);
    expect(r.dropped.reasons[0]).toMatch(reason);
  });

  it("takes a twig dataset key for its datastack", () => {
    const of = (dataset: string) =>
      parseSwapResult(
        NAME,
        file((d) => (d.dataset = dataset)),
      ).dataset;
    expect(of("banc")).toBe("brain_and_nerve_cord");
    expect(of("crantb")).toBe("kronauer_ant");
    expect(of("aedes")).toBe("wclee_aedes_brain");
    expect(of("brain_and_nerve_cord")).toBe("brain_and_nerve_cord");
    expect(of("other")).toBe("other");
  });

  it("frames a site: 2.5 um in 2D, every point in 3D within bounds", () => {
    const s = parseSwapResult(NAME2, TEXT2).sites[0];
    // The farthest point is about 400 nm from the centre: the minimum.
    expect(siteField3d(s)).toBe(SITE_FIELD_3D_MIN_NM);
    const far = {
      ...s,
      center_nm: [409872, 160888, 117250] as [number, number, number],
    };
    expect(siteField3d(far)).toBe(SITE_FIELD_3D_MAX_NM);
    const mid = {
      ...s,
      center_nm: [409872, 162888, 137250] as [number, number, number],
    };
    expect(siteField3d(mid, s.options[1])).toBeCloseTo(
      3 * Math.hypot(64, 2000),
    );
    // 8 nm canonical voxels, a 500 x 400 px panel.
    const z = zoomFor(2500, 8e-9, { width: 500, height: 400 })!;
    expect(z.crossSection * 400 * 8).toBeCloseTo(2500);
    expect(z.projection * 8).toBeCloseTo(2500);
    // Narrower than tall: the width holds the field.
    const tall = zoomFor(2500, 8e-9, { width: 200, height: 400 })!;
    expect(tall.crossSection * 200 * 8).toBeCloseTo(2500);
    expect((tall.projection * 8 * 200) / 400).toBeCloseTo(2500);
    expect(zoomFor(2500, 8e-9, { width: 0, height: 400 })).toBeUndefined();
  });

  it("the piece layer is the watershed with the piece's supervoxels only", () => {
    const url =
      "precomputed://gs://zetta_lee_fly_cns_001_segmentation/v1_sharded";
    const spec = swapPieceSpec(url, ["76561197960295731"]);
    expect(spec).toMatchObject({
      type: "segmentation",
      source: { url, subsources: { mesh: false } },
      segments: ["76561197960295731"],
      ignoreNullVisibleSet: false,
    });
    expect(JSON.stringify(spec)).not.toMatch(/graphene|middleauth/);
    expect(SWAP_PIECE_LAYER).toBe("swap piece");
  });

  it("the view colours two objects, puts colours back, restores the null set", () => {
    const colors = new Uint64Map();
    colors.set(5n, 77n);
    const ignore = { value: true };
    const layer = {
      dataSources: [{ spec: { url: "precomputed://gs://x" } }],
      displayState: {
        segmentStatedColors: { value: colors },
        ignoreNullVisibleSet: ignore,
      },
    } as unknown as SegmentationUserLayer;
    const keys = () =>
      [...colors].map(([k]) => k).sort((a, b) => Number(a - b));
    const view = new SwapView(layer);
    view.colorObjects(1n, 2n);
    expect(keys()).toEqual([1n, 2n, 5n]);
    expect(colors.get(1n)).not.toBe(colors.get(2n));
    view.colorObjects(3n, undefined);
    expect(keys()).toEqual([3n, 5n]);
    view.hideUnselected(true);
    view.hideUnselected(true);
    expect(ignore.value).toBe(false);
    view.hideUnselected(false);
    expect(ignore.value).toBe(true);
    // No twig dataset: no watershed to show a piece on.
    view.colorObjects(1n, 2n, true);
    expect(colors.get(1n)).toBe(colors.get(2n));
    expect(view.showPieces({ off1: ["1"], off2: [] })).toBe(false);
    expect(view.showPieces({ off1: [], off2: [] })).toBe(true);
    view.clear();
    expect(keys()).toEqual([5n]);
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
  it("an option stands as its latest ruling, or a later one on the site", () => {
    const s = parseSwapResult(NAME2, TEXT2).sites[0];
    const at = (id: number, tag: string, opt?: string) => ({
      id,
      tag,
      created: new Date(Date.UTC(2026, 11, 6, 0, 0, id)).toISOString(),
      tag2:
        `src=${SRC2};site=${s.id};kind=swap` +
        (opt === undefined ? "" : `;opt=${opt};opt_kind=swap`) +
        ";obj1=1;obj2=2",
    });
    const of = (rows: object[], opt: string) =>
      optionRuling(foldSwapRows(rows), SRC2, s.id, opt);
    // Leave as is, then one option ruled right after it.
    const rows = [at(1, "swap_leave"), at(2, "swap_choice", "q7")];
    expect(of(rows, "q7")).toBe("right");
    expect(of(rows, "k3")).toBe("wrong");
    expect(siteReviewed(foldSwapRows(rows), SRC2, s)).toBe(true);
    // An option ruled twice: the latest stands; the site is not done.
    const two = [at(1, "swap_choice", "k3"), at(2, "swap_opt_unsure", "k3")];
    expect(of(two, "k3")).toBe("unsure");
    expect(of(two, "q7")).toBeUndefined();
    expect(siteReviewed(foldSwapRows(two), SRC2, s)).toBe(false);
    // A site verdict after the option's ruling stands over it.
    expect(of([at(1, "swap_choice", "k3"), at(2, "swap_unsure")], "k3")).toBe(
      "unsure",
    );
  });

  const site = () => parseSwapResult(NAME, TEXT).sites[0];

  it("records the roots shown, and the file's only when they differ", () => {
    const s = site();
    const pick = { tag: "swap_choice", option: s.options[0] } as const;
    const same = { obj1: s.object_1, obj2: s.object_2 };
    expect(buildSwapTag2(SRC, s, pick, same)).toBe(
      `src=${SRC};site=${IDS[0]};kind=swap;opt=1;opt_kind=swap;cut=1` +
        ";keep=76561197960265730;off=76561197960265731" +
        ";obj1=720575941234567891;obj2=720575941234567893",
    );
    // One differs: both of the file's are written.
    const moved = { ...same, obj2: "18446744073709551614" };
    expect(buildSwapTag2(SRC, s, { tag: "swap_leave" }, moved)).toBe(
      `src=${SRC};site=${IDS[0]};kind=swap` +
        ";obj1=720575941234567891;obj2=18446744073709551614" +
        ";file1=720575941234567891;file2=720575941234567893",
    );
    expect(() => buildSwapTag2(SRC, s, pick, { ...same, obj1: "" })).toThrow();
  });

  it("names the option picked, its kind and its cuts; a merge has none", () => {
    const s = parseSwapResult(NAME2, TEXT2).sites[0];
    const shown = { obj1: s.object_1, obj2: s.object_2 };
    const tag2 = (id: string) =>
      buildSwapTag2(
        SRC2,
        s,
        { tag: "swap_choice", option: s.options.find((o) => o.id === id)! },
        shown,
      );
    expect(tag2("q7")).toBe(
      `src=${SRC2};site=c2site01;kind=swap;opt=q7;opt_kind=merge` +
        ";obj1=720575941234567901;obj2=720575941234567903",
    );
    expect(tag2("a1")).toContain(
      ";opt=a1;opt_kind=swap_two_sided;cut=1,2" +
        ";keep=76561197960295730,76561197960295740" +
        ";off=76561197960295731,76561197960295741;",
    );
    expect(tag2("m2")).toContain(";opt=m2;opt_kind=split;cut=1;");
    const row = swapDecisionOf({ id: 1, tag: "swap_choice", tag2: tag2("a1") });
    expect(row).toMatchObject({ site: "c2site01", option: "a1" });
    // A site stands as its options counted, or as its site verdict.
    expect(siteSummary(undefined, ["right", "wrong", undefined])).toBe(
      "1 right, 1 wrong",
    );
    expect(siteSummary(row, ["right"])).toBe("1 right");
    expect(siteSummary({ ...row!, tag: "swap_other" }, ["wrong"])).toBe(
      "Something else",
    );
    expect(
      siteSummary({ ...row!, tag: "swap_unsure" }, ["right", "unsure"]),
    ).toBe("Unsure: 1 right, 1 unsure");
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
    const tag2 = buildSwapTag2(
      SRC,
      s,
      { tag: "swap_choice", option: s.options[0] },
      { obj1: s.object_1, obj2: s.object_2 },
    );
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
    const option = {
      ...s.options[0],
      id: long,
      kind: "swap_two_sided" as const,
      cuts: Array.from({ length: 3 }, (_, i) => ({
        object: (1 + (i % 2)) as 1 | 2,
        keep: { nm: [0, 0, 0] as [number, number, number], supervoxel_id: max },
        off: { nm: [0, 0, 0] as [number, number, number], supervoxel_id: max },
        offSupervoxels: [],
      })),
    };
    s.object_1 = max;
    s.object_2 = "18446744073709551614";
    const tag2 = buildSwapTag2(
      `swap_${"b".repeat(40)}_20261203_101500`,
      {
        ...s,
        id: long,
      },
      { tag: "swap_choice", option },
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
  for (const s of [
    ...parseSwapResult(NAME, TEXT).sites,
    ...parseSwapResult(NAME2, TEXT2).sites,
  ]) {
    if (s.anchor_1)
      roots.set(s.anchor_1.supervoxel_id, BigInt(s.object_1) + 1000n);
    if (s.anchor_2)
      roots.set(s.anchor_2.supervoxel_id, BigInt(s.object_2) + 1000n);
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
  const view = {
    colorObjects: vi.fn(),
    showPieces: vi.fn(
      (_p: { off1: string[]; off2: string[] }, _after?: boolean) => true,
    ),
    sections: vi.fn(),
    zoom: vi.fn(),
    hideUnselected: vi.fn(),
    clear: vi.fn(),
  };
  /** The supervoxels of the piece on screen. */
  const piece = () => {
    const p = view.showPieces.mock.calls.at(-1)?.[0];
    return p === undefined ? [] : [...new Set([...p.off1, ...p.off2])];
  };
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
  l.twigSwapSession = new Swap(layer, marks, notify, view);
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
    view,
    piece,
    options: (row: HTMLElement) =>
      Array.from(
        row.querySelectorAll<HTMLElement>(".neuroglancer-twig-swap-option"),
      ),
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
const opened2 = { state: { file: NAME2 } };
/** Serve the contract 2 file as well. */
const withBoth = () => {
  files.set(NAME2, TEXT2);
  files.set(
    "index.json",
    JSON.stringify({ results: [{ file: NAME2 }, { file: NAME }] }),
  );
};

describe("the swap list", () => {
  it("opens a file: the first site framed, both objects coloured, no piece yet", async () => {
    const w = world(opened);
    await settle();
    expect(w.rows()).toHaveLength(3);
    expect(w.marked()).toBe(0);
    // Today's roots of a supervoxel on each object.
    expect(w.shown).toEqual([720575941234568891n, 720575941234568893n]);
    expect(w.view.colorObjects).toHaveBeenLastCalledWith(
      720575941234568891n,
      720575941234568893n,
      false,
    );
    expect(w.view.sections).toHaveBeenLastCalledWith(true);
    expect(Array.from(w.position)).toEqual([102468, 40222, 3050]);
    expect(w.view.zoom).toHaveBeenLastCalledWith(2500, SITE_FIELD_3D_MIN_NM);
    expect(w.view.hideUnselected).toHaveBeenCalledWith(true);
    // The site as it is: no option, no points, no piece.
    expect(w.marks.draw).not.toHaveBeenCalled();
    expect(w.piece()).toEqual([]);
    expect(w.posted).toEqual([]);
    expect(w.getRoot).toHaveBeenCalledTimes(2);
    w.noEdits();
    w.tab.dispose();
  });

  it("opens the first file of the catalogue when the link names none", async () => {
    withBoth();
    const w = world();
    await settle();
    expect(w.state.file).toBe(NAME2);
    expect(w.rows()).toHaveLength(2);
    expect(w.marked()).toBe(0);
    w.tab.dispose();
  });

  it("the site on screen lists its options and the site's verdicts", async () => {
    withBoth();
    const w = world(opened2);
    await settle();
    const text = (e: Element) => e.textContent;
    const [first, second] = w.rows();
    expect(w.options(first).map((o) => o.firstChild!.textContent)).toEqual([
      "Cut orange off green, then join",
      "Join blue and green",
      "Cut magenta off blue and orange off green, then join",
      "Cut magenta off blue",
      "Cut magenta off blue, then join (a)",
      "Cut magenta off blue, then join (b)",
    ]);
    for (const o of w.options(first)) {
      expect(Array.from(o.querySelectorAll("button")).map(text)).toEqual([
        "✓",
        "✗",
        "?",
      ]);
    }
    const own = Array.from(first.querySelectorAll("button"))
      .filter((b) => !b.closest(".neuroglancer-twig-swap-option"))
      .map(text);
    expect(own).toEqual(["Leave as is", "Something else", "Unsure"]);
    // Another site: its row only.
    expect(w.options(second)).toEqual([]);
    expect(second.querySelectorAll("button")).toHaveLength(0);
    expect(Array.from(second.querySelectorAll("span")).map(text)).toEqual([
      "c2site02",
      "1 option",
    ]);
    w.tab.dispose();
  });

  it("an option shown: its points, its piece, the 3D framed on it", async () => {
    withBoth();
    const w = world(opened2);
    await settle();
    const s = parseSwapResult(NAME2, TEXT2).sites[0];
    w.options(w.rows()[0])[2].click();
    await settle();
    expect(w.session.shownOption).toBe("a1");
    expect(w.marks.draw).toHaveBeenLastCalledWith(swapMarks(s.options[2]));
    expect(w.piece()).toEqual(offcut(s.options[2]));
    expect(w.view.zoom).toHaveBeenLastCalledWith(
      2500,
      siteField3d(s, s.options[2]),
    );
    expect(
      w
        .options(w.rows()[0])
        .map((o) =>
          o.classList.contains("neuroglancer-twig-swap-option-shown"),
        ),
    ).toEqual([false, false, true, false, false, false]);
    // Each object's piece apart, in its own colour.
    expect(w.view.showPieces).toHaveBeenLastCalledWith(
      { off1: offcutOf(s.options[2], 1), off2: offcutOf(s.options[2], 2) },
      false,
    );
    // The result: one colour for the joined objects, the pieces grey.
    const box = w.tab.element.querySelector<HTMLInputElement>(
      ".neuroglancer-twig-capture-filters input[type=checkbox]",
    )!;
    box.checked = true;
    box.dispatchEvent(new Event("change"));
    expect(w.session.after).toBe(true);
    expect(w.view.colorObjects.mock.calls.at(-1)?.[2]).toBe(true);
    expect(w.view.showPieces.mock.calls.at(-1)?.[1]).toBe(true);
    box.checked = false;
    box.dispatchEvent(new Event("change"));
    expect(w.view.colorObjects.mock.calls.at(-1)?.[2]).toBe(false);
    // A merge takes nothing off.
    w.options(w.rows()[0])[1].click();
    await settle();
    expect(w.piece()).toEqual([]);
    expect(w.marks.draw.mock.calls.at(-1)![0].join).toHaveLength(2);
    // The row itself: the site as it is again.
    w.rows()[0].click();
    await settle();
    expect(w.session.shownOption).toBe("");
    expect(w.piece()).toEqual([]);
    expect(w.posted).toEqual([]);
    w.noEdits();
    w.tab.dispose();
  });

  it("a ruling on an option not shown shows it; the next press records it", async () => {
    withBoth();
    const w = world(opened2);
    await settle();
    const correct = (i: number) =>
      w.options(w.rows()[0])[i].querySelector("button")!;
    correct(3).click();
    await settle();
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.session.shownOption).toBe("m2");
    correct(3).click();
    await settle();
    expect(w.posted).toEqual([
      {
        pt: [409808, 160888, 137250],
        pt2: [409936, 160888, 137250],
        tag: "swap_choice",
        tag2:
          `src=${SRC2};site=c2site01;kind=swap;opt=m2;opt_kind=split;cut=1` +
          ";keep=76561197960295730;off=76561197960295731" +
          ";obj1=720575941234568901;obj2=720575941234568903" +
          ";file1=720575941234567901;file2=720575941234567903",
      },
    ]);
    // On to the site's next option still to rule.
    expect(w.state.site).toBe("c2site01");
    expect(w.session.shownOption).toBe("z9");
    // Each option ruled: the site is reviewed, and the next site shows.
    const wrong = (i: number) =>
      w.options(w.rows()[0])[i].querySelectorAll("button")[1];
    for (const id of ["z9", "b5", "k3", "q7", "a1"]) {
      expect(w.session.shownOption).toBe(id);
      const i = ["k3", "q7", "a1", "m2", "z9", "b5"].indexOf(id);
      wrong(i).click();
      await settle();
    }
    expect(w.posted.map((p) => p.tag)).toEqual([
      "swap_choice",
      ...Array(5).fill("swap_opt_wrong"),
    ]);
    expect(w.posted[1].tag2).toContain(";opt=z9;");
    expect(w.state.site).toBe("c2site02");
    w.tab.dispose();
  });

  it("the writer refuses an option that is not the one on screen", async () => {
    withBoth();
    const w = world(opened2);
    await settle();
    const r = parseSwapResult(NAME2, TEXT2);
    const [s] = r.sites;
    await w.session.show(r, s, s.options[0]);
    const pick = { tag: "swap_choice", option: s.options[1] } as const;
    expect(await w.session.record(r, s, pick)).toBe(false);
    expect(w.messages.join()).toContain("that option is not shown");
    expect(w.store.postRow).not.toHaveBeenCalled();
    w.tab.dispose();
  });

  it("a site with no point on one object takes the file's id for it", async () => {
    withBoth();
    const w = world(opened2);
    await settle();
    w.rows()[1].click();
    await settle();
    expect(w.shown).toEqual([720575941234567905n, 720575941234568907n]);
    w.tab.dispose();
  });

  it("each option shows its ruling; a later one stands over the site's", async () => {
    withBoth();
    const s = parseSwapResult(NAME2, TEXT2).sites[0];
    const shown = { obj1: s.object_1, obj2: s.object_2 };
    const tag2 = buildSwapTag2(
      SRC2,
      s,
      { tag: "swap_choice", option: s.options[4] },
      shown,
    );
    const w = world({
      state: { file: NAME2, review: "any" },
      rows: [
        swapRow(1, "swap_unsure", tag2.replace(/;opt=.*?;obj1/, ";obj1")),
        swapRow(2, "swap_choice", tag2),
      ],
    });
    await settle();
    const tags = w.rows()[0].querySelectorAll(".neuroglancer-twig-capture-tag");
    expect(tags[1]?.textContent).toBe("Unsure: 1 right, 5 unsure");
    const ruled = (o: Element) =>
      ["right", "wrong", "unsure"].find((r) =>
        o.classList.contains(`neuroglancer-twig-swap-option-${r}`),
      );
    expect(w.options(w.rows()[0]).map(ruled)).toEqual([
      "unsure",
      "unsure",
      "unsure",
      "unsure",
      "right",
      "unsure",
    ]);
    const on = w
      .options(w.rows()[0])[4]
      .querySelector(".neuroglancer-twig-swap-ruling-on");
    expect(on?.textContent).toBe("✓");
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
      IDS.map((id) => `site ${id}`),
    );
    w.tab.dispose();
  });

  it("writes exactly one row per press, ids as text, and goes on", async () => {
    const w = world(opened);
    await settle();
    expect(w.posted).toEqual([]);
    w.button(w.rows()[0], "Something else").click();
    await settle();
    expect(w.posted).toEqual([
      {
        pt: [409808, 160888, 137250],
        pt2: [409936, 160888, 137250],
        tag: "swap_other",
        tag2:
          `src=${SRC};site=${IDS[0]};kind=swap` +
          ";obj1=720575941234568891;obj2=720575941234568893" +
          ";file1=720575941234567891;file2=720575941234567893",
      },
    ]);
    expect(w.posted[0].tag2).not.toContain("cand=");
    // The row left the "not reviewed" list, and the next is on screen.
    expect(w.rows()).toHaveLength(2);
    expect(w.state.site).toBe(IDS[1]);
    expect(w.marked()).toBe(0);
    expect(w.shown).toEqual([720575941234568895n, 720575941234568897n]);
    w.button(w.rows()[0], "Leave as is").click();
    await settle();
    // An option: shown by the first press, recorded by the second.
    w.button(w.rows()[0], "✓").click();
    await settle();
    w.button(w.rows()[0], "✓").click();
    await settle();
    expect(w.posted.map((r) => r.tag)).toEqual([
      "swap_other",
      "swap_leave",
      "swap_choice",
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
    w.button(w.rows()[0], "Unsure").click();
    await settle();
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.messages.join()).toContain("could not look up the two objects");
    expect(w.state.site).toBe(IDS[0]);
    w.tab.dispose();
  });

  it("an edit since the site was shown: nothing written, the new roots shown", async () => {
    const w = world(opened);
    await settle();
    const r = parseSwapResult(NAME, TEXT);
    const [s] = r.sites;
    w.options(w.rows()[0])[0].click();
    await settle();
    w.roots.set(s.anchor_1!.supervoxel_id, BigInt(s.object_1));
    w.roots.set(s.anchor_2!.supervoxel_id, BigInt(s.object_2));
    w.button(w.rows()[0], "✓").click();
    await settle();
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.messages).toContain("the objects were edited since; look again.");
    expect(w.shown).toEqual([720575941234567891n, 720575941234567893n]);
    expect(w.state.site).toBe(IDS[0]);
    // The next press records what is now on screen, without the file's.
    w.button(w.rows()[0], "✓").click();
    await settle();
    expect(w.posted[0].tag2).toBe(
      `src=${SRC};site=${IDS[0]};kind=swap;opt=1;opt_kind=swap;cut=1` +
        ";keep=76561197960265730;off=76561197960265731" +
        ";obj1=720575941234567891;obj2=720575941234567893",
    );
    w.tab.dispose();
  });

  it("a press on a site not on screen shows it and writes nothing", async () => {
    const w = world(opened);
    await settle();
    w.button(w.rows()[0], "Unsure"); // the current site's buttons exist
    w.rows()[2].click();
    await settle();
    expect(w.state.site).toBe(IDS[2]);
    expect(w.shown).toEqual([720575941234568891n, 720575941234568899n]);
    // The session moved on underneath: a press shows the site again.
    const r = parseSwapResult(NAME, TEXT);
    await w.session.show(r, r.sites[0]);
    w.button(w.rows()[2], "Unsure").click();
    await settle();
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.session.shown).toBe(swapKey(SRC, IDS[2]));
    w.button(w.rows()[2], "Unsure").click();
    await settle();
    expect(w.posted.map((p) => p.tag2.split(";")[1])).toEqual([
      `site=${IDS[2]}`,
    ]);
    w.tab.dispose();
  });

  it("a site whose objects could not be selected is not recorded", async () => {
    const w = world();
    const r = parseSwapResult(NAME, TEXT);
    w.multicutState.focusSegment.value = 5n;
    await w.session.show(r, r.sites[0]);
    w.multicutState.focusSegment.value = undefined;
    expect(await w.session.record(r, r.sites[0], { tag: "swap_unsure" })).toBe(
      false,
    );
    expect(w.store.postRow).not.toHaveBeenCalled();
    expect(w.messages.join()).toContain("not shown");
    w.tab.dispose();
  });

  it("a verdict that was not saved stays on screen", async () => {
    const w = world(opened);
    await settle();
    w.store.postRow.mockRejectedValueOnce(new Error("no"));
    w.button(w.rows()[0], "Leave as is").click();
    await settle();
    expect(w.rows()).toHaveLength(3);
    expect(w.state.site).toBe(IDS[0]);
    expect(w.messages.join()).toContain("NOT saved");
    w.tab.dispose();
  });

  it("restores verdicts on a reload, the latest standing; old rows read", async () => {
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
    w.table.push(
      swapRow(3, "swap_choice", CHOICE_TAG2.replace(IDS[0], IDS[1])),
    );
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
    w.options(w.rows()[2])[0].click();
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
    w.button(w.rows()[3], "Unsure").click();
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
    // The first file opens by itself; it has no sites.
    expect(w.state.file).toBe(OTHER);
    expect(w.rows()).toHaveLength(0);
    const next = Array.from(w.tab.element.querySelectorAll("button")).find(
      (b) => b.textContent === "File ›",
    )!;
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
    expect(await w.session.record(r, r.sites[0], { tag: "swap_leave" })).toBe(
      false,
    );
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
    await w.session.show(r, r.sites[0], r.sites[0].options[0]);
    expect(w.shown).toEqual([]);
    expect(w.messages.join()).toContain("multicut is in progress");
    w.noEdits();
    w.tab.dispose();
  });

  it("a failed lookup leaves the view; one root is shown once", async () => {
    const w = world();
    const r = parseSwapResult(NAME, TEXT);
    const [s] = r.sites;
    w.shown.push(1n);
    w.roots.clear();
    await w.session.show(r, s);
    expect(w.shown).toEqual([1n]);
    w.roots.set(s.anchor_1!.supervoxel_id, 9n);
    w.roots.set(s.anchor_2!.supervoxel_id, 9n);
    await w.session.show(r, s);
    expect(w.shown).toEqual([9n]);
    w.tab.dispose();
  });

  it("a split list ignores swap rows; the swap view goes with the swap list", async () => {
    const same = `src=${SPLIT_SRC};site=${SPLIT_ID};kind=swap;cut=1;obj1=1;obj2=2`;
    const w = world({ ...opened, rows: [swapRow(1, "swap_correct", same)] });
    await settle();
    const split = parseSplitResult(SPLIT_FIXTURE_NAME, SPLIT_FIXTURE_TEXT);
    w.tab.openResult(split);
    await settle();
    expect(w.rows()).toHaveLength(4);
    expect(w.splitter.verdict(SPLIT_SRC, SPLIT_ID)).toBeUndefined();
    expect(w.tab.element.textContent).toContain("4 of 4 site(s)");
    // The points, the piece and the colours went with the swap list.
    expect(w.marks.clear).toHaveBeenCalled();
    expect(w.view.clear).toHaveBeenCalled();
    expect(w.view.hideUnselected).toHaveBeenLastCalledWith(false);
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
    const [s] = r.sites;
    await postSwapDecision(
      store,
      r.src,
      s,
      { tag: "swap_choice", option: s.options[0] },
      shown,
    );
    expect(post).toHaveBeenCalledTimes(1);
    expect(JSON.parse(post.mock.calls[0][1].body as string)).toEqual({
      annotations: [
        {
          pt: { position: [409808, 160888, 137250] },
          pt2: { position: [409936, 160888, 137250] },
          tag: "swap_choice",
          tag2: CHOICE_TAG2,
        },
      ],
    });
  });
});

describe("optionFocusNm", () => {
  const p = (x: number) => ({
    nm: [x, x, x] as [number, number, number],
    supervoxel_id: "1",
  });
  it("goes to the first piece cut off, else the join's middle", async () => {
    const { optionFocusNm } = await import(
      "#src/layer/segmentation/twig_swap_result.js"
    );
    const cut = {
      object: 1 as const,
      keep: p(1),
      off: p(5),
      offSupervoxels: [],
    };
    expect(
      optionFocusNm({
        id: "a",
        kind: "swap",
        join: { point_1: p(0), point_2: p(2) },
        cuts: [cut],
      }),
    ).toEqual([5, 5, 5]);
    expect(
      optionFocusNm({
        id: "b",
        kind: "merge",
        join: { point_1: p(0), point_2: p(2) },
        cuts: [],
      }),
    ).toEqual([1, 1, 1]);
    expect(optionFocusNm({ id: "c", kind: "split", cuts: [] })).toBeUndefined();
  });
});
