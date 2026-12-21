/**
 * The shared catalog reader. What matters is that the two panes cannot read
 * each other's files: merge and split results have different name shapes
 * and neither pattern accepts the other.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  MERGE_RESULT_FILE_PATTERN,
  SPLIT_RESULT_FILE_PATTERN,
  catalogResults,
  fetchCatalogIndex,
  listedFile,
  listingEntries,
  readStoredCatalogUrl,
  scrubNonFinite,
  storeCatalogUrl,
} from "#src/layer/segmentation/twig_catalog.js";
import { nmToGlobalPosition } from "#src/layer/segmentation/twig_layer.js";

const MERGE = "648518347555941346_20260930_141502.json";
const OLD_MERGE = "amp_results_648518347555941346_20260930_141502.json";
const SPLIT = "split_720575941234567890_20261201_101500.json";

describe("result file names", () => {
  it("the merge pattern takes merge names and rejects split names", () => {
    expect(listedFile(MERGE, MERGE_RESULT_FILE_PATTERN)).toEqual({
      file: MERGE,
      root_id: "648518347555941346",
      timestamp: "2026-09-30T14:15:02",
    });
    expect(listedFile(OLD_MERGE, MERGE_RESULT_FILE_PATTERN)?.root_id).toBe(
      "648518347555941346",
    );
    expect(
      listedFile(`ext_${MERGE}`, MERGE_RESULT_FILE_PATTERN)?.root_id,
    ).toBe("648518347555941346");
    expect(listedFile(SPLIT, MERGE_RESULT_FILE_PATTERN)).toBeUndefined();
    expect(listedFile("index.json", MERGE_RESULT_FILE_PATTERN)).toBeUndefined();
  });

  it("the split pattern takes split names and rejects merge names", () => {
    expect(listedFile(SPLIT, SPLIT_RESULT_FILE_PATTERN)).toEqual({
      file: SPLIT,
      root_id: "720575941234567890",
      timestamp: "2026-12-01T10:15:00",
    });
    expect(listedFile(MERGE, SPLIT_RESULT_FILE_PATTERN)).toBeUndefined();
    expect(listedFile(OLD_MERGE, SPLIT_RESULT_FILE_PATTERN)).toBeUndefined();
    expect(listedFile("index.json", SPLIT_RESULT_FILE_PATTERN)).toBeUndefined();
  });
});

describe("listingEntries", () => {
  const html = `<html><body><pre>
    <a href="../">../</a>
    <a href="index.json">index.json</a>
    <a href="${MERGE}">648518347555941346_2026093..&gt;</a>
    <a href="/twig/split/${SPLIT}?C=M;O=A">${SPLIT}</a>
    <a href="split_720575941234567890_20261202_080000.json">newer</a>
    <a href="split_100_20261201_101500.json">other root</a>
    <a href="${SPLIT}">again</a>
  </pre></body></html>`;

  it("reads hrefs, keeps only the pattern's files, newest first per root", () => {
    expect(
      listingEntries(html, SPLIT_RESULT_FILE_PATTERN).map((e) => e.file),
    ).toEqual([
      "split_100_20261201_101500.json",
      "split_720575941234567890_20261202_080000.json",
      SPLIT,
    ]);
    expect(
      listingEntries(html, MERGE_RESULT_FILE_PATTERN).map((e) => e.file),
    ).toEqual([MERGE]);
  });
});

describe("listingEntries, with a link it cannot decode", () => {
  it("skips that link and keeps the rest of the catalog", () => {
    const html = `<pre>
      <a href="50%.txt">50%.txt</a>
      <a href="%E0%A4%A">cut short</a>
      <a href="${SPLIT}">${SPLIT}</a>
      <a href="split_100_20261201_101500%2Ejson">escaped</a>
    </pre>`;
    expect(
      listingEntries(html, SPLIT_RESULT_FILE_PATTERN).map((e) => e.file),
    ).toEqual(["split_100_20261201_101500.json", SPLIT]);
  });
});

describe("catalogResults", () => {
  it("returns the results array of an index object", () => {
    expect(catalogResults({ results: [{ file: "a" }] })).toEqual([
      { file: "a" },
    ]);
  });

  it("reads a bare array, or anything else, as an empty catalog", () => {
    expect(catalogResults([{ file: "a" }])).toEqual([]);
    expect(catalogResults({ results: "x" })).toEqual([]);
    expect(catalogResults(null)).toEqual([]);
    expect(catalogResults(undefined)).toEqual([]);
    expect(catalogResults(3)).toEqual([]);
  });
});

describe("fetchCatalogIndex", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("prefers index.json and passes on its generated stamp", async () => {
    const fetchMock = vi.fn(
      async () =>
        new Response(
          JSON.stringify({
            generated: "2026-12-01",
            results: [{ file: SPLIT }],
          }),
        ),
    );
    vi.stubGlobal("fetch", fetchMock);
    const index = await fetchCatalogIndex(
      "https://example.org/split/",
      false,
      SPLIT_RESULT_FILE_PATTERN,
    );
    expect(index).toEqual({
      results: [{ file: SPLIT }],
      generated: "2026-12-01",
      fromListing: false,
    });
    expect(fetchMock).toHaveBeenCalledWith(
      "https://example.org/split/index.json",
      {},
    );
  });

  it("bypasses the HTTP cache when forced", async () => {
    const fetchMock = vi.fn(async () => new Response('{"results":[]}'));
    vi.stubGlobal("fetch", fetchMock);
    await fetchCatalogIndex("https://example.org/s/", true, /x/);
    expect(fetchMock).toHaveBeenCalledWith("https://example.org/s/index.json", {
      cache: "reload",
    });
  });

  it("falls back to the directory listing when there is no index.json", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) =>
        String(url).endsWith("index.json")
          ? new Response("not found", { status: 404 })
          : new Response(`<a href="${SPLIT}">x</a><a href="${MERGE}">y</a>`),
      ),
    );
    const index = await fetchCatalogIndex(
      "https://example.org/split/",
      false,
      SPLIT_RESULT_FILE_PATTERN,
    );
    expect(index.fromListing).toBe(true);
    expect(index.results).toEqual([
      {
        file: SPLIT,
        root_id: "720575941234567890",
        timestamp: "2026-12-01T10:15:00",
      },
    ]);
  });

  it("throws when neither can be read", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response("no", { status: 403 })),
    );
    await expect(
      fetchCatalogIndex("https://example.org/s/", false, /x/),
    ).rejects.toThrow(/403/);
  });
});

describe("remembered catalog URL", () => {
  afterEach(() => localStorage.clear());

  it("keeps the two panes and the datasets apart", () => {
    storeCatalogUrl("merge-key", "banc", "https://m/banc/");
    storeCatalogUrl("split-key", "banc", "https://s/banc/");
    storeCatalogUrl("split-key", "aedes", "https://s/aedes/");
    expect(readStoredCatalogUrl("merge-key", "banc", "")).toBe(
      "https://m/banc/",
    );
    expect(readStoredCatalogUrl("split-key", "banc", "")).toBe(
      "https://s/banc/",
    );
    expect(readStoredCatalogUrl("split-key", "aedes", "")).toBe(
      "https://s/aedes/",
    );
    expect(readStoredCatalogUrl("split-key", "crantb", "fallback")).toBe(
      "fallback",
    );
    expect(readStoredCatalogUrl("split-key", undefined, "fallback")).toBe(
      "fallback",
    );
  });

  it("forgets a URL that is cleared", () => {
    storeCatalogUrl("split-key", "banc", "https://s/banc/");
    storeCatalogUrl("split-key", "banc", "");
    expect(readStoredCatalogUrl("split-key", "banc", "fallback")).toBe(
      "fallback",
    );
  });
});

describe("scrubNonFinite", () => {
  it("turns bare NaN and Infinity into null", () => {
    expect(JSON.parse(scrubNonFinite('{"a": NaN, "b": 1}'))).toEqual({
      a: null,
      b: 1,
    });
    expect(
      JSON.parse(scrubNonFinite('{"a":[NaN,Infinity,-Infinity],"b":NaN}')),
    ).toEqual({ a: [null, null, null], b: null });
  });

  it("leaves strings alone, escaped quotes included", () => {
    const text = '{"NaN": "is NaN, or \\"Infinity\\"", "x": NaN}';
    expect(JSON.parse(scrubNonFinite(text))).toEqual({
      NaN: 'is NaN, or "Infinity"',
      x: null,
    });
  });

  it("gives the same result as the merge tab's earlier rule on its files", () => {
    // What run_twigcapture.py writes: NaN in value position.
    const text =
      '{"candidates": [{"id": "cand_1", "pred_context": NaN, "p": 0.5},' +
      ' {"id": "cand_2", "pred_context":NaN}], "x": NaN }';
    const earlier = text.replace(/:\s*NaN\s*([,}])/g, ": null$1");
    expect(JSON.parse(scrubNonFinite(text))).toEqual(JSON.parse(earlier));
  });

  it("is quick on a file cut off inside a string", () => {
    // A result still being written: the last string never closes.
    const text = '{"a": NaN, "b": "' + "x".repeat(200000);
    const started = performance.now();
    expect(scrubNonFinite(text).startsWith('{"a": null, "b": "xxx')).toBe(true);
    expect(performance.now() - started).toBeLessThan(1000);
  });

  it("returns text without either token unchanged", () => {
    const text = '{"a": 1, "b": "c"}';
    expect(scrubNonFinite(text)).toBe(text);
  });
});

describe("nmToGlobalPosition", () => {
  const space = {
    valid: true,
    rank: 3,
    scales: [4e-9, 4e-9, 45e-9],
    units: ["m", "m", "m"],
  };

  it("converts nm to voxels of an anisotropic space", () => {
    const p = nmToGlobalPosition(space, [0, 0, 0], [409872, 160888, 137250])!;
    expect(Array.from(p)).toEqual([102468, 40222, 3050]);
  });

  it("keeps dimensions past the third", () => {
    const p = nmToGlobalPosition(
      {
        ...space,
        rank: 4,
        scales: [...space.scales, 1],
        units: ["m", "m", "m", "s"],
      },
      [0, 0, 0, 7],
      [8, 8, 90],
    )!;
    expect(Array.from(p)).toEqual([2, 2, 2, 7]);
  });

  it("gives up on a space that is invalid, flat or not in metres", () => {
    expect(
      nmToGlobalPosition({ ...space, valid: false }, [0, 0, 0], [1, 2, 3]),
    ).toBeUndefined();
    expect(
      nmToGlobalPosition({ ...space, rank: 2 }, [0, 0], [1, 2, 3]),
    ).toBeUndefined();
    expect(
      nmToGlobalPosition(
        { ...space, units: ["m", "m", "s"] },
        [0, 0, 0],
        [1, 2, 3],
      ),
    ).toBeUndefined();
  });
});
