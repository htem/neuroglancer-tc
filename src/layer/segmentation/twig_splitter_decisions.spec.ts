/**
 * Twig Splitter verdict rows.
 *
 * Two families of rows share twig_capture_decisions, and the thing that
 * must never happen is one pane reading the other's: a split row shown as
 * a merge verdict, or a merge row counted as a split. Both directions are
 * tested here, through the real readers with a mocked CAVE.
 *
 * Nothing in this file talks to a server: `fetch` is stubbed throughout.
 */
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  DECISIONS_TABLE,
  DecisionStore,
  candOf,
  foldDecision,
} from "#src/layer/segmentation/twig_capture_decisions.js";
import type { SplitDecision } from "#src/layer/segmentation/twig_splitter_decisions.js";
import {
  FOUND_SEPARATED,
  SPLIT_QUERY_FRAGMENT,
  SPLIT_TAGS,
  buildSplitTag2,
  createdMs,
  executedSplitKeys,
  fetchSplitDecisions,
  foldSplitRows,
  isSplitTag,
  parseSplitTag2,
  postSplitDecision,
  splitKey,
} from "#src/layer/segmentation/twig_splitter_decisions.js";

const SRC = "split_720575941234567890_20261201_101500";
const SITE = "76561197960265728-76561197960265999";
const CENTER = [409872.0, 160888.0, 137250.0];
const CELL = "720575941234567890";

const site = {
  id: SITE,
  center_nm: CENTER,
  side_a: { point: { coordinate_nm: [409840.0, 160880.0, 137227.5] } },
  side_b: { point: { coordinate_nm: [409936.0, 160912.0, 137272.5] } },
};

describe("split tag2", () => {
  it("builds the documented example", () => {
    expect(
      buildSplitTag2({
        src: SRC,
        site: SITE,
        centerNm: CENTER,
        datastack: "brain_and_nerve_cord",
        cell: CELL,
        op: "812345",
      }),
    ).toBe(
      `src=${SRC};site=${SITE};ctr=51234,20111,3050;cell=${CELL};op=812345`,
    );
  });

  it("round-trips, with and without op", () => {
    for (const op of [undefined, "812345"]) {
      const tag2 = buildSplitTag2({
        src: SRC,
        site: SITE,
        centerNm: CENTER,
        cell: CELL,
        op,
      });
      expect(parseSplitTag2(tag2)).toEqual({
        src: SRC,
        site: SITE,
        ctr: "51234,20111,3050",
        cell: CELL,
        ...(op ? { op } : {}),
      });
      expect(tag2.includes("op=")).toBe(op !== undefined);
    }
  });

  it("round-trips a site found already separated: found=, and no op=", () => {
    const tag2 = buildSplitTag2({
      src: SRC,
      site: SITE,
      centerNm: CENTER,
      datastack: "brain_and_nerve_cord",
      cell: CELL,
      found: FOUND_SEPARATED,
    });
    expect(tag2).toBe(
      `src=${SRC};site=${SITE};ctr=51234,20111,3050;cell=${CELL};found=separated`,
    );
    expect(parseSplitTag2(tag2)).toEqual({
      src: SRC,
      site: SITE,
      ctr: "51234,20111,3050",
      cell: CELL,
      found: "separated",
    });
    expect(tag2.includes("op=")).toBe(false);
    expect(candOf(tag2)).toBe("");
    // A row without the marker reads back without it.
    expect(
      parseSplitTag2(`src=${SRC};site=${SITE};ctr=1,2,3;cell=${CELL};op=5`),
    ).not.toHaveProperty("found");
  });

  it("refuses found= beside an operation id, and a marker it does not know", () => {
    const args = { src: SRC, site: SITE, centerNm: CENTER, cell: CELL };
    expect(() =>
      buildSplitTag2({ ...args, op: "812345", found: FOUND_SEPARATED }),
    ).toThrow(/no operation id/);
    expect(() =>
      buildSplitTag2({ ...args, found: "elsewhere" as never }),
    ).toThrow(/found/);
    // An empty op is no op, as everywhere else.
    expect(buildSplitTag2({ ...args, op: "", found: FOUND_SEPARATED })).toMatch(
      /;found=separated$/,
    );
  });

  it("reads a found= it does not know as no marker, and the row all the same", () => {
    expect(
      parseSplitTag2(`src=${SRC};site=${SITE};ctr=1,2,3;cell=${CELL};found=x`),
    ).toEqual({ src: SRC, site: SITE, ctr: "1,2,3", cell: CELL });
  });

  it("writes ctr on each datastack's own grid", () => {
    const ctr = (datastack?: string) =>
      parseSplitTag2(
        buildSplitTag2({
          src: SRC,
          site: SITE,
          centerNm: [86000, 86000, 90000],
          datastack,
          cell: CELL,
        }),
      )!.ctr;
    expect(ctr("brain_and_nerve_cord")).toBe("10750,10750,2000");
    expect(ctr("wclee_aedes_brain")).toBe("10750,10750,2000");
    expect(ctr(undefined)).toBe("10750,10750,2000");
    // CRANTb: 42 nm sections.
    expect(ctr("kronauer_ant")).toBe("10750,10750,2142");
    // FANC: 8.6 nm in xy.
    expect(ctr("fanc_production_mar2021")).toBe("10000,10000,2000");
  });

  it("refuses ; or = in src or site, and an empty one", () => {
    const build = (src: string, s: string) => () =>
      buildSplitTag2({ src, site: s, centerNm: CENTER, cell: CELL });
    expect(build("a;b", SITE)).toThrow(/src/);
    expect(build("a=b", SITE)).toThrow(/src/);
    expect(build("", SITE)).toThrow(/src/);
    expect(build(SRC, "1;cand=2")).toThrow(/site/);
    expect(build(SRC, "1=2")).toThrow(/site/);
    expect(build(SRC, "")).toThrow(/site/);
  });

  it("refuses a cell or op that is not an id, and a missing centre", () => {
    const args = { src: SRC, site: SITE, centerNm: CENTER, cell: CELL };
    expect(() => buildSplitTag2({ ...args, cell: "" })).toThrow(/cell/);
    expect(() => buildSplitTag2({ ...args, cell: "1;cand=2" })).toThrow(/cell/);
    expect(() => buildSplitTag2({ ...args, op: "x" })).toThrow(/op/);
    expect(() => buildSplitTag2({ ...args, centerNm: [1, 2] })).toThrow(
      /centre/,
    );
    expect(() => buildSplitTag2({ ...args, centerNm: [1, NaN, 3] })).toThrow(
      /centre/,
    );
  });

  it("never carries cand=, which is what hides it from the merge pane", () => {
    for (const [op, found] of [
      [undefined, undefined],
      ["5", undefined],
      [undefined, FOUND_SEPARATED],
    ] as const) {
      for (const datastack of [undefined, "kronauer_ant"]) {
        const tag2 = buildSplitTag2({
          src: SRC,
          site: SITE,
          centerNm: CENTER,
          datastack,
          cell: CELL,
          op,
          found,
        });
        expect(candOf(tag2)).toBe("");
      }
    }
  });

  it("does not read a merge tag2, or one without site=, as a split", () => {
    expect(
      parseSplitTag2("src=1_20261201_000000;cand=99;ctr=1,2,3"),
    ).toBeUndefined();
    // A row that somehow carries both is a merge row: cand= wins.
    expect(parseSplitTag2(`src=${SRC};site=${SITE};cand=99`)).toBeUndefined();
    expect(parseSplitTag2(`src=${SRC};ctr=1,2,3`)).toBeUndefined();
    expect(parseSplitTag2(`site=${SITE}`)).toBeUndefined();
    expect(parseSplitTag2("")).toBeUndefined();
  });
});

describe("split tags", () => {
  it("is the family of three, and nothing from the merge family", () => {
    expect([...SPLIT_TAGS]).toEqual([
      "split_executed",
      "split_rejected",
      "split_unsure",
    ]);
    for (const tag of ["merge", "no_merge", "unsure", "split_needed", ""]) {
      expect(isSplitTag(tag)).toBe(false);
    }
  });

  it("queries the tag family on the decisions table", () => {
    expect(SPLIT_QUERY_FRAGMENT).toBe(
      ',"filter_in_dict":{"twig_capture_decisions":{"tag":' +
        '["split_executed","split_rejected","split_unsure"]}}',
    );
    // The fragment is spliced into a hand-built body; it must stay JSON.
    expect(() =>
      JSON.parse(`{"table":"t"${SPLIT_QUERY_FRAGMENT}}`),
    ).not.toThrow();
    expect(DECISIONS_TABLE).toBe("twig_capture_decisions");
  });
});

describe("createdMs", () => {
  it("reads a number, a numeric string, an ISO date and an HTTP date", () => {
    expect(createdMs(1764583200000)).toBe(1764583200000);
    expect(createdMs("1764583200000")).toBe(1764583200000);
    expect(createdMs("2026-12-01T10:00:00.000Z")).toBe(
      Date.parse("2026-12-01T10:00:00.000Z"),
    );
    expect(createdMs("Tue, 01 Dec 2026 10:00:00 GMT")).toBe(
      Date.parse("2026-12-01T10:00:00.000Z"),
    );
  });

  it("reads anything else as 0", () => {
    for (const junk of [undefined, null, "", "soon", {}, NaN]) {
      expect(createdMs(junk)).toBe(0);
    }
  });
});

const tag2For = (src: string, s: string, op?: string) =>
  `src=${src};site=${s};ctr=1,2,3;cell=${CELL}` + (op ? `;op=${op}` : "");

describe("foldSplitRows", () => {
  const row = (
    id: number,
    tag: string,
    created: unknown,
    tag2 = tag2For(SRC, SITE),
  ) => ({ id, tag, tag2, created });

  const only = (rows: { [k: string]: unknown }[]) =>
    foldSplitRows(rows).get(splitKey(SRC, SITE));

  it("latest wins by created, whatever order the rows arrive in", () => {
    const a = row(1, "split_rejected", 100);
    const b = row(2, "split_unsure", 200);
    expect(only([a, b])?.tag).toBe("split_unsure");
    expect(only([b, a])?.tag).toBe("split_unsure");
    // A later row with a smaller id still wins: created comes first.
    expect(
      only([row(9, "split_rejected", 100), row(3, "split_unsure", 200)])?.tag,
    ).toBe("split_unsure");
  });

  it("breaks a tie in created by id", () => {
    const a = row(7, "split_rejected", 100);
    const b = row(8, "split_executed", 100, tag2For(SRC, SITE, "55"));
    expect(only([a, b])?.tag).toBe("split_executed");
    expect(only([b, a])?.tag).toBe("split_executed");
    expect(only([b, a])?.op).toBe("55");
  });

  it("compares dates given as strings", () => {
    const early = row(1, "split_unsure", "2026-12-01T10:00:00Z");
    const late = row(2, "split_rejected", "Tue, 01 Dec 2026 11:00:00 GMT");
    expect(only([late, early])?.tag).toBe("split_rejected");
  });

  it("keeps the fields of the winning row", () => {
    const d = only([
      row(4, "split_executed", 300, tag2For(SRC, SITE, "812345")),
    ]) as SplitDecision;
    expect(d).toEqual({
      id: 4,
      tag: "split_executed",
      src: SRC,
      site: SITE,
      cell: CELL,
      op: "812345",
      tag2: tag2For(SRC, SITE, "812345"),
      created: 300,
    });
  });

  it("reads rows with and without found=, under the same latest-wins rule", () => {
    const found = `${tag2For(SRC, SITE)};found=separated`;
    const cut = tag2For(SRC, SITE, "812345");
    // The marker changes nothing about which row wins: created, then id.
    const early = row(1, "split_executed", 100, found);
    const late = row(2, "split_executed", 200, cut);
    for (const rows of [
      [early, late],
      [late, early],
    ]) {
      const d = only(rows) as SplitDecision;
      expect(d.op).toBe("812345");
      expect(d).not.toHaveProperty("found");
    }
    const d = only([
      row(3, "split_rejected", 100),
      row(4, "split_executed", 200, found),
    ]) as SplitDecision;
    expect(d).toEqual({
      id: 4,
      tag: "split_executed",
      src: SRC,
      site: SITE,
      cell: CELL,
      found: "separated",
      tag2: found,
      created: 200,
    });
    // A tie in created goes to the higher id, marker or not.
    expect(
      only([
        row(8, "split_executed", 100, found),
        row(7, "split_executed", 100, cut),
      ])?.found,
    ).toBe("separated");
    // The marker belongs to split_executed; on another tag it is not read.
    expect(only([row(5, "split_rejected", 100, found)])).not.toHaveProperty(
      "found",
    );
  });

  it("knows the sites that have an executed row, latest or not", () => {
    const other = "76561197960270000-76561197960270007";
    const keys = executedSplitKeys([
      // executed, then a later verdict: still a site with an executed row
      row(1, "split_executed", 100, tag2For(SRC, SITE, "812345")),
      row(2, "split_rejected", 200),
      // never executed
      row(3, "split_unsure", 100, tag2For(SRC, other)),
      // a found row counts as one
      row(4, "split_executed", 100, `${tag2For(SRC, "1-2")};found=separated`),
      // not split rows
      row(5, "split_executed", 100, `src=${SRC};site=3-4;cand=99`),
      row(6, "merge", 100, "src=1_x;cand=9;ctr=1,2,3"),
      null as unknown as { [k: string]: unknown },
    ]);
    expect([...keys].sort()).toEqual(
      [splitKey(SRC, SITE), splitKey(SRC, "1-2")].sort(),
    );
  });

  it("skips merge rows, rows without site=, and other tags", () => {
    const out = foldSplitRows([
      // merge-family rows
      row(1, "merge", 100, "src=1_20261201_000000;cand=99;ctr=1,2,3;op=4"),
      row(2, "no_merge", 100, "src=1_20261201_000000;cand=98;ctr=1,2,3"),
      row(3, "split_needed", 100, "src=1_x;cand=97;ctr=1,2,3;cell=5;side=sink"),
      // a split tag on a row that carries cand=: a merge row, not ours
      row(4, "split_rejected", 100, `src=${SRC};site=${SITE};cand=99`),
      // a split tag with no site=
      row(5, "split_rejected", 100, `src=${SRC};ctr=1,2,3`),
      // a split tag2 under a tag that is not in the family
      row(6, "unsure", 100),
      // junk
      { id: 7 },
      null as unknown as { [k: string]: unknown },
    ]);
    expect(out.size).toBe(0);
  });

  it("keeps two files with the same site id apart", () => {
    const other = "split_720575941234567890_20261130_090000";
    const out = foldSplitRows([
      row(1, "split_rejected", 100, tag2For(SRC, SITE)),
      row(2, "split_unsure", 200, tag2For(other, SITE)),
    ]);
    expect(out.size).toBe(2);
    expect(out.get(splitKey(SRC, SITE))?.tag).toBe("split_rejected");
    expect(out.get(splitKey(other, SITE))?.tag).toBe("split_unsure");
  });

  it("adds to a map it is given", () => {
    const held = foldSplitRows([row(1, "split_rejected", 100)]);
    foldSplitRows([row(2, "split_unsure", 200)], held);
    expect(held.get(splitKey(SRC, SITE))?.tag).toBe("split_unsure");
  });
});

// ---- the two readers, against the same mixed table ---------------------------

/** What the table holds: both families, as CAVE would return them. */
const MIXED_ROWS = [
  {
    id: 1,
    tag: "merge",
    tag2: "src=720575941234567890_20261128_120000;cand=648518347517868507;ctr=1,2,3;op=4",
    created: 1000,
    pt_root_id: CELL,
  },
  {
    id: 2,
    tag: "no_merge",
    tag2: "src=720575941234567890_20261128_120000;cand=648518347517868508;ctr=1,2,3",
    created: 1100,
    pt_root_id: CELL,
  },
  {
    id: 3,
    tag: "split_executed",
    tag2: tag2For(SRC, SITE, "812345"),
    created: 1200,
    pt_root_id: CELL,
  },
  {
    id: 4,
    tag: "split_rejected",
    tag2: tag2For(SRC, "76561197960270000-76561197960270007"),
    created: 1300,
    pt_root_id: CELL,
  },
  {
    id: 5,
    tag: "split_executed",
    tag2: `${tag2For(SRC, "76561197960280000-76561197960280003")};found=separated`,
    created: 1400,
    pt_root_id: CELL,
  },
];

function stubCave(rows: unknown[]) {
  const calls: { url: string; init?: RequestInit }[] = [];
  localStorage.setItem(
    "auth_token_v2_https://auth.example/sticky_auth",
    JSON.stringify({ tokenType: "Bearer", accessToken: "test-token" }),
  );
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      calls.push({ url: String(url), init });
      if (String(url).endsWith("/auth_info")) {
        return new Response(
          JSON.stringify({ login_url: "https://auth.example/sticky_auth" }),
        );
      }
      if (init?.method === "POST" && String(url).includes("/annotations")) {
        return new Response("[4242]");
      }
      return new Response(JSON.stringify(rows));
    }),
  );
  return calls;
}

describe("two families in one table", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    localStorage.clear();
  });

  it("the merge reader never returns a split row", async () => {
    stubCave(MIXED_ROWS);
    const store = new DecisionStore(
      "https://cave.example",
      "brain_and_nerve_cord",
    );
    for (const found of [
      await store.fetchAll(),
      await store.fetchForNeuron(CELL),
    ]) {
      expect([...found.keys()].sort()).toEqual([
        "648518347517868507",
        "648518347517868508",
      ]);
      for (const row of found.values()) {
        expect(isSplitTag(row.tag)).toBe(false);
        expect(row.tag2.includes("site=")).toBe(false);
      }
    }
  });

  it("a split row cannot be folded onto a merge candidate", () => {
    // foldDecision is keyed by the caller on cand=; a split row has none, so
    // the merge reader skips it before folding.
    for (const row of MIXED_ROWS.slice(2)) expect(candOf(row.tag2)).toBe("");
    // And a merge verdict is not displaced by anything the split family
    // writes, because nothing of that family reaches the fold.
    const merge = {
      id: 1,
      tag: "merge",
      cand: "9",
      tag2: "src=s;cand=9",
      created: 1,
    };
    expect(foldDecision(undefined, merge).tag).toBe("merge");
  });

  it("the split reader never returns a merge row", async () => {
    const calls = stubCave(MIXED_ROWS);
    const store = new DecisionStore(
      "https://cave.example",
      "brain_and_nerve_cord",
    );
    const found = await fetchSplitDecisions(store);
    expect([...found.keys()].sort()).toEqual(
      [
        splitKey(SRC, SITE),
        splitKey(SRC, "76561197960270000-76561197960270007"),
        splitKey(SRC, "76561197960280000-76561197960280003"),
      ].sort(),
    );
    for (const row of found.values()) expect(isSplitTag(row.tag)).toBe(true);
    expect(found.get(splitKey(SRC, SITE))?.op).toBe("812345");
    expect(found.get(splitKey(SRC, SITE))).not.toHaveProperty("found");
    expect(
      found.get(splitKey(SRC, "76561197960280000-76561197960280003")),
    ).toMatchObject({ tag: "split_executed", found: "separated" });
    // One query, filtered on the tag family by the server.
    const queries = calls.filter((c) => c.url.includes("/query"));
    expect(queries).toHaveLength(1);
    expect(String(queries[0].init?.body)).toContain(SPLIT_QUERY_FRAGMENT);
    expect(String(queries[0].init?.body)).toContain(
      '"table":"twig_capture_decisions"',
    );
  });

  it("reads a table nobody has written to as no rows", async () => {
    const store = {
      liveQuery: async () => {
        throw new Error(
          'CAVE query on twig_capture_decisions failed (500): relation "x" does not exist',
        );
      },
    };
    expect((await fetchSplitDecisions(store)).size).toBe(0);
  });

  it("passes on any other query failure", async () => {
    const store = {
      liveQuery: async () => {
        throw new Error("CAVE query failed (401): unauthorised");
      },
    };
    await expect(fetchSplitDecisions(store)).rejects.toThrow(/401/);
  });
});

describe("posting a split verdict", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    localStorage.clear();
  });

  it("posts pt, pt2, tag and a cand-free tag2 to the decisions table", async () => {
    const calls = stubCave([]);
    const store = new DecisionStore(
      "https://cave.example",
      "brain_and_nerve_cord",
    );
    const row = await postSplitDecision(store, {
      src: SRC,
      site,
      verdict: "split_executed",
      cell: CELL,
      op: "812345",
    });
    expect(row.id).toBe(4242);
    expect(row.tag).toBe("split_executed");
    expect(row.op).toBe("812345");
    const post = calls.find((c) => c.url.includes("/annotations"))!;
    expect(post.url).toBe(
      "https://cave.example/annotation/api/v2/aligned_volume/" +
        "brain_and_nerve_cord/table/twig_capture_decisions/annotations",
    );
    const body = JSON.parse(String(post.init?.body));
    expect(body).toEqual({
      annotations: [
        {
          pt: { position: [409840.0, 160880.0, 137227.5] },
          pt2: { position: [409936.0, 160912.0, 137272.5] },
          tag: "split_executed",
          tag2: `src=${SRC};site=${SITE};ctr=51234,20111,3050;cell=${CELL};op=812345`,
        },
      ],
    });
    expect(candOf(body.annotations[0].tag2)).toBe("");
    // What was posted reads back as the same verdict.
    expect(
      foldSplitRows([{ ...body.annotations[0], id: row.id, created: 1 }]).get(
        splitKey(SRC, SITE),
      )?.tag,
    ).toBe("split_executed");
  });

  it("the merge post path is unchanged: it still writes cand=", async () => {
    const calls = stubCave([]);
    const store = new DecisionStore(
      "https://cave.example",
      "brain_and_nerve_cord",
    );
    await store.post(
      {
        sink: { supervoxel_id: "1", coordinate_nm: [8, 16, 45] },
        source: { supervoxel_id: "2", coordinate_nm: [16, 24, 90] },
        coordinate_nm: [80, 160, 450],
        cand: "648518347517868507",
        src: "720575941234567890_20261128_120000",
      },
      "merge",
      "77",
    );
    const body = JSON.parse(
      String(calls.find((c) => c.url.includes("/annotations"))!.init?.body),
    );
    expect(body).toEqual({
      annotations: [
        {
          pt: { position: [8, 16, 45] },
          pt2: { position: [16, 24, 90] },
          tag: "merge",
          tag2:
            "src=720575941234567890_20261128_120000;cand=648518347517868507;" +
            "ctr=10,20,10;op=77",
        },
      ],
    });
  });

  it("refuses a malformed row before anything is sent", async () => {
    const postRow = vi.fn(async () => 1);
    const store = { postRow, datastack: "brain_and_nerve_cord" };
    const args = {
      src: SRC,
      site,
      verdict: "split_rejected" as const,
      cell: CELL,
    };
    await expect(
      postSplitDecision(store, { ...args, op: "5" }),
    ).rejects.toThrow(/operation id/);
    await expect(
      postSplitDecision(store, { ...args, verdict: "merge" as never }),
    ).rejects.toThrow(/not a split verdict/);
    // found= is for split_executed, and never beside an operation id.
    await expect(
      postSplitDecision(store, { ...args, found: FOUND_SEPARATED }),
    ).rejects.toThrow(/found=/);
    await expect(
      postSplitDecision(store, {
        ...args,
        verdict: "split_executed",
        op: "5",
        found: FOUND_SEPARATED,
      }),
    ).rejects.toThrow(/no operation id/);
    await expect(
      postSplitDecision(store, { ...args, cell: "not-a-root" }),
    ).rejects.toThrow(/cell/);
    await expect(
      postSplitDecision(store, { ...args, src: "a;cand=1" }),
    ).rejects.toThrow(/src/);
    await expect(
      postSplitDecision(store, {
        ...args,
        site: { ...site, side_b: { point: { coordinate_nm: [1, 2] } } },
      }),
    ).rejects.toThrow(/point/);
    expect(postRow).not.toHaveBeenCalled();
  });

  it("records an executed split with no operation id, without op=", async () => {
    const postRow = vi.fn(async () => 9);
    const row = await postSplitDecision(
      { postRow, datastack: "kronauer_ant" },
      { src: SRC, site, verdict: "split_executed", cell: CELL },
    );
    expect(row.op).toBeUndefined();
    expect(postRow).toHaveBeenCalledWith({
      pt: [409840.0, 160880.0, 137227.5],
      pt2: [409936.0, 160912.0, 137272.5],
      tag: "split_executed",
      tag2: `src=${SRC};site=${SITE};ctr=51234,20111,3267;cell=${CELL}`,
    });
  });

  it("records a site found already separated with found=, and no op= or cand=", async () => {
    const postRow = vi.fn(async () => 11);
    const row = await postSplitDecision(
      { postRow, datastack: "brain_and_nerve_cord" },
      {
        src: SRC,
        site,
        verdict: "split_executed",
        cell: CELL,
        found: FOUND_SEPARATED,
      },
    );
    const tag2 = `src=${SRC};site=${SITE};ctr=51234,20111,3050;cell=${CELL};found=separated`;
    expect(postRow).toHaveBeenCalledTimes(1);
    expect(postRow).toHaveBeenCalledWith({
      pt: [409840.0, 160880.0, 137227.5],
      pt2: [409936.0, 160912.0, 137272.5],
      tag: "split_executed",
      tag2,
    });
    expect(row).toMatchObject({ id: 11, found: "separated", tag2 });
    expect(row.op).toBeUndefined();
    expect(candOf(tag2)).toBe("");
    // It reads back as the same verdict, marker included.
    expect(
      foldSplitRows([{ id: 11, tag: "split_executed", tag2, created: 1 }]).get(
        splitKey(SRC, SITE),
      ),
    ).toMatchObject({ tag: "split_executed", found: "separated" });
  });
});
