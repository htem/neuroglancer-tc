/**
 * The all-neurons candidate table: decoding (gzip or already decompressed),
 * column -> row conversion, and the p >= / p <= filter.
 */
import { gzipSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import {
  decodeTableBytes,
  passesRange,
  rangeValue,
  rowsFromTable,
  newestFirstPerRoot,
} from "#src/layer/segmentation/twig_capture_table.js";

const TABLE = {
  version: 1,
  generated: "2026-11-21T00:00:00-05:00",
  n: 3,
  files: [
    {
      file: "576460752730258505_20261120_215309.json",
      root_id: "576460752730258505",
      dataset: "kronauer_ant",
    },
    {
      file: "576460752705000070_20261120_220556.json",
      root_id: "576460752705000070",
      dataset: "kronauer_ant",
    },
  ],
  f: [0, 0, 1],
  id: ["cand_1", "cand_2", "cand_1"],
  seg: ["576460752680626465", "576460752797177154", "576460752752532762"],
  p: [0.1032, 0.9857, 0.5],
  l2: [11, 1, 3],
  size: [0.8183, null, 0.2],
  contact: [12, 300, null],
  mito: [0, 1, 0],
  syn: [182, 0, null],
  xyz: [
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 9],
  ],
};

describe("candidate table", () => {
  it("decodes gzip bytes", async () => {
    const bytes = new Uint8Array(gzipSync(JSON.stringify(TABLE)));
    expect(await decodeTableBytes(bytes)).toEqual(TABLE);
  });

  it("decodes bytes the server already decompressed", async () => {
    const bytes = new TextEncoder().encode(JSON.stringify(TABLE));
    expect(await decodeTableBytes(bytes)).toEqual(TABLE);
  });

  it("turns columns into rows tagged with their file and neuron", () => {
    const { files, rows } = rowsFromTable(TABLE);
    expect(files).toHaveLength(2);
    expect(rows).toHaveLength(3);
    expect(rows[0]).toMatchObject({
      id: "cand_1",
      target_segment_id: "576460752680626465",
      prob_merge: 0.1032,
      num_l2_nodes: 11,
      cand_synapses_total: 182,
      likely_mito: false,
      coordinate_nm: [1, 2, 3],
      _file: "576460752730258505_20261120_215309.json",
      _root: "576460752730258505",
      _lite: true,
    });
    expect(rows[1].likely_mito).toBe(true);
    // a table written before the gap column reads as no gap rows
    expect(rows.every((r) => r.gap_contact === false)).toBe(true);
    expect(rows[2]._root).toBe("576460752705000070");
    expect(rows[2].cand_synapses_total).toBeNull();
    // ids above 2^53 stay exact
    expect(rows[1].target_segment_id).toBe("576460752797177154");
  });

  it("reads the optional gap column", () => {
    const { rows } = rowsFromTable({ ...TABLE, gap: [0, 1, 0] });
    expect(rows.map((r) => r.gap_contact)).toEqual([false, true, false]);
  });

  it("reads the optional chain columns, ids as strings", () => {
    const { rows } = rowsFromTable({
      ...TABLE,
      hop: [1, 3, null],
      dep: [1, 2, null],
      par: ["576460752730258505", "576460752680626465", null],
    });
    expect(rows[1]).toMatchObject({
      hop: 3,
      depth: 2,
      parent_root: "576460752680626465",
    });
    expect(rows[2].parent_root).toBeUndefined();
    expect(rows[2].hop).toBeUndefined();
  });

  it("reads a table without chain columns as no chains", () => {
    const { rows } = rowsFromTable(TABLE);
    expect(rows.some((r) => r.parent_root !== undefined)).toBe(false);
  });

  it("rejects a table of another version or with short columns", () => {
    expect(() => rowsFromTable({ ...TABLE, version: 2 })).toThrow();
    expect(() => rowsFromTable({ ...TABLE, p: [0.1] })).toThrow();
    expect(() => rowsFromTable(null)).toThrow();
  });

  it("filters a range inclusively, either side optional", () => {
    expect(passesRange(0.5, 0.5, null)).toBe(true);
    expect(passesRange(0.49, 0.5, null)).toBe(false);
    expect(passesRange(200, null, 200)).toBe(true);
    expect(passesRange(201, null, 200)).toBe(false);
    expect(passesRange(50, 21, 200)).toBe(true);
    expect(passesRange(20, 21, 200)).toBe(false);
    expect(passesRange(1e6, null, null)).toBe(true);
  });

  it("passes a missing value only when there is no min", () => {
    expect(passesRange(null, null, 100)).toBe(true);
    expect(passesRange(undefined, 1, null)).toBe(false);
    expect(passesRange(NaN, 1, 2)).toBe(false);
  });

  it("reads sites and EM brightness from table rows", () => {
    const t = rowsFromTable({
      ...TABLE,
      sites: TABLE.p.map(() => 2),
      em: TABLE.p.map(() => 150),
    });
    expect(rangeValue(t.rows[0], "sites")).toBe(2);
    expect(rangeValue(t.rows[0], "em")).toBe(150);
    expect(rowsFromTable(TABLE).rows[0].contact_sites_found).toBeNull();
  });
});

describe("newestFirstPerRoot", () => {
  it("puts each root's newest run first, whatever the index order", () => {
    const e = (file: string, root_id: string) => ({ file, root_id });
    const out = newestFirstPerRoot([
      e("orph_7_20261217_121407.json", "7"),
      e("5_20261201_000000.json", "5"),
      e("orph_7_20261217_130617.json", "7"),
    ]);
    expect(out.map((x) => x.file)).toEqual([
      "orph_7_20261217_130617.json",
      "orph_7_20261217_121407.json",
      "5_20261201_000000.json",
    ]);
  });
});
