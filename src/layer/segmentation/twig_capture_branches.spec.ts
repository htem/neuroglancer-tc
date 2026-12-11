/**
 * @license
 * Copyright 2026 Google Inc.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import { describe, expect, it } from "vitest";
import type { BranchRow } from "#src/layer/segmentation/twig_capture_branches.js";
import {
  branchIds,
  buildLineage,
  descendantsOf,
  foldBranches,
  groupBranches,
  isDeeperRow,
  isLevelOne,
  isListed,
  rejectedAncestor,
  wholeBranches,
} from "#src/layer/segmentation/twig_capture_branches.js";

// 64-bit ids, above 2^53: they must stay exact strings throughout.
const SEED_A = "720575941480532994";
const SEED_B = "720575941477547545";
const A1 = "720575940703537404";
const A2 = "720575941480538882";
const A3 = "720575940593757495";
const A1b = "720575941514086671";
const B1 = "720575940703537405";

const row = (
  seg: string,
  parent: string,
  depth: number,
  seed: string,
): BranchRow => ({
  target_segment_id: seg,
  parent_root: parent,
  depth,
  _root: seed,
  _file: `orph_${seed}_20261130_183528.json`,
});

// A chain A1 <- A2 <- A3 on seed A, a sibling A1b, and one row of seed B.
// Listed by probability, which put the deepest row first.
const a3 = row(A3, A2, 3, SEED_A);
const b1 = row(B1, SEED_B, 1, SEED_B);
const a1b = row(A1b, SEED_A, 1, SEED_A);
const a2 = row(A2, A1, 2, SEED_A);
const a1 = row(A1, SEED_A, 1, SEED_A);
const LIST = [a3, b1, a1b, a2, a1];
const segs = (rows: BranchRow[]) => rows.map((r) => r.target_segment_id);

describe("isLevelOne", () => {
  it("keeps only the rows attached to the seed of a chain", () => {
    expect(segs(LIST.filter(isLevelOne))).toEqual([B1, A1b, A1]);
  });
  it("keeps plain neuron rows and drops in-browser level 2", () => {
    const plain = { target_segment_id: A1, _root: SEED_A };
    expect(isLevelOne(plain)).toBe(true);
    expect(isLevelOne({ ...plain, hop: 1 })).toBe(true);
    expect(isLevelOne({ ...plain, hop: 2, via_root: A2 })).toBe(false);
    expect(isLevelOne({ ...plain, hop: 2 })).toBe(false);
  });
  it("drops a row found on a later hop, even one touching the seed", () => {
    const seedRow = row(A2, SEED_A, 1, SEED_A);
    expect(isLevelOne({ ...seedRow, hop: 1 })).toBe(true);
    expect(isLevelOne({ ...seedRow, hop: 2 })).toBe(false);
  });
});

describe("isListed", () => {
  it("lists the accepted chain of a chained file, every hop", () => {
    const rows = [
      { ...a3, accepted: true },
      { ...a2, accepted: true },
      { ...a1, accepted: true },
      { ...a1b, accepted: false },
    ];
    expect(segs(rows.filter(isListed))).toEqual([A3, A2, A1]);
  });
  it("lists level 1 where a chained file does not say what was accepted", () => {
    expect(segs(LIST.filter(isListed))).toEqual([B1, A1b, A1]);
  });
  it("lists level 1 of a neuron file", () => {
    const plain = { target_segment_id: A1, _root: SEED_A };
    expect(isListed(plain)).toBe(true);
    expect(isListed({ ...plain, hop: 2, via_root: A2 })).toBe(false);
  });
});

describe("isDeeperRow", () => {
  it("is a row attached to something other than its seed", () => {
    expect(isDeeperRow(a1)).toBe(false);
    expect(isDeeperRow(a2)).toBe(true);
    expect(isDeeperRow({ target_segment_id: "1" })).toBe(false);
  });
});

describe("foldBranches", () => {
  const rows = groupBranches(LIST);

  it("shows only the top rows when nothing is open, and counts what is under each", () => {
    const { shown, below } = foldBranches(rows, () => false);
    expect(segs(shown)).toEqual([B1, A1b, A1]);
    expect(below.get(a1)).toBe(2);
    expect(below.get(a2)).toBe(1);
    expect(below.has(a3)).toBe(false);
  });

  it("drops a row's children down when it is open, one level at a time", () => {
    expect(segs(foldBranches(rows, (c) => c === a1).shown)).toEqual([
      B1,
      A1b,
      A1,
      A2,
    ]);
    expect(segs(foldBranches(rows, (c) => c === a1 || c === a2).shown)).toEqual(
      [B1, A1b, A1, A2, A3],
    );
    // an open row under a closed one stays hidden
    expect(segs(foldBranches(rows, (c) => c === a2).shown)).toEqual([
      B1,
      A1b,
      A1,
    ]);
  });

  it("keeps a row whose parent is filtered out", () => {
    expect(segs(foldBranches([a3, a1b, a1], () => false).shown)).toEqual([
      A3,
      A1b,
      A1,
    ]);
  });
});

describe("groupBranches", () => {
  it("puts each deeper row under its parent, in chain order", () => {
    expect(segs(groupBranches(LIST))).toEqual([B1, A1b, A1, A2, A3]);
  });

  it("keeps the files apart when a segment id repeats", () => {
    // Seed B lists A1 too, at level 1: A2 (seed A) must not go under it.
    const other = row(A1, SEED_B, 1, SEED_B);
    const out = groupBranches([other, a2, a1]);
    expect(out).toEqual([other, a1, a2]);
  });

  it("leaves a row whose parent is filtered out where it was", () => {
    expect(segs(groupBranches([a3, a1b, a1]))).toEqual([A3, A1b, A1]);
  });

  it("returns rows without chains unchanged", () => {
    const plain = [{ target_segment_id: "2" }, { target_segment_id: "1" }];
    expect(groupBranches(plain)).toEqual(plain);
  });

  it("keeps every row of a cycle", () => {
    const x = row("10", "11", 2, SEED_A);
    const y = row("11", "10", 2, SEED_A);
    expect(groupBranches([x, y])).toHaveLength(2);
  });
});

describe("lineage", () => {
  it("gives the whole branch from the seed to the row", () => {
    const parents = buildLineage(LIST).parents.get(a3._file!);
    expect(branchIds(a3, parents, SEED_A)).toEqual([SEED_A, A1, A2, A3]);
    expect(branchIds(a1, parents, SEED_A)).toEqual([SEED_A, A1]);
  });

  it("takes the parent from the merged row when a segment repeats", () => {
    // A report row (no depth) at hop 1, then the hop that merged it under A1.
    const report = { ...row(A3, SEED_A, 1, SEED_A), depth: undefined };
    const parents = buildLineage([report, a3, a2, a1]).parents.get(a3._file!);
    expect(parents?.get(A3)).toBe(A2);
  });

  it("finds a rejected ancestor, nearest first", () => {
    const parents = buildLineage(LIST).parents.get(a3._file!);
    expect(rejectedAncestor(a3, parents, (s) => s === A1)).toBe(A1);
    expect(rejectedAncestor(a3, parents, (s) => s === A2 || s === A1)).toBe(A2);
    expect(rejectedAncestor(a1, parents, () => true)).toBeUndefined();
  });

  it("finds every row beneath a row", () => {
    expect(segs(descendantsOf(a1, LIST))).toEqual([A2, A3]);
    expect(descendantsOf(a3, LIST)).toEqual([]);
  });
});

describe("wholeBranches", () => {
  it("takes a branch parent first", () => {
    expect(segs(wholeBranches(LIST, () => false))).toEqual([
      B1,
      A1b,
      A1,
      A2,
      A3,
    ]);
  });

  it("leaves out rows below a parent that is not taken", () => {
    expect(segs(wholeBranches([a3, a2, a1b], () => false))).toEqual([A1b]);
  });

  it("takes a row whose parent is already merged", () => {
    const merged = (c: BranchRow) => c.parent_root === A1;
    expect(segs(wholeBranches([a3, a2], merged))).toEqual([A2, A3]);
  });
});
