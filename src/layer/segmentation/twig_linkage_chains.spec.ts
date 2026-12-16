/**
 * @license
 * Copyright 2026 Kevin Delgado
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
import type { ChainRow } from "#src/layer/segmentation/twig_linkage_chains.js";
import {
  ancestry,
  buildChains,
  chainElements,
  chainSegments,
  rowsByTarget,
} from "#src/layer/segmentation/twig_linkage_chains.js";

const SEED = "seed";
const link = (
  id: string,
  target: string,
  parent: string | undefined,
  p: number,
  extra: Partial<ChainRow> = {},
): ChainRow => ({
  id,
  target_segment_id: target,
  parent_root: parent,
  prob_merge: p,
  ...extra,
});

// seed -> a -> b -> cell (the file's path_to_cell), plus two side branches:
// seed -> a2, and a -> b2.
const a = link("h1_cand_1", "a", SEED, 0.9, { depth: 1 });
const b = link("h2_cand_1", "b", "a", 0.8, { depth: 2 });
const cell = link("h3_cand_1", "cell", "b", 0.5, { depth: 3, is_cell: true });
const a2 = link("h1_cand_2", "a2", SEED, 0.7);
const b2 = link("h2_cand_2", "b2", "a", 0.6);
const all = [a, a2, b, b2, cell];
const PATH = ["h1_cand_1", "h2_cand_1", "h3_cand_1"];

const ends = (chains: { links: ChainRow[] }[]) =>
  chains.map((c) => c.links.map((l) => l.target_segment_id).join(">"));

describe("ancestry", () => {
  it("walks parent links back to the seed, seed side first", () => {
    expect(
      ancestry(cell, rowsByTarget(all), SEED).map((r) => r.target_segment_id),
    ).toEqual(["a", "b", "cell"]);
  });
  it("stops at a loop or a parent no row proposes", () => {
    const x = link("x", "x", "y", 0.5);
    const y = link("y", "y", "x", 0.5);
    expect(ancestry(x, rowsByTarget([x, y]), SEED)).toEqual([y, x]);
    const lone = link("l", "l", "missing", 0.5);
    expect(ancestry(lone, rowsByTarget([lone]), SEED)).toEqual([lone]);
  });
  it("prefers the accepted row when a segment was proposed twice", () => {
    const again = link("h4_cand_9", "a", "a2", 0.3);
    expect(rowsByTarget([again, a]).get("a")).toBe(a);
  });
});

describe("buildChains", () => {
  it("lists the path to the cell first, then one chain per branch end", () => {
    const chains = buildChains(all, all, SEED, PATH);
    expect(ends(chains)).toEqual(["a>b>cell", "a2", "a>b2"]);
    expect(chains[0].isCellPath).toBe(true);
    expect(chains[0].reachesCell).toBe(true);
    expect(chains[0].probability).toBeCloseTo(0.9 * 0.8 * 0.5);
    expect(chains[1].reachesCell).toBe(false);
  });
  it("keeps the incoming (sorted) order of the branch ends", () => {
    const sorted = [cell, b2, a2, b, a];
    expect(ends(buildChains(all, sorted, SEED, PATH))).toEqual([
      "a>b>cell",
      "a>b2",
      "a2",
    ]);
  });
  it("gives a chain its whole ancestry even when an ancestor is filtered out", () => {
    // Only b2 passes the filters; its chain still starts at the seed.
    expect(ends(buildChains(all, [b2], SEED, PATH))).toEqual(["a>b2"]);
  });
  it("finds the cell path without path_to_cell, by is_cell", () => {
    const chains = buildChains(all, all, SEED);
    const c = chains.find((x) => x.links.includes(cell))!;
    expect(c.reachesCell).toBe(true);
    expect(c.isCellPath).toBe(false);
    expect(ends(chains)).toEqual(["a2", "a>b2", "a>b>cell"]);
  });
  it("reads path_to_cell given as segment ids too", () => {
    expect(ends(buildChains(all, all, SEED, ["a", "b", "cell"]))[0]).toBe(
      "a>b>cell",
    );
  });
  it("leaves out a cell path none of whose links is listed", () => {
    expect(ends(buildChains(all, [a2], SEED, PATH))).toEqual(["a2"]);
  });
  it("treats level-1 rows of an in-browser result as attached to the neuron", () => {
    const l1 = link("cand_1", "l1", undefined, 0.9);
    const l2 = link("cand_2", "l2", "l1", 0.8);
    expect(ends(buildChains([l1, l2], [l1, l2], "neuron"))).toEqual(["l1>l2"]);
  });
});

describe("chainElements", () => {
  it("is the orphan, then each hop with its own link probability, then the cell", () => {
    const [chain] = buildChains(all, all, SEED, PATH);
    const els = chainElements(chain);
    expect(els.map((e) => e.kind)).toEqual(["orphan", "hop", "hop", "cell"]);
    expect(els.map((e) => e.segment)).toEqual([SEED, "a", "b", "cell"]);
    expect(els.map((e) => (e.kind === "orphan" ? undefined : e.prob))).toEqual([
      undefined,
      0.9,
      0.8,
      0.5,
    ]);
    expect(
      els.map((e) => (e.kind === "orphan" ? undefined : e.parent)),
    ).toEqual([undefined, SEED, "a", "b"]);
    expect(els.map((e) => (e.kind === "orphan" ? 0 : e.index))).toEqual([
      0, 1, 2, 3,
    ]);
  });
  it("names the seed as the first link's parent when the row has none", () => {
    const l1 = link("cand_1", "l1", undefined, 0.9);
    const [chain] = buildChains([l1], [l1], "neuron");
    const els = chainElements(chain);
    expect(els[1]).toMatchObject({ kind: "hop", parent: "neuron", prob: 0.9 });
  });
});

describe("chainSegments", () => {
  it("is every segment of the chain, seed first, once each", () => {
    const [chain] = buildChains(all, all, SEED, PATH);
    expect(chainSegments(chain)).toEqual([SEED, "a", "b", "cell"]);
  });
});
