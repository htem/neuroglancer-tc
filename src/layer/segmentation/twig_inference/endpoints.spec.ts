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
import {
  l2EndPoints,
  selectRegions,
} from "#src/layer/segmentation/twig_inference/endpoints.js";

type V = [number, number, number];

describe("l2EndPoints", () => {
  // A trunk along x, 1 um per node (a0..a9), with a long branch (b1..b5) off
  // a3 and a short stub (s1) off a6, plus a cycle edge the tree drops.
  const coords = new Map<string, V>();
  const edges: [string, string][] = [];
  for (let i = 0; i < 10; ++i) coords.set(`a${i}`, [i * 1000, 0, 0]);
  for (let i = 1; i < 10; ++i) edges.push([`a${i - 1}`, `a${i}`]);
  for (let i = 1; i <= 5; ++i) coords.set(`b${i}`, [3000, i * 1000, 0]);
  edges.push(["a3", "b1"]);
  for (let i = 2; i <= 5; ++i) edges.push([`b${i - 1}`, `b${i}`]);
  coords.set("s1", [6000, 500, 0]);
  edges.push(["a6", "s1"]);
  edges.push(["a0", "a2"]);

  it("keeps twig ends and drops short stubs", () => {
    const ends = l2EndPoints(coords, edges);
    expect([...ends.keys()].sort()).toEqual(["a0", "a9", "b5"]);
    expect(ends.get("b5")).toBe(5001);
  });
  it("without pruning, the stub is an end point too", () => {
    expect([...l2EndPoints(coords, edges, 0).keys()].sort()).toEqual([
      "a0",
      "a9",
      "b5",
      "s1",
    ]);
  });
  it("a lone L2 node is an end point", () => {
    const one = new Map<string, V>([["x", [0, 0, 0]]]);
    expect([...l2EndPoints(one, [])]).toEqual([["x", 1]]);
  });
});

describe("selectRegions", () => {
  // 100 bins in a line along x, one bin (70 units) apart.
  const line = Array.from({ length: 100 }, (_, i) => [i * 70, 0, 0] as V);
  const none = line.map(() => 0);

  it("returns every bin when under the cap", () => {
    expect(selectRegions(line, none, 100).sort((a, b) => a - b)).toEqual(
      line.map((_, i) => i),
    );
  });
  it("spreads a capped selection over the whole neuron", () => {
    const xs = selectRegions(line, none, 5).sort((a, b) => a - b);
    expect(xs.length).toBe(5);
    expect(xs[0]).toBe(0);
    expect(xs[xs.length - 1]).toBe(99);
    for (let i = 1; i < xs.length; ++i)
      expect(xs[i] - xs[i - 1]).toBeLessThanOrEqual(26);
  });
  it("searches end points first, longest branch first, then the rest", () => {
    const tip = none.slice();
    tip[40] = 100;
    tip[10] = 5000;
    tip[70] = 2000;
    const order = selectRegions(line, tip, 6);
    expect(order.slice(0, 3)).toEqual([10, 70, 40]);
    expect(order.length).toBe(6);
  });
  it("spreads end points when there are more than the cap", () => {
    const tip = line.map(() => 10);
    const xs = selectRegions(line, tip, 3).sort((a, b) => a - b);
    expect(xs[0]).toBe(0);
    expect(xs[1]).toBeGreaterThanOrEqual(40);
    expect(xs[1]).toBeLessThanOrEqual(60);
    expect(xs[2]).toBe(99);
  });
  it("end points only", () => {
    const tip = none.slice();
    tip[5] = 1;
    tip[60] = 1;
    expect(selectRegions(line, tip, 50, true).sort((a, b) => a - b)).toEqual([
      5, 60,
    ]);
  });
});
