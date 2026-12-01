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
  pairColor,
  pairColors,
} from "#src/layer/segmentation/twig_pair_colors.js";

describe("pairColors", () => {
  it("seed lime, candidate magenta", () => {
    const c = pairColors([
      { root: 1n, role: "seed" },
      { root: 2n, role: "candidate" },
    ]);
    expect(c.get(1n)).toBe(pairColor("seed"));
    expect(c.get(2n)).toBe(pairColor("candidate"));
    expect(pairColor("seed")).not.toBe(pairColor("candidate"));
  });

  it("every chain piece but the candidate is the seed's colour", () => {
    const c = pairColors([
      { root: 1n, role: "seed" },
      { root: 2n, role: "seed" },
      { root: 3n, role: "candidate" },
    ]);
    expect([c.get(1n), c.get(2n)]).toEqual([
      pairColor("seed"),
      pairColor("seed"),
    ]);
    expect(c.get(3n)).toBe(pairColor("candidate"));
  });

  it("a candidate already merged into the seed reads as the seed", () => {
    for (const order of [
      ["seed", "candidate"],
      ["candidate", "seed"],
    ] as const) {
      const c = pairColors(order.map((role) => ({ root: 7n, role })));
      expect(c.get(7n)).toBe(pairColor("seed"));
    }
  });
});
