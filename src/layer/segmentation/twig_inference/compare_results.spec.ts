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
import { compareResults } from "#src/layer/segmentation/twig_inference/compare_results.js";

const result = (): any => ({
  candidates: [
    { id: "cand_1", prob_merge: 0.9, confidence: 0.9, contact_voxels: 12 },
    { id: "cand_2", prob_merge: 0.4, confidence: 0.4, contact_voxels: 30 },
  ],
  rejected: { no_contact: 1, below_threshold: 1 },
  rejected_candidates: [
    { target_segment_id: "3", reason: "no_contact" },
    { target_segment_id: "4", reason: "below_threshold", prob_merge: 0.01 },
  ],
  site_scores: [
    { pair: "1", rank: 1, hop: 1, p: 0.9000001 },
    { pair: "2", rank: 1, hop: 1, p: 0.4 },
    { pair: "4", rank: 1, hop: 1, p: 0.01 },
  ],
});

describe("compareResults", () => {
  it("calls a result the same as itself, to the bit", () => {
    const c = compareResults(result(), result());
    expect(c.same).toBe(true);
    expect(c.exact).toBe(true);
    expect(c.sites).toEqual([3, 3]);
    expect(c.notes).toEqual([]);
  });

  it("accepts site scores within the tolerance, but not as exact", () => {
    const b = result();
    b.site_scores[0].p += 5e-6;
    const c = compareResults(result(), b);
    expect(c.same).toBe(true);
    expect(c.exact).toBe(false);
    expect(c.maxSiteDp).toBeCloseTo(5e-6, 9);
  });

  it("refuses site scores past the tolerance", () => {
    const b = result();
    b.site_scores[1].p += 2e-5;
    expect(compareResults(result(), b).same).toBe(false);
    expect(compareResults(result(), b, 1e-3).same).toBe(true);
  });

  it("sees rows that swap places", () => {
    const b = result();
    b.candidates.reverse();
    const c = compareResults(result(), b);
    expect(c.same).toBe(false);
    expect(c.rowsMoved).toBe(2);
  });

  it("sees a changed field, a missing row and a changed reject log", () => {
    const b = result();
    b.candidates[1].contact_voxels = 31;
    expect(compareResults(result(), b).rowsChanged).toBe(1);
    const c = result();
    c.candidates.pop();
    expect(compareResults(result(), c).rowsMoved).toBe(1);
    const d = result();
    d.rejected_candidates[0].reason = "local_overflow";
    d.rejected = { local_overflow: 1, below_threshold: 1 };
    const cmp = compareResults(result(), d);
    expect(cmp.rejectLogChanged).toBe(1);
    expect(cmp.rejectCountsSame).toBe(false);
    expect(cmp.same).toBe(false);
  });

  it("sees sites scored in another order", () => {
    const b = result();
    [b.site_scores[0], b.site_scores[1]] = [b.site_scores[1], b.site_scores[0]];
    const c = compareResults(result(), b);
    expect(c.sitesMoved).toBe(2);
    expect(c.same).toBe(false);
  });

  it("compares rows alone when site scores were not recorded", () => {
    const a: any = result();
    delete a.site_scores;
    const c = compareResults(a, result());
    expect(c.sites).toBeUndefined();
    expect(c.same).toBe(true);
  });
});
