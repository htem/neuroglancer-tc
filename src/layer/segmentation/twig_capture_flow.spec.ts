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
import type { RowChoice } from "#src/layer/segmentation/twig_capture_flow.js";
import {
  isActionable,
  Linger,
  LINGER_MS,
  nextRow,
  shouldAdvance,
} from "#src/layer/segmentation/twig_capture_flow.js";

const on = { enabled: true, frozenStage: false, batchRunning: false };

describe("shouldAdvance", () => {
  it("moves on after every verdict, not only Merge", () => {
    const choices: RowChoice[] = [
      "merge",
      "no_merge",
      "unsure",
      "new_neuron",
      "split_needed",
      "stage",
    ];
    expect(choices.filter((c) => !shouldAdvance(c, on))).toEqual([]);
  });
  it("stays put when the option is off", () => {
    expect(shouldAdvance("merge", { ...on, enabled: false })).toBe(false);
    expect(shouldAdvance("no_merge", { ...on, enabled: false })).toBe(false);
  });
  it("stays put for an unstage, a frozen staged list or a running batch", () => {
    expect(shouldAdvance("unstage", on)).toBe(false);
    expect(shouldAdvance("unsure", { ...on, frozenStage: true })).toBe(false);
    expect(shouldAdvance("unsure", { ...on, batchRunning: true })).toBe(false);
  });
});

describe("nextRow", () => {
  const rows = ["a", "b", "c", "d"];
  it("takes the next row that is not skipped", () => {
    expect(nextRow(rows, 0, () => false)).toBe("b");
    expect(nextRow(rows, 0, (r) => r === "b")).toBe("c");
  });
  it("wraps to the top when nothing below is left", () => {
    expect(nextRow(rows, 3, () => false)).toBe("a");
    expect(nextRow(rows, 2, (r) => r === "d" || r === "a")).toBe("b");
  });
  it("gives nothing when every other row is skipped or the row is not listed", () => {
    expect(nextRow(rows, 1, (r) => r !== "b")).toBe(undefined);
    expect(nextRow(rows, -1, () => false)).toBe(undefined);
    expect(nextRow([], 0, () => false)).toBe(undefined);
  });
});

describe("Linger", () => {
  it("keeps a judged row for 60 s", () => {
    expect(LINGER_MS).toBe(60_000);
    const l = new Linger();
    l.add("r1", 1000);
    expect(l.has("r1")).toBe(true);
    expect(l.due(1000 + LINGER_MS - 1)).toEqual([]);
    expect(l.due(1000 + LINGER_MS)).toEqual(["r1"]);
    expect(l.nextDue()).toBe(1000 + LINGER_MS);
  });
  it("stays listed past its time until removed", () => {
    const l = new Linger();
    l.add("r1", 0);
    expect(l.has("r1")).toBe(true);
    expect(l.due(10 * LINGER_MS)).toEqual(["r1"]);
    expect(l.has("r1")).toBe(true);
    expect(l.remove(["r1"])).toBe(true);
    expect(l.has("r1")).toBe(false);
    expect(l.remove(["r1"])).toBe(false);
    expect(l.nextDue()).toBe(undefined);
  });
  it("restarts the clock on a second verdict", () => {
    const l = new Linger(100);
    l.add("r1", 0);
    l.add("r1", 50);
    expect(l.due(120)).toEqual([]);
    expect(l.due(150)).toEqual(["r1"]);
  });
  it("lets rows leave in the order they were judged", () => {
    const l = new Linger(100);
    l.add("a", 0);
    l.add("b", 30);
    expect(l.nextDue()).toBe(100);
    expect(l.due(110)).toEqual(["a"]);
    l.remove(l.due(110));
    expect(l.nextDue()).toBe(130);
    expect(l.size).toBe(1);
  });
});

describe("isActionable", () => {
  const pt = { supervoxel_id: "1", coordinate_nm: [0, 0, 0] };
  it("lists a row with both merge points", () => {
    expect(isActionable({ merge_sink: pt, merge_source: pt })).toBe(true);
  });
  it("hides a row missing either merge point", () => {
    expect(isActionable({ merge_sink: pt, merge_source: null })).toBe(false);
    expect(isActionable({ merge_sink: null, merge_source: pt })).toBe(false);
    expect(isActionable({})).toBe(false);
  });
  it("keeps a compact all-neurons row, whose index already filtered", () => {
    expect(isActionable({ _lite: true })).toBe(true);
  });
});
