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
import type { ProofreadMark } from "#src/layer/segmentation/twig_capture_proofread.js";
import {
  isKnownCell,
  applyRow,
  outdatedRoots,
  proofreadTables,
  proofreadText,
} from "#src/layer/segmentation/twig_capture_proofread.js";

const A = "720575941555197697";
const B = "720575941668521137";

function blank(...roots: string[]) {
  const m = new Map<string, ProofreadMark>();
  for (const r of roots) m.set(r, { labels: [], current: false });
  return m;
}

describe("twig_capture_proofread", () => {
  it("knows each dataset's tables, and none for Aedes", () => {
    expect(proofreadTables("brain_and_nerve_cord").map(([t]) => t)).toEqual([
      "backbone_proofread",
    ]);
    expect(proofreadTables("fanc_production_mar2021")).toHaveLength(3);
    expect(proofreadTables("wclee_aedes_brain")).toEqual([]);
    expect(proofreadTables(undefined)).toEqual([]);
  });

  it("reads a mark on this exact root as current", () => {
    const m = blank(A);
    applyRow(
      m,
      { pt_root_id: A, valid_id: A, proofread: true },
      "backbone proofread",
    );
    expect(proofreadText(m.get(A)!, "brain_and_nerve_cord")).toBe(
      "backbone proofread",
    );
  });

  it("flags a mark made on an earlier version", () => {
    const m = blank(B);
    applyRow(
      m,
      { pt_root_id: B, valid_id: A, proofread: true },
      "backbone proofread",
    );
    expect(proofreadText(m.get(B)!, "brain_and_nerve_cord")).toBe(
      "backbone proofread (edited since)",
    );
  });

  it("any current mark wins over an old one, and labels accumulate", () => {
    const m = blank(B);
    applyRow(m, { pt_root_id: B, valid_id: A }, "first-pass proofread");
    applyRow(m, { pt_root_id: B, valid_id: B }, "second-pass proofread");
    applyRow(m, { pt_root_id: B, valid_id: B }, "second-pass proofread");
    expect(proofreadText(m.get(B)!, "fanc_production_mar2021")).toBe(
      "second-pass proofread",
    );
  });

  it("reads CAVE's out-of-date root error", () => {
    expect(
      outdatedRoots(
        "CAVE query on backbone_proofread failed (500): 400 Bad Request: " +
          "Some root_ids passed are not valid at the query timestamp: " +
          `[${A} ${B}]`,
      ),
    ).toEqual([A, B]);
    expect(outdatedRoots("something else")).toEqual([]);
    expect(proofreadText({ labels: [], current: false, outdated: true })).toBe(
      "root out of date",
    );
  });

  it("treats Postgres text 'f' as not proofread", () => {
    const m = blank(A);
    applyRow(
      m,
      { pt_root_id: A, valid_id: A, proofread: "f" },
      "backbone proofread",
    );
    expect(proofreadText(m.get(A)!, "brain_and_nerve_cord")).toBe(
      "not backbone proofread",
    );
    applyRow(
      m,
      { pt_root_id: A, valid_id: A, proofread: "t" },
      "backbone proofread",
    );
    expect(proofreadText(m.get(A)!, "brain_and_nerve_cord")).toBe(
      "backbone proofread",
    );
  });

  it("ignores proofread=false rows and roots it was not asked about", () => {
    const m = blank(A);
    applyRow(
      m,
      { pt_root_id: A, valid_id: A, proofread: false },
      "backbone proofread",
    );
    applyRow(m, { pt_root_id: B, valid_id: B }, "backbone proofread");
    expect(proofreadText(m.get(A)!, "fanc_production_mar2021")).toBe(
      "not proofread",
    );
    expect(m.has(B)).toBe(false);
  });
});

describe("recorded new neurons", () => {
  it('read "new neuron" only while no table marks them', () => {
    expect(
      proofreadText(
        { labels: [], current: true, newNeuron: true },
        "brain_and_nerve_cord",
      ),
    ).toBe("new neuron");
    expect(
      proofreadText(
        { labels: ["backbone proofread"], current: true, newNeuron: true },
        "brain_and_nerve_cord",
      ),
    ).toBe("backbone proofread");
  });
  it("count as known cells", () => {
    expect(isKnownCell({ labels: [], current: true, newNeuron: true })).toBe(
      true,
    );
    expect(isKnownCell({ labels: [], current: true })).toBe(false);
    expect(isKnownCell(undefined)).toBe(false);
  });
});
