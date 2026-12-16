import { describe, expect, it } from "vitest";
import type { DecisionRow } from "#src/layer/segmentation/twig_capture_decisions.js";
import {
  alignedVolume,
  decisionsAllowed,
  findDecision,
  foldDecision,
  foldRows,
  isNotAMerge,
} from "#src/layer/segmentation/twig_capture_decisions.js";

describe("twig_capture_decisions", () => {
  it("allows decisions on FANC now that its table exists", () => {
    expect(
      decisionsAllowed([
        "graphene://middleauth+https://cave.fanc-fly.com/segmentation/table/mar2021_prod",
      ]),
    ).toBe(true);
  });

  it("refuses a volume that is not on the allowlist", () => {
    expect(
      decisionsAllowed([
        "graphene://middleauth+https://cave.fanc-fly.com/segmentation/table/some_other_table",
      ]),
    ).toBe(false);
  });

  it("posts FANC annotations under its aligned volume, fanc_v4", () => {
    expect(alignedVolume("fanc_production_mar2021")).toBe("fanc_v4");
    expect(alignedVolume("brain_and_nerve_cord")).toBe("brain_and_nerve_cord");
    expect(alignedVolume("kronauer_ant")).toBe("kronauer_ant");
  });
});

describe("foldDecision: new_neuron is a note beside the pair verdict", () => {
  const row = (id: number, tag: string, extra = ""): DecisionRow => ({
    id,
    tag,
    cand: "2",
    tag2: `src=s;cand=2${extra}`,
    created: id,
  });
  const fold = (...rows: DecisionRow[]) =>
    rows.reduce<DecisionRow | undefined>(
      (prev, r) => foldDecision(prev, r),
      undefined,
    )!;

  it("merge then new neuron keeps merge and notes the cell", () => {
    const d = fold(row(1, "merge"), row(2, "new_neuron", ";cell=9;side=sink"));
    expect(d.tag).toBe("merge");
    expect(d.newNeuron).toEqual(["9"]);
  });

  it("new neuron then merge: merge wins, note kept", () => {
    const d = fold(row(1, "new_neuron", ";cell=9;side=sink"), row(2, "merge"));
    expect(d.tag).toBe("merge");
    expect(d.newNeuron).toEqual(["9"]);
  });

  it("new neuron alone still reads as reviewed", () => {
    const d = fold(row(1, "new_neuron", ";cell=9;side=source"));
    expect(d.tag).toBe("new_neuron");
    expect(d.newNeuron).toEqual(["9"]);
  });

  it("pair verdicts: latest wins, order of arrival irrelevant", () => {
    expect(fold(row(2, "no_merge"), row(1, "merge")).tag).toBe("no_merge");
    expect(fold(row(1, "merge"), row(2, "no_merge")).tag).toBe("no_merge");
  });

  it("merge then split needed keeps merge and notes the cell", () => {
    const d = fold(
      row(1, "merge"),
      row(2, "split_needed", ";cell=9;side=sink"),
    );
    expect(d.tag).toBe("merge");
    expect(d.splitNeeded).toEqual(["9"]);
  });

  it("split needed then not a merge: the verdict wins, note kept", () => {
    const d = fold(
      row(1, "split_needed", ";cell=8;side=source"),
      row(2, "no_merge"),
    );
    expect(d.tag).toBe("no_merge");
    expect(d.splitNeeded).toEqual(["8"]);
  });

  it("split needed alone reads as reviewed, and is not a verdict", () => {
    const d = fold(row(1, "split_needed", ";cell=8;side=source"));
    expect(d.tag).toBe("split_needed");
    expect(d.splitNeeded).toEqual(["8"]);
    expect(d.newNeuron).toBeUndefined();
  });

  it("both notes on one pair, beside a merge", () => {
    const d = fold(
      row(1, "new_neuron", ";cell=9;side=sink"),
      row(2, "split_needed", ";cell=8;side=source"),
      row(3, "merge"),
    );
    expect(d.tag).toBe("merge");
    expect(d.newNeuron).toEqual(["9"]);
    expect(d.splitNeeded).toEqual(["8"]);
  });

  it("only no_merge says do not join", () => {
    expect(isNotAMerge("no_merge")).toBe(true);
    expect(isNotAMerge("new_neuron")).toBe(false);
  });
});

describe("foldRows", () => {
  const row = (o: Record<string, unknown>) => ({
    id: 1,
    tag: "no_merge",
    created: 1,
    pt_root_id: "720575941596303909",
    pt2_root_id: "720575941598574213",
    tag2: "src=f;cand=720575941598574213;ctr=1,2,3",
    ...o,
  });
  it("finds a verdict under the candidate's root today as well", () => {
    const m = foldRows([row({ pt2_root_id: "720575941700000001" })]);
    expect(m.get("720575941598574213")?.tag).toBe("no_merge");
    const today = "720575941700000001";
    expect(findDecision(m, "720575941596303909", today)?.tag).toBe("no_merge");
  });
  it("does not carry the verdict to another neuron", () => {
    const m = foldRows([row({ pt2_root_id: "720575941700000001" })]);
    expect(findDecision(m, "720575941500000009", "720575941700000001")).toBe(
      undefined,
    );
    expect(m.get("720575941700000001")).toBe(undefined);
  });
  it("knows the neuron by its result file and by the list's own root", () => {
    const m = foldRows(
      [
        row({
          pt2_root_id: "720575941700000001",
          tag2: "src=orph_720575941500000007_20261201_1;cand=720575941598574213",
        }),
      ],
      "720575941500000008",
    );
    for (const n of ["720575941500000007", "720575941500000008"]) {
      expect(findDecision(m, n, "720575941700000001")?.tag).toBe("no_merge");
    }
  });
  it("lets the latest verdict win when two candidates are one root today", () => {
    const now = "720575941700000001";
    const m = foldRows([
      row({ id: 1, created: 1, pt2_root_id: now }),
      row({
        id: 2,
        created: 5,
        tag: "unsure",
        tag2: "src=f;cand=720575941598574299;ctr=1,2,3",
        pt2_root_id: now,
      }),
    ]);
    expect(findDecision(m, "720575941596303909", now)?.tag).toBe("unsure");
  });
  it("adds no alias when the root is unchanged or unknown", () => {
    expect(foldRows([row({})]).size).toBe(1);
    expect(foldRows([row({ pt2_root_id: null })]).size).toBe(1);
    expect(foldRows([row({ pt2_root_id: "0" })]).size).toBe(1);
  });
  it("adds no alias when the candidate was joined to the neuron", () => {
    const m = foldRows([
      row({ tag: "merge", pt2_root_id: "720575941596303909" }),
    ]);
    expect(m.size).toBe(1);
  });
  it("keeps a row recorded against the new id itself", () => {
    const m = foldRows([
      row({ pt2_root_id: "720575941700000001" }),
      row({
        id: 2,
        tag: "merge",
        tag2: "src=g;cand=720575941700000001;ctr=1,2,3",
        pt2_root_id: "720575941700000001",
      }),
    ]);
    expect(m.get("720575941700000001")?.tag).toBe("merge");
    expect(m.get("720575941598574213")?.tag).toBe("no_merge");
  });
  it("still lets the latest row for one candidate win", () => {
    const m = foldRows([
      row({ id: 5, created: 9, tag: "unsure" }),
      row({ id: 2, created: 3 }),
    ]);
    expect(m.get("720575941598574213")?.tag).toBe("unsure");
  });
});
