import { describe, expect, it } from "vitest";
import type { DecisionRow } from "#src/layer/segmentation/twig_capture_decisions.js";
import {
  alignedVolume,
  decisionsAllowed,
  foldDecision,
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

  it("only no_merge says do not join", () => {
    expect(isNotAMerge("no_merge")).toBe(true);
    expect(isNotAMerge("new_neuron")).toBe(false);
  });
});
