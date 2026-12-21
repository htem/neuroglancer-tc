/**
 * TwigSplitterState: what a shared link carries for the Twig Splitter tab.
 *
 * Two properties matter. An untouched pane must add nothing to a link, and
 * no input, however broken, may throw: a restoreState that throws takes the
 * whole viewer down.
 */
import { describe, expect, it } from "vitest";
import {
  TWIG_SPLITTER_JSON_KEY,
  TwigSplitterState,
} from "#src/layer/segmentation/twig_splitter_state.js";

function restored(obj: unknown) {
  const s = new TwigSplitterState();
  s.restoreState(obj);
  return s;
}

describe("TwigSplitterState", () => {
  it("has its own layer key, not the merge pane's", () => {
    expect(TWIG_SPLITTER_JSON_KEY).toBe("twigSplitter");
  });

  it("defaults to not reviewed, best score first, no threshold", () => {
    const s = new TwigSplitterState();
    expect(s.review).toBe("none");
    expect(s.sortKey).toBe("score");
    expect(s.minScore).toBe(0);
  });

  it("serialises to nothing when untouched", () => {
    expect(new TwigSplitterState().toJSON()).toBeUndefined();
    expect(restored({}).toJSON()).toBeUndefined();
    expect(restored(undefined).toJSON()).toBeUndefined();
  });

  it("emits only the fields that differ from the defaults", () => {
    const s = new TwigSplitterState();
    s.file = "split_1_20261201_101500.json";
    s.review = "split_unsure";
    expect(s.toJSON()).toEqual({
      file: "split_1_20261201_101500.json",
      review: "split_unsure",
    });
  });

  it("round-trips every field", () => {
    const full = {
      catalogUrl: "https://example.org/twigcapture_banc/split/",
      file: "split_720575941234567890_20261201_101500.json",
      site: "76561197960265728-76561197960265999",
      minScore: 0.5,
      review: "done",
      sortKey: "synapses",
      l2Min: 20,
      l2Max: 500,
      synMin: 5,
      synMax: 1000,
    };
    expect(restored(full).toJSON()).toEqual(full);
    expect(restored(restored(full).toJSON()).toJSON()).toEqual(full);
  });

  it("hides the proofread label only when a link says so", () => {
    const s = new TwigSplitterState();
    expect(s.hideProofread).toBe(false);
    s.restoreState({ hideProofread: true });
    expect(s.hideProofread).toBe(true);
    expect(s.toJSON()).toEqual({ hideProofread: true });
    s.restoreState({ hideProofread: "yes" });
    expect(s.hideProofread).toBe(false);
  });

  it("falls back to the default for an unknown review or sort", () => {
    expect(restored({ review: "merge" }).review).toBe("none");
    expect(restored({ review: 3 }).review).toBe("none");
    expect(restored({ sortKey: "prob" }).sortKey).toBe("score");
    expect(restored({ sortKey: null }).sortKey).toBe("score");
    for (const review of [
      "none",
      "any",
      "done",
      "split_executed",
      "split_rejected",
      "split_unsure",
    ]) {
      expect(restored({ review }).review).toBe(review);
    }
    for (const sortKey of ["score", "size", "file"]) {
      expect(restored({ sortKey }).sortKey).toBe(sortKey);
    }
  });

  it("keeps the score threshold within 0..1 and ignores a non-number", () => {
    expect(restored({ minScore: 7 }).minScore).toBe(1);
    expect(restored({ minScore: -1 }).minScore).toBe(0);
    expect(restored({ minScore: "0.5" }).minScore).toBe(0);
    expect(restored({ minScore: NaN }).minScore).toBe(0);
  });

  it("never throws on junk", () => {
    for (const junk of [
      null,
      undefined,
      0,
      "x",
      [],
      [1, 2],
      {
        file: 5,
        site: {},
        catalogUrl: [],
        minScore: {},
        review: {},
        sortKey: [],
      },
    ]) {
      expect(() => restored(junk)).not.toThrow();
      expect(restored(junk).toJSON()).toBeUndefined();
    }
  });

  it("tells the layer when it is restored", () => {
    const s = new TwigSplitterState();
    let n = 0;
    s.changed.add(() => n++);
    s.restoreState({ file: "split_1_20261201_101500.json" });
    expect(n).toBe(1);
  });

  it("has no size or synapse range by default, and drops bad ones", () => {
    const s = new TwigSplitterState();
    expect([s.l2Min, s.l2Max, s.synMin, s.synMax]).toEqual([
      null,
      null,
      null,
      null,
    ]);
    const bad = restored({ l2Min: "5", l2Max: -1, synMin: NaN, synMax: null });
    expect([bad.l2Min, bad.l2Max, bad.synMin, bad.synMax]).toEqual([
      null,
      null,
      null,
      null,
    ]);
    expect(bad.toJSON()).toBeUndefined();
  });
});
