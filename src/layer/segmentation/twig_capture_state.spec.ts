/**
 * TwigCaptureState: links made before the filter facets must keep working.
 *
 * mito replaced a pair of hideMito/mitoOnly booleans on 2026-10-06. Links
 * carrying the old keys are already pasted into chats and tickets, and a
 * state restore that silently drops them would change what a shared link
 * shows without saying so -- the reader would be looking at a different set
 * of candidates from the sender and neither would know.
 */
import { describe, expect, it } from "vitest";
import { TwigCaptureState } from "#src/layer/segmentation/twig_capture_tab.js";

function restored(obj: unknown) {
  const s = new TwigCaptureState();
  s.restoreState(obj);
  return s;
}

describe("TwigCaptureState legacy links", () => {
  it("maps hideMito to mito=hide", () => {
    expect(restored({ hideMito: true }).mito).toBe("hide");
  });

  it("maps mitoOnly to mito=only", () => {
    expect(restored({ mitoOnly: true }).mito).toBe("only");
  });

  it("falls back to the default (hide) when neither is set", () => {
    expect(restored({ minProb: 0.9 }).mito).toBe("hide");
  });

  it("keeps the other legacy fields", () => {
    const s = restored({
      catalogUrl: "https://example.org/x/",
      file: "648518347601362272_20261002_164317.json",
      candidate: "648518347517868507",
      minProb: 0.5,
      hideMito: true,
      sortKey: "synapses",
    });
    expect(s.catalogUrl).toBe("https://example.org/x/");
    expect(s.file).toBe("648518347601362272_20261002_164317.json");
    expect(s.candidate).toBe("648518347517868507");
    expect(s.minProb).toBe(0.5);
    expect(s.sortKey).toBe("synapses");
    expect(s.mito).toBe("hide");
  });

  it("defaults review to not reviewed, including for older links", () => {
    expect(restored({ hideMito: true }).review).toBe("none");
    expect(new TwigCaptureState().review).toBe("none");
  });

  it("keeps an explicit review: any in the link", () => {
    const s = new TwigCaptureState();
    s.review = "any";
    expect(s.toJSON()).toEqual({ review: "any" });
    expect(restored({ review: "any" }).review).toBe("any");
    expect(new TwigCaptureState().toJSON()).toBeUndefined();
  });

  it("prefers the new key when both somehow appear", () => {
    expect(restored({ hideMito: true, mito: "only" }).mito).toBe("only");
  });

  it("ignores junk rather than throwing", () => {
    // A restoreState that throws takes the whole viewer down, not one tab.
    expect(restored({ mito: "nonsense", review: 7 }).mito).toBe("hide");
    expect(restored({ mito: "nonsense", review: 7 }).review).toBe("none");
    expect(() => restored(null)).not.toThrow();
    expect(() => restored("a string")).not.toThrow();
  });

  it("defaults gap to any, and ignores junk", () => {
    expect(restored({ hideMito: true }).gap).toBe("any");
    expect(restored({ gap: "nonsense" }).gap).toBe("any");
    expect(restored({ gap: "only" }).gap).toBe("only");
  });

  it("round-trips gap through toJSON, and omits it at any", () => {
    const s = new TwigCaptureState();
    expect(s.toJSON()).toBeUndefined();
    s.gap = "hide";
    const t = new TwigCaptureState();
    t.restoreState(s.toJSON());
    expect(t.gap).toBe("hide");
  });

  it("round-trips the new facets through toJSON", () => {
    const s = new TwigCaptureState();
    s.mito = "only";
    s.review = "unsure";
    const json = s.toJSON()!;
    expect(json.mito).toBe("only");
    expect(json.review).toBe("unsure");
    expect(restored(json).mito).toBe("only");
    expect(restored(json).review).toBe("unsure");
  });

  it("emits nothing for an untouched tab", () => {
    expect(new TwigCaptureState().toJSON()).toBeUndefined();
  });

  it("round-trips maxProb, and leaves it out at the default", () => {
    const s = new TwigCaptureState();
    expect(s.maxProb).toBeNull();
    s.maxProb = 0.9;
    const json = s.toJSON()!;
    expect(json).toEqual({ maxProb: 0.9 });
    expect(restored(json).maxProb).toBe(0.9);
    s.maxProb = null;
    expect(s.toJSON()).toBeUndefined();
  });

  it("reads an old probOp <= link as 0..minProb", () => {
    const s = restored({ minProb: 0.5, probOp: "<=" });
    expect([s.minProb, s.maxProb]).toEqual([0, 0.5]);
    expect(restored({ minProb: 0.5 }).maxProb).toBeNull();
    expect(restored({ probOp: "<" }).maxProb).toBeNull();
  });
});

describe("TwigCaptureState neuron filters", () => {
  it("round-trips set filters and omits empty ones", () => {
    const s = new TwigCaptureState();
    expect(s.toJSON()).toBeUndefined();
    s.neuron = { super_class: "descending", flow: "" };
    expect(s.toJSON()).toEqual({ neuron: { super_class: "descending" } });
    expect(restored(s.toJSON()).neuron).toEqual({ super_class: "descending" });
  });
  it("drops unknown fields and non-string values", () => {
    expect(
      restored({ neuron: { super_class: 3, bogus: "x", status: "OK" } }).neuron,
    ).toEqual({ status: "OK" });
    expect(restored({ neuron: "descending" }).neuron).toEqual({});
  });
});

describe("TwigCaptureState ranges", () => {
  it("round-trips through a link and is absent by default", () => {
    const s = restored({ l2Min: 21, l2Max: 200, sitesMax: 1, emMin: 110 });
    expect(s.ranges).toEqual({
      l2: [21, 200],
      syn: [1, null],
      sites: [null, 1],
      contact: [null, null],
      em: [110, null],
    });
    expect(s.toJSON()).toEqual({
      l2Min: 21,
      l2Max: 200,
      sitesMax: 1,
      emMin: 110,
    });
    expect(new TwigCaptureState().toJSON()).toBeUndefined();
    expect(restored({ l2Min: "big" }).ranges.l2).toEqual([null, null]);
  });

  it("defaults to p >= 0.8, one synapse and hidden mito, and links say when cleared", () => {
    const s = new TwigCaptureState();
    expect([s.minProb, s.mito, s.ranges.syn]).toEqual([0.8, "hide", [1, null]]);
    s.minProb = 0.75;
    s.mito = "any";
    s.ranges.syn = [null, null];
    const json = s.toJSON()!;
    expect(json).toEqual({ minProb: 0.75, mito: "any", synMin: null });
    const t = restored(json);
    expect([t.minProb, t.mito, t.ranges.syn]).toEqual([
      0.75,
      "any",
      [null, null],
    ]);
  });

  it("reads the older single-bound links", () => {
    const s = restored({ l2: 200, syn: 5000, synOp: ">=" });
    expect(s.ranges.l2).toEqual([null, 200]);
    expect(s.ranges.syn).toEqual([5000, null]);
    expect(s.toJSON()).toEqual({ l2Max: 200, synMin: 5000 });
  });
});
