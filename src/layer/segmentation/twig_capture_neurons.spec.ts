/**
 * neurons.json: the SeaTable annotations behind the tab's neuron filters.
 */
import { describe, expect, it } from "vitest";
import {
  BLANK,
  fieldOptions,
  hasNeuronFilters,
  LMB_DATASETS,
  lmbUrl,
  neuronLabel,
  parseNeuronMeta,
  parseSegmentProperties,
  passesNeuronFilters,
} from "#src/layer/segmentation/twig_capture_neurons.js";

const META = parseNeuronMeta({
  version: 1,
  fields: ["cell_type", "super_class", "cell_class", "status", "flow", "bogus"],
  neurons: {
    "1": {
      super_class: "descending",
      cell_type: "DNg30",
      status: ["BACKBONE_PROOFREAD"],
      flow: "efferent",
    },
    "2": {
      super_class: "descending",
      status: ["PARTIALLY_PROOFREAD", "TRACING_ISSUE"],
    },
    "3": { super_class: "kenyon_cell", cell_class: "clawed_kenyon_cell" },
    "4": { super_class: "kenyon_cell", status: "adequate" },
  },
});

describe("parseNeuronMeta", () => {
  it("keeps known fields only", () => {
    expect(META.fields).toEqual([
      "cell_type",
      "super_class",
      "cell_class",
      "status",
      "flow",
    ]);
  });
  it("reads a single-valued status (Aedes) as a list", () => {
    expect(META.neurons.get("4")!.status).toEqual(["adequate"]);
  });
  it("rejects other versions", () => {
    expect(() => parseNeuronMeta({ version: 2, neurons: {} })).toThrow();
  });
});

describe("passesNeuronFilters", () => {
  const a = (r: string) => META.neurons.get(r);
  it("passes everything with no filters", () => {
    expect(passesNeuronFilters(a("1"), {})).toBe(true);
    expect(passesNeuronFilters(undefined, {})).toBe(true);
  });
  it("matches single fields exactly", () => {
    expect(passesNeuronFilters(a("1"), { super_class: "descending" })).toBe(
      true,
    );
    expect(passesNeuronFilters(a("3"), { super_class: "descending" })).toBe(
      false,
    );
  });
  it("matches any one of a multi-valued status", () => {
    expect(passesNeuronFilters(a("2"), { status: "TRACING_ISSUE" })).toBe(true);
    expect(passesNeuronFilters(a("1"), { status: "TRACING_ISSUE" })).toBe(
      false,
    );
  });
  it("ANDs fields together", () => {
    const f = { super_class: "descending", status: "BACKBONE_PROOFREAD" };
    expect(passesNeuronFilters(a("1"), f)).toBe(true);
    expect(passesNeuronFilters(a("2"), f)).toBe(false);
  });
  it("BLANK selects neurons without the field, and unannotated ones", () => {
    expect(passesNeuronFilters(a("2"), { cell_type: BLANK })).toBe(true);
    expect(passesNeuronFilters(a("1"), { cell_type: BLANK })).toBe(false);
    expect(passesNeuronFilters(undefined, { cell_type: BLANK })).toBe(true);
    expect(passesNeuronFilters(undefined, { cell_type: "DNg30" })).toBe(false);
  });
});

describe("fieldOptions", () => {
  const roots = ["1", "2", "3", "4", "5"];
  it("counts values, most common first, BLANK last", () => {
    expect(fieldOptions(META, "super_class", roots, {})).toEqual([
      ["descending", 2],
      ["kenyon_cell", 2],
      [BLANK, 1],
    ]);
  });
  it("counts under the other fields' filters, not its own", () => {
    const f = { super_class: "descending" };
    expect(fieldOptions(META, "status", roots, f)).toEqual([
      ["BACKBONE_PROOFREAD", 1],
      ["PARTIALLY_PROOFREAD", 1],
      ["TRACING_ISSUE", 1],
    ]);
    expect(fieldOptions(META, "super_class", roots, f).length).toBe(3);
  });
});

describe("helpers", () => {
  it("labels by type, else class, else super class", () => {
    expect(neuronLabel(META.neurons.get("1"))).toBe("DNg30");
    expect(neuronLabel(META.neurons.get("3"))).toBe("clawed_kenyon_cell");
    expect(neuronLabel(META.neurons.get("2"))).toBe("descending");
    expect(neuronLabel(undefined)).toBe("");
  });
  it("knows when any filter is set", () => {
    expect(hasNeuronFilters({})).toBe(false);
    expect(hasNeuronFilters({ flow: "" })).toBe(false);
    expect(hasNeuronFilters({ flow: "efferent" })).toBe(true);
  });
});

describe("parseSegmentProperties", () => {
  const AEDES = LMB_DATASETS.wclee_aedes_brain;
  // The shape the LMB's transform-service actually returns, cut to 3 ids.
  const PROPS = {
    "@type": "neuroglancer_segment_properties",
    inline: {
      ids: ["648518347606497160", "648518347673977668", "648518347485777673"],
      properties: [
        {
          id: "labels",
          type: "label",
          values: [
            "cb_intrinsic|ALPN|ALIC_adPN",
            "<NA>|<NA>|<NA>",
            "cb_sensory|ORN|<NA>",
          ],
        },
        {
          id: "tags",
          type: "tags",
          tags: ["<NA>", "proofread", "fragment"],
          values: [[1], [0], []],
        },
      ],
    },
  };

  it("splits the label template into fields and reads the tag", () => {
    const meta = parseSegmentProperties(PROPS, AEDES);
    expect(meta.neurons.get("648518347606497160")).toEqual({
      super_class: "cb_intrinsic",
      cell_class: "ALPN",
      cell_type: "ALIC_adPN",
      status: ["proofread"],
    });
    // A column the service has no value for is absent, not "<NA>".
    expect(meta.neurons.get("648518347485777673")).toEqual({
      super_class: "cb_sensory",
      cell_class: "ORN",
    });
    // Every id is present, even one annotated with nothing at all.
    expect(meta.neurons.get("648518347673977668")).toEqual({});
    expect(meta.neurons.size).toBe(3);
  });

  it("offers a filter only for a field some neuron fills", () => {
    const meta = parseSegmentProperties(PROPS, AEDES);
    // flow is not asked for; status is, and one neuron has it.
    expect(meta.fields).toEqual([
      "super_class",
      "cell_class",
      "cell_type",
      "status",
    ]);
    const bare = parseSegmentProperties(
      { inline: { ids: ["1"], properties: [] } },
      AEDES,
    );
    expect(bare.fields).toEqual([]);
    expect(bare.neurons.get("1")).toEqual({});
  });

  it("names where it came from, and rejects anything else", () => {
    const meta = parseSegmentProperties(PROPS, AEDES);
    expect(meta.source).toBe("SeaTable (aedes)");
    expect(meta.origin).toBe("flyem.mrc-lmb.cam.ac.uk");
    expect(() => parseSegmentProperties({ inline: {} }, AEDES)).toThrow();
    expect(() => parseSegmentProperties(null, AEDES)).toThrow();
  });

  it("builds the templated url the service expects", () => {
    expect(lmbUrl(AEDES)).toBe(
      "https://flyem.mrc-lmb.cam.ac.uk/transform-service/" +
        "segmentation_annotations/aedes/live/" +
        "%7Bsuperclass%7D%7C%7Bclass%7D%7C%7Btype%7D/status/info",
    );
  });
});

describe("the LMB's per-project differences", () => {
  const BANC = LMB_DATASETS.brain_and_nerve_cord;

  it("asks each project for its own status column", () => {
    expect(lmbUrl(LMB_DATASETS.wclee_aedes_brain)).toContain("/status/info");
    expect(lmbUrl(BANC)).toContain("/banc_status/info");
    // The alias column rides along in the label template: one request.
    expect(lmbUrl(BANC)).toContain("%7C%7Broot_888%7D");
  });

  it("splits a status cell that holds a set of flags", () => {
    const meta = parseSegmentProperties(
      {
        inline: {
          ids: ["720575941652939029"],
          properties: [
            {
              type: "label",
              values: ["central_brain_intrinsic|<NA>|PLP191|0"],
            },
            {
              type: "tags",
              tags: ["CANNOT_TRACE,TOO_SMALL,UNROOTED"],
              values: [[0]],
            },
          ],
        },
      },
      BANC,
    );
    expect(meta.neurons.get("720575941652939029")).toEqual({
      super_class: "central_brain_intrinsic",
      cell_type: "PLP191",
      status: ["CANNOT_TRACE", "TOO_SMALL", "UNROOTED"],
    });
  });

  it("indexes the older root too, without shadowing a live one", () => {
    const meta = parseSegmentProperties(
      {
        inline: {
          ids: ["100", "200"],
          properties: [
            // 200's alias is 100, which is already a live id of its own.
            { type: "label", values: ["sc_a|c_a|t_a|900", "sc_b|c_b|t_b|100"] },
          ],
        },
      },
      BANC,
    );
    expect(meta.neurons.get("900")).toEqual(meta.neurons.get("100"));
    expect(meta.neurons.get("900")?.cell_type).toBe("t_a");
    // 100 keeps ITS OWN annotation, not 200's.
    expect(meta.neurons.get("100")?.cell_type).toBe("t_a");
    expect(meta.neurons.size).toBe(3);
  });
});
