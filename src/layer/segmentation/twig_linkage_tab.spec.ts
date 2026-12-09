/**
 * Chain row ordering: parents before children.
 *
 * The tab draws a chain row indented under a "└─" glyph, which
 * promises the row above is its parent. Sorting by probability broke that
 * promise -- see the orph_720575941392519830 case below, taken from a real
 * file -- so the ordering gets a test even though the rest of the tab does
 * not.
 */
import { describe, expect, it } from "vitest";
import { orderChainRows } from "#src/layer/segmentation/twig_linkage_tab.js";

const SEED = "seed";
const row = (id: string, parent?: string) => ({
  target_segment_id: id,
  parent_root: parent,
});

/** Every row's parent, if present at all, appears before it. */
function parentsFirst(
  out: { target_segment_id: string; parent_root?: string }[],
) {
  const at = new Map(out.map((c, i) => [c.target_segment_id, i]));
  return out.every((c, i) => {
    const p = c.parent_root === undefined ? undefined : at.get(c.parent_root);
    return p === undefined || p < i;
  });
}

describe("orderChainRows", () => {
  it("puts a parent before its child even when the child sorts higher", () => {
    // The real case: hop 2 "...340490" (p 0.988) outranked its own parent
    // hop 1 "...391340" (p 0.986), so it rendered one row ABOVE it.
    const incoming = [row("340490", "391340"), row("391340", SEED)];
    const out = orderChainRows(incoming, SEED);
    expect(out.map((c) => c.target_segment_id)).toEqual(["391340", "340490"]);
    expect(parentsFirst(out)).toBe(true);
  });

  it("keeps siblings in the order they arrived, so the sort control still works", () => {
    const incoming = [row("a", SEED), row("b", SEED), row("c", SEED)];
    expect(
      orderChainRows(incoming, SEED).map((c) => c.target_segment_id),
    ).toEqual(["a", "b", "c"]);
  });

  it("walks a branch depth-first before starting the next one", () => {
    const incoming = [
      row("a", SEED),
      row("b", SEED),
      row("a1", "a"),
      row("a2", "a"),
      row("b1", "b"),
    ];
    expect(
      orderChainRows(incoming, SEED).map((c) => c.target_segment_id),
    ).toEqual(["a", "a1", "a2", "b", "b1"]);
  });

  it("keeps a row whose parent was filtered out instead of dropping it", () => {
    // `gone` is not in the list -- minProb removed it. The child must still
    // be shown: hiding a candidate because of where its parent fell would
    // mean the reviewer never learns it exists.
    const incoming = [row("a", SEED), row("orphaned", "gone")];
    const out = orderChainRows(incoming, SEED);
    expect(out).toHaveLength(2);
    expect(out.map((c) => c.target_segment_id)).toContain("orphaned");
  });

  it("does not hang or drop rows when parent links form a cycle", () => {
    const incoming = [row("x", "y"), row("y", "x"), row("a", SEED)];
    const out = orderChainRows(incoming, SEED);
    expect(out).toHaveLength(3);
    expect(out[0].target_segment_id).toBe("a");
  });

  it("leaves a forward (non-chain) file untouched", () => {
    const incoming = [row("a"), row("b"), row("c")];
    expect(orderChainRows(incoming, SEED)).toBe(incoming);
    expect(orderChainRows([row("a", SEED)], undefined)).toHaveLength(1);
  });
});
