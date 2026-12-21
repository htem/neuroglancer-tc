/**
 * A Twig Capture row against today's graph: both sides by supervoxel, and
 * each row checked against the object its own contact is on, which after a
 * split may be the cut-off piece.
 */
import { describe, expect, it, vi } from "vitest";
import {
  pairIds,
  sinkRoots,
} from "#src/layer/segmentation/twig_capture_live.js";

const NEURON = 720575941000000001n;
const PIECE = 720575941000000002n;

const row = (sink?: string, source?: string) => ({
  merge_sink: sink ? { supervoxel_id: sink } : null,
  merge_source: source ? { supervoxel_id: source } : undefined,
  target_segment_id: "720575941000000099",
});

describe("pairIds", () => {
  it("shows both sides by supervoxel, neuron side first", () => {
    const { ids, supervoxels } = pairIds(row("11", "22"), () => NEURON);
    expect(ids).toEqual([11n, 22n]);
    expect([...supervoxels]).toEqual([11n, 22n]);
  });

  it("falls back to the neuron's root and the candidate's recorded root", () => {
    const { ids, supervoxels } = pairIds(row(), () => NEURON);
    expect(ids).toEqual([NEURON, 720575941000000099n]);
    expect(supervoxels.size).toBe(0);
  });
});

describe("sinkRoots", () => {
  // After a split: supervoxel 11 stayed on the neuron, 12 is on the cut-off
  // piece.
  const today = new Map<bigint, bigint>([
    [11n, NEURON],
    [12n, PIECE],
  ]);

  it("gives each row the object its own contact is on", async () => {
    const getRoot = vi.fn(async (sv: bigint) => today.get(sv)!);
    const of = sinkRoots(getRoot, { sv: "11", root: NEURON });
    expect(await of(row("11"))).toBe(NEURON);
    expect(await of(row("12"))).toBe(PIECE);
    expect(await of(row())).toBe(NEURON);
    // The anchor's root is known: only 12 was looked up.
    expect(getRoot).toHaveBeenCalledTimes(1);
  });

  it("looks a supervoxel up once however many rows share it", async () => {
    const getRoot = vi.fn(async (sv: bigint) => today.get(sv)!);
    const of = sinkRoots(getRoot, { sv: undefined, root: NEURON });
    await Promise.all([of(row("12")), of(row("12")), of(row("12"))]);
    expect(getRoot).toHaveBeenCalledTimes(1);
  });

  it("asks again after a failed lookup", async () => {
    let fail = true;
    const getRoot = vi.fn(async (sv: bigint) => {
      if (fail) throw new Error("timeout");
      return today.get(sv)!;
    });
    const of = sinkRoots(getRoot, { sv: undefined, root: NEURON });
    await expect(of(row("12"))).rejects.toThrow("timeout");
    await Promise.resolve();
    fail = false;
    expect(await of(row("12"))).toBe(PIECE);
  });

  it("a candidate already on the cut-off piece reads as joined to it", async () => {
    const getRoot = async (sv: bigint) => today.get(sv)!;
    const of = sinkRoots(getRoot, { sv: "11", root: NEURON });
    // source supervoxel 22 is on PIECE too
    const sourceRoot = PIECE;
    expect((await of(row("12", "22"))) === sourceRoot).toBe(true);
    expect((await of(row("11", "22"))) === sourceRoot).toBe(false);
  });
});
