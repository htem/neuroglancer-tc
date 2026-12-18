/**
 * Twig Splitter: the two rules a real edit depends on.
 *
 * planPrefill decides which points go into graphene's multicut tool and
 * where; splitOutcome decides whether a finished multicut is recorded as a
 * split of the suggested site. Neither talks to a chunkedgraph here.
 */
import { describe, expect, it } from "vitest";
import {
  SPLIT_FIXTURE_NAME,
  SPLIT_FIXTURE_TEXT,
} from "#src/layer/segmentation/twig_splitter_fixture.js";
import type {
  ArmedSite,
  MulticutPoint,
  MulticutStateLike,
} from "#src/layer/segmentation/twig_splitter_prefill.js";
import {
  applyPrefill,
  completionConcerns,
  holdsPrefill,
  multicutInUse,
  planPrefill,
  siteSupervoxels,
  splitOutcome,
} from "#src/layer/segmentation/twig_splitter_prefill.js";
import { parseSplitResult } from "#src/layer/segmentation/twig_splitter_result.js";

const site = parseSplitResult(SPLIT_FIXTURE_NAME, SPLIT_FIXTURE_TEXT).sites[0];
const A = "76561197960265728";
const A1 = "76561197960265730";
const A2 = "76561197960265731";
const B = "76561197960265999";
const B1 = "76561197960266001";
const ROOT = 720575941234567890n;
const OTHER = 720575941234567999n;

/** BANC's graph layer: 16 x 16 x 45 nm voxels. */
const SCALE = [16, 16, 45];

const rootsAll = (root: bigint) =>
  new Map([A, A1, A2, B, B1].map((sv) => [sv, root]));

/** A stand-in for graphene's MulticutState, with its self-clearing focus. */
function fakeState() {
  const log: string[] = [];
  const set = (name: string) => {
    const values = new Set<MulticutPoint>();
    return {
      get size() {
        return values.size;
      },
      add(p: MulticutPoint) {
        log.push(`${name}.add`);
        values.add(p);
      },
      clear() {
        values.clear();
      },
      [Symbol.iterator]: () => values[Symbol.iterator](),
    };
  };
  const sinks = set("sinks");
  const sources = set("sources");
  let focus: bigint | undefined;
  const state = {
    focusSegment: {
      get value() {
        return focus;
      },
      set value(v: bigint | undefined) {
        log.push(`focus=${v}`);
        focus = v;
      },
    },
    sinks,
    sources,
    reset() {
      log.push("reset");
      focus = undefined;
      sinks.clear();
      sources.clear();
    },
  };
  return { state: state as MulticutStateLike, log };
}

describe("siteSupervoxels", () => {
  it("lists the two representative points first, then the extras", () => {
    expect(siteSupervoxels(site)).toEqual([A, B, A1, A2, B1]);
  });
});

describe("planPrefill", () => {
  it("puts side A in sinks and side B in sources, on today's root", () => {
    const plan = planPrefill(site, rootsAll(ROOT), SCALE);
    if (plan.kind !== "prefill") throw new Error(plan.kind);
    expect(plan.root).toBe(ROOT);
    expect(plan.sinks.map((p) => String(p.sv))).toEqual([A, A1, A2]);
    expect(plan.sources.map((p) => String(p.sv))).toEqual([B, B1]);
    expect(plan.dropped).toBe(0);
  });

  it("converts nm to the graph layer's coordinates, per axis", () => {
    const plan = planPrefill(site, rootsAll(ROOT), SCALE);
    if (plan.kind !== "prefill") throw new Error(plan.kind);
    // side A's point: [409840, 160880, 137227.5] nm on a 16 x 16 x 45 grid.
    expect(Array.from(plan.sinks[0].position)).toEqual([25615, 10055, 3049.5]);
    // Multiplying back by the scale, as the tool does at submit, gives nm.
    const back = Array.from(plan.sinks[0].position).map((v, i) => v * SCALE[i]);
    expect(back).toEqual([409840, 160880, 137227.5]);
    // Not nm: a position left in nm would be scaled a second time at submit.
    expect(plan.sinks[0].position[0]).not.toBe(409840);
  });

  it("follows a different, non-integer scale (FANC)", () => {
    const plan = planPrefill(site, rootsAll(ROOT), [17.2, 17.2, 45]);
    if (plan.kind !== "prefill") throw new Error(plan.kind);
    expect(plan.sinks[0].position[0]).toBeCloseTo(409840 / 17.2, 2);
    expect(plan.sinks[0].position[2]).toBeCloseTo(3049.5, 3);
  });

  it("drops an extra point that is on another root or unresolved", () => {
    const roots = rootsAll(ROOT);
    roots.set(A1, OTHER);
    roots.delete(B1);
    const plan = planPrefill(site, roots, SCALE);
    if (plan.kind !== "prefill") throw new Error(plan.kind);
    expect(plan.sinks.map((p) => String(p.sv))).toEqual([A, A2]);
    expect(plan.sources.map((p) => String(p.sv))).toEqual([B]);
    expect(plan.dropped).toBe(2);
  });

  it("drops a supervoxel that is repeated", () => {
    const doubled = {
      ...site,
      side_a: {
        ...site.side_a,
        extra_points: [
          ...site.side_a.extra_points,
          {
            supervoxel_id: A1,
            coordinate_nm: [1, 2, 3] as [number, number, number],
          },
        ],
      },
    };
    const plan = planPrefill(doubled, rootsAll(ROOT), SCALE);
    if (plan.kind !== "prefill") throw new Error(plan.kind);
    expect(plan.sinks.map((p) => String(p.sv))).toEqual([A, A1, A2]);
    expect(plan.dropped).toBe(1);
  });

  it("says already separated when the two sides have different roots", () => {
    const roots = rootsAll(ROOT);
    roots.set(B, OTHER);
    expect(planPrefill(site, roots, SCALE)).toEqual({
      kind: "separated",
      rootA: ROOT,
      rootB: OTHER,
    });
    // ...and needs no scale to say so.
    expect(planPrefill(site, roots, undefined).kind).toBe("separated");
  });

  it("plans nothing when a representative point could not be resolved", () => {
    const roots = rootsAll(ROOT);
    roots.delete(A);
    expect(planPrefill(site, roots, SCALE)).toEqual({ kind: "unresolved" });
    expect(planPrefill(site, new Map(), SCALE)).toEqual({ kind: "unresolved" });
  });

  it("plans nothing without a usable scale", () => {
    for (const scale of [undefined, [16, 16], [16, 0, 45], [16, NaN, 45]]) {
      expect(planPrefill(site, rootsAll(ROOT), scale)).toEqual({
        kind: "no-scale",
      });
    }
  });
});

describe("applyPrefill", () => {
  const plan = planPrefill(site, rootsAll(ROOT), SCALE);
  if (plan.kind !== "prefill") throw new Error(plan.kind);

  it("resets, then sets the focus, then adds the points", () => {
    const { state, log } = fakeState();
    applyPrefill(state, plan);
    expect(log).toEqual([
      "reset",
      `focus=${ROOT}`,
      "sinks.add",
      "sinks.add",
      "sinks.add",
      "sources.add",
      "sources.add",
    ]);
  });

  it("adds real supervoxels on the focus root, never the root as a point", () => {
    const { state } = fakeState();
    applyPrefill(state, plan);
    expect(state.focusSegment.value).toBe(ROOT);
    for (const p of [...state.sinks, ...state.sources]) {
      expect(p.rootId).toBe(ROOT);
      // The tool colours nothing for a point whose segmentId is its root.
      expect(p.segmentId).not.toBe(p.rootId);
    }
    expect([...state.sinks].map((p) => String(p.segmentId))).toEqual([
      A,
      A1,
      A2,
    ]);
    expect([...state.sources].map((p) => String(p.segmentId))).toEqual([B, B1]);
  });

  it("returns the points it placed, which is how ownership is told", () => {
    const { state } = fakeState();
    const placed = applyPrefill(state, plan);
    expect(placed.size).toBe(5);
    expect(holdsPrefill(state, placed)).toBe(true);
    expect(multicutInUse(state)).toBe(true);
  });
});

describe("holdsPrefill", () => {
  const plan = planPrefill(site, rootsAll(ROOT), SCALE);
  if (plan.kind !== "prefill") throw new Error(plan.kind);

  it("is false for an empty state, or with nothing placed", () => {
    const { state } = fakeState();
    expect(holdsPrefill(state, new Set())).toBe(false);
    expect(holdsPrefill(state, undefined)).toBe(false);
    expect(holdsPrefill(undefined, new Set())).toBe(false);
    expect(multicutInUse(state)).toBe(false);
  });

  it("stays true when graphene retargets the points to a new root", () => {
    const { state } = fakeState();
    const placed = applyPrefill(state, plan);
    // What MulticutState.replaceSegments does after an edit elsewhere.
    state.focusSegment.value = OTHER;
    for (const p of [...state.sinks, ...state.sources]) p.rootId = OTHER;
    expect(holdsPrefill(state, placed)).toBe(true);
  });

  it("is false once the reviewer has added a point of their own", () => {
    const { state } = fakeState();
    const placed = applyPrefill(state, plan);
    state.sinks.add({
      segmentId: 5n,
      rootId: ROOT,
      position: Float32Array.of(1, 2, 3),
    });
    expect(holdsPrefill(state, placed)).toBe(false);
  });

  it("is false for points placed entirely by hand", () => {
    const { state } = fakeState();
    state.focusSegment.value = ROOT;
    state.sinks.add({
      segmentId: 5n,
      rootId: ROOT,
      position: new Float32Array(3),
    });
    expect(holdsPrefill(state, new Set())).toBe(false);
    expect(multicutInUse(state)).toBe(true);
  });
});

describe("splitOutcome", () => {
  const armed: ArmedSite = {
    src: "split_720575941234567890_20261201_101500",
    site: site.id,
    root: ROOT,
    svA: BigInt(A),
    svB: BigInt(B),
  };
  const completion = {
    oldRoot: ROOT,
    newRoots: [11n, 12n],
    operationId: "812345",
  };

  it("records an executed split when the two sides now differ", () => {
    expect(splitOutcome(armed, completion, 11n, 12n)).toEqual({
      kind: "executed",
      cell: ROOT, // the root BEFORE the cut
      operationId: "812345",
    });
  });

  it("passes on a missing operation id rather than inventing one", () => {
    expect(
      splitOutcome(armed, { ...completion, operationId: undefined }, 11n, 12n),
    ).toEqual({ kind: "executed", cell: ROOT, operationId: undefined });
  });

  it("ignores a multicut on another root", () => {
    expect(
      splitOutcome(
        armed,
        { oldRoot: OTHER, newRoots: [11n, 12n], operationId: "1" },
        11n,
        12n,
      ),
    ).toEqual({ kind: "ignore" });
  });

  it("ignores every multicut when no site is armed", () => {
    expect(splitOutcome(undefined, completion, 11n, 12n)).toEqual({
      kind: "ignore",
    });
  });

  it("records nothing when the sides are still together", () => {
    expect(splitOutcome(armed, completion, 11n, 11n)).toEqual({
      kind: "elsewhere",
    });
  });

  it("records nothing for sides that were already apart before this cut", () => {
    // Another tab (or proofreader) had separated the sides: A on 900, B on
    // 901. The reviewer then cut something else on the stale root. The sides
    // differ afterwards, but this operation did not separate them, so the
    // row must not carry its id.
    const unrelated = { oldRoot: ROOT, newRoots: [50n, 51n], operationId: "7" };
    expect(splitOutcome(armed, unrelated, 900n, 901n)).toEqual({
      kind: "apart-before",
    });
    // One side on a new root is still not this cut separating the two.
    expect(splitOutcome(armed, unrelated, 50n, 901n)).toEqual({
      kind: "apart-before",
    });
    expect(splitOutcome(armed, unrelated, 900n, 51n)).toEqual({
      kind: "apart-before",
    });
    // A cut into three pieces: both sides on roots it made.
    expect(
      splitOutcome(
        armed,
        { ...unrelated, newRoots: [50n, 51n, 52n] },
        52n,
        50n,
      ),
    ).toMatchObject({ kind: "executed", operationId: "7" });
  });

  it("records nothing when a side could not be looked up", () => {
    expect(splitOutcome(armed, completion, undefined, 12n)).toEqual({
      kind: "unknown",
    });
    expect(splitOutcome(armed, completion, 11n, undefined)).toEqual({
      kind: "unknown",
    });
  });

  it("follows its own points to a newer root of the same cell", () => {
    // An edit elsewhere replaced ROOT by OTHER; graphene retargeted the
    // placed points, and the cut was then submitted on OTHER.
    const retargeted = {
      oldRoot: OTHER,
      newRoots: [11n, 12n],
      operationId: "9",
      sinks: [{ segmentId: BigInt(A) }, { segmentId: BigInt(A1) }],
      sources: [{ segmentId: BigInt(B) }],
    };
    expect(completionConcerns(armed, retargeted)).toBe(true);
    expect(splitOutcome(armed, retargeted, 11n, 12n)).toEqual({
      kind: "executed",
      cell: OTHER,
      operationId: "9",
    });
    // Someone else's points on another root are still not ours.
    expect(
      completionConcerns(armed, {
        oldRoot: OTHER,
        sinks: [{ segmentId: BigInt(A) }],
        sources: [{ segmentId: 5n }],
      }),
    ).toBe(false);
  });
});
