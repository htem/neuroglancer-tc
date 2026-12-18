import { describe, expect, it } from "vitest";
import { runPool } from "#src/layer/segmentation/twig_pool.js";

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

describe("runPool", () => {
  it("never runs more than `limit` at once", async () => {
    let running = 0;
    let peak = 0;
    const items = Array.from({ length: 40 }, (_, i) => i);
    await runPool(items, 8, async () => {
      running++;
      peak = Math.max(peak, running);
      await tick();
      running--;
    });
    expect(peak).toBe(8);
    expect(running).toBe(0);
  });

  it("keeps the order of the items, whatever order they finish in", async () => {
    const items = [30, 0, 20, 10, 5];
    const out = await runPool(items, 3, async (ms, index) => {
      await new Promise((resolve) => setTimeout(resolve, ms));
      return `${index}:${ms}`;
    });
    expect(out).toEqual(["0:30", "1:0", "2:20", "3:10", "4:5"]);
  });

  it("handles an empty list and a limit above the list length", async () => {
    expect(await runPool([], 8, async (x) => x)).toEqual([]);
    expect(await runPool([1, 2], 8, async (x) => x * 2)).toEqual([2, 4]);
  });

  it("rejects when a call rejects", async () => {
    await expect(
      runPool([1, 2, 3], 2, async (x) => {
        if (x === 2) throw new Error("boom");
        return x;
      }),
    ).rejects.toThrow("boom");
  });
});
