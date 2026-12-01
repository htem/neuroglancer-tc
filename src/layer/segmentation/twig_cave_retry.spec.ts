import { describe, expect, it } from "vitest";
import {
  caveOutageText,
  isCaveOutage,
  retryThroughCaveOutage,
} from "#src/layer/segmentation/twig_cave_retry.js";
import {
  cpuWorkerCount,
  dealOut,
} from "#src/layer/segmentation/twig_inference/cpu_worker.js";

const http = (status: number) => Object.assign(new Error("x"), { status });

describe("isCaveOutage", () => {
  it("takes status 0, 429 and 5xx as an outage", () => {
    for (const s of [0, 429, 500, 502, 503]) {
      expect(isCaveOutage(http(s))).toBe(true);
    }
    expect(isCaveOutage(new TypeError("Failed to fetch"))).toBe(true);
  });
  it("does not take a refusal, a missing object or a cancel as one", () => {
    for (const s of [400, 401, 403, 404]) {
      expect(isCaveOutage(http(s))).toBe(false);
    }
    expect(isCaveOutage(new Error("bad json"))).toBe(false);
    expect(isCaveOutage(new DOMException("cancelled", "AbortError"))).toBe(
      false,
    );
  });
});

describe("retryThroughCaveOutage", () => {
  it("asks again until CAVE answers", async () => {
    let calls = 0;
    const waits: number[] = [];
    const r = await retryThroughCaveOutage(
      async () => {
        if (++calls < 3) throw http(0);
        return "ok";
      },
      { waitsS: [0, 0, 0], onWait: (_s, attempt) => waits.push(attempt) },
    );
    expect(r).toBe("ok");
    expect(calls).toBe(3);
    expect(waits).toEqual([1, 2]);
  });
  it("gives up after the last wait with the outage itself", async () => {
    let calls = 0;
    await expect(
      retryThroughCaveOutage(
        async () => {
          ++calls;
          throw http(503);
        },
        { waitsS: [0, 0] },
      ),
    ).rejects.toMatchObject({ status: 503 });
    expect(calls).toBe(3);
  });
  it("does not retry other failures", async () => {
    let calls = 0;
    await expect(
      retryThroughCaveOutage(
        async () => {
          ++calls;
          throw http(404);
        },
        { waitsS: [0, 0] },
      ),
    ).rejects.toMatchObject({ status: 404 });
    expect(calls).toBe(1);
  });
  it("stops waiting when cancelled", async () => {
    const abort = new AbortController();
    const p = retryThroughCaveOutage(
      async () => {
        throw http(0);
      },
      { waitsS: [60], signal: abort.signal, onWait: () => abort.abort() },
    );
    await expect(p).rejects.toMatchObject({ name: "AbortError" });
  });
  it("says the neuron is not at fault", () => {
    expect(caveOutageText(http(0))).toContain("network error");
    expect(caveOutageText(http(500))).toContain("HTTP 500");
  });
});

describe("CPU worker pool sizing", () => {
  it("leaves one core for the page and caps the count", () => {
    expect(cpuWorkerCount(undefined)).toBe(1);
    expect(cpuWorkerCount(1)).toBe(1);
    expect(cpuWorkerCount(2)).toBe(1);
    expect(cpuWorkerCount(4)).toBe(3);
    expect(cpuWorkerCount(16)).toBe(4);
    expect(cpuWorkerCount(16, 4)).toBe(2);
    expect(cpuWorkerCount(16, 8)).toBe(4);
  });
  it("deals patches out in order and evenly", () => {
    expect(dealOut(16, 3)).toEqual([
      [0, 6],
      [6, 11],
      [11, 16],
    ]);
    expect(dealOut(2, 4)).toEqual([
      [0, 1],
      [1, 2],
    ]);
    expect(dealOut(0, 3)).toEqual([]);
    expect(dealOut(5, 1)).toEqual([[0, 5]]);
  });
});
