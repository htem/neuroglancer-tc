/**
 * @license
 * Copyright 2026 Google Inc.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// How the network hands patches to the GPU, without a GPU: a stand-in
// device that "computes" each patch's first value as its first logit when a
// pass is submitted, and answers read-backs a little later. What is checked
// is the scheduling: order, the in-flight window, batches, cancelling.

import { describe, expect, it } from "vitest";
import { R3dNetwork } from "#src/layer/segmentation/twig_inference/gpu/r3d_network.js";

const FLOATS = 8;

class FakeBuffer {
  data: Uint8Array;
  mapped = false;
  destroyed = false;
  constructor(
    readonly size: number,
    private readonly device: FakeDevice,
  ) {
    this.data = new Uint8Array(size);
  }
  mapAsync() {
    return new Promise<void>((resolve) =>
      setTimeout(() => {
        this.mapped = true;
        this.device.outstanding--;
        resolve();
      }, this.device.readDelay),
    );
  }
  getMappedRange() {
    return this.data.buffer.slice(0);
  }
  unmap() {
    this.mapped = false;
  }
  destroy() {
    this.destroyed = true;
  }
}

class FakeDevice {
  features = new Set<string>();
  lost = new Promise<never>(() => {});
  readDelay = 1;
  outstanding = 0;
  maxOutstanding = 0;
  /** Per submitted pass: patches, and each dispatch's name and groups. */
  passes: { n: number; steps: [string, number[]][] }[] = [];
  input = new FakeBuffer(4 * FLOATS * 4, this);
  packed = new FakeBuffer(4 * FLOATS, this);
  logits = new FakeBuffer(8 * 4, this);
  createBuffer({ size }: { size: number }) {
    return new FakeBuffer(size, this);
  }
  createCommandEncoder() {
    const steps: [string, number[]][] = [];
    const copies: (() => void)[] = [];
    let current = "";
    return {
      beginComputePass: () => ({
        setPipeline: (p: string) => (current = p),
        setBindGroup: () => {},
        dispatchWorkgroups: (...g: number[]) => steps.push([current, g]),
        end: () => {},
      }),
      copyBufferToBuffer: (
        src: FakeBuffer,
        so: number,
        dst: FakeBuffer,
        d: number,
        size: number,
      ) => copies.push(() => dst.data.set(src.data.subarray(so, so + size), d)),
      finish: () => ({ steps, copies }),
    };
  }
  queue = {
    writeBuffer: (
      b: FakeBuffer,
      offset: number,
      data: ArrayBuffer,
      dataOffset: number,
      size: number,
    ) => b.data.set(new Uint8Array(data, dataOffset, size), offset),
    submit: ([cmd]: {
      steps: [string, number[]][];
      copies: (() => void)[];
    }[]) => {
      const n = cmd.steps[cmd.steps.length - 1][1][0];
      const bytes = cmd.steps[0][0] === "unpack";
      const out = new Float32Array(this.logits.data.buffer);
      const floats = new Float32Array(this.input.data.buffer);
      for (let i = 0; i < n; ++i) {
        out[2 * i] = bytes ? this.packed.data[i * FLOATS] : floats[i * FLOATS];
        out[2 * i + 1] = this.passes.length;
      }
      for (const c of cmd.copies) c();
      this.passes.push({ n, steps: cmd.steps });
      this.outstanding++;
      this.maxOutstanding = Math.max(this.maxOutstanding, this.outstanding);
    },
    onSubmittedWorkDone: () => Promise.resolve(),
  };
  destroy() {}
}

function network(batch = 1) {
  const device = new FakeDevice();
  const step = (name: string, per: number) => ({
    name,
    pipeline: name,
    group: null,
    groups: (n: number) => [n * per, 1, 1] as const,
  });
  const net = new R3dNetwork(
    device,
    [step("conv", 10), step("head", 1)],
    [],
    device.input,
    device.logits,
    { buffer: device.packed, dispatch: step("unpack", 2) },
    FLOATS,
    0,
    "fake",
    batch,
  );
  return { device, net };
}

const floats = (v: number) => new Float32Array(FLOATS).fill(v);
const bytes = (v: number) => new Uint8Array(FLOATS).fill(v);

describe("R3dNetwork scheduling", () => {
  it("answers each patch with its own logits, in order", async () => {
    const { device, net } = network();
    const out = await net.logitsFor([floats(3), floats(1), floats(2)]);
    expect([out[0], out[2], out[4]]).toEqual([3, 1, 2]);
    // One pass a patch, in the order asked.
    expect([out[1], out[3], out[5]]).toEqual([0, 1, 2]);
    expect(device.passes.map((p) => p.n)).toEqual([1, 1, 1]);
    expect(net.stats.patches).toBe(3);
    expect(net.stats.passes).toBe(3);
  });

  it("takes bytes through the unpack dispatch, floats without it", async () => {
    const { device, net } = network();
    expect(net.takesBytes).toBe(true);
    const out = await net.logitsFor([bytes(7), floats(9)]);
    expect([out[0], out[2]]).toEqual([7, 9]);
    expect(device.passes[0].steps.map((s) => s[0])).toEqual([
      "unpack",
      "conv",
      "head",
    ]);
    expect(device.passes[1].steps.map((s) => s[0])).toEqual(["conv", "head"]);
    net.bytesAgree = false;
    expect(net.takesBytes).toBe(false);
  });

  it("is one stream for several callers, inside the window", async () => {
    const { device, net } = network();
    net.inFlight = 4;
    device.readDelay = 3;
    const a = net.logitsFor(Array.from({ length: 10 }, (_, i) => bytes(i)));
    const b = net.logitsFor(
      Array.from({ length: 10 }, (_, i) => bytes(100 + i)),
    );
    const [ra, rb] = await Promise.all([a, b]);
    expect(Array.from({ length: 10 }, (_, i) => ra[2 * i])).toEqual(
      Array.from({ length: 10 }, (_, i) => i),
    );
    expect(Array.from({ length: 10 }, (_, i) => rb[2 * i])).toEqual(
      Array.from({ length: 10 }, (_, i) => 100 + i),
    );
    // The first caller's patches were all submitted before the second's.
    expect(rb[1]).toBe(10);
    // The window was full, and the second caller did not wait for the
    // first to be read back: 20 passes with never more than 4 outstanding.
    expect(device.maxOutstanding).toBe(4);
    expect(device.passes).toHaveLength(20);
  });

  it("makes up batches from what is waiting, the last one short", async () => {
    const { device, net } = network(4);
    const out = await net.logitsFor(
      Array.from({ length: 10 }, (_, i) => bytes(i + 1)),
    );
    expect(Array.from({ length: 10 }, (_, i) => out[2 * i])).toEqual(
      Array.from({ length: 10 }, (_, i) => i + 1),
    );
    expect(device.passes.map((p) => p.n)).toEqual([4, 4, 2]);
    // A short batch dispatches fewer workgroups.
    expect(device.passes[2].steps).toEqual([
      ["unpack", [4, 1, 1]],
      ["conv", [20, 1, 1]],
      ["head", [2, 1, 1]],
    ]);
    expect(net.stats.patches).toBe(10);
    expect(net.stats.passes).toBe(3);
  });

  it("does not mix bytes and floats in a batch", async () => {
    const { device, net } = network(4);
    const out = await net.logitsFor([bytes(1), bytes(2), floats(3), bytes(4)]);
    expect([out[0], out[2], out[4], out[6]]).toEqual([1, 2, 3, 4]);
    expect(device.passes.map((p) => p.n)).toEqual([2, 1, 1]);
  });

  it("refuses patches not yet submitted when cancelled", async () => {
    const { device, net } = network();
    net.inFlight = 2;
    device.readDelay = 5;
    const stop = new AbortController();
    const all = Array.from({ length: 8 }, (_, i) =>
      net.logits(bytes(i), stop.signal).then(
        (v) => v[0],
        (e) => (e as Error).name,
      ),
    );
    setTimeout(() => stop.abort(), 2);
    const got = await Promise.all(all);
    expect(got.slice(0, 2)).toEqual([0, 1]);
    expect(got[7]).toBe("AbortError");
    expect(device.passes.length).toBeLessThan(8);
    // The network still works afterwards.
    expect((await net.logits(bytes(42)))[0]).toBe(42);
  });

  it("refuses a patch of the wrong size, and works on", async () => {
    const { net } = network();
    await expect(net.logits(new Float32Array(3))).rejects.toThrow(/8 values/);
    expect((await net.logits(floats(5)))[0]).toBe(5);
  });

  it("refuses work once closed", async () => {
    const { net } = network();
    net.destroy();
    await expect(net.logits(floats(1))).rejects.toThrow(/closed/);
  });
});
