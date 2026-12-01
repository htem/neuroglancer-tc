/**
 * @license
 * Ported from Coda by Philipp Schlegel (https://github.com/navis-org/coda,
 * src/packs/seam/gpuAssessor), with changes for the Twig Capture model.
 *
 * MIT License
 *
 * Copyright (c) 2026 NAVis
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

/**
 * The Twig Capture model on WebGPU without ONNX Runtime: one compute pass a
 * patch. `r3d_plan.ts` says what to compute and `r3d_shaders.ts` how; this
 * owns the buffers, the pipelines and the submits.
 *
 * Coda's network.ts (Philipp Schlegel), cut down: everything is allocated
 * when the network is built and reused for every patch, so scoring a patch is
 * one upload, ~30 dispatches and a 24-byte read back.
 *
 * **Bytes in.** A patch given as bytes (`ByteInput`: the EM byte and 0/1
 * masks) is uploaded as it is, 0.9 MB instead of 3.5, and a first dispatch
 * expands it to the network's floats through a table made on the page, so
 * the floats are the ones the page used to make itself, to the bit.
 *
 * **Submitted in turn, read back together.** The buffers are shared between
 * patches, so patches are submitted one after another, but a patch's answer
 * is not awaited before the next is submitted: the queue runs submitted work
 * (and `writeBuffer`) in order, so patch n+1's upload cannot land before
 * patch n has been computed, and each patch copies its logits to a read-back
 * buffer of its own. Up to `IN_FLIGHT` patches are outstanding, which spares
 * every patch the round trip of a wait (Firefox's is ~100 ms, Coda measured).
 * The answers are the same to the bit either way.
 *
 * **One stream.** `logits` may be called for any number of patches by any
 * number of callers at once: they are submitted in the order asked, and the
 * in-flight window slides over all of them, so the GPU has the next patches
 * queued while it computes (it used to drain at the end of every call).
 */

import type { R3dPlan } from "#src/layer/segmentation/twig_inference/gpu/r3d_plan.js";
import type {
  ByteInput,
  Precision,
  Tile,
} from "#src/layer/segmentation/twig_inference/gpu/r3d_shaders.js";
import {
  convLayout,
  convShader,
  convWeightFloats,
  convWeightLayout,
  FLAT,
  DEFAULT_TILE,
  F32,
  frugalShaders,
  headShader,
  toHalfBits,
  headWeights,
  reduceShader,
  unpackGroups,
  unpackShader,
  voxelsOf,
} from "#src/layer/segmentation/twig_inference/gpu/r3d_shaders.js";

// GPUBufferUsage / GPUMapMode, as numbers (no @webgpu/types in this repo).
const MAP_READ = 0x1;
const COPY_SRC = 0x4;
const COPY_DST = 0x8;
const STORAGE_USE = 0x80;
const QUERY_RESOLVE = 0x200;
const MAP_MODE_READ = 0x1;
const STORAGE = STORAGE_USE | COPY_DST | COPY_SRC;

/**
 * Patches outstanding at once. Coda found nothing was bought past 12 for
 * the round trip of a wait; here the window is also what the GPU works
 * through while the page's main thread is busy (a region's label and
 * neighbour passes hold it for up to ~1.5 s, measured), so it is two
 * seconds of work deep. A queued patch costs its upload (0.9 MB as bytes).
 */
export const IN_FLIGHT = 48;

interface Dispatch {
  readonly name: string;
  readonly pipeline: any;
  readonly group: any;
  readonly groups: readonly [number, number, number];
}

/**
 * What the network has done since it was built. `gpuMs` is the GPU's own
 * time inside the compute passes, from timestamp queries (0 without the
 * `timestamp-query` feature: see `timestamps`); `submitMs` is the page's
 * time uploading and encoding.
 */
export interface NetworkStats {
  patches: number;
  gpuMs: number;
  submitMs: number;
}

export interface StepTiming {
  readonly name: string;
  readonly ms: number;
}

/**
 * A high-performance WebGPU device with the adapter's buffer limits.
 * `optional` features are asked for where the adapter has them.
 */
export async function r3dDevice(
  features: string[] = [],
  optional: string[] = [],
): Promise<{ device: any; adapter: string }> {
  const gpu = (navigator as any).gpu;
  if (!gpu) throw new Error("this browser offers no WebGPU");
  const adapter = await gpu.requestAdapter({
    powerPreference: "high-performance",
  });
  if (!adapter) throw new Error("WebGPU offered no adapter");
  const missing = features.filter((f) => !adapter.features.has(f));
  if (missing.length)
    throw new Error(`this GPU lacks WebGPU feature(s) ${missing.join(", ")}`);
  const device = await adapter.requestDevice({
    requiredFeatures: [
      ...features,
      ...optional.filter((f) => adapter.features.has(f)),
    ],
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });
  const info = adapter.info ?? {};
  const name =
    [info.vendor, info.architecture, info.description]
      .filter(Boolean)
      .join(" ") || "unknown adapter";
  return { device, adapter: name };
}

/** A built network: GPU objects only, so nothing of the plan or the file stays reachable. */
export class R3dNetwork {
  private queue: Promise<unknown> = Promise.resolve();
  /** Read-backs outstanding, oldest first (at most IN_FLIGHT). */
  private readonly flying: Promise<unknown>[] = [];
  /** The in-flight window (IN_FLIGHT; settable for measuring). */
  inFlight = IN_FLIGHT;
  private destroyed = false;
  private lost: string | undefined;
  private readonly spare: any[] = [];
  /** A two-entry timestamp query set and its resolve buffer, if offered. */
  private readonly clock: { set: any; resolved: any } | undefined;
  readonly stats: NetworkStats = { patches: 0, gpuMs: 0, submitMs: 0 };

  constructor(
    private readonly device: any,
    private readonly dispatches: readonly Dispatch[],
    private readonly owned: readonly any[],
    private readonly input: any,
    private readonly logitsBuffer: any,
    /** The byte input and its dispatch, when built with `bytes`. */
    private readonly packed: { buffer: any; dispatch: Dispatch } | undefined,
    /** Floats a patch holds. */
    readonly patchFloats: number,
    /** Multiply-adds x 2 per patch. */
    readonly flops: number,
    readonly adapter: string,
  ) {
    this.bytes = owned.reduce((n, b) => n + b.size, 0);
    if (device.features.has("timestamp-query")) {
      this.clock = {
        set: device.createQuerySet({ type: "timestamp", count: 2 }),
        resolved: device.createBuffer({
          size: 16,
          usage: QUERY_RESOLVE | COPY_SRC,
        }),
      };
    }
    void device.lost.then((info: any) => {
      this.lost = info.message || info.reason || "device lost";
    });
  }

  /** GPU memory held, in bytes: weights and every intermediate. */
  readonly bytes: number;
  /** Whether `stats.gpuMs` is measured (the device has timestamp queries). */
  get timestamps(): boolean {
    return this.clock !== undefined;
  }
  /** Built in the Firefox form (`frugalShaders`). */
  frugal = false;
  precision: Precision = F32;
  tile: Tile = DEFAULT_TILE;

  /**
   * `frugal`: the Firefox form of the shaders (unrolled inner loop), by
   * default where `frugalShaders` says so. The logits are the same either way.
   */
  static async build(
    plan: R3dPlan,
    opts: {
      splitTarget?: number;
      frugal?: boolean;
      precision?: Precision;
      tile?: Tile;
      /** Also take input as bytes (see `ByteInput`). */
      bytes?: ByteInput;
    } = {},
  ) {
    const precision = opts.precision ?? F32;
    const f16 = precision.store === "f16" || precision.math === "f16";
    const { device, adapter } = await r3dDevice(f16 ? ["shader-f16"] : [], [
      "timestamp-query",
    ]);
    const owned: any[] = [];
    const frugal = opts.frugal ?? frugalShaders();
    try {
      const net = await assemble(
        device,
        adapter,
        plan,
        owned,
        opts.splitTarget,
        frugal,
        precision,
        opts.tile ?? DEFAULT_TILE,
        opts.bytes,
      );
      net.frugal = frugal;
      net.precision = precision;
      net.tile = opts.tile ?? DEFAULT_TILE;
      return net;
    } catch (e) {
      for (const b of owned) b.destroy();
      device.destroy();
      throw e;
    }
  }

  /** Cleared if byte input was found to differ from float input here. */
  bytesAgree = true;
  /** Whether input can be given as bytes. */
  get takesBytes(): boolean {
    return this.packed !== undefined && this.bytesAgree;
  }

  /**
   * The two logits of one patch: the network's floats, or (if built with
   * `bytes`) its bytes. Patches are submitted in the order asked, with up to
   * IN_FLIGHT on the GPU at once, whoever asked. A patch not yet submitted
   * when `signal` aborts is refused with an AbortError.
   */
  logits(
    patch: Float32Array | Uint8Array,
    signal?: AbortSignal,
  ): Promise<[number, number]> {
    const sent = this.serial(async () => {
      while (this.flying.length >= this.inFlight) await this.flying.shift();
      if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
      const read = this.read(this.submit(patch));
      this.flying.push(read.catch(() => {}));
      // Wrapped, so the next patch is submitted without waiting for this
      // one's answer.
      return { read };
    });
    return sent.then((s) => s.read);
  }

  /** Logits (2 per patch) for these patches, in their order. */
  async logitsFor(
    patches: (Float32Array | Uint8Array)[],
    signal?: AbortSignal,
  ): Promise<Float32Array> {
    const out = new Float32Array(2 * patches.length);
    await Promise.all(
      patches.map((p, i) =>
        this.logits(p, signal).then((v) => {
          out[2 * i] = v[0];
          out[2 * i + 1] = v[1];
        }),
      ),
    );
    return out;
  }

  private serial<T>(f: () => Promise<T>): Promise<T> {
    const run = this.queue.then(f, f);
    this.queue = run.catch(() => {});
    return run;
  }

  private submit(patch: Float32Array | Uint8Array): any {
    if (this.destroyed) throw new Error("the WebGPU network has been closed");
    if (this.lost) throw new Error(`the GPU went away: ${this.lost}`);
    if (patch.length !== this.patchFloats)
      throw new Error(
        `a patch is ${this.patchFloats} values, got ${patch.length}`,
      );
    const bytes = patch instanceof Uint8Array;
    if (bytes && !this.packed)
      throw new Error("this network was not built to take bytes");
    if (!bytes && !(patch instanceof Float32Array))
      throw new Error("a patch is float32 or bytes");
    const t = performance.now();
    if (bytes) {
      // writeBuffer takes whole words: a last partial word is padded.
      let b: Uint8Array = patch;
      if (b.byteLength % 4) {
        b = new Uint8Array(Math.ceil(b.byteLength / 4) * 4);
        b.set(patch);
      }
      this.device.queue.writeBuffer(
        this.packed!.buffer,
        0,
        b.buffer,
        b.byteOffset,
        b.byteLength,
      );
    } else {
      this.device.queue.writeBuffer(
        this.input,
        0,
        patch.buffer,
        patch.byteOffset,
        patch.byteLength,
      );
    }
    // 8 bytes of logits, then the pass's begin and end times (ns, u64).
    const rb =
      this.spare.pop() ??
      this.device.createBuffer({ size: 24, usage: MAP_READ | COPY_DST });
    const enc = this.device.createCommandEncoder();
    const clock = this.clock;
    const pass = enc.beginComputePass(
      clock
        ? {
            timestampWrites: {
              querySet: clock.set,
              beginningOfPassWriteIndex: 0,
              endOfPassWriteIndex: 1,
            },
          }
        : undefined,
    );
    for (const d of bytes
      ? [this.packed!.dispatch, ...this.dispatches]
      : this.dispatches) {
      pass.setPipeline(d.pipeline);
      pass.setBindGroup(0, d.group);
      pass.dispatchWorkgroups(...d.groups);
    }
    pass.end();
    enc.copyBufferToBuffer(this.logitsBuffer, 0, rb, 0, 8);
    if (clock) {
      // In the same command buffer, so the next patch cannot overwrite them.
      enc.resolveQuerySet(clock.set, 0, 2, clock.resolved, 0);
      enc.copyBufferToBuffer(clock.resolved, 0, rb, 8, 16);
    }
    this.device.queue.submit([enc.finish()]);
    this.stats.submitMs += performance.now() - t;
    return rb;
  }

  private async read(rb: any): Promise<[number, number]> {
    // Unmapped whatever happens: a buffer left mapped refuses later mapAsync.
    try {
      await rb.mapAsync(MAP_MODE_READ);
      const range = rb.getMappedRange();
      const v = new Float32Array(range, 0, 2);
      this.stats.patches++;
      if (this.clock) {
        const ns = new BigUint64Array(range, 8, 2);
        // A clock that went backwards (allowed by the spec) counts nothing.
        if (ns[1] > ns[0]) this.stats.gpuMs += Number(ns[1] - ns[0]) / 1e6;
      }
      return [v[0], v[1]];
    } finally {
      rb.unmap();
      if (this.destroyed) rb.destroy();
      else this.spare.push(rb);
    }
  }

  /**
   * Each step timed alone, recorded `repeats` times in one submit and
   * divided, so the round trip of a wait is spread thin. For measuring only.
   */
  profile(patch: Float32Array, repeats = 30): Promise<StepTiming[]> {
    return this.serial(async () => {
      this.device.queue.writeBuffer(
        this.input,
        0,
        patch.buffer,
        patch.byteOffset,
        patch.byteLength,
      );
      await this.device.queue.onSubmittedWorkDone();
      const out: StepTiming[] = [];
      for (const d of this.dispatches) {
        const enc = this.device.createCommandEncoder();
        const pass = enc.beginComputePass();
        for (let r = 0; r < repeats; r++) {
          pass.setPipeline(d.pipeline);
          pass.setBindGroup(0, d.group);
          pass.dispatchWorkgroups(...d.groups);
        }
        pass.end();
        const t = performance.now();
        this.device.queue.submit([enc.finish()]);
        await this.device.queue.onSubmittedWorkDone();
        out.push({ name: d.name, ms: (performance.now() - t) / repeats });
      }
      return out;
    });
  }

  /** Refuse new work; free the GPU once what was submitted has finished. */
  destroy(): void {
    this.destroyed = true;
    void this.queue
      .then(() => this.device.queue.onSubmittedWorkDone())
      .catch(() => {})
      .then(() => {
        for (const b of this.owned) b.destroy();
        for (const b of this.spare.splice(0)) b.destroy();
        this.clock?.set.destroy();
        this.clock?.resolved.destroy();
        this.device.destroy();
      });
  }
}

async function assemble(
  device: any,
  adapter: string,
  plan: R3dPlan,
  owned: any[],
  splitTarget?: number,
  frugal = false,
  precision: Precision = F32,
  tile: Tile = DEFAULT_TILE,
  bytes?: ByteInput,
): Promise<R3dNetwork> {
  /** Bytes per stored activation or weight. */
  const SB = precision.store === "f16" ? 2 : 4;
  const limit = device.limits.maxStorageBufferBindingSize;
  const buffer = (bytes: number, mapped = false) => {
    if (bytes > limit)
      throw new Error(
        `a ${bytes}-byte buffer is past this GPU's ${limit}-byte binding limit`,
      );
    const b = device.createBuffer({
      size: Math.max(4, Math.ceil(bytes / 4) * 4),
      usage: STORAGE,
      mappedAtCreation: mapped,
    });
    owned.push(b);
    return b;
  };
  /** A new buffer filled through its mapped range: no staging copy. */
  const filled = (floats: number, fill: (into: Float32Array) => void) => {
    const b = buffer(floats * 4, true);
    fill(new Float32Array(b.getMappedRange(), 0, floats));
    b.unmap();
    return b;
  };
  /** A new buffer of these values as f16, through its mapped range. */
  const halves = (a: Float32Array<ArrayBufferLike>) => {
    const b = buffer(a.length * 2, true);
    const into = new Uint16Array(b.getMappedRange(), 0, a.length);
    for (let i = 0; i < a.length; ++i) into[i] = toHalfBits(a[i]);
    b.unmap();
    return b;
  };
  const upload = (a: Float32Array<ArrayBufferLike>) =>
    filled(a.length, (into) => into.set(a));

  const patchFloats = plan.input.reduce((a, b) => a * b, 1);
  const input = buffer(patchFloats * 4);
  const tensors = new Map<string, any>([["input", input]]);

  // Liveness: an activation's buffer is reused once its last reader has run.
  const lastUse = new Map<string, number>();
  plan.convs.forEach((c, i) => {
    lastUse.set(c.input, i);
    if (c.residual) lastUse.set(c.residual, i);
  });
  lastUse.set(plan.head.input, plan.convs.length);
  const free = new Map<number, any[]>();
  const take = (bytes: number) => free.get(bytes)?.pop() ?? buffer(bytes);
  const give = (name: string, b: any) => {
    if (name === "input") return;
    const list = free.get(b.size) ?? [];
    list.push(b);
    free.set(b.size, list);
  };

  const layouts = plan.convs.map((c) => convLayout(c, splitTarget, tile));
  const partialBytes = Math.max(
    4,
    ...plan.convs.map((c, i) =>
      layouts[i].splits > 1
        ? layouts[i].splits * c.cout * voxelsOf(c.outShape) * 4
        : 0,
    ),
  );
  const partial = buffer(partialBytes);

  const pipelines = new Map<string, Promise<any>>();
  const pipeline = (code: string) => {
    const had = pipelines.get(code);
    if (had) return had;
    const made: Promise<any> = device.createComputePipelineAsync({
      layout: "auto",
      compute: {
        module: device.createShaderModule({ code }),
        entryPoint: "main",
      },
    });
    pipelines.set(code, made);
    return made;
  };
  const bind = (pipe: any, buffers: any[]) =>
    device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: buffers.map((b, i) => ({ binding: i, resource: { buffer: b } })),
    });

  const dispatches: Dispatch[] = [];
  for (let i = 0; i < plan.convs.length; ++i) {
    const c = plan.convs[i];
    const L = layouts[i];
    const wbuf =
      SB === 4
        ? filled(convWeightFloats(c, L), (into) =>
            convWeightLayout(c, L, c.weight(), into),
          )
        : halves(convWeightLayout(c, L, c.weight()));
    const bias = upload(c.bias);
    const inp = tensors.get(c.input);
    const res = c.residual ? tensors.get(c.residual) : undefined;
    if (!inp || (c.residual && !res))
      throw new Error(`${c.name}: an input is not computed before it`);
    const out = take(c.cout * voxelsOf(c.outShape) * SB);
    tensors.set(c.output, out);
    const conv = await pipeline(
      convShader(c, L, { unrolled: frugal, precision }),
    );
    if (L.splits === 1) {
      dispatches.push({
        name: c.name,
        pipeline: conv,
        group: bind(
          conv,
          res ? [inp, wbuf, out, bias, res] : [inp, wbuf, out, bias],
        ),
        groups: L.groups,
      });
    } else {
      dispatches.push({
        name: `${c.name} (${L.splits} splits)`,
        pipeline: conv,
        group: bind(conv, [inp, wbuf, partial]),
        groups: L.groups,
      });
      const red = await pipeline(reduceShader(c, L.splits, precision));
      dispatches.push({
        name: `${c.name} sum`,
        pipeline: red,
        group: bind(
          red,
          res ? [partial, out, bias, res] : [partial, out, bias],
        ),
        groups: [Math.ceil((c.cout * voxelsOf(c.outShape)) / FLAT), 1, 1],
      });
    }
    // Free what this step read for the last time (never its own output).
    for (const name of [c.input, c.residual]) {
      if (name && lastUse.get(name) === i && name !== c.output) {
        give(name, tensors.get(name));
        tensors.delete(name);
      }
    }
  }
  const head = plan.head;
  const headIn = tensors.get(head.input);
  const logits = buffer(8);
  const hp = await pipeline(headShader(head, precision));
  dispatches.push({
    name: "head",
    pipeline: hp,
    group: bind(hp, [headIn, upload(headWeights(head)), logits]),
    groups: [1, 1, 1],
  });
  let packed: { buffer: any; dispatch: Dispatch } | undefined;
  if (bytes) {
    if (bytes.lut.length !== 256 || bytes.lutChannels > plan.input[0])
      throw new Error("byte input: a 256-entry table and a channel count");
    const up = await pipeline(
      unpackShader(
        patchFloats,
        bytes.lutChannels * (patchFloats / plan.input[0]),
      ),
    );
    const src = buffer(Math.ceil(patchFloats / 4) * 4);
    packed = {
      buffer: src,
      dispatch: {
        name: "bytes to floats",
        pipeline: up,
        group: bind(up, [src, upload(bytes.lut), input]),
        groups: unpackGroups(patchFloats),
      },
    };
  }
  return new R3dNetwork(
    device,
    dispatches,
    owned,
    input,
    logits,
    packed,
    patchFloats,
    plan.flops,
    adapter,
  );
}
