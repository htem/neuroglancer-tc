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
 *
 * **Batches.** Built with `batch` > 1, a pass computes up to that many
 * patches (activations are [patch][C][D][H][W]; see `convShader`), and a
 * pass over fewer dispatches fewer workgroups. Each patch's sums are the
 * ones a pass of its own would make. One patch a pass is the default and
 * what the merge model runs with: its patch fills the GPU by itself. The
 * batch is for small inputs (the split model's low-resolution scan), where
 * a pass is too short to be worth a submit of its own.
 */

import { addMainThread } from "#src/layer/segmentation/twig_inference/diagnostics.js";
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
  /** Workgroups to dispatch for this many patches of a batch. */
  readonly groups: (patches: number) => readonly [number, number, number];
}

/** A patch waiting to be submitted, and who to tell. */
interface Waiting {
  readonly patch: Float32Array | Uint8Array;
  readonly signal?: AbortSignal;
  readonly resolve: (v: [number, number]) => void;
  readonly reject: (e: unknown) => void;
}

/**
 * What the network has done since it was built. `gpuMs` is the GPU's own
 * time inside the compute passes, from timestamp queries (0 without the
 * `timestamp-query` feature: see `timestamps`); `submitMs` is the page's
 * time uploading and encoding.
 */
export interface NetworkStats {
  patches: number;
  /** Compute passes (one a batch). */
  passes: number;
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
  /** Patches asked for and not yet submitted, in the order asked. */
  private readonly waiting: Waiting[] = [];
  private pumping = false;
  /** Batches submitted and not yet answered, oldest first. */
  private readonly flying: Promise<unknown>[] = [];
  /** The in-flight window, in patches (IN_FLIGHT; settable for measuring). */
  inFlight = IN_FLIGHT;
  private destroyed = false;
  private lost: string | undefined;
  private readonly spare: any[] = [];
  /** A two-entry timestamp query set and its resolve buffer, if offered. */
  private readonly clock: { set: any; resolved: any } | undefined;
  readonly stats: NetworkStats = {
    patches: 0,
    passes: 0,
    gpuMs: 0,
    submitMs: 0,
  };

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
    /** Patches a pass computes at most. */
    readonly batch: number,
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
      /**
       * Patches a pass (default 1), cut down to what the device's limits
       * and `memoryBudget` allow (`batchLimit`).
       */
      batch?: number;
      /** Bytes of activations the batch may take (default 512 MB). */
      memoryBudget?: number;
    } = {},
  ) {
    const precision = opts.precision ?? F32;
    const f16 = precision.store === "f16" || precision.math === "f16";
    const { device, adapter } = await r3dDevice(f16 ? ["shader-f16"] : [], [
      "timestamp-query",
    ]);
    const owned: any[] = [];
    const frugal = opts.frugal ?? frugalShaders();
    const tile = opts.tile ?? DEFAULT_TILE;
    try {
      const batch = Math.max(
        1,
        Math.min(
          Math.floor(opts.batch ?? 1),
          batchLimit(plan, {
            splitTarget: opts.splitTarget,
            tile,
            storeBytes: precision.store === "f16" ? 2 : 4,
            maxBinding: device.limits.maxStorageBufferBindingSize,
            maxGroups: device.limits.maxComputeWorkgroupsPerDimension,
            memoryBudget: opts.memoryBudget,
          }),
        ),
      );
      const net = await assemble(
        device,
        adapter,
        plan,
        owned,
        opts.splitTarget,
        frugal,
        precision,
        tile,
        opts.bytes,
        batch,
      );
      net.frugal = frugal;
      net.precision = precision;
      net.tile = tile;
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
   * `bytes`) its bytes. Patches are submitted in the order asked, `batch`
   * to a pass when that many are waiting, with up to `inFlight` on the GPU
   * at once, whoever asked. A patch not yet submitted when `signal` aborts
   * is refused with an AbortError.
   */
  logits(
    patch: Float32Array | Uint8Array,
    signal?: AbortSignal,
  ): Promise<[number, number]> {
    return new Promise((resolve, reject) => {
      this.waiting.push({ patch, signal, resolve, reject });
      if (!this.pumping) {
        this.pumping = true;
        // After the caller's own turn, so a caller handing over many
        // patches has them all waiting when the first batch is made up.
        queueMicrotask(() => void this.pump());
      }
    });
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

  /** Submit what is waiting, a batch at a time, inside the window. */
  private async pump() {
    try {
      while (this.waiting.length) {
        const window = Math.max(1, Math.ceil(this.inFlight / this.batch));
        // An answered batch takes itself off `flying`.
        while (this.flying.length >= window) await this.flying[0];
        // One batch: the next patches of one kind (floats or bytes).
        const group: Waiting[] = [];
        while (group.length < this.batch && this.waiting.length) {
          const w = this.waiting[0];
          if (
            group.length &&
            w.patch instanceof Uint8Array !==
              group[0].patch instanceof Uint8Array
          )
            break;
          this.waiting.shift();
          if (w.signal?.aborted)
            w.reject(new DOMException("cancelled", "AbortError"));
          else group.push(w);
        }
        if (!group.length) continue;
        let rb: any;
        try {
          rb = this.submit(group.map((w) => w.patch));
        } catch (e) {
          for (const w of group) w.reject(e);
          continue;
        }
        const answered: Promise<void> = this.read(rb, group.length)
          .then(
            (v) => group.forEach((w, i) => w.resolve([v[2 * i], v[2 * i + 1]])),
            (e) => group.forEach((w) => w.reject(e)),
          )
          .then(() => {
            this.flying.splice(this.flying.indexOf(answered), 1);
          });
        this.flying.push(answered);
      }
    } finally {
      this.pumping = false;
    }
  }

  /** Upload a batch (one kind) and encode its pass; its read-back buffer. */
  private submit(patches: (Float32Array | Uint8Array)[]): any {
    if (this.destroyed) throw new Error("the WebGPU network has been closed");
    if (this.lost) throw new Error(`the GPU went away: ${this.lost}`);
    const n = patches.length;
    const bytes = patches[0] instanceof Uint8Array;
    for (const patch of patches) {
      if (patch.length !== this.patchFloats)
        throw new Error(
          `a patch is ${this.patchFloats} values, got ${patch.length}`,
        );
      if (!bytes && !(patch instanceof Float32Array))
        throw new Error("a patch is float32 or bytes");
    }
    if (bytes && !this.packed)
      throw new Error("this network was not built to take bytes");
    const t = performance.now();
    const queue = this.device.queue;
    if (!bytes) {
      patches.forEach((p, i) =>
        queue.writeBuffer(
          this.input,
          i * this.patchFloats * 4,
          p.buffer,
          p.byteOffset,
          p.byteLength,
        ),
      );
    } else if (this.patchFloats % 4 === 0) {
      patches.forEach((p, i) =>
        queue.writeBuffer(
          this.packed!.buffer,
          i * this.patchFloats,
          p.buffer,
          p.byteOffset,
          p.byteLength,
        ),
      );
    } else {
      // writeBuffer takes whole words at word offsets: patches whose size
      // is not a multiple of four go up as one padded run.
      const all = new Uint8Array(Math.ceil((n * this.patchFloats) / 4) * 4);
      patches.forEach((p, i) => all.set(p as Uint8Array, i * this.patchFloats));
      queue.writeBuffer(this.packed!.buffer, 0, all.buffer, 0, all.byteLength);
    }
    // The logits (8 bytes a patch), then the pass's begin and end times
    // (ns, u64).
    const size = 8 * this.batch + 16;
    const rb =
      this.spare.pop() ??
      this.device.createBuffer({ size, usage: MAP_READ | COPY_DST });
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
      pass.dispatchWorkgroups(...d.groups(n));
    }
    pass.end();
    enc.copyBufferToBuffer(this.logitsBuffer, 0, rb, 0, 8 * this.batch);
    if (clock) {
      // In the same command buffer, so the next pass cannot overwrite them.
      enc.resolveQuerySet(clock.set, 0, 2, clock.resolved, 0);
      enc.copyBufferToBuffer(clock.resolved, 0, rb, 8 * this.batch, 16);
    }
    queue.submit([enc.finish()]);
    this.stats.submitMs += performance.now() - t;
    addMainThread("gpu_submit", performance.now() - t);
    return rb;
  }

  /** The logits of a submitted batch of `n` patches. */
  private async read(rb: any, n: number): Promise<Float32Array> {
    // Unmapped whatever happens: a buffer left mapped refuses later mapAsync.
    try {
      await rb.mapAsync(MAP_MODE_READ);
      const range = rb.getMappedRange();
      const v = new Float32Array(range, 0, 2 * n).slice();
      this.stats.patches += n;
      this.stats.passes++;
      if (this.clock) {
        const ns = new BigUint64Array(range, 8 * this.batch, 2);
        // A clock that went backwards (allowed by the spec) counts nothing.
        if (ns[1] > ns[0]) this.stats.gpuMs += Number(ns[1] - ns[0]) / 1e6;
      }
      return v;
    } finally {
      rb.unmap();
      if (this.destroyed) rb.destroy();
      else this.spare.push(rb);
    }
  }

  /** Resolves when nothing is waiting or on the GPU. */
  private async idle() {
    for (;;) {
      if (this.pumping) await new Promise((r) => setTimeout(r, 0));
      else if (this.flying.length) await Promise.all(this.flying);
      else return;
    }
  }

  /**
   * Each step timed alone, recorded `repeats` times in one submit and
   * divided, so the round trip of a wait is spread thin. For measuring only,
   * with nothing else being scored meanwhile.
   */
  profile(patch: Float32Array, repeats = 30): Promise<StepTiming[]> {
    return this.idle().then(async () => {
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
          pass.dispatchWorkgroups(...d.groups(1));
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
    void this.idle()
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
  batch = 1,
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
  const input = buffer(batch * patchFloats * 4);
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
        ? layouts[i].splits * batch * c.cout * voxelsOf(c.outShape) * 4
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
    const vo = voxelsOf(c.outShape);
    const out = take(batch * c.cout * vo * SB);
    tensors.set(c.output, out);
    const conv = await pipeline(
      convShader(c, L, { unrolled: frugal, precision }, batch),
    );
    const convGroups = (n: number) =>
      [Math.ceil((n * vo) / L.tile.n), L.groups[1], L.groups[2]] as const;
    if (L.splits === 1) {
      dispatches.push({
        name: c.name,
        pipeline: conv,
        group: bind(
          conv,
          res ? [inp, wbuf, out, bias, res] : [inp, wbuf, out, bias],
        ),
        groups: convGroups,
      });
    } else {
      dispatches.push({
        name: `${c.name} (${L.splits} splits)`,
        pipeline: conv,
        group: bind(conv, [inp, wbuf, partial]),
        groups: convGroups,
      });
      const red = await pipeline(reduceShader(c, L.splits, precision, batch));
      dispatches.push({
        name: `${c.name} sum`,
        pipeline: red,
        group: bind(
          red,
          res ? [partial, out, bias, res] : [partial, out, bias],
        ),
        groups: (n) => [Math.ceil((n * c.cout * vo) / FLAT), 1, 1],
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
  const logits = buffer(8 * batch);
  const hp = await pipeline(headShader(head, precision, batch));
  dispatches.push({
    name: "head",
    pipeline: hp,
    group: bind(hp, [headIn, upload(headWeights(head)), logits]),
    groups: (n) => [n, 1, 1],
  });
  let packed: { buffer: any; dispatch: Dispatch } | undefined;
  if (bytes) {
    if (bytes.lut.length !== 256 || bytes.lutChannels > plan.input[0])
      throw new Error("byte input: a 256-entry table and a channel count");
    const up = await pipeline(
      unpackShader(
        patchFloats,
        bytes.lutChannels * (patchFloats / plan.input[0]),
        batch,
      ),
    );
    const src = buffer(Math.ceil((batch * patchFloats) / 4) * 4);
    packed = {
      buffer: src,
      dispatch: {
        name: "bytes to floats",
        pipeline: up,
        group: bind(up, [src, upload(bytes.lut), input]),
        groups: (n) => unpackGroups(n * patchFloats),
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
    batch,
  );
}

/**
 * The most patches a pass can take for this plan: every buffer within the
 * device's binding limit, every dispatch within its workgroup limit, and
 * the activations within `memoryBudget` bytes (default 512 MB; at most four
 * activation buffers are alive at once, plus the input and the partial
 * sums). At least 1. The merge model's 18 x 128 x 128 patch takes ~85 MB a
 * patch; a small low-resolution cutout takes a few MB, so dozens fit.
 */
export function batchLimit(
  plan: R3dPlan,
  opts: {
    splitTarget?: number;
    tile?: Tile;
    storeBytes?: number;
    maxBinding?: number;
    maxGroups?: number;
    memoryBudget?: number;
  } = {},
): number {
  const tile = opts.tile ?? DEFAULT_TILE;
  const SB = opts.storeBytes ?? 4;
  const maxBinding = opts.maxBinding ?? 134217728;
  const maxGroups = opts.maxGroups ?? 65535;
  const budget = opts.memoryBudget ?? 512 * 1024 * 1024;
  const input = plan.input.reduce((a, b) => a * b, 1) * 4;
  let largest = input;
  let activation = 0;
  let partial = 0;
  let limit = Infinity;
  for (const c of plan.convs) {
    const L = convLayout(c, opts.splitTarget, tile);
    const vo = voxelsOf(c.outShape);
    const out = c.cout * vo * SB;
    activation = Math.max(activation, out);
    largest = Math.max(largest, out);
    // Voxel-axis workgroups, and the reduce pass's one-thread-per-element.
    limit = Math.min(limit, Math.floor((maxGroups * tile.n) / vo));
    if (L.splits > 1) {
      const part = L.splits * c.cout * vo * 4;
      partial = Math.max(partial, part);
      largest = Math.max(largest, part);
      limit = Math.min(limit, Math.floor((maxGroups * FLAT) / (c.cout * vo)));
    }
  }
  limit = Math.min(
    limit,
    Math.floor(maxBinding / largest),
    Math.floor(budget / (4 * activation + input + partial)),
    maxGroups,
  );
  return Math.max(1, limit);
}
