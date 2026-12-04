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

/**
 * The merge classifier, run on the reviewer's machine.
 *
 * Three runtimes, chosen by `Backend`:
 * - **webgpu** (and auto, where the browser offers WebGPU): our own WebGPU
 *   network (gpu/, ported from Philipp Schlegel's Coda), which runs the r3d_18
 *   straight from the ONNX file's weights about 2-3x faster than ONNX
 *   Runtime's WebGPU path (BRIEF.md, "The model"). The first time a model is
 *   opened on a GPU it is checked against ONNX Runtime on two patches; if
 *   they disagree by more than PARITY_MAX_DP (or the network cannot be
 *   built), ONNX Runtime on WebGPU is used instead, and the verdict is kept
 *   per model and adapter so later opens skip the check.
 * - **webgpu-ort**: ONNX Runtime Web on WebGPU, the previous path.
 * - **wasm**: ONNX Runtime Web on the CPU, in a worker where the browser
 *   allows it (see cpu_worker.ts), so the viewer stays responsive.
 *
 * ONNX Runtime is loaded on first use from jsDelivr (pinned version) rather
 * than bundled, so the viewer build does not carry ~20 MB of wasm for people
 * who never run inference. The model bytes are cached in IndexedDB by URL,
 * so they are downloaded once per browser.
 */

import { CpuWorkerPool } from "#src/layer/segmentation/twig_inference/cpu_worker.js";
import { logEvent } from "#src/layer/segmentation/twig_inference/diagnostics.js";
import { readOnnx } from "#src/layer/segmentation/twig_inference/gpu/onnx_proto.js";
import { R3dNetwork } from "#src/layer/segmentation/twig_inference/gpu/r3d_network.js";
import { r3dPlan } from "#src/layer/segmentation/twig_inference/gpu/r3d_plan.js";
import type {
  ByteInput,
  Precision,
  Tile,
} from "#src/layer/segmentation/twig_inference/gpu/r3d_shaders.js";
import { ORT_VERSION } from "#src/layer/segmentation/twig_inference/ort_version.js";
import { PATCH_VOXELS } from "#src/layer/segmentation/twig_inference/volume_ops.js";
import {
  CACHE,
  idbGet,
  idbPut,
} from "#src/layer/segmentation/twig_local_results.js";

const ORT_URL = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort.webgpu.min.js`;

export type Backend = "auto" | "webgpu" | "webgpu-ort" | "wasm";

/** The WebGPU network's precision and tile shape (r3d_shaders.ts). */
export interface GpuOptions {
  precision?: Precision;
  tile?: Tile;
  /**
   * Patches a compute pass (default 1; R3dNetwork cuts it to what the GPU
   * can hold). The answers are the same; see BRIEF.md, "Round 5".
   */
  batch?: number;
}

/** Largest |p| difference from ONNX Runtime the WebGPU network may show. */
export const PARITY_MAX_DP = 1e-4;
/** The same for f16 storage (measured 1.2e-4 against f32 on 24 patches). */
export const PARITY_MAX_DP_F16 = 1e-3;
/** f16 storage, f32 arithmetic and accumulation: the "f16" GPU precision. */
export const F16_STORAGE: Precision = { store: "f16", math: "f32" };

let ortPromise: Promise<any> | undefined;

function loadOrt(): Promise<any> {
  const w = window as any;
  if (w.ort) return Promise.resolve(w.ort);
  if (!ortPromise) {
    ortPromise = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = ORT_URL;
      s.crossOrigin = "anonymous";
      s.onload = () => resolve(w.ort);
      s.onerror = () => {
        ortPromise = undefined;
        reject(new Error(`could not load ONNX Runtime Web from ${ORT_URL}`));
      };
      document.head.appendChild(s);
    });
  }
  return ortPromise;
}

export async function webgpuAvailable(): Promise<boolean> {
  try {
    const gpu = (navigator as any).gpu;
    if (!gpu) return false;
    return !!(await gpu.requestAdapter());
  } catch {
    return false;
  }
}

/** Model bytes from the IndexedDB cache, else downloaded and cached. */
export async function getModelBytes(
  url: string,
  onProgress?: (msg: string) => void,
): Promise<ArrayBuffer> {
  const key = `model:${url}`;
  const cached = await idbGet<ArrayBuffer>(CACHE, key);
  if (cached) return cached;
  onProgress?.("downloading model (once per browser)…");
  const r = await fetch(url);
  if (!r.ok) throw new Error(`model ${url}: HTTP ${r.status}`);
  const buf = await r.arrayBuffer();
  await idbPut(CACHE, key, buf);
  return buf;
}

/** Store model bytes chosen from a local file, under a `file:` key. */
export async function putLocalModel(file: File): Promise<string> {
  const url = `file:${file.name}:${file.size}`;
  await idbPut(CACHE, `model:${url}`, await file.arrayBuffer());
  return url;
}

/**
 * The EM byte as the model's float, in the arithmetic the pipeline always
 * used: (b / 255) * 2 - 1, rounded to float32 when stored.
 */
export const EM_LUT = Float32Array.from(
  { length: 256 },
  (_, b) => (b / 255) * 2 - 1,
);
/** A patch as bytes: one EM channel through EM_LUT, then the masks. */
export const PATCH_BYTES: ByteInput = { lutChannels: 1, lut: EM_LUT };

/** A patch as bytes: EM (0-255) then the two masks (0 or 1) of `x`. */
export function packPatch(em: Uint8Array, x: Float32Array): Uint8Array {
  const v = PATCH_VOXELS;
  const out = new Uint8Array(3 * v);
  out.set(em, 0);
  for (let k = v; k < 3 * v; ++k) out[k] = x[k];
  return out;
}

/** The model's floats for a packed patch. */
export function unpackPatch(b: Uint8Array): Float32Array {
  const v = PATCH_VOXELS;
  const x = new Float32Array(3 * v);
  for (let k = 0; k < v; ++k) x[k] = EM_LUT[b[k]];
  for (let k = v; k < 3 * v; ++k) x[k] = b[k];
  return x;
}

/** Packed patches expanded at once off the GPU network (memory: 3.5 MB each). */
const UNPACK_AT_ONCE = 16;

/** n patches packed in x, as views. */
function split(x: Float32Array, n: number): Float32Array[] {
  const per = 3 * PATCH_VOXELS;
  return Array.from({ length: n }, (_, i) =>
    x.subarray(i * per, (i + 1) * per),
  );
}

/** softmax(logits)[1] for n patches' logit pairs. */
function probs(logits: Float32Array, n: number, into = new Float32Array(n)) {
  for (let j = 0; j < n; ++j) {
    const a = logits[2 * j];
    const b = logits[2 * j + 1];
    const mx = Math.max(a, b);
    const ea = Math.exp(a - mx);
    const eb = Math.exp(b - mx);
    into[j] = eb / (ea + eb);
  }
  return into;
}

/**
 * Two deterministic test patches, like make_bench_assets.py's reference
 * patches: noisy EM and two masks (a straight boundary, then a disc in a
 * ring), so the check exercises both masks, the EM and every padded edge.
 */
export function parityPatches(): Float32Array {
  const [D, H, W] = [18, 128, 128];
  const v = D * H * W;
  const x = new Float32Array(2 * 3 * v);
  let seed = 12345;
  const rnd = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  for (let p = 0; p < 2; ++p) {
    const o = p * 3 * v;
    for (let i = 0; i < v; ++i) {
      // ~N(0, 0.4) clipped to [-1, 1], from the sum of four uniforms.
      const g = (rnd() + rnd() + rnd() + rnd() - 2) * 0.4 * Math.sqrt(3);
      x[o + i] = Math.max(-1, Math.min(1, g));
      const yy = Math.floor(i / W) % H;
      const xx = i % W;
      const r = Math.hypot(xx - 64, yy - 64);
      x[o + v + i] = p === 0 ? +(xx < 64) : +(r < 30);
      x[o + 2 * v + i] = p === 0 ? +(xx >= 66) : +(r > 33);
    }
  }
  return x;
}

/** A deterministic packed patch: every EM byte value, and both masks. */
export function bytePatch(): Uint8Array {
  const v = PATCH_VOXELS;
  const b = new Uint8Array(3 * v);
  let seed = 2463534242;
  for (let i = 0; i < v; ++i) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    b[i] = i < 256 ? i : seed >>> 24;
    const xx = i % 128;
    b[v + i] = +(xx < 60);
    b[2 * v + i] = +(xx >= 62);
  }
  return b;
}

export class MergeModel {
  private constructor(
    private ort: any,
    private session: any,
    readonly backend: "webgpu" | "wasm",
    /** The WebGPU network, when it runs the model instead of ONNX Runtime. */
    readonly gpu?: R3dNetwork,
    /** The CPU workers, when ONNX Runtime runs there. */
    private worker?: CpuWorkerPool,
  ) {}

  /** Calls to `scorePacked` off the GPU network, one after another. */
  private chain: Promise<unknown> = Promise.resolve();

  /** Storage precision of what scores the patches ("f32" off the GPU network). */
  get precision(): "f32" | "f16" {
    return this.gpu?.precision.store ?? "f32";
  }

  /** What scores the patches, for the result's benchmark block. */
  get runtime() {
    if (this.gpu)
      return `twig-capture webgpu r3d (Coda-derived${this.gpu.frugal ? ", unrolled" : ""}${this.gpu.precision.store === "f16" ? `, ${this.gpu.precision.store} storage ${this.gpu.precision.math} math` : ""}) on ${this.gpu.adapter}`;
    return `onnxruntime-web ${ORT_VERSION} (${this.backend}${this.worker ? `, ${this.worker.size} worker${this.worker.size > 1 ? "s" : ""}` : ""})`;
  }

  static async create(
    modelUrl: string,
    backend: Backend,
    onProgress?: (msg: string) => void,
    /** Force the Firefox shader form on or off (measuring only). */
    frugal?: boolean,
    /** The WebGPU network's precision and tile (default f32, Coda's tile). */
    gpuOptions: GpuOptions = {},
  ): Promise<MergeModel> {
    const bytes = await getModelBytes(modelUrl, onProgress);
    const useGpu =
      backend === "webgpu" ||
      backend === "webgpu-ort" ||
      (backend === "auto" && (await webgpuAvailable()));
    if (useGpu && backend !== "webgpu-ort") {
      // f16 needs shader-f16: without it (or if it fails its check), f32.
      const gpu =
        (await openGpuNetwork(
          modelUrl,
          bytes,
          onProgress,
          frugal,
          gpuOptions,
        )) ??
        (gpuOptions.precision
          ? await openGpuNetwork(modelUrl, bytes, onProgress, frugal, {
              ...gpuOptions,
              precision: undefined,
            })
          : undefined);
      if (gpu) return new MergeModel(undefined, undefined, "webgpu", gpu);
    }
    if (!useGpu) {
      const worker = await CpuWorkerPool.open(bytes, onProgress);
      if (worker)
        return new MergeModel(undefined, undefined, "wasm", undefined, worker);
    }
    const ort = await loadOrt();
    const { session, ep } = await ortSession(
      ort,
      bytes,
      useGpu,
      backend,
      onProgress,
    );
    return new MergeModel(ort, session, ep);
  }

  /**
   * p(merge) for n patches packed in x ([n, 3, 18, 128, 128] float32).
   */
  async score(x: Float32Array, n: number): Promise<Float32Array> {
    return this.scorePatches(split(x, n));
  }

  /** p(merge) for each patch ([3, 18, 128, 128] float32 each). */
  async scorePatches(patches: Float32Array[]): Promise<Float32Array> {
    return probs(await this.logits(patches), patches.length);
  }

  /** The network's two logits for each patch, before the softmax. */
  async logits(patches: Float32Array[]): Promise<Float32Array> {
    if (this.gpu) return this.gpu.logitsFor(patches);
    if (this.worker) return this.worker.logits(patches);
    return ortLogits(this.ort, this.session, patches);
  }

  /**
   * p(merge) for each packed patch (`packPatch`), in order. Scoring starts
   * at once, behind whatever was asked before, so a caller can hand over
   * the next region's patches while the last one's are still being scored
   * and the GPU never waits for a hand-over. On the WebGPU network the
   * bytes are uploaded as they are and expanded there; elsewhere they are
   * expanded here, a few at a time. Patches not yet started when `signal`
   * aborts are refused with an AbortError.
   */
  async scorePacked(
    patches: Uint8Array[],
    signal?: AbortSignal,
  ): Promise<Float32Array> {
    return probs(await this.logitsPacked(patches, signal), patches.length);
  }

  /** The network's two logits per packed patch; as `scorePacked`. */
  logitsPacked(
    patches: Uint8Array[],
    signal?: AbortSignal,
  ): Promise<Float32Array> {
    const n = patches.length;
    const gpu = this.gpu;
    if (gpu?.takesBytes) return gpu.logitsFor(patches, signal);
    const run = this.chain.then(async () => {
      const out = new Float32Array(2 * n);
      for (let k = 0; k < n; k += UNPACK_AT_ONCE) {
        if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
        const part = patches.slice(k, k + UNPACK_AT_ONCE).map(unpackPatch);
        out.set(await this.logits(part), 2 * k);
      }
      return out;
    });
    this.chain = run.catch(() => {});
    return run;
  }

  async release() {
    this.gpu?.destroy();
    this.worker?.close();
    await this.session?.release?.();
  }
}

async function ortSession(
  ort: any,
  bytes: ArrayBuffer,
  useGpu: boolean,
  backend: Backend,
  onProgress?: (msg: string) => void,
): Promise<{ session: any; ep: "webgpu" | "wasm" }> {
  const start = async (ep: "webgpu" | "wasm") => {
    if (ep === "wasm") {
      // Threads need crossOriginIsolated (COOP/COEP); without it ORT runs
      // single-threaded.
      ort.env.wasm.numThreads = self.crossOriginIsolated
        ? Math.min(navigator.hardwareConcurrency || 4, 8)
        : 1;
    }
    onProgress?.(
      `starting model on ${ep === "webgpu" ? "GPU (WebGPU)" : "CPU (WASM)"}…`,
    );
    logEvent("info", `starting ONNX Runtime ${ORT_VERSION} on ${ep}`);
    // Graph optimisation is safe for the Conv2d model (no Pad feeds a Conv).
    return ort.InferenceSession.create(bytes, {
      executionProviders: [ep],
      graphOptimizationLevel: "all",
    });
  };
  let ep: "webgpu" | "wasm" = useGpu ? "webgpu" : "wasm";
  let session;
  try {
    session = await start(ep);
  } catch (e) {
    // A GPU that advertises WebGPU but cannot run the model (old drivers,
    // missing features, some Windows/Intel setups) must not end the run
    // when the user asked for "auto": fall back to the CPU and say so.
    if (ep !== "webgpu" || backend !== "auto") throw e;
    logEvent("warn", "WebGPU session failed; falling back to CPU (WASM)", e);
    ep = "wasm";
    session = await start(ep);
  }
  logEvent(
    "info",
    `model ready on ${ep} (${(bytes.byteLength / 1e6).toFixed(1)} MB)`,
  );
  return { session, ep };
}

/**
 * Logits for each patch through an ONNX Runtime session, one at a time
 * (batch 1 measured fastest on Apple WebGPU; the CPU gains nothing).
 */
async function ortLogits(
  ort: any,
  session: any,
  patches: Float32Array[],
): Promise<Float32Array> {
  const out = new Float32Array(2 * patches.length);
  for (let i = 0; i < patches.length; ++i) {
    const t = new ort.Tensor("float32", patches[i], [1, 3, 18, 128, 128]);
    const res = await session.run({ x_local: t });
    out.set((res.logits.data as Float32Array).subarray(0, 2), 2 * i);
    t.dispose?.();
  }
  return out;
}

/**
 * The WebGPU network for this model, checked against ONNX Runtime the first
 * time on this adapter; undefined (with the reason logged) if it cannot be
 * built or does not match, so the caller falls back to ONNX Runtime.
 */
async function openGpuNetwork(
  modelUrl: string,
  bytes: ArrayBuffer,
  onProgress?: (msg: string) => void,
  frugal?: boolean,
  gpuOptions: GpuOptions = {},
): Promise<R3dNetwork | undefined> {
  let net: R3dNetwork | undefined;
  try {
    onProgress?.("starting model on GPU (WebGPU)…");
    net = await R3dNetwork.build(r3dPlan(readOnnx(new Uint8Array(bytes))), {
      frugal,
      ...gpuOptions,
      bytes: PATCH_BYTES,
    });
    const key =
      `gpuParity:v1:${modelUrl}:${net.adapter}` +
      (net.frugal ? ":frugal" : "") +
      (gpuOptions.precision
        ? `:${gpuOptions.precision.store}${gpuOptions.precision.math}`
        : "") +
      (gpuOptions.tile ? `:${Object.values(gpuOptions.tile).join("x")}` : "") +
      (net.batch > 1 ? `:batch${net.batch}` : "");
    let verdict = await idbGet<{ ok: boolean; maxDp: number }>(CACHE, key);
    if (!verdict) {
      onProgress?.("checking the GPU model against ONNX Runtime (once)…");
      const x = parityPatches();
      const ort = await loadOrt();
      const { session, ep } = await ortSession(ort, bytes, true, "webgpu");
      let ref: Float32Array;
      try {
        ref = probs(await ortLogits(ort, session, split(x, 2)), 2);
      } finally {
        await session.release?.();
      }
      const got = probs(await net.logitsFor(split(x, 2)), 2);
      const maxDp = Math.max(...[0, 1].map((i) => Math.abs(got[i] - ref[i])));
      const tol =
        net.precision.store === "f16" ? PARITY_MAX_DP_F16 : PARITY_MAX_DP;
      verdict = { ok: maxDp <= tol && Number.isFinite(maxDp), maxDp };
      logEvent(
        verdict.ok ? "info" : "warn",
        `WebGPU network vs ONNX Runtime (${ep}): max|dp| ${maxDp.toExponential(2)}` +
          ` (p ${[...got].map((v) => v.toFixed(6))} vs ${[...ref].map((v) => v.toFixed(6))})`,
      );
      await idbPut(CACHE, key, verdict);
    }
    if (!verdict.ok) {
      logEvent(
        "warn",
        `WebGPU network disagrees with ONNX Runtime on ${net.adapter} (max|dp| ${verdict.maxDp}); using ONNX Runtime`,
      );
      net.destroy();
      return undefined;
    }
    // Bytes in must give the floats' answer to the bit (it also compiles
    // and warms every pipeline before the first real patch).
    const packed = bytePatch();
    const [viaBytes, viaFloats] = await Promise.all([
      net.logitsFor([packed]),
      net.logitsFor([unpackPatch(packed)]),
    ]);
    if (viaBytes[0] !== viaFloats[0] || viaBytes[1] !== viaFloats[1]) {
      logEvent(
        "warn",
        `WebGPU network: byte input differs from float input on ${net.adapter} (${[...viaBytes]} vs ${[...viaFloats]}); uploading floats`,
      );
      net.bytesAgree = false;
    }
    logEvent(
      "info",
      `model ready on WebGPU network (${net.adapter}, ${(net.bytes / 1e6).toFixed(0)} MB GPU memory)`,
    );
    return net;
  } catch (e) {
    net?.destroy();
    logEvent("warn", "WebGPU network unavailable; using ONNX Runtime", e);
    return undefined;
  }
}

/**
 * For measuring from the console (BRIEF.md, "Measuring"):
 * `await twigCaptureModel.open(url, "webgpu")`, then `.score(x, n)`, or for
 * the WebGPU network `.gpu.profile(patch)`.
 */
(globalThis as any).twigCaptureModel = {
  open: (
    url: string,
    backend: Backend,
    frugal?: boolean,
    gpuOptions?: GpuOptions,
  ) => MergeModel.create(url, backend, undefined, frugal, gpuOptions),
  /**
   * The WebGPU network alone, with no ONNX Runtime check (measuring, and
   * what another model of this family, such as the split model's stages,
   * is built with): `extent` is the input's (depth, height, width), `bytes`
   * the byte input (default the merge patch's).
   */
  network: async (
    url: string,
    opts: GpuOptions & {
      frugal?: boolean;
      extent?: [number, number, number];
      bytes?: ByteInput;
      memoryBudget?: number;
    } = {},
  ) =>
    R3dNetwork.build(
      r3dPlan(readOnnx(new Uint8Array(await getModelBytes(url))), opts.extent),
      { bytes: PATCH_BYTES, ...opts },
    ),
  bytePatch,
  unpackPatch,
  parityPatches,
};

/**
 * For measuring (README, "Checking a change"): score the same `n` random
 * patches on the CPU with each worker count, and report patches per second
 * and the largest logit difference from the first count. From the console:
 * `await twigCaptureCheck.cpuSpeed("<model url>", [1, 3])`.
 */
async function cpuSpeed(modelUrl: string, counts = [1, 3], n = 12) {
  // Downloaded afresh: a measurement should not depend on the cache.
  const bytes = await (await fetch(modelUrl)).arrayBuffer();
  const per = 3 * 18 * 128 * 128;
  const patches = Array.from({ length: n }, (_, k) => {
    const p = new Float32Array(per);
    for (let i = 0; i < per; ++i)
      p[i] = ((i * 2654435761 + k * 97) % 255) / 255;
    return p;
  });
  const rows = [];
  let first: Float32Array | undefined;
  for (const count of counts) {
    const pool = await CpuWorkerPool.open(bytes, undefined, count);
    if (pool === undefined) throw new Error("no CPU worker");
    try {
      await pool.logits(patches.slice(0, pool.size)); // warm up
      const t0 = performance.now();
      const logits = await pool.logits(patches);
      const seconds = (performance.now() - t0) / 1000;
      first ??= logits;
      let maxDiff = 0;
      logits.forEach((v, i) => {
        maxDiff = Math.max(maxDiff, Math.abs(v - first![i]));
      });
      rows.push({
        workers: pool.size,
        seconds: +seconds.toFixed(1),
        patchesPerS: +(n / seconds).toFixed(3),
        maxLogitDiff: maxDiff,
      });
    } finally {
      pool.close();
    }
  }
  return rows;
}
((globalThis as any).twigCaptureCheck ??= {}).cpuSpeed = cpuSpeed;
