# In-browser Twig Capture: brief

Branch `browser-inference` (off `crantb`), started 2026-11-23.

## Goal

Run the Twig Capture merge model inside the viewer, on the reviewer's own
GPU or CPU, so anyone can ask "suggest merges for this fragment" with nothing
to install. The model and the image data are both fetched over the web: the
model as an ONNX file (radagast now, GCS later), and EM and segmentation from
the same sources neuroglancer already reads for BANC, Aedes and CRANTb.

The plan is to split the pipeline into one core that runs both in batch on
O2 and in the browser:

| part | batch (O2) | browser |
|---|---|---|
| fetch EM, segmentation, L2 graph | Python (cloudvolume, caveclient) | neuroglancer's chunk fetching, with the user's CAVE token |
| candidate finding and patch building | one I/O-free numpy module | the same module, run under Pyodide |
| model | ONNX on onnxruntime-gpu | ONNX on ONNX Runtime Web (WebGPU, else WASM) |

Steps:

1. Export the model to ONNX and check it against PyTorch. **Done.**
2. Score real-sized patches in the browser: correctness and speed. **Done
   (2026-11-23): exact on WebGPU at 83 ms/patch on an Apple M-series GPU,
   about 2 min per 1,500-candidate fragment** (the Conv2d rewrite, below).
3. Separate candidate finding and patch building (the `run_twigcapture_v2.py`
   region loop) from all I/O. Run it under Pyodide on neuroglancer's cutouts.
4. Move the batch runner onto the same module and ONNX model, so batch and
   browser cannot drift apart.

## The model

`LocalOnlyClassifier`: a torchvision `r3d_18` with a 3-channel stem and a
512→256→2 head, defined in twigcapture `scripts/model_utils.py`.

- **Input** `x_local`, float32 `[N, 3, 18, 128, 128]` in (z, y, x) order. The
  channels are:
  1. EM at 8 nm, scaled to [-1, 1];
  2. the neuron-side mask;
  3. the candidate-side mask.

  The masks come from 32 nm segmentation, upsampled ×4 in xy. This is how
  `run_twigcapture_v2.py` builds a patch (around line 1830).
- **Output** `logits [N, 2]`; p(merge) = softmax(logits)[:, 1].
- **Checkpoint:** `joint_finetune_20261123_105038` ep8, Kevin's combined
  Aedes+BANC model, fine-tuned on reviewer decisions.

### Our own WebGPU network (2026-11-25, adapted from Coda)

ONNX Runtime Web runs a 3D Conv on WebGPU through a naive per-voxel shader
(`Conv3DNaive`). Our Conv2d rewrite (below) sidestepped most of that, at
82 ms/patch, about 1.5 TFLOP/s for the model's ~124 GFLOP. Philipp
Schlegel's Coda (https://github.com/navis-org/coda,
`src/packs/seam/gpuAssessor`, MIT) went further for SEAM's 3D ResNet-18: no
ONNX Runtime at all, with every convolution an implicit matrix multiply in
WGSL. `src/layer/segmentation/twig_inference/gpu/` is that approach, ported
and generalised to our anisotropic patch:

- `onnx_proto.ts`: Coda's ONNX reader (initializers and nodes only).
- `r3d_plan.ts`: our r3d_18 as a fixed plan. Every weight is checked by
  shape. It reads either the Conv2d rewrite we serve
  (`local_fp32c2d.onnx`, with the depth taps unstacked again) or the plain
  3D export, so no new model file is needed. BN is folded into the conv
  biases by the export.
- `r3d_shaders.ts`: a 64 × 64 output tile per workgroup, 8 × 4 per thread,
  16 reduction terms per tile. Layers 3 and 4 split the reduction across
  workgroups and add the partial sums in a second pass. Bias, ReLU and the
  residual are folded into each conv. The head (pool, fc, ReLU, fc) is one
  workgroup.
- `r3d_network.ts`: buffers are allocated once and reused when dead, with
  one submit and an 8-byte read back per patch. Up to 12 patches are in
  flight.

**Measured (Apple M1 Max, 32-core GPU, Chrome, the published
`local_fp32c2d.onnx`):**

| | ms/patch | |
|---|---|---|
| ONNX Runtime 1.22, WebGPU (c2d) | 80.4 | |
| **our WebGPU network** | **40.7** | 3.0 TFLOP/s |

- **Parity:** max \|dp\| against ONNX Runtime is 1.2e-7 over 24 patches.
  ORT itself matches PyTorch exactly on the reference patches
  (p 0.8288575, 0.5244967).
- **Per step** (`gpu.profile`): stem 2.5 ms; each layer1 conv 5.1 ms
  (3.2 TFLOP/s, 82 ms of 41); layer2 convs 2.9; layer3 1.6; layer4 1.0.
  Every stage runs at 2.6–3.2 TFLOP/s, so what is left is the kernel's
  own speed (plain f32, no subgroups), not the plan. Coda's figures were
  measured on an M3 Max.
- **The page checks it the first time.** When a model is first opened on
  an adapter, two test patches are scored by both runtimes. If they differ
  by more than 1e-4, or the network cannot be built, ONNX Runtime is used.
  The verdict is kept in IndexedDB per model URL and adapter.
- **Device setting:** auto and **GPU (WebGPU)** use our network.
  **GPU (ONNX Runtime)** is the previous path.

**End to end** (Aedes `648518347555976042`: 36 regions, 2,477 patches,
432 suggestions, M1 Max). Busy seconds per phase (`benchmark.phase_seconds`):

| | total | model | em_cutout | sites (CPU) | sv_cutout | cand_l2 | sv_roots |
|---|---|---|---|---|---|---|---|
| before: ORT, one region at a time | 512 s | 205 | 111 | 105 | 34 | 34 | 18 |
| after: our network + overlap | 247–263 s | 164* | 90–101 | 90 | 26–32 | 33 | 32–39 |

\* Overlapped with everything else. Busy time includes waiting while the
page's main thread is busy with the next region, so it reads about
66 ms/patch, against 41 alone.

The suggestions are identical: the same 432 rows in the same order with
the same prob_merge, and the same rejects. The next bottleneck is the
page's own work: the CPU site building (~90 s) and the EM cutouts (~95 s,
JPEG decode included). These now set the pace, not the GPU.

**The search side (2026-11-25).** Once the GPU was fast, the page's own
work set the pace. With finer phases (`labels`, `touching`, `contacts`,
`sites`), N=1 on the reference root showed `contacts`
(`findContactSites`) at 107 s of 264 s. Each candidate scanned the whole
cutout to find its bounding box. `labelBoxes` now finds every candidate's
box in one pass. A region's search work (labels, neighbour search, partner
sizes, contact sites) also runs while the previous region fetches its EM
(`prepareRegion`); claims, rejects and scores stay in region order
(`finishRegion`). The EM pool went from 6 to 12. The results are identical
to the field (rows, p, rejects and reject log, at N=0 and N=1). N=1:
302 s → 226 s (contacts 107 → 69 s). What remains is mostly the
per-candidate dilations, the EM fetches (~93 s, overlapped) and the model.
Coda's search-side ideas (a step per queue, several ends at once) map onto
this overlap. A worker pool for the contact search is the next step if
needed.

**Round 3 (2026-11-25).**
- The contact search runs on neuroglancer's async-computation workers, one
  candidate's crop per task. It is identical, and the N=1 run takes 180 s
  (was 226).
- The fp16 path (setting "GPU precision") is off: it gives the same
  suggestion set but a ranking that differs in 20 places.
- Tile shapes are a parameter; none beat Coda's by more than 2%.
- "Stop at first confident site" (`early_stop_p` in the header) is opt-in.

See PR #2 for the numbers.

**Deferred from the PR #2 code review (notes, not changes):**
- `precomputed_reader.ts` has the reviewer's nits.
- ONNX Runtime still loads from the jsDelivr CDN rather than being
  bundled. Bundling would let it use ORT's own worker proxy, but it adds
  ~20 MB to the build.

**Round 4: scheduling (2026-11-25).**
- Every result's `benchmark.timeline` says how long the GPU was idle and
  what it waited for.
- BANC's S3 requests are spread over three equivalent hostnames
  (HTTP/1.1, 6 connections each).
- The next region's EM is prefetched into a 1,024-chunk cache.
- Queued patches are kept as bytes, so 512 can wait for the model
  (~450 MB).

Aedes N=1 runs in 157 s (was 174), with GPU idle 13% (was 28%). See
PR #2.

**Round 5: what the GPU waits for (2026-11-30).** M1 Max, Chrome.

*Measured first.* WebGPU timestamp queries give the GPU's own time in each
pass (`benchmark.gpu_pass_seconds`, `gpu_busy_pct`). They showed that the
"GPU busy" of round 4 was the time patches were *with* the model, not the
time the GPU computed:

| BANC `720575941461247472`, 3 regions + coverage, 581 patches | before |
|---|---|
| end to end | 52.8 s |
| patches with the model (`model`) | 29.3 s, 50.5 ms/patch |
| GPU computing (timestamps) | 23.8 s, 40.9 ms/patch: **45% of the run** |
| page expanding patches to floats (`unpack`) | 3.8 s, 6.5 ms/patch |
| page uploading 3.5 MB a patch (`gpu_submit`) | 2.4 s, 4.1 ms/patch |
| to the first patch | ~17 s (L2 graph, cutout, roots, search, EM) |

In the steady state of a larger BANC run (Delta7, 15 regions) the model
scored 11.8 patches/s against the 24.4/s the GPU can do: the GPU computed
48% of the time. The page's main thread, which feeds it, was held 73% of
the time, in tasks of up to 1.6 s (a region's label and neighbour passes),
and the 12 patches in flight last 0.5 s.

*What changed* (results identical: rows, reject log and every site's
unrounded p; see "Checking a change"):

1. **Bytes in, one stream** (38c19fb).
   - A patch is uploaded as its bytes (0.9 MB) and expanded on the GPU by a
     first dispatch, through a 256-entry table made with the arithmetic the
     page used, so the network's input is the same to the bit. Every open
     checks bytes against floats on a test patch; a GPU where they differ
     uploads floats.
   - `R3dNetwork.logits` is one stream for all callers, and a region's
     patches are handed over when the region is ready. The network no
     longer drains every 16 patches and between regions. Scores are still
     applied in region order.
   - The in-flight window is 48 patches (2 s of work), so the GPU has work
     while the main thread is held.
2. **The main thread** (28f5c49).
   - `touchingLabelsCenter` and each patch's EM checks (zero count,
     organelle features) run on the async-computation workers.
   - Masks are written as bytes straight into the patch: no 3.5 MB float
     array per site, held until its EM arrived (1.4 GB for a 400-site
     region).
   - The labels present and the relabelling use tables over the label
     indices instead of a Set and a Map over 4.8 million voxels.
   - `benchmark.main_thread_seconds` reports the pipeline's synchronous
     sections, and `main_thread_long_task_seconds` tasks over 50 ms.
3. **Overlap** (28f5c49). Partner sizes, coverage and contact sites of a
   region run together; a cutout's `roots_binary` batches go together; two
   regions are prepared ahead (`TUNING` in `pipeline.ts`,
   `twigCaptureTuning` in the console). The cutout prefetch used to
   refetch a region once the region prepared ahead had taken its cutout,
   and then stall on the two copies nobody took. It now skips them.
4. **The engine for other models** (5967357). `r3dPlan(graph, extent)`
   plans the same weights for any input size and reads the channel count
   from the stem. `R3dNetwork` can compute `batch` patches a pass. The
   merge model stays at one patch a pass, and its shaders are pinned by a
   digest in `r3d_plan.spec.ts`.

*Measured after step 1* (the same root and settings, the build at
38c19fb):

| BANC `720575941461247472`, 581 patches | before | after step 1 |
|---|---|---|
| end to end | 52.8 s | **44.7 s** |
| patches with the model | 29.3 s, 50.5 ms/patch | 23.7 s, 40.8 ms/patch |
| GPU computing | 23.8 s, 45% of the run | 23.6 s, 53% of the run |
| GPU computing while it has patches | 81% | 99.5% |
| patches/s while it has patches | 19.8 | 24.5 |
| page expanding to floats | 3.8 s | 0 (done on the GPU) |
| page uploading | 2.4 s | 1.2 s |
| to the first patch | ~17 s | 16.6 s |
| fetch, busy: EM / supervoxels / roots / partner sizes | 9.7 / 8.9 / 20.2 / 9.0 s | 7.0 / 9.0 / 14.1 / 9.6 s |
| result | 63 rows, 581 sites | the same, every p equal to the bit |

The fetch phases overlap each other and the model, so they do not add up.
What is left of this run is its start: 16.6 s before the GPU has anything,
which steps 2 and 3 are aimed at. In the larger run's steady state the
model went from 11.8 to 17 patches/s with step 1 alone; the GPU can do
24.4.

**Steps 2 to 4 are not measured end to end yet** (2026-11-30): the user
was working in the same browser. They pass the unit specs (the worker
tasks call the same functions; `patch_bytes.spec.ts`, `r3d_network.spec.ts`,
`r3d_plan.spec.ts`), but a before/after run with `twigCaptureCheck.compare`
is still due, on the BANC root above and on Aedes `648518347555976042`.
The same goes for the f16 delta on the new path and for a batched pass
against single passes on a real GPU.

*Tried or considered, and left.*
- **A faster kernel in f32.** Each output must stay the same sum of the
  same terms in the same order, which rules out Winograd, subgroup
  reductions and reordered taps. Tile shapes were swept in round 3. Not
  tried: reading weights and input straight from the storage buffers
  (no workgroup copy), which needs a GPU session to measure.
- **Masks, cutouts and resampling in compute shaders; chunks kept in GPU
  textures.** Once patches cross as bytes the page spends ~0.3 ms a patch
  uploading. The label volume a mask shader would need is 19 MB a region,
  and the EM a patch reads is 0.3 MB, so there is nothing left to win on
  the upload, and the CPU side of it moved to workers instead.
- **Reading back less.** A patch's read-back was already 8 bytes and
  already pipelined; it is 24 with the timestamps.
- **A batch for the merge model.** Its patch fills the GPU by itself
  (every stage runs at 2.6-3.2 TFLOP/s), so a batch can only save the
  per-pass overhead. Not measured yet.

**What the split model's stages need from this engine.** The Twig Splitter
(branch `splitter`, `SPLITTER.md`) scans a neuron in three stages. None is
built here; this is what each will need:
- **A, the no-EM ranker over L2 nodes:** no GPU. Its inputs are the L2
  cache attributes the merge pipeline already fetches (`getL2Attributes`,
  2,000 ids a request).
- **B, the low-resolution EM scan:** many small cutouts. Build the network
  with `r3dPlan(graph, [d, h, w])` for the scan's cutout and
  `R3dNetwork.build(plan, { batch, bytes })`: `batchLimit` says how many
  fit (25 cutouts of 9 x 32 x 32 within WebGPU's default binding limit,
  more with the adapter's). Hand every cutout to `logits()` as bytes; the
  network makes up the batches and keeps the window full. If the scan's
  model has another head or stem than r3d_18's, `r3d_plan.ts` has to learn
  it: the plan is a fixed architecture, not an ONNX interpreter.
- **C, the full-resolution two-mask model:** the merge model's input, so
  `MergeModel.scorePacked` as it is. Each site is scored in both mask
  orders (`p_merge_orders`): the second patch is the first with its two
  mask channels swapped, 0.9 MB of bytes and no second EM cutout.
- **Shared:** the EM chunk cache (`PrecomputedVolume`, 1,024 chunks), the
  S3 mirrors, `twigPatchChecks` on the workers, the timeline and
  `benchmark` fields, and `twigCaptureCheck.compare` for before/after.
- **Not there yet:** a batch whose patches differ only in their masks
  uploads the EM once per patch; f16 and the batch have not been measured
  together; `MAX_QUEUED_PATCHES` is counted in merge-sized patches.

**Firefox form.** The unrolled inner loop (Coda §18) is built for Firefox
on a Mac and is bit-identical (forced in Chrome: same p on 24 patches). It
is not measured in Firefox: release Firefox 141 on macOS has no WebGPU, so
those users run the CPU worker. Forced in Chrome on the M1 Max, it is 2x
slower.

**Measuring:** from the console, `m = await twigCaptureModel.open(url,
"webgpu")`, then `await m.scorePatches([...])`, or
`await m.gpu.profile(patch, 30)` for per-step times. `"webgpu-ort"` gives
ONNX Runtime for comparison.

**Checking a change.** A change to the inference code must leave a
neuron's result as it was. From the console of a viewer on the old build
and again on the new one:

```js
sel = viewer.layerManager.getLayerByName("seg").layer.twigSelector;
r = await sel.checkRun("<root>", { maxRegions: 3 });  // saves nothing
// keep `r` (e.g. in IndexedDB) across the reload, then:
twigCaptureCheck.compare(before, after);              // tol 1e-5
```

`checkRun` runs the root with the current settings, shows and saves
nothing, writes no decision, and returns the result with every scored
site's unrounded p (`site_scores`). `compare` reports rows moved or
changed, the reject counts and log, and the largest |dp| over sites;
`same` is the verdict and `exact` means every p is equal to the bit
(`compare_results.ts`, with a spec). The f16 option is expected to fail
this at 1e-5: pass a tolerance to see its delta. Check that the root is
still the latest first, since an edit between the two runs changes the
result by itself.

## What has been measured

ONNX against PyTorch on the 2 reference patches:

| model file | size | largest difference in p | ORT CPU, 8 O2 cores |
|---|---|---|---|
| `local_fp32.onnx` | 133 MB | 6e-8 | 1.26 s/patch |
| `local_fp16.onnx` (weights fp16, fp32 inputs and outputs) | 67 MB | 5e-5 | |
| `local_fp16pad.onnx` (WebGPU-compatible graph, below) | 67 MB | 5e-5 | |

The reference p values are 0.8289 and 0.5245.

At 1.26 s/patch, CPU alone takes about 30 minutes for one fragment
(~1,500 candidates). **WebGPU is required.**

### WebGPU on ONNX Runtime Web (1.20.1 and 1.22.0, Apple M-series / Metal)

1. The original graph fails on the first 3D Conv with
   `Unsupported padding parameter: 1,3,3,1,3,3`.
2. `scripts/explicit_pad.py` rewrites every padded Conv as
   `Pad(0) -> Conv(pads=0)`. The session must then be created with
   `graphOptimizationLevel: "disabled"`, otherwise ORT fuses the Pad back
   into the Conv. With that, **all 3D Convs run on WebGPU.**
3. Next it failed on `GlobalAveragePool` ("kernelShape.length > 2 is not
   supported for NHWC"). `explicit_pad.py` now replaces it with
   `ReduceMean(axes=[2,3,4], keepdims=1)`. Verified on CPU.
4. (2026-11-23, headless Chromium 1243 on O2, SwiftShader adapter, ORT
   1.22.0) `local_fp16pad.onnx`: the session now builds on WebGPU, so
   `ReduceMean` is accepted. The run fails only because SwiftShader lacks
   `shader-f16` ("'f16' type used without 'f16' extension enabled" in the
   Cast kernel), so every p comes out 0.5000. This is a SwiftShader limit;
   Metal and NVIDIA have f16. The padded graph now has only Cast, Pad, Conv,
   Relu, Add, ReduceMean, Flatten and Gemm, all in ORT Web's WebGPU op set.
   Still to run: fp16pad on a real GPU (Mac click, or the gpu_requeue job
   below), and `local_fp32pad.onnx` (new, 133 MB) on SwiftShader.

### The fix: every Conv3d as Conv2d (2026-11-23, Apple M-series, Chrome, Metal-3)

`local_fp32pad.onnx` was exact on WebGPU but took 3.7 s/patch at every batch
size, slower than O2's CPU. ORT Web 1.22 runs 3D Conv on WebGPU with
`Conv3DNaive`. Its 2D Conv uses tuned matmul kernels.

`scripts/conv3d_as_conv2d.py` rewrites the graph so activations stay in
(N, D, C, H, W) layout. Each Conv3d becomes: zero-pad depth only, slice the
kd depth taps, then either

- **concat** (`c2d`): stack the taps along channels and run one Conv2d with
  the weight reordered to (Co, kd·Ci, kh, kw), 20 Conv2d nodes in all; or
- **sum** (`s2d`): one Conv2d per tap, then add, 54 Conv2d nodes.

H and W padding stays inside the Conv2d, and GlobalAveragePool becomes
ReduceMean over axes (1, 3, 4). No Pad feeds a Conv directly, so these models
load with full graph optimisation. `scripts/check_onnx.py` checks any model
against PyTorch on CPU.

| model | WebGPU ms/patch (batch 1 / 4 / 8) | max \|dp\| on WebGPU | 1,500 candidates |
|---|---|---|---|
| `local_fp32pad.onnx` (3D Conv) | 3704 / 3689 / – | 1e-7 | 93 min |
| `local_fp32s2d.onnx` | 335 / 251 / 232 | 1e-7 | 6 min |
| **`local_fp32c2d.onnx`** | **83** / 126 / 131 | **9e-8** | **2.1 min** |
| `local_fp16c2d.onnx` | 67 / 67 / 70 | 3.8e-3 | 1.7 min |
| `local_fp16pad.onnx` | 3 / 11 / 2 | 0.28: p is 0.5520 for every input | – |

- **Use `local_fp32c2d.onnx` at batch 1.** It is exact, and fp16 saves only
  about 20%.
- The rewrite also halves CPU time with onnxruntime: 370 ms/patch against
  716 ms on the Mac.
- fp16pad's constant output is a bug in the fp16 3D/Pad path on WebGPU: the
  fp16 Conv2d model is fine. It has not been chased further, because Conv2d
  replaces that path.
- The batch 4/8 slowdown for c2d comes from only 2 timing reps, so it may be
  noise. Re-check when real patches are scored.

Build the models (any machine with onnx and onnxruntime; fp16 also needs
onnxconverter-common):

```
python scripts/conv3d_as_conv2d.py <dev>/local_fp32.onnx <dev>/local_fp32c2d.onnx concat
python scripts/conv3d_as_conv2d.py <dev>/local_fp32.onnx <dev>/local_fp32s2d.onnx sum
python -c "import onnx; from onnxconverter_common import float16 as f; onnx.save(f.convert_float_to_float16(onnx.load('<dev>/local_fp32c2d.onnx'), keep_io_types=True), '<dev>/local_fp16c2d.onnx')"
python scripts/check_onnx.py <dev> <dev>/local_fp32c2d.onnx
```

## In the viewer: Twig Selector (2026-11-23)

A **Twig Selector** tab on graphene segmentation layers (BANC, Aedes,
CRANTb) queues objects ("Add visible segments", or paste root ids) and runs
the whole pipeline in the browser. Results open in the **Twig Capture** tab,
listed as `[this browser]`. Nothing runs on a server:

- **Data:** read straight from the public volumes (supervoxels at 32 nm, EM
  at 8 nm), plus the chunkedgraph and L2 cache using the layer's own CAVE
  login.
- **Model:** runs on the GPU (WebGPU) or, without one, on the CPU (WASM).
- **Cache:** the model bytes and every result are kept in IndexedDB.
- **Verdicts:** go to the same CAVE decisions tables. Results carry
  `dataset` = the datastack, and `src=browser_<root>_<stamp>`.

Code: `src/layer/segmentation/twig_inference/`, with `twig_selector_tab.ts`
and `twig_local_results.ts` beside it.

| file | what it does |
|---|---|
| `datasets.ts` | the per-dataset sources (from twigcapture `configs/*.yaml`) and filter values |
| `precomputed_reader.ts` | exact cutouts from sharded or unsharded precomputed volumes (compressed_segmentation, jpeg, raw). gs:// is read through the GCS JSON API, for CORS |
| `volume_ops.ts` | 1:1 port of `touching_labels_center`, `find_contact_sites`, `supervoxel_near`, the zoom(order=0) mask upsampling and `organelle_features` |
| `pipeline.ts` | `run_twigcapture_v2.py`'s region loop; writes the runner's result schema |
| `model.ts` | the runtimes: our WebGPU network (checked against ONNX Runtime once per model and adapter), else ONNX Runtime Web (from jsDelivr, pinned) on WebGPU or WASM; model cache |
| `gpu/` | the WebGPU r3d_18, adapted from Coda (Philipp Schlegel, MIT): ONNX reader, plan, WGSL, buffers and submits |

**Level.** Level 1 suggests merges onto the object. Level N+1 treats the
level-N suggestions with p ≥ the chain threshold (default 0.75) as already
merged, by relabelling them as the object, as the orphan-first runner does.
It then searches around them. Those rows carry `hop` and `via_root` (the
suggestion they attach to; merge that one first). The tab shows a "level N"
chip, and the sink side is labelled "via".

**Checks:**

- `volume_ops.spec.ts` compares against the runner's own Python
  (`scripts/gen_volume_ops_fixture.py` execs its functions under scipy). On
  1,363 contact blobs everything matches exactly: the neighbours, the
  rejections, the blob sizes and centroids, the supervoxel_near voxels and
  the zoom indices.
  - numpy's argsort is not stable above 16 elements, so blobs of equal size
    can be listed in another order. That only matters at the 8-site cutoff.
- The BANC cutouts are identical to CloudVolume's: all 79,660 distinct
  supervoxels in a 200×200×120 region, the sampled voxels, and the EM mean
  and zero fraction (so JPEG decoding is exact).
- In the viewer, the model gives exactly PyTorch's p on the reference patches:
  - WebGPU (Apple M-series): 82 ms/patch with ONNX Runtime, 41 ms/patch with
    our own WebGPU network (above, max |dp| 1.2e-7);
  - CPU (WASM): 3.1 s/patch.

**Differences from the cluster runner:**

- No synapse-density gate (it needs a grid that exists only on the
  cluster), so every non-backbone L2 bin is searched. Use "max regions" to
  cap it.
- BANC EM is the public 8 nm mip, which is downsampled. The runner instead
  takes every second voxel of the 4 nm zarr.
- No synapse counts.

**Contact gap (2026-11-25), as the runner's `contact_gap_voxels` /
`contact_gap_mode`** (twigcapture gap-merges 8d6ba0b). The default is N = 1,
`nontouching`, set in `TWIG_PARAMS` and by the Selector's **contact gap**
field:
- The neighbour search counts a neighbour that touches the target's centre
  mask on the one-voxel ring, as at N = 0. The (1+N) ring only adds
  neighbours that do not touch, and those rows carry `gap_contact: true`.
- The sites use a pair's one-voxel interface over the candidate's bbox if it
  has any voxel, otherwise the (1+N) interface. "Touches" is judged on the
  centre-masked ring in the search and on the whole bbox for the interface,
  as in the runner.
- The header records `contact_gap_voxels` and `contact_gap_mode`. A cached
  result with another gap is not reused.
- `all` is the runner's first rule, which widens every pair. On Aedes
  `648518347555976042` it moved 180 of 432 rows' p and pushed 14 touching
  candidates past max_contact (p up to 0.94 lost), for 3 true gap rows.
- The fixture (`gen_volume_ops_fixture.py`) runs the runner's own functions
  at gap 0 and 1. `volume_ops.spec.ts` also ports `test_contact_gap.py`.

**CPU.** Runs single-threaded, because the page is not cross-origin isolated:
COOP/COEP would break CAVE's login popup. Since 2026-11-25 it runs in a
worker (`cpu_worker.ts`), so the viewer stays responsive. ORT's own worker
proxy cannot start from the cross-origin CDN script, so the worker is made
from a Blob, which has the page's origin, and loads the same pinned ORT with
`importScripts`. On the M1 Max: 3.3 s/patch, the same as on the page, with
the main thread never blocked for more than 1 ms (it used to stall ~3 s
per patch). If the worker cannot be made (e.g. a CSP forbidding blob
workers), ORT runs on the page as before. With the region overlap, the
site building and cutouts now also run while the worker scores. On CPU,
set sites/pair to 1 and keep max regions small.

**Cluster runner on CPU** (not changed here): the same Conv2d rewrite
halves onnxruntime's CPU time against the 3D graph (370 vs 716 ms/patch on
the Mac; 382 ms measured again 2026-11-25). A CPU-only O2 run could score
`local_fp32c2d.onnx` with onnxruntime instead of PyTorch.

**End-to-end runs (2026-11-24, Apple M-series, Chrome, WebGPU):**

| dataset | root | regions | patches | time | result |
|---|---|---|---|---|---|
| BANC | 720575941598365041 | 15 (capped) | ~1,080 | 3.5 min | 108 suggestions; opens in Twig Capture; verdict buttons live |
| BANC, level 2 | 720575941598365041 | 6 + 4 (capped) | 859 | 146 s | level 2 searched around the level-1 suggestions (see note) |
| Aedes | 648518347555976042 | 36 (all) | 1,915 | 354 s | 427 suggestions, `dataset` wclee_aedes_brain |
| CRANTb | (needs the zetta login) | | | | EM and supervoxel reads identical to CloudVolume |

- Results are cached in IndexedDB and survive a reload. Re-adding a root
  that has a result at this level or deeper shows it as done.
- **Decisions:** the BANC `twig_capture_decisions` read works with the
  layer's token (HTTP 200). A verdict on a browser row goes through the same
  `DecisionStore.post`, with `src=browser_<root>_<stamp>.json`. No test row
  was written.
- **Against the cluster (Aedes 648518347555976042):** the cluster searched
  2 regions (5 L2 nodes, after its synapse gate), the browser 36 (46 L2
  nodes, no gate). Of the cluster's 25 candidates, 18 are in the browser
  result. Their p agree only loosely, because the checkpoints differ: the
  cluster run used `20260920_143447_aedes/ckpt_0016`, the browser model is
  the joint Aedes+BANC fine-tune. The other 7 were not rejected. The browser
  now logs pairs scored at or below the report threshold as
  `below_threshold`, so whether they were scored low can be checked.
- **Level 2, honestly labelled:** a row's `hop` now says what its sink
  touches. 1 means the neuron, even when the row was found while searching a
  later level (that level's windows overlap the neuron wherever the level-1
  region cap stopped short). Higher means a suggestion, and then `via_root`
  names it. On the test neuron all accepted level-1 suggestions were tiny
  pieces lying against the neuron, so no true second-order rows came up.
- **Site claims are released** when a site's EM is unusable (em_overflow,
  em_zero_frac), as the runner does, so another region can still score it.

**Several neurons at once.** The Selector queues and predicts any number of
roots in turn. Tick finished ones and press **Open ticked together**: Twig
Capture lists all their candidates as one list (`members` on the combined
result). The graph check, decisions and **Stage all → Merge staged** then
work per neuron. Each neuron's root is established from its own level-1
contacts, and merges run neuron by neuron, each against its own advancing
root.

**Bug reports.** **Copy diagnostics** (always shown), and **Copy report** on
a failed item, put a plain-text block on the clipboard. It holds the
browser, OS, CPU threads and memory, the WebGPU adapter (vendor,
architecture, f16, buffer limits, fallback adapter), cross-origin isolation,
the ORT version, the backend actually used, the settings, the error with its
stack, and the last 60 run events (model start, fallbacks, per-region
failures with stacks). No tokens and no URL hash. If the clipboard is
refused, the report opens in a text box instead. In "auto" mode a WebGPU
session that fails to start falls back to the CPU and logs why.

**Deploying (radagast).** One build serves three folders, each with its own
`default_state.json` (in `deploy/<dataset>/`). A link with no state opens
that folder's dataset, with the Twig Capture catalog of its newest model's
results (`twigcapture_<dataset>/results/`, see README "Results folders"). See `deploy/deploy.sh`. The default
and remembered catalog are now per dataset, so a BANC layer no longer opens
the Aedes catalog. CRANTb's cluster results (`twig_capture/crantb_v2.2`)
are not served on catmaid2 yet; `catmaid2/twigcapture_crantb/` currently
falls through to WEBKNOSSOS.

## How to test (browser)

Page: https://radagast.hms.harvard.edu/twigcapture_dev/bench.html
(the copy in this folder is `bench.html`).

The radagast folder `/twigcapture_dev/` is
`/n/data3_vast/hms/neurobio/htem2/twig_capture/dev/` on O2. It also holds:

- the `.onnx` files (fp32, fp16, fp16pad, fp32pad);
- `ref_input_2x3x18x128x128_f32.bin` (2 patches, float32);
- `ref_output.json` (PyTorch's p for those patches).

The model files are not in git (too large); rebuild them with the scripts
below.

The page has one button per backend and model: WebGPU fp16, WebGPU fp16
explicit padding, WebGPU fp32, WebGPU fp32 explicit padding, WASM fp16,
WASM fp32. Graph optimisation is off for every `*pad` model. Each run logs:

- the GPU adapter;
- the model download time and the session start time;
- p for both reference patches against PyTorch (green if |dp| < 1e-3);
- ms/patch at batch sizes 1, 4 and 8, converted to minutes per
  1,500-candidate fragment.

`?ort=<version>` picks the ONNX Runtime Web release (default 1.22.0). Use a
hard reload (Cmd+Shift+R) after a model file changes.

Not set up yet:

- `crossOriginIsolated` is false on radagast, so WASM runs single-threaded.
  Multithreaded WASM needs COOP/COEP headers. Try it only if WebGPU fails,
  because COEP can block cross-origin bucket loads.

## Rebuilding the model files (O2)

Use the venv `/n/data3_vast/hms/neurobio/htem2/users/ab714/envs/tc_onnx`
(system site packages from the Twig Capture env, plus onnx, onnxruntime and
onnxconverter-common). Run on a compute node: the login node caps memory at
2 GiB.

```
python scripts/export_local_onnx.py <ckpt.pth> <out_fp32.onnx>       # export + torch check
python scripts/make_bench_assets.py <fp32.onnx> <ckpt.pth> <dev dir> # fp16 + reference patches
python scripts/explicit_pad.py <dev>/local_fp16.onnx <dev>/local_fp16pad.onnx
```

The scripts import `model_utils` from the twigcapture checkout
(`/n/data3_vast/hms/neurobio/htem2/users/ab714/twigcapture/scripts`).

### Headless, on O2 (`headless/`)

`headless/bench.mjs` drives the same page with Playwright and Chromium and
prints its log. **Never run it on a login node**: RC kills Chrome there.
Use `srun -p interactive` or `sbatch headless/bench.sh`, which asks
gpu_requeue (account wilson) for one GPU and starts Chromium with Vulkan
WebGPU flags. `bench.sh` runs from `$BENCH_DIR` (default
`~/jobs/browser_bench`), which must hold `bench.mjs` and
`node_modules/playwright-core` (`npm i playwright-core`). The Chromium
build is `~/.cache/ms-playwright/chromium-1243`.

- The first argument is the list of buttons to click, as `ep:model` pairs,
  e.g. `webgpu:fp16pad,wasm:fp16`. `bench.sh` takes it from `$WHICH`.
- `STOP=<regex>` ends each run early, e.g. `STOP='FAILED|patch 1:'` skips the
  timing loop, which is very slow on SwiftShader.
- Without a GPU, Chromium falls back to SwiftShader, which has no f16, so it
  can only check fp32 models.

## Next steps

1. Copy `local_fp32c2d.onnx` to the radagast dev folder (`DEFAULT_MODEL_URL`),
   then deploy with `deploy/deploy.sh` and check the three links.
2. Serve CRANTb's results (`twig_capture/crantb_v2.2`) as
   `catmaid2/twigcapture_crantb/` with an `index.json`, and run CRANTb end to
   end after a zetta login.
3. Optional synapse gate in the browser: serve each dataset's 500 nm density
   grid (`data_files/<ds>/synapse_counts_500nm.npy`) and apply
   `min_synapses_within` as the runner does. That makes runs faster and
   region-for-region comparable with the cluster.
4. Bundle onnxruntime-web, so the CPU path can use ORT's worker proxy (the UI
   stays responsive) and, with COOP/COEP, threads.

## Also on this branch (viewer changes since `crantb` fed5bf0)

- **Two new Twig Capture verdicts:**
  - `new_neuron`: that cell is a whole neuron of its own. Counts as no_merge
    in training.
  - `split_needed`: that cell contains a false merge. Left out of training.

  Each names one side of the pair: `tag2 ...;cell=<current root>;side=sink|source`.
  Each row gets a line per cell (the cell's role and id, then its buttons):
  in neuron-first results the roles are neuron and candidate; in orphan-first
  results they are seed and candidate. `cell=` is resolved from the side's
  supervoxel when you click, so it is the current root, not the root at
  inference.
- **Orphan-first result files** (`orph_<seed>_*.json`) now open: the root is
  read from `seed_id`. Their All-neurons rows recognise the seed.
- **Graphene segmentation layers get Spelunker's shortcuts:** M merge,
  C multicut, F find path. A key the link or another layer has already bound
  is left alone.

Companion work in `htem/twigcapture` (branch `banc-fragments`):

- the orphan-first BANC runner;
- `make_orph_index.py` writes `candidates.json.gz`;
- new_neuron is mapped to no_merge in the training scripts.
