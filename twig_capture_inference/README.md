# Twig Capture: merge suggestions in the browser

![Twig Capture tutorial on BANC: a neuron is queued in the Twig Selector, merges are predicted in the browser, the suggestions at p ≥ 0.75 are staged, one large merge is unticked, and the 3D view is rotated](docs/twig_capture_banc_tutorial.gif)

*BANC IN08A007 `720575941596303909` (316 L2 nodes), start to finish in the
[BANC viewer](https://radagast.hms.harvard.edu/twigcapture_banc/):*

1. *In **Twig Selector**, the root id is typed and **Add**ed. The queue
   shows its size (177 regions) and a time estimate.*
2. ***Run** predicts merges on this laptop's GPU (WebGPU, the `joint_ft`
   model): 191 regions with the coverage pass, 18,885 patches, 1,552
   suggestions. The GIF is a time-lapse of about 100 minutes; CAVE was under
   load, and the model itself took 72 ms per patch.*
3. ***Open in Twig Capture** lists the suggestions. A click on a row jumps
   to it, with the neuron in lime and the candidate in magenta.*
4. ***Stage all** stages the 163 at p ≥ 0.75. Staging edits nothing.*
5. *One staged row is tagged **large merge**: a backbone-proofread neuron
   of 1,470 L2 nodes and 21,379 synapses, which is not part of this one. It
   is unticked, leaving 162 (1,873 synapses).*
6. *The 3D view is rotated to check the staged pieces along the arbour.
   **Merge staged** is not clicked.*

## Links

| dataset | viewer |
|---|---|
| BANC | https://radagast.hms.harvard.edu/twigcapture_banc/ |
| BANC sensory orphans | https://radagast.hms.harvard.edu/twigcapture_banc_orphans/ (orphan-first results only) |
| Aedes | https://radagast.hms.harvard.edu/twigcapture_aedes/ |
| CRANTb | https://radagast.hms.harvard.edu/twigcapture_crantb/ |
| FANC | https://radagast.hms.harvard.edu/twigcapture_fanc/ (new, see below) |

Each link opens its dataset, with the Twig Capture tab connected to the
cluster results of that dataset's newest model, served beside the viewer
(`twigcapture_<dataset>/results/`). Sign in to CAVE when asked (CRANTb has
its own login).

**Results folders.** On O2, `twig_capture/viewers/results_<dataset>/` holds
links to the newest model's result files plus `index.json` and
`candidates.json.gz` (`make_results_index.py`, for the root picker and "All
neurons") and `neurons.json` (`make_seatable_meta.py`, for the SeaTable
filters). Today: BANC `banc_v2.0` (banc_finetune 2026-11-13), Aedes
`aedes_v2.0_test` (aedes_finetune 2026-11-13), CRANTb
`crantb_test_aedes_v2.1`. When a newer model's results land, relink the
folder and re-run both scripts.

**FANC** (`fanc_production_mar2021`) is new:
- **Cluster results** (`results_fanc/` -> `twig_capture/fanc_v1`): 297
  proofread FANC neurons (in `proofread_first_pass` or
  `proofread_second_pass`), drawn from the cell-info table
  `neuron_information` by twigcapture `scripts/fanc/select_inference_neurons.py`:
  150 central (50 ascending, 50 descending, 50 other), 80 sensory, 60 motor
  and 7 efferent non-motor, each 50-1,500 L2 nodes. Run on O2 CPUs with
  the joint model (`joint_finetune_20261123_105038` ep8), threshold 0.05.
  The list and its labels are `inference_v1.txt` / `.csv` in that folder.
  Neuron filters come from `neuron_information` (identity, primary class,
  hemilineage), proofreading status from the two proofread tables, and
  flow from primary class (ascending / descending from the projection tag).
- **Decisions are recorded.** FANC's `twig_capture_decisions` table was
  created on 2026-11-27 (twigcapture
  `scripts/cave/create_twig_capture_tables.py --dataset fanc --create`), and
  FANC is on the decisions allowlist (`twig_capture_decisions.ts`), so the
  verdict buttons work as on the other datasets. `ctr` is written on an
  8.6 × 8.6 × 45 nm grid. FANC's aligned volume is `fanc_v4`, not its
  datastack name, so the writer maps it (`alignedVolume`).
- **Resolution.** FANC has no 32 nm supervoxel mip, so it runs at 34.4 nm
  (supervoxels) and 8.6 nm (EM), keeping the model's 1:4 ratio. Each patch
  therefore covers about 7.5% more tissue than in training, and no model has
  seen FANC yet, so treat FANC probabilities as uncalibrated until a model
  trained with FANC data (see twigcapture `docs/fanc/PLAN.md`) is published.

## Merging down a list

Press **Merge** and the pane goes straight to the next suggestion while the
merge runs in the background (**next after merge**, on by default; untick it
beside the list count to stay on the row until the merge is confirmed, a
choice remembered per browser). The merged row shows **Queued** or **...**
and then **Merged**; with the review filter on "not reviewed" it leaves the
list once the server confirms. If the merge fails the row stays, marked
**Retry**, with a message saying why. Merges run one at a time, in the
order you pressed them.

## Colours

Clicking a suggestion shows the pair in fixed colours: the neuron (or, in an
orphan-first result, the seed with every piece already joined to it) in
**lime**, the suggested merge in **magenta**. A staged list shows many
candidates at once and keeps the layer's own varied colours. A colour you
set yourself on a segment is left alone.

## Keyboard shortcuts

| Key | Does |
|---|---|
| **m** or Shift+M | merge tool (click two segments) |
| **c** or Shift+C | multicut (split) tool |
| **f** or Shift+F | find path tool |
| **Alt+T** | queue the neuron under the mouse in the Twig Selector and run |
| **t** or Shift+T | queue every visible neuron and run |
| Esc | leave the current tool |

Shortcuts are ignored while you type in a text box; the Twig panels hand
the keyboard back to the view after you pick from a menu or press Enter.

## Predicting merges for your own neurons

1. Select the segmentation layer and open the **Twig Selector** tab.
2. Queue neurons in any of these ways:
   - **Add visible segments**;
   - paste root ids;
   - point at a neuron and press **Alt+T** (Option+T on a Mac). This queues
     the neuron and starts the model;
   - press **t** (or Shift+T) to queue every neuron shown in the selected layer
     and start the model.
3. Press **Run merge model**. Every queued neuron runs in turn, on the GPU (WebGPU)
   where there is one, otherwise on the CPU (slower, but it works).
4. **Open in Twig Capture** shows the suggestions. To work on several
   neurons at once, tick them and use **Open ticked together**.
5. Review as usual: **Merge**, **Not a merge**, **Unsure**, **New neuron**,
   **Split needed**. Or **Stage all → Merge staged**: staging edits nothing,
   so untick what you don't want before merging. **Not a merge** on a staged
   row unticks it.

**The cell row.** Above the candidates, a row names the neuron (or orphan
seed) itself, with its proofread label and **Split needed** (plus **New
neuron** for a seed that is not already proofread). A result with no
candidates at all, such as an orphan seed already inside a typed cell
(`seed_in_cell`), still shows its cell in the viewer so it can be judged
there. These verdicts are written with the cell's root as `cand=` and a
point inside it for both ends.

**Proofread labels.** Beside **neuron …** and **candidate …** each row says
whether that cell is marked as proofread in the dataset's CAVE tables
(BANC and CRANTb `backbone_proofread`; FANC `proofreading_status_table_v0`,
`proofread_first_pass`, `proofread_second_pass`), read live. "edited since" means it was marked on
an earlier version. A proofread **candidate** is shown in red: merging it
joins two finished cells, which is rarely right, and **New neuron** is
disabled for a cell that is already proofread. Aedes has no proofreading
table in CAVE, so it shows no label.

**Review while it runs.** As soon as a running neuron has found something,
its row offers **Open so far**. Twig Capture lists it as **[running]**,
says how many regions are done, and says "more found, press Refresh" when
there is more; **Refresh** adds it without losing your place, merges or
verdicts. If the run is stopped or fails, what it found stays, marked
**[stopped]**; it never counts as a finished result, so the neuron is run
again next time.

Everything runs and is cached in your browser: the model is downloaded once,
and results survive a reload. Verdicts are still recorded in the dataset's
`twig_capture_decisions` CAVE table, as for cluster results.

**Contact gap.** Pieces up to 1 supervoxel voxel (32 nm) apart count as
touching by default, as the cluster runner's `--contact_gap 1`. This finds
merges across a thin gap, such as a neck that vanishes at 32 nm. Those rows
are tagged **gap** in Twig Capture (filter them with the gap facet), and
they are less reliable than touching ones. Pairs that really touch are
scored exactly as without the gap. The **contact gap** setting offers 0
(touching only), 1 or 2.

**Level.** Level 1 suggests merges onto the neuron. Level 2 also suggests
merges onto the confident level-1 suggestions (p ≥ the chain threshold),
and so on. Those rows say which suggestion they attach to ("via").

**Speed.** The model runs on Twig Capture's own WebGPU network (adapted
from Philipp Schlegel's Coda, see Acknowledgements): about 41 ms per patch
on an Apple M1 Max, against 81 ms with ONNX Runtime. EM for the next
regions is fetched and cut out while the GPU scores the current one. Aedes
`648518347555976042` (36 regions, 2,477 patches) went from 512 s to about
150 s, with identical suggestions. Expect about 7 s per region, so a few minutes for a small
neuron and longer for a big one. On the CPU, expect about 3 s per patch
per core. The model runs on up to four cores at once (one is left for the
page; a 4-core machine uses three), each in its own worker with its own
copy of the model: measured on an M1 Max in headless Chromium, 8 patches
took 25.2 s on one worker, 12.9 s on two and 6.6 s on four, with identical
outputs. To measure a machine, run
`await twigCaptureCheck.cpuSpeed("<model url>", [1, 3])` in the console.
On the CPU, set sites/pair to 1 and cap max regions. The **device** setting can
also pick **GPU (ONNX Runtime)**, the previous GPU path.

*Round 5 (2026-11-30), Apple M1 Max, Chrome.* Timestamp queries showed
the GPU computing for only 45% of a run: the page's main thread, which
feeds it, was the limit. Patches now cross to the GPU as bytes in one
stream, and a region's heavy passes run on workers.

| BANC `720575941461247472`, 3 regions + coverage, 581 patches | before | after |
|---|---|---|
| end to end | 52.8 s | 44.7 s |
| model, per patch | 50.5 ms | 40.8 ms (the GPU's own time: 40.6) |
| patches/s while the model has patches | 19.8 | 24.5 |
| GPU computing while the model has patches | 81% | 99.5% |
| GPU computing, share of the whole run | 45% | 53% |
| page: expanding and uploading patches | 6.2 s | 1.2 s |
| suggestions | 63 | the same 63, every p equal to the bit |

"After" is the first of the round's changes only; the rest (workers,
overlap, the start of a run) is in the code but not measured end to end
yet. Phases, what was tried and left, and what the split model's stages
will need from this engine are in [BRIEF.md](BRIEF.md), "Round 5". To
check a change yourself, see "Checking a change" there.

## Twig Splitter: split suggestions

Twig Capture suggests merges. The **Twig Splitter** tab suggests **splits**:
places where a neuron may be two cells wrongly joined. It is new (v0.1), and
there are no published split results yet, so its URL box starts empty.

1. Select the segmentation layer and open the **Twig Splitter** tab.
2. Paste the URL of a split results directory and press **Connect**. Type a
   root id to open that neuron's suggested sites, best first.
3. Click a row. The view flies there and shows the cell. The two sides of
   the suggested cut go into Neuroglancer's own multicut tool, side A in
   red and side B in blue, and the tool opens.
4. Look, then press **Split**. **This cuts the shared segmentation at once**,
   under your name. To move or add points first, do so and press **Submit** in
   the multicut tool (or Enter) instead. When the cut separates the two sides,
   it is recorded as a split, with its operation id. **Undo cut** undoes the
   newest cut made here since the page was opened.
5. If it is not a false merge, press **Not a split**, or **Unsure**. With
   **next after ruling** ticked, a ruling goes on to the next suggestion;
   **‹ Cell** and **Cell ›** step through the list of cells.
   **All neurons** lists every cell's suggestions together; **Neuron** on a row
   opens its cell alone.
6. A site that is already two cells (cut before, by you or anyone) says
   "already separated". **Record split** on that row records it as a split
   found already separated, without an operation id. Nothing is recorded
   for such a site unless you press it.

Verdicts go to the same CAVE table as merge verdicts
(`twig_capture_decisions`), under their own tags (`split_executed`,
`split_rejected`, `split_unsure`). Twig Capture does not show them, and the
Twig Splitter does not show merge verdicts. The list shows sites nobody has
reviewed yet unless you change the **review** filter.

### Predicting splits for your own neurons (experimental)

In the **Twig Selector**, press **Run split model**. It runs the queue with
the model at the **split model** address; pressed while the merge model is
running, it follows it. A split result
opens in the Twig Splitter with **Open in Twig Splitter**; tick several
neurons and press **Open ticked splits** to go through them with the pane's
run menu. Results are kept in this browser.

The split model is **experimental**: on held-out test objects the true cut
was in its top 5 for 18% of objects (43 of 240). It scans the 30 most
suspicious places of a neuron; on a CPU it scans 5. How it works, and how it
was compared with the cluster run:
[SPLITTER_BROWSER.md](SPLITTER_BROWSER.md).

The result file format, the design of the tab and what is still open are
in [SPLITTER.md](SPLITTER.md). The python side is the `splitter` branch of
twigcapture.

## Something went wrong?

If CAVE stops answering (it replies with a 5xx, or the browser reports
"HTTP error 0: Network or CORS error"), a queued neuron waits and asks
again for about five minutes before it is marked failed. The failure then
says CAVE is not answering: run the neuron again later.

Press **Copy diagnostics**, or **Copy report** next to a failed neuron, and
paste the text into a message to us. It holds your browser and OS, GPU
details, the settings, the error and a short run log. It contains no login
tokens.

## Updating the in-browser model

When twigcapture has a newer checkpoint (Kevin's runs are in
`kd193/automergeproof/models/models_local/<run>/local_classifier_ckpt_<N>.pth`;
the newest one used for cluster results is named in `configs/<dataset>.yaml`,
`models.local_model_path`):

1. **Build and publish it** (on O2, from this folder of a neuroglancer-tc
   checkout):

   ```bash
   sbatch scripts/build_browser_model.sh <ckpt.pth> [name]
   ```

   The job exports the checkpoint to ONNX, rewrites every Conv3d as Conv2d
   (WebGPU is about 40× faster on it), and checks the result against
   PyTorch. It fails if they differ by more than 1e-4. It then publishes
   `https://radagast.hms.harvard.edu/twigcapture_dev/models/<name>/local_fp32c2d.onnx`
   with a `MODEL.txt` recording the checkpoint, the sha256 and the check.
   The name defaults to `<run>_ep<N>`, and a published name is never
   overwritten.
2. **Try it:** paste that URL into the Twig Selector's **merge model** field.
   Results record the model URL (`local_model`), and a result made with a
   different model is not reused.
3. **Make it the default:** set `DEFAULT_MODEL_URL` in
   `src/layer/segmentation/twig_inference/datasets.ts` to the new URL,
   commit, and redeploy (`deploy/deploy.sh`).

Each model needs its own URL because browsers cache the model by URL:
replacing a file in place would leave browsers scoring with the old copy.

**Which models so far**

| name | checkpoint | notes |
|---|---|---|
| `joint_finetune_20261123_105038_ep8` | Kevin's joint Aedes+BANC fine-tune on reviewer decisions, epoch 8 | the default until 2026-12-07 (also served as `twigcapture_dev/local_fp32c2d.onnx`) |
| `base_20261128_ep20` | Kevin's Aedes+BANC+CRANTb run 20261128_171056, checkpoint 20, the base of his ep43 | the default since 2026-12-07 |

## For developers

See [BRIEF.md](BRIEF.md) for how it works, what has been measured against
the cluster runner, and how to rebuild the model. `deploy/deploy.sh`
builds and deploys the three viewers.

## Acknowledgements

The in-browser GPU model (`src/layer/segmentation/twig_inference/gpu/`) is
adapted from **Philipp Schlegel's** hand-written WebGPU 3D ResNet in
[Coda](https://github.com/navis-org/coda) (`src/packs/seam/gpuAssessor`,
MIT licence, Copyright (c) 2026 NAVis). Philipp found that ONNX Runtime
Web runs 3D convolutions through a naive shader, and replaced it with an
implicit-matrix-multiply convolution in WGSL. We use his ONNX reader, his
convolution, split-reduction and epilogue shaders (generalised from cubes
to our 18 × 128 × 128 patch and (3, 7, 7) stem), and his in-flight scoring.
Each ported file carries his MIT notice.

