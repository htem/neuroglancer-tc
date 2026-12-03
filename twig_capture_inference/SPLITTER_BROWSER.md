# Split (false-merge) suggestions in the browser

The in-browser run of the split model, offered in the Twig Selector beside
the merge model. The reference is `scripts/splitter/suggest.py` on the
`splitter` branch of twigcapture (mode `roots`). The result is a contract v1
object ([SPLITTER.md](SPLITTER.md), section 1), opened by the Twig Splitter
tab like any result file. Code: `src/layer/segmentation/twig_inference/split/`.

## Steps

| step | Python | browser (`split/`) | reused from the merge run |
|---|---|---|---|
| L2 nodes, L2 graph, L2 cache | `get_leaves(stop_layer=2)`, `level2_chunk_graph`, `l2_features` | `run.ts`, `stage_a.ts` l2Table | getLeavesL2, getL2Attributes (more attributes); the L2 graph request is new |
| stage A: rank L2 nodes | `where_to_look.features` (no filling), scikit-learn gradient boosting | `stage_a.ts`, `tree_model.ts` | none |
| windows: one centred on each of 30 nodes, up to 6 tiles of the chunk at the first 10 | `fetch_box`, `tile_windows` | `windows.ts`, `scan.ts` | PrecomputedVolume cutouts |
| which supervoxels are the neuron | `get_leaves(root, bounds)` | leaves of the neuron's L2 nodes in the chunks the window touches, once per L2 node | fetchGraph |
| affinities inside the window | `get_subgraph(root, bounds)` | `graph_requests.ts` | fetchGraph |
| region adjacency | `voxel_rag`, `_assemble` | `region_graph.ts` | none |
| cuts, best 20 per window | `tree_cuts` | `cuts.ts` | none |
| mask patch, site sides, site id | `patch`, `site_sides`, `site_key` | `sites.ts` | none (the merge masks are resampled by another rule) |
| one row per cut (least clipped window, then earlier node) | `run_object` | `run.ts` entries | none |
| EM, both mask orders, network | `Scorer` | `run.ts` scoreBatch | EM reader and cache, MergeModel (WebGPU or CPU worker) |
| geometry head | `fusion.py` | `fusion.ts` | none |
| result | `result_file` | `run.ts` doc | none |

Three things follow from how the model was trained and are easy to miss:

- **splitter2_hard is a FUSED checkpoint.** Its score is the softmax of the
  video network's logits plus a small geometry head over ten numbers of the
  cut and two gradient-boosted scores of them (`geom_head_0010.pt`). The
  network alone is another, unevaluated model. The head and the boosted
  trees ship as `fusion.json` beside the ONNX file.
- The two-edge candidate family and the first-pass re-ranking are off in
  the runs that write result files, so they are not ported.
- Ties decide cuts. Pairs without a chunkedgraph edge all get the median
  strength, so many edges tie and their order decides which enter the
  spanning tree. scipy's `minimum_spanning_tree` sorts stably (checked with
  scipy 1.15.3), and so does `cuts.ts`.

## Requests and permissions

Every chunkedgraph and L2-cache request goes through the layer's own login
(`GraphAccess.fetchGraph`), as the merge run's do. Checked 2026-12-02 on
cave.fanc-fly.com (BANC, Aedes, FANC) and data.proofreading.zetta.ai
(CRANTb), unauthenticated, from origin radagast.hms.harvard.edu: the
preflight for `subgraph`, `lvl2_graph` and `l2cache .../attributes` answers
200 with that origin, the `authorization` header and GET / POST allowed.
Checked with a CAVE client on O2: `subgraph` and `lvl2_graph` accept
`int64_as_str=1`. Two facts about the subgraph answer: affinities of
continuation edges are the bare word `Infinity`, which is not JSON, so the
text is fixed before parsing; and the order of its edges changes between
identical calls. No server change is needed.

Per neuron of 30 scanned nodes: 1 leaves, 1 L2 graph and the L2 attributes
(one request per 2,000 nodes), 40 subgraph requests (30 windows, 10 tiled
chunks), and one leaves request per L2 node of the neuron in the chunks
touched. At most 3 are open at once. `get_leaves` over a bounded root was
the slowest CAVE call of the Python runs (about 180 of 310 thread-seconds
of a 43-window cell, result `split_720575941637445053_20261202_211109`), and
the browser does not make it.

## Cost

The 60 BANC evaluation objects scored a median of 1,258 cuts each with this
scan (`objects_banc_splitter2_hard_fx.json`). Both mask orders are scored,
so about 2,500 patches: at the 41 ms per patch measured for the merge model
on an M1 Max that is about 100 s of GPU per neuron, plus the requests. On a
CPU at 3 s per patch it would be two hours, so a CPU run scans 5 nodes, 5
cuts per window and no tiles: at most 25 cuts. These are estimates; no
browser run has been timed yet.

## Model files

One folder per model (browsers cache by URL), built by
`scripts/build_split_model.sh`:

| file | what |
|---|---|
| `split_fp32c2d.onnx` | the video network, exported and rewritten as the merge model |
| `stage_a.json` | stage A's trees |
| `fusion.json` | the geometry head, its statistics and its two boosted classifiers |
| `check_rows.json`, `export_check.json` | rows and results of the export check; not read by the viewer |

## Agreement with suggest.py (2026-12-02)

Eight held-out proofread cells, two per dataset, from the runner's scan
cache: the chunkedgraph's and L2 cache's answers replayed, supervoxels read
from the public buckets by `PrecomputedVolume`, `runTwigSplitter` in Node at
30 nodes, 20 cuts, 6 tiles at 10 nodes.

- **Cuts:** 7,706 of 7,706 identical (none missing, none extra), with the
  same node, rank, candidate count, centre, points, sides, area and affinity.
- **Scores** of about 117 cuts per cell (the 30 best and others at random)
  against the runner's GPU scores, with the ONNX file on a CPU:

| | same EM as the runner: max, median difference in p(split) | the browser's EM: max, median |
|---|---|---|
| Aedes | 0.0003, 0.00003 | the same EM |
| CRANTb | 0.0002, 0.00003 | the same EM |
| BANC | 0.0003, 0.00002 | 0.053, 0.0025 |
| FANC | 0.0003, 0.00001 | 0.057, 0.0006 |

  The runner reads another EM for BANC (the 4 nm zarr, subsampled) and FANC;
  the mean difference is 7 to 8 grey levels. The best 10 of the scored cuts
  were the same in 7 cells, and 9 of 10 in one BANC cell.
- **Exports:** stage A in TypeScript against scikit-learn on 400 real rows,
  max difference in p 1.1e-16; the head against PyTorch on 400 real cuts, max
  logit difference 3.5e-7; the ONNX network against PyTorch on 2 synthetic
  patches, max difference in p 6.0e-8.

Not verified: a run in a browser (WebGPU scores, the JPEG EM decode of this
path, the login, real request times, the time estimate), an edited neuron's
root lookup, and the pane by eye.

## First browser run (3 Dec 2026)

BANC cell 720575941633512930 (14 L2 nodes), Chrome on an M1 Max, WebGPU, *Both*,
from `twigcapture_dev/splitter/`. The split network matches ONNX Runtime to
6.0e-8. The split part took 19 s by the result's own clock: 14 of 14 nodes, 10
sites, opened in Twig Splitter. The merge part gave 106 suggestions, all
byte-identical to a fresh run in the live BANC viewer. The split scores of this
cell were not compared with the cluster runner. Other datasets were not run.
