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
| cuts, best 20 per window | `tree_cuts` | `cuts.ts`, `numeric.ts` (numpy's argsort) | none |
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
  strength, so many edges tie and numpy's unstable argsort decides which
  enter the spanning tree. numpy's introsort is reproduced. numpy takes
  another path on CPUs with AVX-512, so the Python run itself can differ
  between machines there.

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
