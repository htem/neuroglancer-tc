# Twig Splitter: result contract and pane design

Branch `splitter` (viewer: htem/neuroglancer-tc, python: htem/twigcapture).
Written 2026-11-30. Status: viewer side implemented the same day (tab
v0.2), tested with unit tests only; see section 5 for what differs from this
design and what has not been checked against a live server. Python side: no
result writer yet.

Twig Capture suggests merges. Twig Splitter suggests **splits** (false
merges). A python run scans one neuron in three stages (A: no-EM ranker over
L2 nodes, B: low-res EM scan, C: full-res two-mask model) and writes a result
file. The viewer pane lists the suggested sites, jumps to one on click,
pre-fills Neuroglancer's own multicut tool, and records the reviewer's
verdict in the existing CAVE table `twig_capture_decisions`.

This document has three parts: the result contract (for the python author),
the pane design, and the implementation plan. Open questions are at the end.

Rules that hold throughout:

- A suggestion is a **site**: a location plus two sides, each given by
  supervoxels and points. It is not an L2 edge, because real cuts fall inside
  an L2 node.
- **Supervoxel ids are the only stable anchor.** Root ids go out of date with
  every edit, including a split made from this pane. The viewer never queries
  CAVE or shows a segment using a root id taken from a file.
- **Every 64-bit id is a JSON string** (root, L2, supervoxel, operation).
- **No bare `NaN` or `Infinity`** in any file: write `null`
  (`json.dump(..., allow_nan=False)`).
- **Coordinates are in nm.** The viewer converts once, where needed.
- The pane edits the graph **only on a button press**: Split submits the
  multicut it placed, Undo cut undoes the newest cut. Opening a file, a link or
  a row never does.

---

## 1. Result contract v1

### 1.1 Files and catalog

- One file per run per neuron: `split_<root>_<YYYYmmdd>_<HHMMSS>.json`.
- Split results live in **their own directory with their own `index.json`**,
  never in the merge results directory. Reasons: the merge index script globs
  `*_*_*.json`, which also matches `split_*`; and the merge pane opens any
  file its catalog names and throws on a file with no `candidates` array.
  Proposed location: `.../twigcapture_<dataset>/split/` beside `results/`.
- The file stem (name without `.json`) is the `src=` value in decision rows,
  so it must not contain `;` or `=`.

Column "use" below: **R** = the pane requires it (a file or site without it
is rejected), **U** = the pane uses it when present, **D** = display only.
Every D and U field may be `null` or absent.

### 1.2 File header

| field | type | use | meaning |
|---|---|---|---|
| `mode` | `"split"` | R | Anything else is rejected by the parser. |
| `contract` | int | R | `1`. |
| `sites` | array of Site | R | May be empty. Best first is conventional; the pane sorts anyway. |
| `dataset` | string | U | CAVE datastack name, as in merge files (`brain_and_nerve_cord`, ...). The pane takes the datastack from the layer. If this field disagrees, **or is missing**, rows only navigate: no root is looked up, nothing is pre-filled and no verdict is written. |
| `root_id` | string | U | Root that was scanned (after following a retired root). Label and type-ahead only. |
| `requested_root_id` | string | D | Root the run was asked for. |
| `root_was_resolved` | bool | D | True if `root_id` differs from the request. |
| `timestamp` | string, ISO 8601 | D | When the run finished. |
| `score_kind` | string | D | Which number `score` is: `"stage_c"`, `"stage_a"`, `"generator"`, ... Lets a file be reviewed before stage C exists. |
| `models` | object | D | `{stage_a, stage_b, stage_c}`, each `{name: string, sha256: string}` or `null`. |
| `params` | object | D | Free-form: `top_k`, `score_threshold`, `window_voxels`, `sv_res_nm`, `min_vox`, ... Never credentials or a config dump that holds a token. |
| `counts` | object | D | `{l2_nodes, nodes_ranked, windows, candidates, sites}`, ints or `null`. |
| `benchmark` | object | D | `{total_seconds: number, phases_seconds: {seg_fetch, leaves_lookup, graph_fetch, rag, candidates, masks, em_fetch, ...}}`. |

### 1.3 Site

| field | type | use | meaning |
|---|---|---|---|
| `id` | string | R | Unique within the file, matching `^[A-Za-z0-9_.-]{1,80}$`. Goes into `site=` of the decision row. Recommended: the two supervoxels of the removed tree edge, `<lower id>-<higher id>`. That is stable across re-runs and makes overlapping windows that propose the same cut collapse to one site. |
| `score` | number 0..1, or `null` | R (key) | Probability that the two sides should be **separate**. High = split. For stage C this is `1 - p(merge)`. `null` sorts last. |
| `center_nm` | `[x, y, z]` numbers | R | Cut centre in nm (`ctr_nm` in `window.patch`). The view jumps here. |
| `side_a`, `side_b` | Side | R | The two sides, see below. Side A is `pt`, side B is `pt2` in decision rows. |
| `stages` | `{a, b, c}` numbers or `null` | D | Per-stage score, each oriented so that **high = more likely a false merge**. `b` stays `null` until stage B exists. |
| `p_merge` | number or `null` | D | Raw stage C output (mean of both mask orders), low = split. |
| `p_merge_orders` | `[number, number]` or `null` | D | Stage C in each mask order. |
| `stage_a_rank` | int or `null` | D | Rank of the window's L2 node within the neuron, 1 = most suspicious. |
| `gen_score`, `gen_rank`, `n_cand` | number, int, int or `null` | D | Generator numbers from `cuts.py`; `gen_score` is low = suspicious. |
| `l2_id` | string or `null` | D | L2 node at the window centre. |
| `ctr_voxels` | `[int, int, int]` or `null` | D | `floor(center_nm / grid)` on the decision grid: 8 x 8 x 45 nm (BANC, Aedes), 8 x 8 x 42 (CRANTb), 8.6 x 8.6 x 45 (FANC). The pane recomputes `ctr=` from `center_nm` and never trusts this field; it is there so python can join rows without redoing the arithmetic. |
| `smaller_side` | `"a"`, `"b"` or `null` | D | Which side is believed smaller over the **whole neuron**. `null` when only in-window sizes are known. |
| `cut` | object | D | `{area_nm2, mean_affinity, flat_frac}`, numbers or `null`. `mean_affinity` is `null` when the cut has no chunkedgraph edge. |
| `flags` | object of bool or `null` | D | Known keys: `undo_like`, `two_nuclei`. A true flag is shown as a chip; unknown keys are shown by name. |

### 1.4 Side

| field | type | use | meaning |
|---|---|---|---|
| `point` | `{supervoxel_id: string, coordinate_nm: [x, y, z]}` | R | Representative point, same shape as `merge_sink` / `merge_source` in merge files. |
| `extra_points` | array of the same shape | U | Up to 8 more points on this side (largest supervoxels near the cut). The pane adds them to the multicut, which makes the cut follow the suggestion more closely and colours more of the side. Extra entries beyond 8 are ignored. |
| `n_l2` | int or `null` | D | L2 nodes on this side over the whole neuron, if a graph division was done. |
| `n_supervoxels` | int or `null` | D | Supervoxels on this side inside the window. |
| `volume_um3` | number or `null` | D | Volume of this side. |
| `volume_scope` | `"window"`, `"neuron"` or `null` | D | What `volume_um3` measures. In-window volume is a lower bound and the pane labels it as such. |
| `supervoxel_ids` | array of strings, at most 64 | D | Largest supervoxels of the side. When the server refuses a cut that takes off labelled points only, they are the seeds that tell the two whole sides apart on the chunkedgraph edges (`twig_splitter_sides.ts`). |
| `supervoxel_ids_truncated` | bool | D | True if the side has more supervoxels than listed. |

Requirements on points, because three consumers depend on them:

1. `coordinate_nm` must lie **inside** `supervoxel_id`: use the centre of a
   voxel of that supervoxel, preferably an interior voxel (all in-plane
   neighbours in the same supervoxel), never a centroid or an L2
   `rep_coord_nm`. The chunkedgraph uses the coordinates to bound the local
   min-cut, and CAVE binds `pt` / `pt2` to whatever supervoxel is under the
   position.
2. No supervoxel may appear on both sides, or twice on one side.
3. The two representative points should be near the cut, within the window.

### 1.5 Example

```json
{
  "mode": "split", "contract": 1,
  "dataset": "brain_and_nerve_cord",
  "root_id": "720575941234567890",
  "requested_root_id": "720575941234567890",
  "root_was_resolved": false,
  "timestamp": "2026-12-01T10:15:00",
  "score_kind": "stage_c",
  "models": {"stage_a": {"name": "hgb_banc_v1", "sha256": "..."},
             "stage_b": null,
             "stage_c": {"name": "split_pilot_ep4", "sha256": "..."}},
  "params": {"top_k": 20, "window_voxels": [128, 128, 48]},
  "counts": {"l2_nodes": 1840, "nodes_ranked": 1840, "windows": 184,
             "candidates": 5210, "sites": 20},
  "benchmark": {"total_seconds": 212.4, "phases_seconds": {"em_fetch": 96.0}},
  "sites": [{
    "id": "76561197960265728-76561197960265999",
    "score": 0.93,
    "stages": {"a": 0.71, "b": null, "c": 0.93},
    "p_merge": 0.07, "stage_a_rank": 4,
    "l2_id": "160032475051786497",
    "center_nm": [409872.0, 160888.0, 137250.0],
    "ctr_voxels": [51234, 20111, 3050],
    "side_a": {"point": {"supervoxel_id": "76561197960265728",
                         "coordinate_nm": [409840.0, 160880.0, 137227.5]},
               "extra_points": [], "n_l2": null, "n_supervoxels": 41,
               "volume_um3": 1.9, "volume_scope": "window"},
    "side_b": {"point": {"supervoxel_id": "76561197960265999",
                         "coordinate_nm": [409936.0, 160912.0, 137272.5]},
               "n_l2": null, "n_supervoxels": 6,
               "volume_um3": 0.21, "volume_scope": "window"},
    "smaller_side": null,
    "cut": {"area_nm2": 81000.0, "mean_affinity": 0.12, "flat_frac": 0.0},
    "flags": {"undo_like": false, "two_nuclei": null}
  }]
}
```

### 1.6 `index.json`

Top level is an **object** (a bare array reads as an empty catalog):

```json
{"generated": "2026-12-01T10:20:00", "mode": "split", "contract": 1,
 "source_directory": "...", "n_files": 1, "n_roots": 1, "results": [ ... ]}
```

Each entry of `results`, newest first within a root, repeat runs all listed:

| field | type | use | meaning |
|---|---|---|---|
| `file` | string | R | `split_<root>_<YYYYmmdd>_<HHMMSS>.json`. |
| `mode` | `"split"` | R | Entries with another mode are ignored. |
| `root_id` | string | R | Keys the root type-ahead. |
| `timestamp` | string | U | Orders runs of one root. |
| `dataset` | string | D | |
| `site_count` | int | D | Shown next to the root. |
| `max_score` | number or `null` | D | Best `score` in the file. |
| `score_kind` | string | D | |
| `requested_root_id`, `root_was_resolved` | string, bool | D | |
| `stage_a_model`, `stage_c_model`, `stage_c_model_sha256` | string or `null` | D | |
| `bytes`, `seconds`, `phases_seconds`, `counts` | as in the file | D | |

If `index.json` is missing the pane falls back to the directory listing and
accepts only names matching `^split_(\d+)_(\d{8})_(\d{6})\.json$`.

Reserved for later, not in v1: `sites.json.gz`, a gzipped columnar table of
all sites of all neurons (file index, site id, score, xyz, smaller-side
size, cut area, stage A rank), following `candidates.json.gz`. It would feed
an all-neurons list with one fetch.

### 1.7 What comes back: verdict rows

The other half of the contract is what the pane writes for python to read:
rows in `twig_capture_decisions`, specified in 2.6 and read as in 2.7. In
short, per site (`src` + `site`), latest row wins:

| `tag` | `tag2` ends with | meaning for training |
|---|---|---|
| `split_executed` | `;op=<id>` | Positive. The cut was made from the pane by this reviewer; `cell=` is the root before it. |
| `split_executed` | neither `op=` nor `found=` | Positive, made from the pane; the server returned no operation id. |
| `split_executed` | `;found=separated` | Positive **of unknown operation**: the reviewer found the two sides already separate and recorded it. The cut may have been made by anyone; never `op=`, and `cell=` is a root from after the cut. |
| `split_rejected` | | Negative: one cell here. |
| `split_unsure` | | Neither. |

No split row ever carries `cand=`.

---

## 2. Pane design

Paths are under `src/layer/segmentation/` unless stated. "The merge tab" is
`twig_capture_tab.ts`.

### 2.1 Pieces and lifetimes

Neuroglancer builds a tab lazily and disposes it whenever the panel hides.
A reviewer may confirm the cut while another tab is showing, so anything that
must survive belongs to the layer.

| object | lifetime | file | holds |
|---|---|---|---|
| `TwigSplitterState` | layer, in the link | `twig_splitter_state.ts` | Catalog URL, file, site, filters, sort. Pure, no DOM. |
| `TwigSplitterSession` | layer, not in the link | `twig_splitter_session.ts` | The armed site, the listener for finished multicuts, the decision cache, the writer. |
| `TwigSplitterTab` | while the panel shows | `twig_splitter_tab.ts` | Controls and rows only. |

The tab is registered like the other two: `this.tabs.add("twigSplitter",
{label: "Twig Splitter", order: -19.5, getter, hidden: hideGraphTab})`, which
places it between Twig Capture (-20) and Twig Selector (-19).

### 2.2 State

`TwigSplitterState`, layer JSON key `"twigSplitter"`:

| field | default | values |
|---|---|---|
| `catalogUrl` | `""` | Set only when a link must carry it. |
| `file` | `""` | Result file name. |
| `site` | `""` | Site id last clicked. |
| `minScore` | `0` | Sites with `score >= minScore`. `null` scores pass only at 0. Default is 0 until stage C has a calibrated threshold. |
| `review` | `"none"` | `none` (not reviewed), `any`, `done`, `split_executed`, `split_rejected`, `split_unsure`. |
| `sortKey` | `"score"` | `score` (descending), `size` (smaller side, descending), `file` (file order). |

Same rules as `TwigCaptureState`: `toJSON` emits only non-default fields and
returns `undefined` for an untouched pane; `restoreState` never throws,
whitelists every enum, and ends with `changed.dispatch()`. It is wired at the
same four places in `index.ts` (field, `changed` to `specificationChanged`,
`restoreState`, `toJSON`).

The catalog URL is remembered per browser and per dataset under its own
localStorage key, `neuroglancer-twig-splitter-catalog-url:<dataset key>`, so
it cannot overwrite the merge pane's. The default comes from a new optional
`splitCatalogUrl` on `TwigDataset` (`twig_inference/datasets.ts`).

A shared link that names a file and a site opens the file, highlights the
row and scrolls to it once. It **never** pre-fills the multicut by itself.

### 2.3 Layout and rows

Top to bottom, reusing the `neuroglancer-twig-capture-*` CSS classes:

1. Catalog row: URL box, Connect, reload, root-id box with a datalist. The
   root box opens the newest file for a matching root and blurs itself.
2. Neuron line: root today, proofread label, sites shown / total, model and
   run time. One line; `null` fields are left out, not shown as "n/a".
3. Filters: min score, review, sort.
4. List, 100 rows per page.
5. Version footer (`TWIG_SPLITTER_VERSION`, `TWIG_SPLITTER_DATE`).

A row is one line:

- rank and `score` (two decimals); stage chips `A` `B` `C` for non-null
  stages;
- smaller side: `n_l2` if known, else volume, marked "in window" when
  `volume_scope` is `"window"`;
- cut area and mean affinity when present; flag chips;
- status: the latest verdict, or "already separated", or "..." while a post
  is pending;
- buttons **Split**, **Not a split**, **Unsure**. Hidden when decisions are
  not allowed for the layer. On a site found already separated with no
  split recorded, the first button reads **Record split** (2.5, 2.6).

Everything else (L2 id, generator numbers, both mask orders) goes in the
row's tooltip.

### 2.4 Clicking a row

Clicking a row arms the site. Its **Split** button arms it and submits the
cut in the same press (decided by the user, 2026-12-02); a failed submit leaves
the points in the tool. Side A is red and
goes to `multicutState.sinks`; side B is blue and goes to
`multicutState.sources`. That mapping is fixed here and does not follow the
server's own naming, which is inverted and irrelevant because the cut is
symmetric.

Steps, each guarded by a click counter so a later click wins, and by
`wasDisposed`:

1. Write `state.site`, re-render to mark the row, and fly to `center_nm`
   (`flyToNm`, the same `globalPosition` write the merge tab uses).
2. Get the graph: `layer.displayState.segmentationGroupState.value.graph
   .value` and `layer.graphConnection.value`, read through a structural
   interface (no import of `datasource/graphene/frontend.ts`, which would be
   circular). With no graph, stop here: the row still navigates.
3. If `graphConnection.segmentsState.timestamp.value !== undefined` the
   layer is showing an older state and the tool would refuse. Say so and
   stop.
4. If `multicutState.focusSegment.value` is set and it is not this session's
   own pre-fill, stop with "a multicut is already in progress, clear it
   first". The pane does not wipe points the reviewer placed by hand.
5. Resolve today's roots: `graph.getRoot(BigInt(supervoxel_id))` for the two
   representative points in parallel, then for the extra points through the
   8-worker pool. At most 18 lookups per click.
6. If the two representative points have **different roots**, the site is
   already separated: mark the row, show both roots, do not pre-fill.
7. Otherwise `planPrefill` (pure) builds the point lists: drop extra points
   whose root differs, drop duplicate supervoxels (`WatchableSet` compares
   by identity only), and convert each position from nm to the graph
   layer's coordinates, `position[i] = nm[i] / annotationToNanometers[i]`.
   Putting nm into the multicut state would be scaled a second time at
   submit.
8. Apply, in this order:

   ```ts
   const ms = graph.state.multicutState;
   ms.reset();                      // before touching the visible set
   showOnly(layer, [root]);         // clear, then selected, then visible
   ms.focusSegment.value = root;    // after reset, before the first add
   for (const p of plan.sinks)   ms.sinks.add({segmentId: p.sv, rootId: root, position: p.position});
   for (const p of plan.sources) ms.sources.add({segmentId: p.sv, rootId: root, position: p.position});
   session.armed = {src, site, root, ...};
   ```

   `segmentId` is always the real supervoxel: the tool colours nothing for a
   point whose `segmentId` equals its `rootId`.
9. Activate the tool by id, never by key:

   ```ts
   const binder = layer.toolBinder;
   const key = binder.jsonToKey.get(JSON.stringify("grapheneMulticutSegments"));
   const bound = key === undefined ? undefined : binder.get(key);
   if (bound !== undefined) {
     if (!binder.globalBinder.isActive(bound)) binder.globalBinder.activate(key!);
   } else {
     binder.globalBinder.activateDirect(restoreTool(layer, "grapheneMulticutSegments"));
   }
   ```

   The tool is a toggle, so calling `activate` on an already active tool
   would close it; hence the `isActive` check. Points are added before
   activation so the tool's display is built once.

**What "two colours" means in v1.** Both sides are one root until the cut,
so they cannot be coloured by segment id. The colours are the multicut
tool's own: red and blue point annotations (2D and 3D) and the red and blue
supervoxels of the points in 2D, with the rest of the cell dimmed. Only the
supervoxels that carry a point are coloured, which is why `extra_points`
matter. Painting the whole of each side from `supervoxel_ids` would need a
display-only addition to the tool and is left for later.

The pre-fill is cleared (`ms.reset()`, only if it is still this session's
own) when another site is armed, when a verdict is recorded for the armed
site, and when another file is opened. Multicut points are saved in the
layer state and each holds the layer's time lock, so a stale pre-fill would
travel in shared links and block the time control.

### 2.5 Detecting success and the operation id

Today `submitMulticut` returns a boolean, `splitSegments` drops the
`operation_id` of the `/split` response, and the tool's Clear button leaves
the same empty state as a successful cut. Success must therefore come from
an explicit event. Additions to `src/datasource/graphene/frontend.ts`, kept
as small as possible because this is upstream code:

1. `GrapheneGraphServerInterface.splitSegmentsWithOperation(first, second):
   Promise<{newRoots: bigint[]; operationId: string | undefined}>` beside
   `mergeSegmentsWithOperation`. `splitSegments` keeps its signature and
   returns `.newRoots` of the new method. Parsing the response goes through
   a small pure function (`edit_response.ts`) so it can be tested.
2. `GrapheneState.multicutCompleted`, a `Signal` carrying
   `{oldRoot, newRoots, operationId, sinks, sources}`. `submitMulticut`
   copies the points before `multicutState.reset()`, calls the new method,
   and dispatches after the visible set and `replaceSegments` are updated.
   `GrapheneState.multicutSubmitting` (a `WatchableValue<boolean>`) is true
   from the request until after that dispatch. The focus segment is read
   before the request, not after it.
3. `GraphConnection.annotationToNanometers(): Float64Array | undefined`,
   holding the scale lookup that `submitAction` does inline today. Both the
   tool and the pane call it, so the pre-fill and the submit cannot drift.
4. `submitAction` re-enables the Submit icon in a `finally`. A failed split
   currently leaves it disabled until the tool is reopened.

`TwigSplitterSession` subscribes to `multicutCompleted` whenever
`layer.graphConnection` changes. On a completion:

1. Ignore it unless a site is armed and `oldRoot === armed.root`.
2. Resolve `getRoot` for the armed site's two representative supervoxels.
3. If the roots differ **and both are among `newRoots`**, this operation cut
   the suggested site: record `split_executed` with `op=<operationId>` and
   `cell=<oldRoot>`. The record is posted at once, as the merge pane does
   after a merge, because an executed edit that waits for a second click is
   easily left unrecorded. If the post fails, the session keeps the
   operation id and the row's Split button retries the post.
4. If the roots are equal, the reviewer cut somewhere else on the same cell.
   Record nothing, say so, and disarm.
5. If the roots differ but are not both among `newRoots`, the sides were
   already apart before this cut (an edit this tab had not seen). Record
   nothing: the operation id is not this site's.

While `multicutSubmitting` is true the points in the tool are the ones the
completion will be about. The session then arms nothing (`arm()` returns
"busy"), does not clear the pre-fill and keeps the armed site; a clear asked
for meanwhile (another file opened, the file closed) is done when the flag
drops, which is after the completion.

The decision in steps 1 to 4 is a pure function, `splitOutcome`, so it is
tested without a server. If `/split` returns no `operation_id` the row is
still recorded, without `op=`, and a message says so.

A site found already separated (a cut made before a reload, or by someone
else) is shown as "already separated". Nothing is recorded for it by
itself: the automatic record above is only for a multicut this session saw
succeed. The reviewer **can** record it, with the row's **Record split**
button (question 8, decided). That click, and nothing else, runs
`TwigSplitterSession.recordFound`:

1. Refuse while this site's cut is being submitted (`multicutSubmitting`
   with the site armed), and while the session holds a cut of its own for
   the site whose record has not gone through. That one has an operation
   id and is retried by the same button through `split()`.
2. Read the split verdicts from CAVE again: a read started after the click,
   not the 30 s cache and not a read that was already in flight. If the
   site has a `split_executed` row, **the latest or an earlier one, with or
   without `found=`**, write nothing and show that row. If the read fails,
   write nothing.
3. Look up both representative supervoxels again (two lookups). Write
   nothing unless both resolve and their roots still differ; if they are
   equal the row redraws as uncut.
4. Check 1 and 2 once more against what arrived meanwhile, then post one
   `split_executed` row with `;found=separated` and no `op=` (2.6).

A second click while the first is still checking or posting does nothing.

### 2.6 Verdicts and the rows written

Table `twig_capture_decisions`, schema `bound_2tag`, append-only.

| button | `tag` | when |
|---|---|---|
| Split | `split_executed` | After a finished multicut separated the two sides (2.5). Automatic. |
| Record split, on a site found already separated | `split_executed` with `found=separated` | On click, after the checks of 2.5. Never automatic. |
| Not a split | `split_rejected` | On click, if the site is still uncut. |
| Unsure | `split_unsure` | On click, if the site is still uncut. |

"Still uncut" is checked by the writer at the click, not left to the
disabled button: both representative supervoxels are looked up afresh (two
lookups) and nothing is written when they are on different roots, when the
session holds an executed or a not-yet-recorded split for the site, or while
the site's cut is being submitted. A `split_rejected` row written after the
cut would replace `split_executed` under latest-wins.

Every row:

- `pt` = `side_a.point.coordinate_nm`, `pt2` = `side_b.point.coordinate_nm`,
  in nm.
- `tag2` = `src=<file stem>;site=<site id>;ctr=<x,y,z>;cell=<root>[;op=<id>][;found=separated]`
  - `src`: file name without `.json`.
  - `ctr`: `center_nm` on the decision grid of the datastack, from the
    existing `ctrVoxels` (to be exported), so CRANTb and FANC get their own
    grids.
  - `cell`: root of the reviewed cell at review time. For a
    `split_executed` row of a cut made here it is the root **before** the
    cut; otherwise today's root of side A. On a `found=separated` row that
    is side A's root **after** the cut: the root before it is not known.
  - `op`: only on `split_executed`, when the server returned one.
  - `found=separated`: only on `split_executed`, and never together with
    `op=`. The reviewer found the two sides already on different roots and
    recorded that. The cut was **not** made from this pane: who made it,
    when, with which points and by which operation are unknown, and the row
    is attributed to the reviewer who recorded it, not to whoever cut. A
    `split_executed` row **without** `found=` is a cut this pane saw
    succeed (with `op=` unless the server returned none). `separated` is
    the only value; a reader ignores a value it does not know.
  - **No `cand=`.** The merge pane keys rows on `cand=` and skips rows
    without it, so it never sees these, including in deployed viewers.

Examples, a cut made here and a site found already separated:
`src=split_720575941234567890_20261201_101500;site=76561197960265728-76561197960265999;ctr=51234,20111,3050;cell=720575941234567890;op=812345`
`src=split_720575941234567890_20261201_101500;site=76561197960265728-76561197960265999;ctr=51234,20111,3050;cell=720575941234567901;found=separated`

The builder refuses a `src` or `site` containing `;` or `=`, `found=` beside
an `op=`, and `found=` on any tag but `split_executed`. The writer
refuses when `decisionsAllowed(urls)` is false, when there is no CAVE token
(it never opens a login), and when the file's `dataset` is missing or
disagrees with the layer's datastack. Hiding the buttons is a courtesy; the
refusal is the safeguard.

`DecisionStore.post()` is not used: it always writes `cand=`. A new
`DecisionStore.postRow({pt, pt2, tag, tag2})` does the POST, and `post()` is
changed to build its tag2 and call it, with no change in behaviour.

### 2.7 Reading verdicts back

Never through `fetchRows`, `fetchForNeuron` or `fetchAll`: they key on
`cand=` and drop every split row.

One query per datastack, through the existing public
`DecisionStore.liveQuery`:

```ts
store.liveQuery(DECISIONS_TABLE, new Date().toISOString(),
  `,"filter_in_dict":{"twig_capture_decisions":{"tag":` +
  `["split_executed","split_rejected","split_unsure"]}}`, signal);
```

- The filter is on the tag family, not on a root, so a retired root can
  never make it fail, and an executed split is found whichever of its two
  new roots a point landed in.
- `foldSplitRows(rows)` (pure) parses each `tag2`, skips rows that have
  `cand=` or lack `site=`, and keys the result on `src` + `site`. Site ids
  are unique only within a file, so the key carries both, and nothing needs
  clearing when another file is opened.
- **Latest wins**, by `created`, ties broken by `id`: the same rule as merge
  verdicts. Python must apply the same rule when building training sets.
  `found=` plays no part in it: rows with and without the marker are
  ordered alike, and the winning row keeps its own `op` or `found`.
- **Python, training:** treat a `split_executed` row with `found=separated`
  as a positive of unknown operation. The site is a real split, but the cut
  may have been made by anyone, at any time and with any points; there is
  no `op=` to join on, and `cell=` is a root from after the cut.
- Beside the latest verdict per site, the session keeps the set of sites
  that have any `split_executed` row (`executedSplitKeys`), from the same
  rows. That set is what "Record split" on a found site is checked against.
- "relation does not exist" (a table never written to) means no rows, not an
  error.
- The result is cached on the session per server and datastack. It is
  refetched when a file is opened and the cache is older than 30 s, and by
  the reload button. The session's own posts are folded in at once.
- The review filter is skipped entirely when decisions are not allowed for
  the layer; otherwise "reviewed" would hide every row.

This is one request however many sites or files are open. If the split
family ever passes about 50,000 rows, add a server-side filter on `src`.

### 2.8 Stale roots

- **At click time** (2.4, steps 5 and 6): always. This is what correctness
  rests on.
- **After opening a file**: a sweep resolves the representative supervoxels
  of the rows on the current page (at most 200 lookups, deduplicated,
  through the 8-worker pool) to label rows "already separated" and to get
  the neuron's root today. Progress is patched in place; the list is
  re-rendered once at the end. The sweep is abandoned if the file or page
  changes.
- **After an executed split**: the session clears the cached roots of that
  file, since every other site may now be on a different root.
- The proofread label on the neuron line uses the root from the sweep and
  one `fetchProofread` call for that single root. There is no per-row
  proofread lookup in v1, so the merge pane's queueing is not needed.
- If the armed root changes before the cut (for example a merge elsewhere),
  `MulticutState.replaceSegments` retargets or clears the points. The
  session compares `focusSegment` with `armed.root` before trusting its
  pre-fill and re-arms from the file if they differ.

### 2.9 Speed

| action | requests |
|---|---|
| Show the pane | 1 (`index.json`) |
| Open a file | 1 file, 1 decision query (cached), 1 proofread query, up to 200 `getRoot` (8 at a time) |
| Click a row | 2 to 18 `getRoot` |
| Record a verdict | 2 `getRoot`, 1 POST |
| Record split on a site found already separated | 1 decision query (forced), 2 `getRoot`, 1 POST |
| Finished multicut | 2 `getRoot`, 1 POST |

Rendering follows the merge tab: full rebuild with the scroll position kept,
100 rows per page, no fetch inside the row builder, and every awaited step
re-checks that its file is still the open one.

### 2.10 Keyboard

`releaseFocusAfterUse(root)` covers selects, checkboxes and Enter in text
boxes. It does not blur buttons. While the multicut tool is active, Enter
submits a real edit, and a focused button would also fire on Enter. So every
button in this pane blurs itself after its click, through one small wrapper.

Letting go has its own hazard: the viewer then focuses a data panel, and an
Enter meant for the control (pressed out of habit after pasting a root id,
or still held down) would submit the multicut tool. Two measures:

- `guardEnterAfterRelease()` (`twig_focus.ts`) swallows Enter after every
  programmatic blur, for about a second, or until another key, a press of
  the mouse, or an Enter aimed at a form control. `releaseFocusAfterUse`
  calls it, so the merge pane and the Twig Selector have it too.
- Opening another file clears the armed site's pre-fill **before** the file
  is fetched, so a later Enter finds an empty tool.

### 2.11 Reused, extracted, new

Imported as they are: `releaseFocusAfterUse`; `decisionsAllowed`,
`alignedVolume`, `DecisionStore` and its `liveQuery`; `fetchProofread`,
`proofreadText`, `isKnownCell`; `datasetForUrls`; `restoreTool`
(`src/ui/tool.ts`); the `neuroglancer-twig-capture-*` CSS classes.

Small changes to shared code:

| file | change |
|---|---|
| `twig_capture_decisions.ts` | Export `ctrVoxels` and the table name as `DECISIONS_TABLE`; add `postRow`; `post()` calls it. |
| `twig_inference/datasets.ts` | Optional `splitCatalogUrl` per dataset. |
| `twig_capture.css` | A few classes for the side chips and status. |
| `index.ts` | State at the four touch points, the session, the tab. |
| `src/datasource/graphene/frontend.ts` | The four additions in 2.5. |

Extracted from the merge tab, behaviour unchanged:

| new file | moved out of `twig_capture_tab.ts` | merge tab afterwards |
|---|---|---|
| `twig_catalog.ts` | `readStoredCatalogUrl`, `storeCatalogUrl`, `fetchDirectoryListing`, the `index.json`-or-listing fetch, the bare-`NaN` scrub. The storage key and the file-name pattern become parameters. | Imports them and passes its present key and pattern. |
| `twig_layer.ts` | Bodies of `nmToPosition`, `caveServer`, `sourceUrls`; plus new `flyToNm` and `showOnly`. | Its private methods become one-line calls. |

Not extracted: `showSegments` (the splitter needs a different order of
operations), the proofread queue, the row builder, and the two inline
8-worker loops. The splitter gets a ten-line `runPool(items, limit, fn)` in
`twig_pool.ts`; moving the merge tab's loops onto it is a possible later
clean-up, not part of this work.

New files: `twig_splitter_result.ts` (types, parser, filter and sort),
`twig_splitter_decisions.ts` (tags, tag2 builder and parser, fold, query
fragment), `twig_splitter_state.ts`, `twig_splitter_prefill.ts`
(`planPrefill`, `splitOutcome`, structural graph types),
`twig_splitter_session.ts`, `twig_splitter_tab.ts`, `twig_pool.ts`,
`src/datasource/graphene/edit_response.ts`.

---

## 3. Implementation plan

All edits in `/Users/abates/projects/htem/neuroglancer-tc-splitter`. Tests
are vitest specs beside the code, pure modules only. No test talks to CAVE
or a chunkedgraph: `graphServer`, `fetch` and `getRoot` are mocked, and
nothing dispatches the tool's submit action.

| step | work | files | tests |
|---|---|---|---|
| 1 | Result types and parser. Rejects a file without `mode: "split"` or a `sites` array. Drops, and counts, a site that lacks a required field, has a numeric id (it may already be rounded), a bad `id`, or a supervoxel on both sides. Scrubs bare `NaN` / `Infinity` defensively. `filterAndSortSites`. | `twig_splitter_result.ts` | `twig_splitter_result.spec.ts`: valid file; each rejection; `null` scores sort last; min-score and review filters; review filter skipped when decisions are not allowed. |
| 2 | tag2 builder and parser, fold, query fragment. | `twig_splitter_decisions.ts`; exports in `twig_capture_decisions.ts` | `twig_splitter_decisions.spec.ts`: round trip; `op` optional; `;` or `=` in `src` / `site` refused; `candOf(tag2) === ""` for every built tag2; `ctr` per datastack grid; fold is latest-wins with the `id` tie-break; rows with `cand=`, without `site=`, or of another tag are skipped; two files with the same site id stay apart. Existing `twig_capture_decisions.spec.ts` still passes. |
| 3 | State. | `twig_splitter_state.ts` | `twig_splitter_state.spec.ts`: untouched state gives `undefined`; round trip; junk input never throws; unknown `review` or `sortKey` falls back to the default. |
| 4 | Catalog and layer helpers extracted; merge tab switched to them. | `twig_catalog.ts`, `twig_layer.ts`, `twig_pool.ts`, `twig_capture_tab.ts` | `twig_catalog.spec.ts`: the merge pattern rejects `split_*` names and the split pattern rejects merge names; index entries with another `mode` are dropped; a bare-array index gives an empty catalog. `twig_pool.spec.ts`: never more than `limit` running; order of results kept. Existing merge specs still pass. |
| 5 | Graphene additions. | `src/datasource/graphene/frontend.ts`, `edit_response.ts` | `edit_response.spec.ts`: response with and without `operation_id`, ids as strings, more than two new roots. |
| 6 | Pre-fill plan and outcome rule. | `twig_splitter_prefill.ts` | `twig_splitter_prefill.spec.ts`: nm to layer coordinates with anisotropic scales; duplicates and wrong-root extras dropped; differing roots give "already separated"; `splitOutcome` for a matching completion, another root, no armed site, and sides still together. |
| 7 | Session: armed site, completion listener, decision cache, writer with its refusals. | `twig_splitter_session.ts`, `DecisionStore.postRow` | Covered through the pure functions of steps 2 and 6; the writer's refusals with a mocked store. |
| 8 | Tab, CSS, registration, `splitCatalogUrl`, version footer. | `twig_splitter_tab.ts`, `twig_capture.css`, `index.ts`, `datasets.ts` | `npx tsc --noEmit`, lint, the full vitest run. |
| 9 | Manual check on a hand-written fixture file served locally: navigation, pre-fill, colours, tool opens, filters, link round trip. Stop before Submit; record no verdict. | none | none |

Steps 1 to 3 and 5 are independent. Step 4 touches the merge tab and should
land as its own commit so a regression is easy to find.

### Out of scope

- Running the split model in the browser from the Twig Selector. Kept
  possible: the tab opens results through a function that takes a parsed
  object, so a local store can feed it. When that work starts, split results
  must be kept apart from merge results in IndexedDB (a `mode` check or a
  name prefix before the merge pane parses them).
- Stages A, B and C, the result writer and the index builder (python).
- An all-neurons list (`sites.json.gz`).
- Painting whole sides from `supervoxel_ids`.
- Undo of a split from the pane, and per-row proofread labels.
- Any real CAVE write or graph edit during development.

---

## 4. Open questions

For the python author:

1. Site id: is `<lower sv>-<higher sv>` of the removed tree edge acceptable?
   Any stable string within the charset works for the viewer.
2. Can each side carry up to 8 extra points, and are the points chosen
   inside their supervoxel (1.4)?
3. Directory: is `.../twigcapture_<dataset>/split/` right, with an index
   builder that writes the entries of 1.6?
4. `decision_tags.py` still marks the three tag names as proposed. This
   design treats them as decided.

To verify before step 5 is trusted, from PyChunkedGraph source or a recorded
response, never by a live split:

5. That `/split` returns `operation_id` beside `new_root_ids`, as `/merge`
   does. **Checked 2026-11-30 against PyChunkedGraph `main`**
   (`pychunkedgraph/app/segmentation/v1/routes.py`, `handle_split`): the
   reply is built with both keys, exactly as `handle_merge`'s. Not checked
   against the version each CAVE deployment runs.
6. The type of `created` in a `liveQuery` row (number or ISO string). The
   fold accepts both.

For the user (both decided by the user, 2026-11-30):

7. **Decided: keep as built.** Split is recorded automatically once the
   multicut has separated the two sides (2.5), and the Split button makes
   the cut (since 2026-12-02; it only armed it before) and retries a failed
   record. The alternative, a second explicit
   click after the cut, was not chosen.
8. **Decided: yes, it can be recorded.** A site found already separated can
   be recorded as `split_executed` without `op=`. The first version did
   this on one click from a verdict cache that can be 30 s old or empty, so
   the op-less row could duplicate or replace a genuine row with `op=`
   under latest-wins, and nothing told it from a cut made here; a review
   removed it. It is back in a safe form: an explicit **Record split**
   button, a fresh read of the verdicts and a fresh lookup of both sides
   before the post, and the marker `;found=separated` in `tag2` (2.5, 2.6).

---

## 5. Implementation status (2026-11-30)

Sections 2 and 3 are implemented on branch `splitter`, steps 1 to 8. Step 9
(the manual check in a running viewer) is **not done**.

### 5.1 Where things are

Under `src/layer/segmentation/` unless stated.

| file | holds |
|---|---|
| `twig_splitter_result.ts` | Types, the parser, `splitCatalogEntries`, `filterAndSortSites`. |
| `twig_splitter_fixture.ts` | A hand-written result file and index, as text. For tests and for step 9. |
| `twig_splitter_decisions.ts` | Tags, tag2 builder and parser (with `found=separated`), `foldSplitRows`, `executedSplitKeys`, `fetchSplitRows`, `fetchSplitDecisions`, `postSplitDecision`, `splitWriteRefusal`. |
| `twig_splitter_state.ts` | `TwigSplitterState`, layer key `twigSplitter`. |
| `twig_splitter_prefill.ts` | `planPrefill`, `applyPrefill`, `holdsPrefill`, `completionConcerns`, `splitOutcome`, structural graphene types. |
| `twig_splitter_session.ts` | `TwigSplitterSession` (`layer.twigSplitterSession`), with `recordFound`. |
| `twig_splitter_tab.ts` | `TwigSplitterTab`, version footer. |
| `twig_catalog.ts`, `twig_layer.ts`, `twig_pool.ts` | Extracted from the merge tab, which now calls them. |
| `twig_capture_decisions.ts` | `DECISIONS_TABLE`, `ctrVoxels` exported, `DecisionStore.postRow`. |
| `src/datasource/graphene/edit_response.ts`, `frontend.ts` | The four additions of 2.5. |

Each has a `.spec.ts` beside it. `twig_splitter_session.spec.ts` drives the
session against a stand-in layer (fake `getRoot`, multicut state, tool
binder and store), and `twig_splitter_tab.spec.ts` renders the tab in
jsdom. Neither was in the plan; they stand in for step 9 until it is done.

### 5.2 Where the code differs from this design

1. **A row is two lines**, as in the merge tab: score, chips and status
   above; size, cut and the buttons below, right-aligned. One line does not
   fit the side panel, and the buttons must not move between rows.
2. **Whose pre-fill it is** (2.4 step 4, 2.8) is decided by the identity of
   the point objects the session placed, not by `focusSegment ===
   armed.root`. Graphene retargets placed points to a new root in place, so
   identity still holds after an edit elsewhere; a point added by hand is
   not one of them, so a state holding one is never wiped.
3. **A completion on a newer root** (2.5 step 1) is also accepted when the
   submitted points include both representative supervoxels of the armed
   site. Otherwise a merge elsewhere on the cell, followed by the cut,
   would leave the cut unrecorded.
4. **A site found already separated is recorded only on its own click**
   (question 8, decided): `recordFound`, with the checks of 2.5 and the
   `found=separated` marker of 2.6. The first version recorded such a site
   from the Split path, unmarked and from cached verdicts; a review removed
   that, and it has not come back: `split()` still records nothing for a
   cut it did not see. The check against existing rows is wider than the
   latest verdict: any `split_executed` row for the site stops it, so a
   found row cannot sit on top of an executed row that a later verdict
   covered. A found row **can** follow a `split_rejected` or `split_unsure`
   row, and then wins under latest-wins: the site is two cells today.
5. **On a site that is already cut** "Not a split" and "Unsure" are
   disabled, as the merge tab disables "Not a merge" on a joined candidate.
   "Cut" is what the graph says today, not what was recorded: see 16. The
   first button reads "Record split" in two cases, which write
   different rows: a cut made from this pane whose record did not reach
   CAVE (posted again with the operation id kept), and a site found already
   separated with no split recorded (`found=separated`, no `op=`).
   Otherwise it reads "Split" and is disabled. While the checks of a found
   record run, the row shows "…" as it does during a post.
6. **`catalogUrl` in the link** is set while a file is open and cleared
   otherwise. Connecting to another directory closes the open file.
7. **Parser**: a missing `contract` reads as 1 and a newer one is rejected;
   a site with no `score` key is dropped, a `score` that is not a finite
   number reads as `null`. An operation id that is not a plain number is
   left out of `tag2`.
8. **The NaN scrub** (`scrubNonFinite`) skips string literals and also
   covers `Infinity`. The merge tab uses it too; for a file that only has
   bare `NaN` values the result is the same as before.
9. **`splitCatalogUrl`** exists on `TwigDataset` but is unset for every
   dataset until question 3 is answered, so the URL box starts empty.
10. **Repeat runs** of one root get a small select beside the root box,
    shown only when there is more than one.
11. **The parsed file is kept on the session**, so a tab rebuilt after the
    panel was hidden shows it without fetching it again.
12. The neuron's proofread label does not include "new neuron" marks.
13. **A file written for another datastack, or naming none** (1.2,
    `dataset`) loses more than its verdict buttons: its rows only navigate.
    No root is looked up and nothing is put into the multicut tool, because
    its supervoxel ids would name unrelated cells in this layer's graph
    (BANC, Aedes and FANC share one CAVE server and build ids alike).
14. **A link's site on a later page**: until the marked row has been shown
    once, every render turns to the page that holds it, so it is found
    after the verdicts arrive and after the panel is rebuilt.
15. **A reply to `/split` without `new_root_ids`** is an error, as it was
    before `edit_response.ts` (then a TypeError), not "No split found".

Added on 2026-12-01, from a review of the pane:

16. **An undone cut can be judged again.** "Already cut" is decided from
    today's roots, looked up afresh, and from a cut of this pane's still to
    be recorded; never from the cached verdict. A site whose latest verdict
    is `split_executed` and whose two sides are one cell again (the cut was
    undone, or merged back) gets its three buttons back, with a chip "one
    cell again", and `recordVerdict` writes for it. A row drawn before its
    sides have been looked up keeps the buttons disabled if a split is
    recorded; clicking the row looks them up. A `split_rejected` written
    this way is the latest verdict, over the `split_executed` of the cut
    that was undone; the earlier row stays in the table.
17. **A verdict and a cut of one site in the same moments.** `recordVerdict`
    asks again, after its lookups, whether the site's cut is being
    submitted or waiting to be recorded, and looks the roots up once more
    if any multicut finished while it was looking (its answers may be from
    before the cut). Posts are one at a time per site: a second "Not a
    split" is dropped, but a `split_executed` waits for a post in flight
    and is then written, so it is the latest row. Before, it was dropped
    and had to be retried by hand.
18. **A cut whose sides cannot be looked up afterwards keeps its operation
    id.** It is held like a cut whose post failed, with the roots the cut
    made, and the row shows "cut, not recorded" and "Record split". That
    button looks the sides up again and writes `split_executed` with `op=`
    only if both are on those roots (the rule of 2.5). If they are one
    cell, or apart on other roots (edited again since), nothing is written
    with the id and the cut is no longer held; in the second case the site
    then reads as found already separated. While it is held neither
    "Not a split" nor a `found=separated` record is written for the site.
    Held in memory only: a reload of the page loses it, as it loses a
    failed post.
19. **Root lookups are quiet.** The sweep, a row click and the checks
    before a record go through `GrapheneGraphSource.getRootQuiet`, which
    shows no status message and leaves none on failure. A sweep stops at
    its first failed lookup (at most the eight in flight are let finish)
    and that page is not swept again until the reload button or a cut; one
    line under the list says so. Other pages are still tried, each to its
    own first failure.
20. **Another file asked for stops a row click still in flight**: the
    pending `arm()` is cancelled when the file is asked for
    (`cancelPendingArm`), not when it arrives. One pick of a root fetches
    its file once.
21. **Stale roots after a cut made by hand.** A finished multicut that is
    not the armed site's, but is on a root one of the open file's rows is
    on, drops the cached roots, and the page is swept again.
22. **The proofread label** is asked for again after the reload button, and
    after the layer changes datastack; one failed query no longer silences
    it for the life of the layer.
23. **A directory listing with a link that cannot be decoded** (a stray
    `%`) loses that link only. Both panes read listings through this.
24. **After a multicut the roots of the submitted points are deselected**,
    as the loop in `submitMulticut` always meant to: it read the point sets
    after they had been emptied, so it never ran.

### 5.3 Not verified: needs a live CAVE or chunkedgraph session

Nothing below was exercised against a server. No split, merge or decision
row was made during development.

1. **The pre-fill in the real tool.** That points added to
   `multicutState` directly appear as red and blue annotations and colour
   their supervoxels, that the tool opens (bound to a key or not), and
   that a second click does not close it. Tested only against stand-ins.
2. **Positions.** That `nm / annotationToNanometers()` lands each point on
   its supervoxel in the view, on BANC, Aedes, CRANTb and FANC (17.2 nm).
3. **The submit path.** `submitMulticut` now calls
   `splitSegmentsWithOperation` and dispatches `multicutCompleted`. The
   reply shape is confirmed from PyChunkedGraph source only (question 5).
4. **The verdict query.** `filter_in_dict` on `tag` through `liveQuery`
   (the merge pane already uses `filter_equal_dict` on `tag` there), the
   type of `created` in its rows (question 6; number, ISO and HTTP dates
   are all read), and its size and speed once many rows exist.
5. **The verdict post.** That CAVE accepts a `bound_2tag` row whose `tag`
   is one of the three new values, on each datastack.
6. **`showOnly` with a live multicut**: that graphene's "can't hide the
   active multicut segment" guard stays quiet in the order used.
7. **The layer's time lock.** That an armed pre-fill holds it and that it
   is released when the pre-fill is cleared.
8. **The look of the tab**: layout, the chips, the pager.
9. **A click during a submit.** With the Submit request held back (blocked
   or throttled in devtools, on a test layer), click another row: it must
   say "a multicut is being submitted" and leave the points alone. Tested
   against stand-ins only; `submitMulticut` itself has no unit test.
10. **Enter after the root box.** Arm a site, paste another root into the
    root box and press Enter at once, with the Submit request blocked: no
    `/split` request may be made. Same with Enter held down in the URL box.
    The path (blur, the viewer refocusing a data panel, the tool's
    `at:shift?+enter` binding) was read from the code, not run in a browser.
11. **That `newRoots` holds the root of each side after a cut**, which the
    "executed" rule now needs. True of PyChunkedGraph's `/split` reply by
    its source; if a deployment returned fewer roots, a real cut would be
    left unrecorded with the message "already separate cells before that
    cut".

12. **"Record split" on a site found already separated.** The whole path
    against a real table: that the forced `liveQuery` returns a row another
    reviewer posted seconds before (the check against duplicates is only
    as fresh as that read; two reviewers clicking within the same second
    can still both post, and latest-wins then picks one of two equivalent
    rows), and that CAVE accepts a `tag2` ending in `;found=separated`.
    Tested against stand-ins only.

13. **Quiet lookups against a real server.** That `getRootQuiet` shows
    nothing while a page is swept and after a refused lookup (a 4xx or 5xx
    from the chunkedgraph, or an expired login), and what the server
    answers for a supervoxel it does not know: any failure stops that
    page's sweep, so a file with one bad id leaves the rest of its page
    unlabelled until the rows are clicked.
14. **Undo, then judge again** (5.2 item 16): cut a site on a test layer,
    undo the cut, reload the roots, and check the row offers its three
    buttons and that "Not a split" is accepted by CAVE as the latest row.
15. **The races of 5.2 items 17 and 18** were driven with stand-ins whose
    answers were held back; in a browser they need the `/split`, the
    `/root` and the decision post throttled in devtools.
16. **Deselecting the roots of the submitted points** (5.2 item 24) after a
    real multicut: `submitMulticut` has no unit test, only the helper that
    names the roots.

A fixture for step 9 is `SPLIT_FIXTURE_TEXT` in `twig_splitter_fixture.ts`.
Its ids are invented, so it shows the list and navigation but resolves no
root; a real check needs a file written for a real neuron.

---

## 6. Swap review (contracts 1 and 2)

A **site** is a place where two objects meet. It has one or more **options**,
each a candidate fix: join the two objects (`merge`), cut one first (`swap`),
cut both first (`swap_two_sided`), or cut without a join (`split`). The pane
lists sites for a blinded review; the reviewer looks at each option and picks
the right one, or none. It records verdicts and edits nothing. Code:
`twig_swap_{result,decisions,marks,view,session,pane}.ts`; tests:
`twig_swap.spec.ts`, fixtures in `testdata/twig_swap/`.

**Files.** A served folder of its own, with `index.json` and
`swap_<dataset>_<YYYYmmdd>[_<HHMMSS>].json`. Each `results` entry of the index
has `file`, and optionally `mode: "swap"`, `timestamp` and `site_count`.

```
{"mode": "swap", "contract": 2, "dataset", "timestamp", "sites": [
  {"id", "object_1", "object_2", "center_nm",
   "options": [
     {"id", "kind": "merge" | "swap" | "swap_two_sided" | "split",
      "join": {"point_1": {"nm": [x,y,z], "supervoxel_id"}, "point_2": {...}}
              | null,
      "cuts": [{"object": 1 | 2, "keep": {"nm", "supervoxel_id"},
                "off": {"nm", "supervoxel_id"},
                "keep_supervoxel_ids": [..], "off_supervoxel_ids": [..]}]}]}]}
```

Every id is a string; site and option ids follow 1.3 (option ids unique in
their site). `dataset` is the CAVE datastack; a twig key (`banc`, `crantb`,
`aedes`, ...) is read as its datastack. A `merge` has no cuts; a `swap` has
cuts on one object; a `swap_two_sided` on both; a `split` has cuts and no
join, every other kind a join (point 1 on object 1). Options are in the
file's order, which should be a seeded random one with ids not derived from
scores. A site or option that breaks a rule drops the site, counted. Fields
not listed here are not read.

Contract 1 had `join` and `cuts` on the site itself, all cuts on one object:
it is read as a site with the one option `"1"` of kind `swap`.

**What is shown.** A site row expands, when it is the current one, to its
options, labelled by what they do ("Merge", "Cut 1, merge", "Cut both, merge",
"Cut 1"; a label used twice gets "(a)", "(b)"), the object numbers in the
objects' colours. Clicking the site row shows the site as it is: the roots, in
the state the layer shows, of a point on each object (the first an option
gives; else the file's id), object 1 blue and object 2 green, the view at
`center_nm`, the 2D cross-section 2.5 um across, the 3D zoomed to three times
the farthest drawn point (4 to 20 um). Clicking an option also draws its join
points (blue) and each cut's keep and off points with a line (red), and shows
its `off_supervoxel_ids` (the piece inside the writer's window, up to a few thousand) in magenta in a helper layer "swap piece": the
dataset's watershed (`TwigDataset.supervoxelUrl`, precomputed, mesh
subsource off, so 2D only), never serialised, removed when the swap list
goes. While the swap list is up and nothing is shown, no segment is drawn
(`ignoreNullVisibleSet` off, restored after). Nothing is selected while a
multicut is in progress, and nothing is ever put into the multicut tool.

**Rows.** In `twig_capture_decisions`, through `DecisionStore.postRow`, after
`splitWriteRefusal`, on a press only. Each option is ruled on by itself, or
the whole site at once:

| button | `tag` |
|---|---|
| ✓ (on an option): a right fix | `swap_choice` |
| ✗ (on an option): wrong | `swap_opt_wrong` |
| ? (on an option): unsure | `swap_opt_unsure` |
| Leave as is | `swap_leave` |
| Something else | `swap_other` |
| Unsure | `swap_unsure` |

Per option, and per site, the latest row stands. A site row stands for every
option ruled before it: Leave as is and Something else as wrong, Unsure as
unsure. A site is reviewed once it has a site row or every option a ruling.
After an option is ruled the pane shows the site's next option still to rule,
then the next site.

- `pt`, `pt2`: the points on objects 1 and 2, in nm (`center_nm` if none).
- `tag2`: `src=<file stem>;site=<id>;kind=swap[;opt=<id>;opt_kind=<kind>[;cut=<1|2|1,2>;keep=<sv>;off=<sv>]];obj1=<root>;obj2=<root>[;file1=<root>;file2=<root>]`.
  No `cand=` and no `ctr=`.
  - `opt`, `opt_kind`: the option ruled on (option rows only); `cut`,
    `keep`, `off`: its cuts' objects and the supervoxels of their keep and
    off points, comma-separated in the file's order; none for a merge.
  - `obj1`, `obj2`: the roots shown, looked up again at the press. If either
    lookup fails nothing is written. If they are not the roots selected when
    the site was shown, nothing is written, the new roots are selected and the
    pane says "the objects were edited since; look again"; the next press
    records them. A press on a site or an option not on screen shows it and
    writes nothing; an option is recorded only while it is the one shown.
  - `file1`, `file2`: the file's `object_1` and `object_2`, only when either
    differs from `obj1` / `obj2`.
  - Length: under 500 characters at the contract's limits.

Rows of contract 1 (`swap_correct` "Swap", `swap_wrong_cut` "Join, wrong
cut", `swap_wrong` "Not a swap"; `cut=` without `opt=`) are still read and
shown. The latest row per `src` and `site` stands (2.7). Split lists query
and read split tags only; swap lists query and read swap tags with
`kind=swap` only.

**How to open.** Enter the folder's URL in the Twig Splitter tab and press
Connect. A folder that also holds split files lists those; its swap files then
open by a link that names one. A link to a swap folder that names no file
opens its first file. A local example is `testdata/twig_swap/` (contract 1:
three sites; contract 2: two sites, six and one options; invented ids).

Not verified in a browser: the drawn points, the piece layer, the zoom, the
layout, and a post or read of the new tags against CAVE.
