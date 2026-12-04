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
 * A hand-written split result, for tests and for trying the Twig Splitter
 * pane against a locally served file. Shaped as SPLITTER.md section 1; the
 * ids and coordinates are invented and belong to no real neuron, so nothing
 * here can be cut.
 *
 * It is TEXT, not an object, because the things worth testing are in the
 * text: ids as strings past 2^53, and the bare NaN / Infinity python writes
 * unless told not to.
 */

export const SPLIT_FIXTURE_NAME =
  "split_720575941234567890_20261201_101500.json";

export const SPLIT_FIXTURE_TEXT = `{
  "mode": "split", "contract": 1,
  "dataset": "brain_and_nerve_cord",
  "root_id": "720575941234567890",
  "requested_root_id": "720575941234567001",
  "root_was_resolved": true,
  "timestamp": "2026-12-01T10:15:00",
  "score_kind": "stage_c",
  "models": {"stage_a": {"name": "hgb_banc_v1", "sha256": "aa11"},
             "stage_b": null,
             "stage_c": {"name": "split_pilot_ep4", "sha256": "bb22"}},
  "params": {"top_k": 20, "window_voxels": [128, 128, 48], "min_vox": 50},
  "counts": {"l2_nodes": 1840, "nodes_ranked": 1840, "windows": 184,
             "candidates": 5210, "sites": 4},
  "benchmark": {"total_seconds": 212.4,
                "phases_seconds": {"em_fetch": 96.0, "rag": 14.2}},
  "writer_version": "0.1-fixture",
  "sites": [
    {
      "id": "76561197960265728-76561197960265999",
      "score": 0.93,
      "stages": {"a": 0.71, "b": null, "c": 0.93},
      "p_merge": 0.07, "p_merge_orders": [0.05, 0.09],
      "stage_a_rank": 4, "gen_score": 0.012, "gen_rank": 2, "n_cand": 31,
      "l2_id": "160032475051786497",
      "center_nm": [409872.0, 160888.0, 137250.0],
      "ctr_voxels": [51234, 20111, 3050],
      "side_a": {"point": {"supervoxel_id": "76561197960265728",
                           "coordinate_nm": [409840.0, 160880.0, 137227.5]},
                 "extra_points": [
                   {"supervoxel_id": "76561197960265730",
                    "coordinate_nm": [409776.0, 160848.0, 137182.5]},
                   {"supervoxel_id": "76561197960265731",
                    "coordinate_nm": [409712.0, 160816.0, 137137.5]}],
                 "n_l2": null, "n_supervoxels": 41,
                 "volume_um3": 1.9, "volume_scope": "window",
                 "supervoxel_ids": ["76561197960265728", "76561197960265730",
                                    "76561197960265731"],
                 "supervoxel_ids_truncated": true},
      "side_b": {"point": {"supervoxel_id": "76561197960265999",
                           "coordinate_nm": [409936.0, 160912.0, 137272.5]},
                 "extra_points": [
                   {"supervoxel_id": "76561197960266001",
                    "coordinate_nm": [410000.0, 160944.0, 137317.5]}],
                 "n_l2": null, "n_supervoxels": 6,
                 "volume_um3": 0.21, "volume_scope": "window"},
      "smaller_side": null,
      "cut": {"area_nm2": 81000.0, "mean_affinity": 0.12, "flat_frac": 0.0},
      "flags": {"undo_like": false, "two_nuclei": null}
    },
    {
      "id": "76561197960270000-76561197960270007",
      "score": 0.61,
      "stages": {"a": 0.44, "b": null, "c": 0.61},
      "p_merge": 0.39, "stage_a_rank": 17,
      "l2_id": "160032475051790001",
      "center_nm": [512000.0, 200000.0, 90000.0],
      "side_a": {"point": {"supervoxel_id": "76561197960270000",
                           "coordinate_nm": [511968.0, 199984.0, 89977.5]},
                 "n_l2": 912, "n_supervoxels": 55,
                 "volume_um3": 310.0, "volume_scope": "neuron"},
      "side_b": {"point": {"supervoxel_id": "76561197960270007",
                           "coordinate_nm": [512032.0, 200016.0, 90022.5]},
                 "n_l2": 928, "n_supervoxels": 12,
                 "volume_um3": 402.5, "volume_scope": "neuron"},
      "smaller_side": "a",
      "cut": {"area_nm2": 640000.0, "mean_affinity": NaN, "flat_frac": 0.31},
      "flags": {"undo_like": false, "two_nuclei": true}
    },
    {
      "id": "76561197960280000-76561197960280003",
      "score": null,
      "stages": {"a": 0.9, "b": null, "c": null},
      "p_merge": null, "stage_a_rank": 1, "gen_score": Infinity,
      "center_nm": [300000.0, 120000.0, 45000.0],
      "side_a": {"point": {"supervoxel_id": "76561197960280000",
                           "coordinate_nm": [299984.0, 119984.0, 44977.5]},
                 "volume_um3": 0.8, "volume_scope": "window"},
      "side_b": {"point": {"supervoxel_id": "76561197960280003",
                           "coordinate_nm": [300016.0, 120016.0, 45022.5]},
                 "volume_um3": 0.05, "volume_scope": "window"},
      "cut": {"area_nm2": 12000.0, "mean_affinity": 0.4, "flat_frac": 0.0},
      "flags": {"undo_like": true}
    },
    {
      "id": "76561197960290000-76561197960290002",
      "score": 0.18,
      "stages": {"a": 0.2, "b": null, "c": 0.18},
      "p_merge": 0.82, "stage_a_rank": 60,
      "center_nm": [100000.0, 80000.0, 22500.0],
      "side_a": {"point": {"supervoxel_id": "76561197960290000",
                           "coordinate_nm": [99984.0, 79984.0, 22477.5]},
                 "volume_um3": 2.4, "volume_scope": "window"},
      "side_b": {"point": {"supervoxel_id": "76561197960290002",
                           "coordinate_nm": [100016.0, 80016.0, 22522.5]},
                 "volume_um3": 1.1, "volume_scope": "window"},
      "cut": {"area_nm2": 30000.0, "mean_affinity": 0.77, "flat_frac": 0.5}
    }
  ]
}`;

/** The matching index.json, with one entry that does not belong in it. */
export const SPLIT_FIXTURE_INDEX_TEXT = `{
  "generated": "2026-12-01T10:20:00", "mode": "split", "contract": 1,
  "source_directory": "/data/twigcapture_banc/split", "n_files": 2,
  "n_roots": 1,
  "results": [
    {"file": "split_720575941234567890_20261201_101500.json", "mode": "split",
     "root_id": "720575941234567890", "timestamp": "2026-12-01T10:15:00",
     "dataset": "brain_and_nerve_cord", "site_count": 4, "max_score": 0.93,
     "score_kind": "stage_c", "bytes": 4096, "seconds": 212.4},
    {"file": "split_720575941234567890_20261130_090000.json", "mode": "split",
     "root_id": "720575941234567890", "timestamp": "2026-11-30T09:00:00",
     "dataset": "brain_and_nerve_cord", "site_count": 2, "max_score": null,
     "score_kind": "stage_a"},
    {"file": "720575941234567890_20261128_120000.json",
     "root_id": "720575941234567890", "timestamp": "2026-11-28T12:00:00",
     "candidate_count": 51}
  ]
}`;
