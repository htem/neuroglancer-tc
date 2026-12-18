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
 * The numbers of a cut, added to the video network's logits (twigcapture
 * scripts/splitter/fusion.py). The shipped split model is a fused one: its
 * network alone is not the model that was evaluated.
 */

import type { TreeModelJson } from "#src/layer/segmentation/twig_inference/split/tree_model.js";
import {
  checkTreeModel,
  sigmoid,
  treeScore,
} from "#src/layer/segmentation/twig_inference/split/tree_model.js";

/** The features, in order; fusion.json must name exactly these. */
export const FUSION_FEATURES = [
  "l_small",
  "l_big",
  "l_area",
  "flat_frac",
  "mean_aff",
  "l_strength",
  "gen_rank",
  "n_cand",
  "n_target",
  "n_cand_vox",
];

export interface FusionJson {
  name: string;
  checkpoint_sha256: string;
  head_sha256: string;
  feats: string[];
  mean: number[];
  std: number[];
  mean_aff_fill: number;
  boost: TreeModelJson[];
  layers: { w: number[][]; b: number[] }[];
}

export interface CutNumbers {
  volS: number;
  volR: number;
  area: number;
  flatFrac: number;
  /** NaN: no chunkedgraph edge across the cut. */
  meanAff: number;
  strength: number;
  /** Rank within its window, 0 the best. */
  genRank: number;
  nCand: number;
  /** Mask voxels of the larger side and of the other, in the patch. */
  nTarget: number;
  nOther: number;
}

export function checkFusion(f: FusionJson) {
  if (f.feats.join() !== FUSION_FEATURES.join())
    throw new Error("fusion.json: unknown features");
  for (const b of f.boost) checkTreeModel(b, FUSION_FEATURES.length);
  let width = f.feats.length + f.boost.length;
  for (const l of f.layers) {
    if (l.w.length !== l.b.length || l.w.some((r) => r.length !== width))
      throw new Error("fusion.json: layer shapes do not fit");
    width = l.w.length;
  }
  if (width !== 2) throw new Error("fusion.json: the head must give 2 logits");
}

/** The standardised inputs of the head. */
export function fusionFeatures(f: FusionJson, c: CutNumbers): number[] {
  const raw = [
    Math.log(Math.min(c.volS, c.volR) + 1),
    Math.log(Math.max(c.volS, c.volR) + 1),
    Math.log(c.area + 1),
    c.flatFrac,
    Number.isNaN(c.meanAff) ? f.mean_aff_fill : c.meanAff,
    Math.log(Math.max(c.strength, 0) + 1),
    c.genRank,
    c.nCand,
    c.nTarget,
    c.nOther,
  ];
  const x = raw.map((v, i) => (v - f.mean[i]) / f.std[i]);
  for (const b of f.boost) {
    const p = Math.min(Math.max(sigmoid(treeScore(b, raw)), 1e-4), 1 - 1e-4);
    x.push(Math.log(p / (1 - p)) / 3);
  }
  return x.map((v) =>
    Number.isNaN(v) ? 0 : Math.fround(Math.min(Math.max(v, -8), 8)),
  );
}

/** The head's two logits, to be added to the network's. */
export function headLogits(f: FusionJson, features: number[]): number[] {
  let x = features;
  f.layers.forEach(({ w, b }, k) => {
    const out = w.map(
      (row, i) => row.reduce((s, v, j) => s + v * x[j], 0) + b[i],
    );
    x = k < f.layers.length - 1 ? out.map((v) => Math.max(v, 0)) : out;
  });
  return x;
}

/** p(keep): the softmax of network + head. */
export function fusedKeep(
  net: ArrayLike<number>,
  at: number,
  head: readonly number[],
): number {
  return sigmoid(net[at + 1] + head[1] - (net[at] + head[0]));
}
