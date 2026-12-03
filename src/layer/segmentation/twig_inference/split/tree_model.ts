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
 * Gradient-boosted trees as flat arrays (export_split_model.py): stage A's
 * ranker and the two classifiers inside the fused split model.
 */

export interface TreeModelJson {
  kind: "hgb";
  n_features: number;
  baseline: number;
  trees: {
    /** Feature per node, -1 at a leaf. */
    f: number[];
    /** Threshold per node; null is +infinity. */
    t: (number | null)[];
    /** 1 where a missing value goes left. */
    m: number[];
    l: number[];
    r: number[];
    /** Leaf values. */
    v: number[];
  }[];
}

export const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

/** The boosted score of one row (a logit). NaN is a missing value. */
export function treeScore(
  model: TreeModelJson,
  x: ArrayLike<number>,
  offset = 0,
): number {
  let s = model.baseline;
  for (const { f, t, m, l, r, v } of model.trees) {
    let i = 0;
    while (f[i] >= 0) {
      const value = x[offset + f[i]];
      const threshold = t[i];
      const left = Number.isNaN(value)
        ? m[i] === 1
        : threshold === null || value <= threshold;
      i = left ? l[i] : r[i];
    }
    s += v[i];
  }
  return s;
}

export function checkTreeModel(m: TreeModelJson, features: number) {
  if (m?.kind !== "hgb" || m.n_features !== features)
    throw new Error(`tree model: expected ${features} features`);
}
