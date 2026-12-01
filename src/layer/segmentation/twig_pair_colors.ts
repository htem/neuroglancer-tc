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

import { packColor } from "#src/util/color.js";
import { vec3 } from "#src/util/geom.js";

/**
 * Fixed colours for a one-to-one view in Twig Capture: the neuron (or the
 * seed being grown, with every piece already joined to it) is always lime,
 * the suggested merge always magenta. Random segment colours made each pair
 * a fresh puzzle -- which of these two is mine? -- and sometimes drew both
 * in near-identical hues. A staged list shows many candidates at once and
 * keeps the layer's own varied colours.
 */
// As RGB in [0, 1], not CSS strings: parsing a CSS colour needs a canvas.
export const SEED_COLOR = vec3.fromValues(125 / 255, 1, 0); // lime, #7dff00
export const CANDIDATE_COLOR = vec3.fromValues(1, 0, 1); // magenta, #ff00ff

export type PairRole = "seed" | "candidate";

export function pairColor(role: PairRole): bigint {
  return BigInt(packColor(role === "seed" ? SEED_COLOR : CANDIDATE_COLOR));
}

/**
 * Colour per shown root. A root that is both (the candidate has already
 * been merged in, so both ids resolve to one root) reads as the seed.
 */
export function pairColors(
  shown: readonly { root: bigint; role: PairRole }[],
): Map<bigint, bigint> {
  const out = new Map<bigint, bigint>();
  for (const { root, role } of shown) {
    if (role === "candidate" && !out.has(root)) {
      out.set(root, pairColor("candidate"));
    }
  }
  for (const { root, role } of shown) {
    if (role === "seed") out.set(root, pairColor("seed"));
  }
  return out;
}
