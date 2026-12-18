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
 * The split model's small parts, which sit beside its ONNX file: stage A's
 * ranker and the geometry head. Cached in this browser by URL, as the model.
 */

import { getModelBytes } from "#src/layer/segmentation/twig_inference/model.js";
import type { FusionJson } from "#src/layer/segmentation/twig_inference/split/fusion.js";
import { checkFusion } from "#src/layer/segmentation/twig_inference/split/fusion.js";
import { STAGE_A_FEATURES } from "#src/layer/segmentation/twig_inference/split/stage_a.js";
import type { TreeModelJson } from "#src/layer/segmentation/twig_inference/split/tree_model.js";
import { checkTreeModel } from "#src/layer/segmentation/twig_inference/split/tree_model.js";

export interface SplitModelFiles {
  stageA: TreeModelJson & { name: string; sha256: string };
  fusion: FusionJson;
}

export async function loadSplitModelFiles(
  modelUrl: string,
  onProgress?: (msg: string) => void,
): Promise<SplitModelFiles> {
  if (!/^https?:\/\/.*\//.test(modelUrl))
    throw new Error(
      "the split model needs a URL: stage_a.json and fusion.json are read from the same folder",
    );
  const read = async (name: string) =>
    JSON.parse(
      new TextDecoder().decode(
        await getModelBytes(modelUrl.replace(/[^/]*$/, name), onProgress),
      ),
    );
  const [stageA, fusion] = await Promise.all([
    read("stage_a.json"),
    read("fusion.json"),
  ]);
  checkTreeModel(stageA, STAGE_A_FEATURES);
  checkFusion(fusion);
  return { stageA, fusion };
}
