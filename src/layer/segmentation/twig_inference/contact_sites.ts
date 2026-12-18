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

import { registerAsyncComputation } from "#src/async_computation/handler.js";
import {
  twigContactSites,
  twigPatchChecks,
  twigTouching,
} from "#src/layer/segmentation/twig_inference/contact_sites_request.js";
import {
  PATCH_VOXELS,
  checkBlankSections,
  emZeroFrac,
  findContactSites,
  organelleFeatures,
  touchingLabelsCenter,
} from "#src/layer/segmentation/twig_inference/volume_ops.js";

registerAsyncComputation(twigTouching, async (lab, shape, target, opts) => ({
  value: touchingLabelsCenter(lab, shape, target, opts),
}));

registerAsyncComputation(twigPatchChecks, async (em, patch, maxZeroFrac) => {
  let zeros = 0;
  for (let k = 0; k < em.length; ++k) if (em[k] === 0) zeros++;
  // Whole blank sections away from the contact are kept, and left out of the
  // zero fraction; a blank centre section or neighbour still refuses the site.
  const gaps = checkBlankSections(em);
  if (
    gaps === null ||
    emZeroFrac(gaps.zerosRest, gaps.voxelsRest) > maxZeroFrac
  )
    return { value: { zeros, patch }, transfer: [patch.buffer] };
  const features = organelleFeatures(
    em,
    patch.subarray(PATCH_VOXELS, 2 * PATCH_VOXELS),
    patch.subarray(2 * PATCH_VOXELS),
  );
  patch.set(em, 0);
  return {
    value: { zeros, features, patch, blankSections: gaps.blankSections },
    transfer: [patch.buffer],
  };
});

registerAsyncComputation(
  twigContactSites,
  async (
    lab,
    shape,
    target,
    candidate,
    minVoxels,
    maxSites,
    gap,
    fallbackGap,
    origin,
  ) => {
    const find = (g: number) =>
      findContactSites(
        lab,
        shape,
        target,
        candidate,
        minVoxels,
        maxSites,
        g,
        undefined,
        origin,
      );
    let sites = find(gap);
    // gap 0 finds sites iff the pair has a one-voxel interface here.
    const touches = gap === 0 ? sites.length > 0 : find(0).length > 0;
    if (!sites.length && fallbackGap !== undefined) sites = find(fallbackGap);
    return { value: { sites, touches } };
  },
);
