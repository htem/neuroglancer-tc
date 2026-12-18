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
 * A candidate's contact sites on neuroglancer's async-computation workers
 * (up to min(12, cores), shared with chunk decoding), so the Twig Selector's
 * contact search runs off the main thread and several candidates at once.
 */

import { asyncComputation } from "#src/async_computation/index.js";
import type {
  organelleFeatures,
  touchingLabelsCenter,
} from "#src/layer/segmentation/twig_inference/volume_ops.js";

export type ContactSites = Array<[number, [number, number, number]]>;

export interface ContactSearch {
  sites: ContactSites;
  /**
   * The pair has a one-voxel interface somewhere in the crop (the runner's
   * pair_touches). When it does not, its sites came from the widened one.
   */
  touches: boolean;
}

/**
 * `touchingLabelsCenter` on a worker: three dilations of a whole cutout,
 * ~0.8 s that used to hold the page's main thread once a region.
 */
export const twigTouching =
  asyncComputation<
    (
      lab: Uint32Array<ArrayBuffer>,
      shape: [number, number, number],
      target: number,
      opts: Parameters<typeof touchingLabelsCenter>[3],
    ) => ReturnType<typeof touchingLabelsCenter>
  >("twigTouching");

/** What `twigPatchChecks` says of one patch. */
export interface PatchChecks {
  /** EM voxels that are 0. */
  zeros: number;
  /** Whole blank sections kept in the patch (checkBlankSections); absent when refused. */
  blankSections?: number;
  /** `organelleFeatures`, unless the patch is refused for its zeros. */
  features?: ReturnType<typeof organelleFeatures>;
  /** The patch handed in, with the EM written as its first channel. */
  patch: Uint8Array<ArrayBuffer>;
}

/**
 * A patch's EM checks on a worker: the zero count, and unless more than
 * `maxZeroFrac` of it is zero, the organelle features (an erosion and a
 * dilation of the patch) and the EM copied in as the patch's first channel.
 * `patch` is 3 * PATCH_VOXELS bytes with the two masks already written.
 */
export const twigPatchChecks =
  asyncComputation<
    (
      em: Uint8Array<ArrayBuffer>,
      patch: Uint8Array<ArrayBuffer>,
      maxZeroFrac: number,
    ) => PatchChecks
  >("twigPatchChecks");

export const twigContactSites = asyncComputation<
  (
    /** The candidate's crop of the label cutout, x fastest. */
    lab: Uint32Array<ArrayBuffer>,
    shape: [number, number, number],
    target: number,
    candidate: number,
    minVoxels: number,
    maxSites: number,
    /** Tried first; if it finds no contact and `fallbackGap` is set, that. */
    gap: number,
    fallbackGap: number | undefined,
    /** The crop's corner in the cutout, added to the centroids. */
    origin: [number, number, number],
  ) => ContactSearch
>("twigContactSites");
