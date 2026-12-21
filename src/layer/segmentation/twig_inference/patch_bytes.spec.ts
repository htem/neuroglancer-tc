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

// A patch as bytes must be the patch the pipeline used to build as floats:
// the masks written as bytes, the labels found without a Set, and the
// byte-to-float expansion the GPU does (r3d_shaders.ts `unpackShader`,
// modelled here in JavaScript).

import { describe, expect, it } from "vitest";
import {
  unpackGroups,
  unpackShader,
  FLAT,
  UNPACK_ROW,
} from "#src/layer/segmentation/twig_inference/gpu/r3d_shaders.js";
import type { Shape } from "#src/layer/segmentation/twig_inference/volume_ops.js";
import {
  PATCH_VOXELS,
  checkBlankSections,
  emZeroFrac,
  organelleFeatures,
  presentLabels,
  writeMasks,
} from "#src/layer/segmentation/twig_inference/volume_ops.js";

function rng(seed: number) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

/** A blocky random label volume with labels 0..4. */
function labels(s: Shape, seed: number): Uint32Array {
  const rnd = rng(seed);
  const lab = new Uint32Array(s[0] * s[1] * s[2]);
  const block = new Map<string, number>();
  for (let z = 0; z < s[2]; ++z)
    for (let y = 0; y < s[1]; ++y)
      for (let x = 0; x < s[0]; ++x) {
        const k = `${x >> 3},${y >> 3},${z >> 2}`;
        let v = block.get(k);
        if (v === undefined) block.set(k, (v = Math.floor(rnd() * 5)));
        lab[x + s[0] * (y + s[1] * z)] = v;
      }
  return lab;
}

describe("patches as bytes", () => {
  const s: Shape = [48, 40, 24];
  const lab = labels(s, 7);

  it("writeMasks writes the same masks as bytes and as floats", () => {
    const c = [22, 20, 11];
    const f = new Float32Array(3 * PATCH_VOXELS);
    const b = new Uint8Array(3 * PATCH_VOXELS);
    expect(writeMasks(lab, s, c, 1, 2, f, PATCH_VOXELS)).toBe(true);
    expect(writeMasks(lab, s, c, 1, 2, b, PATCH_VOXELS)).toBe(true);
    let ones = 0;
    for (let i = 0; i < f.length; ++i) {
      if (f[i] !== b[i]) throw new Error(`differs at ${i}`);
      ones += b[i];
    }
    expect(ones).toBeGreaterThan(0);
    // The EM channel is left for the EM.
    expect(b.subarray(0, PATCH_VOXELS).every((v) => v === 0)).toBe(true);
    // A window that leaves the cutout is refused either way.
    expect(writeMasks(lab, s, [5, 20, 11], 1, 2, b, PATCH_VOXELS)).toBe(false);
  });

  it("organelleFeatures reads byte masks as it reads float masks", () => {
    const c = [22, 20, 11];
    const f = new Float32Array(3 * PATCH_VOXELS);
    const b = new Uint8Array(3 * PATCH_VOXELS);
    writeMasks(lab, s, c, 1, 2, f, PATCH_VOXELS);
    writeMasks(lab, s, c, 1, 2, b, PATCH_VOXELS);
    const rnd = rng(3);
    const em = Uint8Array.from({ length: PATCH_VOXELS }, () =>
      Math.floor(rnd() * 256),
    );
    const viaFloats = organelleFeatures(
      em,
      f.subarray(PATCH_VOXELS, 2 * PATCH_VOXELS),
      f.subarray(2 * PATCH_VOXELS),
    );
    const viaBytes = organelleFeatures(
      em,
      b.subarray(PATCH_VOXELS, 2 * PATCH_VOXELS),
      b.subarray(2 * PATCH_VOXELS),
    );
    expect(viaBytes).toEqual(viaFloats);
    expect(viaBytes.enclosure).not.toBeNull();
  });

  it("presentLabels lists labels as a Set of them did", () => {
    const viaSet = new Set<number>();
    for (let i = 0; i < lab.length; ++i) viaSet.add(lab[i]);
    viaSet.delete(0);
    expect(presentLabels(lab, 5)).toEqual([...viaSet]);
    expect(presentLabels(new Uint32Array(8), 1)).toEqual([]);
  });

  it("emZeroFrac rounds to four places", () => {
    expect(emZeroFrac(1, 3)).toBe(0.3333);
    expect(emZeroFrac(0, 294912)).toBe(0);
  });
});

describe("the byte unpack pass", () => {
  it("dispatches a thread for every word, for any size", () => {
    for (const floats of [
      1,
      4,
      5,
      884736,
      4 * UNPACK_ROW,
      4 * UNPACK_ROW + 1,
    ]) {
      const [gx, gy, gz] = unpackGroups(floats);
      const words = Math.ceil(floats / 4);
      expect(gz).toBe(1);
      expect(gx).toBeLessThanOrEqual(65535);
      expect(gy).toBeLessThanOrEqual(65535);
      // Rows are whole (UNPACK_ROW words) except when there is one row.
      if (gy > 1) expect(gx * FLAT).toBe(UNPACK_ROW);
      expect(
        gy > 1 ? gy * UNPACK_ROW : gx * FLAT,
        `${floats} floats`,
      ).toBeGreaterThanOrEqual(words);
    }
  });

  it("bounds its writes by the float count and the table's channels", () => {
    const code = unpackShader(884736, 294912);
    expect(code).toContain("if (e < 884736u)");
    expect(code).toContain("if (e < 294912u) { dst[e] = lut[b]; }");
    expect(code).toContain("w >= 221184u");
  });
});

describe("checkBlankSections (as twigcapture em_gaps.check_blank_sections)", () => {
  const SEC = 128 * 128;
  const patch = (blank: number[]) => {
    const em = new Uint8Array(18 * SEC);
    for (let z = 0; z < 18; ++z)
      if (!blank.includes(z)) em.fill(z + 1, z * SEC, (z + 1) * SEC);
    return em;
  };
  it("keeps two blank sections away from the contact, out of the zero fraction", () => {
    expect(checkBlankSections(patch([3, 4]))).toEqual({
      blankSections: 2,
      zerosRest: 0,
      voxelsRest: 16 * SEC,
    });
  });
  it("drops a blank centre section or neighbour", () => {
    for (const z of [8, 9, 10])
      expect(checkBlankSections(patch([z]))).toBeNull();
    expect(checkBlankSections(patch([7]))?.blankSections).toBe(1);
  });
  it("counts a partial blank towards the zero fraction", () => {
    const em = patch([]);
    em.fill(0, 2 * SEC, 2 * SEC + SEC / 2);
    expect(checkBlankSections(em)).toEqual({
      blankSections: 0,
      zerosRest: SEC / 2,
      voxelsRest: 18 * SEC,
    });
  });
  it("drops an all-blank patch", () => {
    expect(checkBlankSections(new Uint8Array(18 * SEC))).toBeNull();
  });
});
