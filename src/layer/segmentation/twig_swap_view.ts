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
 * What a swap review draws besides the points: the two objects in fixed
 * colours, the pieces an option cuts off in colours of their own, and the
 * zoom onto the site. AFTER shows the option done: the joined objects in one
 * colour and the pieces cut off in grey. Everything comes from the file and
 * the watershed in the browser; nothing is computed ahead for a site.
 *
 * The piece is a helper segmentation layer on the dataset's watershed
 * (precomputed, no graph), so nothing it shows can become an edit. It is
 * never serialised: the link holds no trace of it.
 */

import type { ManagedUserLayer } from "#src/layer/index.js";
import { makeLayer } from "#src/layer/index.js";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import { datasetForUrls } from "#src/layer/segmentation/twig_inference/datasets.js";
import { sourceUrls } from "#src/layer/segmentation/twig_layer.js";
import { zoomFor } from "#src/layer/segmentation/twig_swap_result.js";
import { packColor } from "#src/util/color.js";
import { vec3 } from "#src/util/geom.js";

export const SWAP_PIECE_LAYER = "swap piece";

/** The colours a review draws in, and the words labels use for them. */
export const SWAP_COLORS = {
  /** Object 1 and the piece cut off it. */
  object1: "#3d9cff",
  piece1: "#ff2fd0",
  /** Object 2 and the piece cut off it. */
  object2: "#38c96a",
  piece2: "#ff9a1f",
  /** After: the joined object, and a piece cut off. */
  joined: "#ffd23d",
  loose: "#a0a0a0",
} as const;

export const SWAP_COLOR_WORDS: Record<string, string> = {
  blue: SWAP_COLORS.object1,
  magenta: SWAP_COLORS.piece1,
  green: SWAP_COLORS.object2,
  orange: SWAP_COLORS.piece2,
  yellow: SWAP_COLORS.joined,
  grey: SWAP_COLORS.loose,
};

/** The supervoxels an option cuts off each object, as text. */
export interface SwapPieces {
  off1: string[];
  off2: string[];
}

/** "#rrggbb" as a packed colour, without a canvas. */
function packHex(hex: string): bigint {
  const n = parseInt(hex.slice(1), 16);
  return BigInt(
    packColor(
      vec3.fromValues(
        ((n >> 16) & 255) / 255,
        ((n >> 8) & 255) / 255,
        (n & 255) / 255,
      ),
    ),
  );
}

/** The helper layer's state: the watershed, the pieces' supervoxels only. */
export function swapPieceSpec(supervoxelUrl: string, segments: string[]) {
  return {
    type: "segmentation",
    source: {
      url: supervoxelUrl,
      // The watershed's "mesh" is graphene's; it cannot be read as one.
      subsources: { default: true, bounds: true, mesh: false },
      enableDefaultSubsources: false,
    },
    segments,
    segmentDefaultColor: SWAP_COLORS.piece1,
    selectedAlpha: 0.85,
    notSelectedAlpha: 0,
    ignoreNullVisibleSet: false,
    hoverHighlight: false,
    pick: false,
  };
}

/** What the session asks of the view; stubbed in the specs. */
export interface SwapViewLike {
  /**
   * Colour the two objects, or both in the joined colour; undefined for one
   * clears its colour.
   */
  colorObjects(
    object1: bigint | undefined,
    object2: bigint | undefined,
    joined?: boolean,
  ): void;
  /** Show the pieces, or all in grey once cut off; none removes the layer. */
  showPieces(pieces: SwapPieces, after?: boolean): boolean;
  /** The section planes in 3D, so the pieces show there too. */
  sections(on: boolean): void;
  /** 2D and 3D onto a field of these sizes, in nm. */
  zoom(fieldNm: number, field3dNm: number): void;
  /** Show no segment while the swap list is up and nothing is shown. */
  hideUnselected(on: boolean): void;
  clear(): void;
}

interface Panel {
  element: HTMLElement;
  sliceView?: unknown;
  viewer?: { showSliceViews?: { value: boolean } };
  navigationState?: {
    zoomFactor?: { value: number; canonicalVoxelPhysicalSize: number };
  };
}

export class SwapView implements SwapViewLike {
  private colored: bigint[] = [];
  private piece: ManagedUserLayer | undefined;
  /** ignoreNullVisibleSet as it was before the list hid everything. */
  private savedIgnoreNull: boolean | undefined;
  /** Each 3D panel's Sections setting before the review turned it on. */
  private savedSections = new Map<{ value: boolean }, boolean>();

  constructor(private layer: SegmentationUserLayer) {}

  colorObjects(
    object1: bigint | undefined,
    object2: bigint | undefined,
    joined = false,
  ) {
    const colors = this.layer.displayState.segmentStatedColors.value;
    for (const id of this.colored) colors.delete(id);
    this.colored = [];
    const set = (id: bigint | undefined, color: string) => {
      if (id === undefined) return;
      colors.set(id, packHex(color));
      this.colored.push(id);
    };
    set(object1, joined ? SWAP_COLORS.joined : SWAP_COLORS.object1);
    if (object2 !== object1) {
      set(object2, joined ? SWAP_COLORS.joined : SWAP_COLORS.object2);
    }
  }

  showPieces(pieces: SwapPieces, after = false): boolean {
    const off1 = pieces.off1.map((sv) => BigInt(sv));
    const off2 = pieces.off2.map((sv) => BigInt(sv));
    const supervoxels = [...new Set([...off1, ...off2])];
    if (supervoxels.length === 0) {
      this.removePiece();
      return true;
    }
    const url = datasetForUrls(sourceUrls(this.layer))?.supervoxelUrl;
    if (url === undefined) {
      this.removePiece();
      return false;
    }
    const existing = this.piece;
    if (existing !== undefined && !existing.wasDisposed) {
      const seg = existing.layer as SegmentationUserLayer | null;
      const group = seg?.displayState?.segmentationGroupState.value;
      if (group !== undefined) {
        // In one call each: a piece can hold thousands of supervoxels.
        group.visibleSegments.clear();
        group.selectedSegments.clear();
        group.selectedSegments.add(supervoxels);
        group.visibleSegments.set(supervoxels, true);
        this.paintPieces(seg!, off1, off2, after);
        return true;
      }
      this.removePiece();
    }
    const { root } = this.layer.manager;
    const { layerManager } = root;
    const name = layerManager.getUniqueLayerName(SWAP_PIECE_LAYER);
    const managed = makeLayer(
      root,
      name,
      swapPieceSpec(
        url,
        supervoxels.map((sv) => sv.toString()),
      ),
    );
    // Not in the link, as a drag target's place is not.
    managed.toJSON = () => undefined;
    layerManager.addManagedLayer(managed);
    this.piece = managed;
    const seg = managed.layer as SegmentationUserLayer | null;
    if (seg?.displayState !== undefined) {
      this.paintPieces(seg, off1, off2, after);
    }
    return true;
  }

  private paintPieces(
    seg: SegmentationUserLayer,
    off1: bigint[],
    off2: bigint[],
    after: boolean,
  ) {
    const colors = seg.displayState.segmentStatedColors.value;
    colors.clear();
    const paint = (ids: bigint[], hex: string) => {
      const c = packHex(hex);
      for (const id of ids) colors.set(id, c);
    };
    paint(off1, after ? SWAP_COLORS.loose : SWAP_COLORS.piece1);
    paint(off2, after ? SWAP_COLORS.loose : SWAP_COLORS.piece2);
  }

  sections(on: boolean) {
    if (!on) {
      for (const [value, was] of this.savedSections) value.value = was;
      this.savedSections.clear();
      return;
    }
    const panels = this.layer.manager?.root?.display?.panels as
      | Set<unknown>
      | undefined;
    for (const raw of panels ?? []) {
      const value = (raw as Panel).viewer?.showSliceViews;
      if (value === undefined || (raw as Panel).sliceView !== undefined) {
        continue;
      }
      if (!this.savedSections.has(value)) {
        this.savedSections.set(value, value.value);
      }
      value.value = true;
    }
  }

  private removePiece() {
    const managed = this.piece;
    this.piece = undefined;
    if (managed === undefined || managed.wasDisposed) return;
    for (const container of [...managed.containers]) {
      container.removeManagedLayer(managed);
    }
  }

  zoom(fieldNm: number, field3dNm: number) {
    const panels = this.layer.manager.root.display.panels as Set<unknown>;
    for (const raw of panels) {
      const panel = raw as Panel;
      const zoom = panel.navigationState?.zoomFactor;
      const { element } = panel;
      if (zoom === undefined || element === undefined) continue;
      const is2d = panel.sliceView !== undefined;
      const values = zoomFor(
        is2d ? fieldNm : field3dNm,
        zoom.canonicalVoxelPhysicalSize,
        { width: element.clientWidth, height: element.clientHeight },
      );
      if (values === undefined) continue;
      zoom.value = is2d ? values.crossSection : values.projection;
    }
  }

  hideUnselected(on: boolean) {
    const value = this.layer.displayState.ignoreNullVisibleSet;
    if (on) {
      if (this.savedIgnoreNull === undefined) {
        this.savedIgnoreNull = value.value;
      }
      value.value = false;
    } else if (this.savedIgnoreNull !== undefined) {
      value.value = this.savedIgnoreNull;
      this.savedIgnoreNull = undefined;
    }
  }

  clear() {
    this.colorObjects(undefined, undefined);
    this.removePiece();
    this.sections(false);
  }
}
