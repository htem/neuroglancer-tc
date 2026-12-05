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
 * colours, the piece an option takes off in a colour of its own, and the
 * zoom onto the site.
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

/** Object 1, object 2 and the piece taken off. */
export const SWAP_COLORS = {
  object1: "#3d9cff",
  object2: "#38c96a",
  piece: "#ff2fd0",
} as const;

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

/** The helper layer's state: the watershed, the piece's supervoxels only. */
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
    segmentDefaultColor: SWAP_COLORS.piece,
    selectedAlpha: 0.7,
    notSelectedAlpha: 0,
    ignoreNullVisibleSet: false,
    hoverHighlight: false,
    pick: false,
  };
}

/** What the session asks of the view; stubbed in the specs. */
export interface SwapViewLike {
  /** Colour the two objects; undefined for one clears its colour. */
  colorObjects(object1: bigint | undefined, object2: bigint | undefined): void;
  /** Show these supervoxels as the piece; none removes the layer. */
  showPiece(supervoxels: string[]): boolean;
  /** 2D and 3D onto a field of these sizes, in nm. */
  zoom(fieldNm: number, field3dNm: number): void;
  /** Show no segment while the swap list is up and nothing is shown. */
  hideUnselected(on: boolean): void;
  clear(): void;
}

interface Panel {
  element: HTMLElement;
  sliceView?: unknown;
  navigationState?: {
    zoomFactor?: { value: number; canonicalVoxelPhysicalSize: number };
  };
}

export class SwapView implements SwapViewLike {
  private colored: bigint[] = [];
  private piece: ManagedUserLayer | undefined;
  /** ignoreNullVisibleSet as it was before the list hid everything. */
  private savedIgnoreNull: boolean | undefined;

  constructor(private layer: SegmentationUserLayer) {}

  colorObjects(object1: bigint | undefined, object2: bigint | undefined) {
    const colors = this.layer.displayState.segmentStatedColors.value;
    for (const id of this.colored) colors.delete(id);
    this.colored = [];
    const set = (id: bigint | undefined, color: string) => {
      if (id === undefined) return;
      colors.set(id, packHex(color));
      this.colored.push(id);
    };
    set(object1, SWAP_COLORS.object1);
    if (object2 !== object1) set(object2, SWAP_COLORS.object2);
  }

  showPiece(supervoxels: string[]): boolean {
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
        const ids = supervoxels.map((sv) => BigInt(sv));
        group.visibleSegments.clear();
        group.selectedSegments.clear();
        group.selectedSegments.add(ids);
        group.visibleSegments.set(ids, true);
        return true;
      }
      this.removePiece();
    }
    const { root } = this.layer.manager;
    const { layerManager } = root;
    const name = layerManager.getUniqueLayerName(SWAP_PIECE_LAYER);
    const managed = makeLayer(root, name, swapPieceSpec(url, supervoxels));
    // Not in the link, as a drag target's place is not.
    managed.toJSON = () => undefined;
    layerManager.addManagedLayer(managed);
    this.piece = managed;
    return true;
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
  }
}
