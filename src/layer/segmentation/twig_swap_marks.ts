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
 * The points of the swap on screen, as read-only annotations of the
 * segmentation layer: the join points blue, the cuts red. Never serialised.
 */

import {
  AnnotationDisplayState,
  AnnotationLayerState,
} from "#src/annotation/annotation_layer_state.js";
import { LocalAnnotationSource } from "#src/annotation/index.js";
import type { LoadedDataSubsource } from "#src/layer/layer_data_source.js";
import type { SegmentationUserLayer } from "#src/layer/segmentation/index.js";
import type { SwapMarks } from "#src/layer/segmentation/twig_swap_result.js";
import { markAnnotations } from "#src/layer/segmentation/twig_swap_result.js";
import { RenderLayerRole } from "#src/renderlayer.js";
import { WatchableValue } from "#src/trackable_value.js";
import { vec3 } from "#src/util/geom.js";

const JOIN_COLOR = vec3.fromValues(0.2, 0.5, 1);
const CUT_COLOR = vec3.fromValues(1, 0.15, 0.15);

/** The graph's subsource, as graphene's own points use; else the first. */
function subsourceOf(
  layer: SegmentationUserLayer,
): LoadedDataSubsource | undefined {
  let first: LoadedDataSubsource | undefined;
  for (const { loadState } of layer.dataSources) {
    if (loadState === undefined || loadState.error !== undefined) continue;
    for (const s of loadState.subsources) {
      if (!s.enabled || s.activated === undefined) continue;
      if (s.subsourceEntry.id === "graph") return s;
      first ??= s;
    }
  }
  return first;
}

interface Sources {
  subsource: LoadedDataSubsource;
  join: LocalAnnotationSource;
  cuts: LocalAnnotationSource;
}

export class SwapMarkLayer {
  private sources: Sources | undefined;

  constructor(private layer: SegmentationUserLayer) {}

  private makeSource(
    subsource: LoadedDataSubsource,
    subsubsourceId: string,
    color: vec3,
  ): LocalAnnotationSource {
    const { layer } = this;
    const source = new LocalAnnotationSource(
      subsource.loadedDataSource.transform,
      new WatchableValue([]),
      [],
    );
    source.readonly = true;
    const displayState = new AnnotationDisplayState();
    displayState.color.value.set(color);
    layer.addAnnotationLayerState(
      new AnnotationLayerState({
        localPosition: layer.localPosition,
        transform: subsource.getRenderLayerTransform(),
        source,
        displayState,
        dataSource: subsource.loadedDataSource.layerDataSource,
        subsourceIndex: subsource.subsourceIndex,
        subsourceId: subsource.subsourceEntry.id,
        subsubsourceId,
        role: RenderLayerRole.ANNOTATION,
      }),
      subsource,
    );
    return source;
  }

  private ensure(): Sources | undefined {
    if (this.sources !== undefined) return this.sources;
    const subsource = subsourceOf(this.layer);
    if (subsource === undefined) return undefined;
    const sources: Sources = {
      subsource,
      join: this.makeSource(subsource, "twigSwapJoin", JOIN_COLOR),
      cuts: this.makeSource(subsource, "twigSwapCut", CUT_COLOR),
    };
    // The annotation layers go with the data source.
    subsource.activated!.registerDisposer(() => {
      if (this.sources === sources) this.sources = undefined;
    });
    this.sources = sources;
    return sources;
  }

  /** False when there is no loaded source to draw on. */
  draw(marks: SwapMarks): boolean {
    this.clear();
    const sources = this.ensure();
    if (sources === undefined) return false;
    const { scales } =
      sources.subsource.loadedDataSource.transform.inputSpace.value;
    const drawn = markAnnotations(marks, scales);
    for (const a of drawn.join) sources.join.add(a).dispose();
    for (const a of drawn.cuts) sources.cuts.add(a).dispose();
    return true;
  }

  clear() {
    this.sources?.join.clear();
    this.sources?.cuts.clear();
  }
}
