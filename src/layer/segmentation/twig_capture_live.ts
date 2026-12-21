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
 * A Twig Capture row against the graph as it is now.
 *
 * A row's ids are roots as they stood when inference ran. Its supervoxels
 * never change, so they say which object each side is on today: after a
 * split, the neuron side of a row may be on the cut-off piece rather than on
 * the neuron, and the row then joins that piece.
 */

interface Endpoint {
  supervoxel_id: string;
}

export interface LiveRow {
  merge_sink?: Endpoint | null;
  merge_source?: Endpoint | null;
  target_segment_id: string;
}

/**
 * The ids to show for a row, neuron side first: supervoxels when the row has
 * them (each resolves to its root today), else `neuronRoot` and the
 * candidate's recorded root. `supervoxels` says which ids are supervoxels.
 */
export function pairIds(
  row: LiveRow,
  neuronRoot: () => bigint,
): { ids: bigint[]; supervoxels: Set<bigint> } {
  const supervoxels = new Set<bigint>();
  const sv = (e: Endpoint | null | undefined) => {
    if (!e?.supervoxel_id) return undefined;
    const id = BigInt(e.supervoxel_id);
    supervoxels.add(id);
    return id;
  };
  const sink = sv(row.merge_sink) ?? neuronRoot();
  const source = sv(row.merge_source) ?? BigInt(row.target_segment_id);
  return { ids: [sink, source], supervoxels };
}

/**
 * The object each row joins today: the root of its own sink supervoxel,
 * looked up once per supervoxel. `anchor` is a supervoxel whose root is
 * already known (the neuron's), and rows without a sink fall back to it.
 */
export function sinkRoots(
  getRoot: (sv: bigint) => Promise<bigint>,
  anchor: { sv: string | undefined; root: bigint },
): (row: LiveRow) => Promise<bigint> {
  const cache = new Map<string, Promise<bigint>>();
  return (row) => {
    const sv = row.merge_sink?.supervoxel_id;
    if (!sv || sv === anchor.sv) return Promise.resolve(anchor.root);
    let p = cache.get(sv);
    if (p === undefined) {
      p = getRoot(BigInt(sv));
      // A failed lookup is not cached: the next check asks again.
      p.catch(() => cache.delete(sv));
      cache.set(sv, p);
    }
    return p;
  };
}
