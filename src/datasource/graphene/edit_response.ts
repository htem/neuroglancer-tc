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
 * Reading the chunkedgraph's reply to an edit.
 *
 * PyChunkedGraph answers /merge, /split and /undo with the same object,
 *   {"operation_id": ..., "new_root_ids": [...]}
 * (pychunkedgraph/app/segmentation/v1/routes.py). The operation id is the
 * only handle on an edit afterwards, so it is kept; with int64_as_str=1 the
 * roots arrive as strings, and the operation id as a string or a number.
 *
 * A pure function in its own module so it can be tested without a server.
 */

import { parseUint64 } from "#src/util/json.js";

export interface EditResponse {
  newRoots: bigint[];
  /** Undefined when the server sent none. */
  operationId: string | undefined;
}

/**
 * The roots to deselect after a multicut: those of the points that were
 * submitted. `live` is the multicut state's points just before it is reset
 * (their rootId is the newest, since an edit elsewhere on the cell
 * retargets them in place); `submitted` is the copy taken at submit, which
 * is all there is when the state was cleared or refilled while the server
 * was answering. Each root once.
 */
export function submittedPointRoots(
  live: Iterable<{ rootId: bigint }>,
  submitted: Iterable<{ rootId: bigint }>,
): bigint[] {
  const roots = new Set<bigint>();
  for (const point of live) roots.add(point.rootId);
  for (const point of submitted) roots.add(point.rootId);
  return [...roots];
}

export function parseEditResponse(json: unknown): EditResponse {
  const obj = (json ?? {}) as {
    new_root_ids?: unknown;
    operation_id?: unknown;
  };
  // A reply without the list is malformed, not "nothing was cut": the edit
  // may well have been made. An EMPTY list is the server saying no cut.
  if (!Array.isArray(obj.new_root_ids)) {
    throw new Error("the chunkedgraph's reply has no new_root_ids");
  }
  const roots = obj.new_root_ids;
  const { operation_id: op } = obj;
  return {
    newRoots: roots.map((x) => parseUint64(x)),
    operationId: op === undefined || op === null ? undefined : String(op),
  };
}
