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

export function parseEditResponse(json: unknown): EditResponse {
  const obj = (json ?? {}) as {
    new_root_ids?: unknown;
    operation_id?: unknown;
  };
  const roots = Array.isArray(obj.new_root_ids) ? obj.new_root_ids : [];
  const { operation_id: op } = obj;
  return {
    newRoots: roots.map((x) => parseUint64(x)),
    operationId: op === undefined || op === null ? undefined : String(op),
  };
}
