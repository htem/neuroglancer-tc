/**
 * @license
 * Copyright 2026 Kevin Delgado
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
 * Twig Capture review flow: what happens to the list after a choice.
 *
 * Two rules, kept apart from the tab so they can be tested:
 *
 *   ADVANCE. Every choice on a row (Merge, Not a merge, Unsure, New neuron,
 *   Split needed, adding it to the staged list) moves on to the next row
 *   when the "next" option is on -- not Merge alone, which reviewers found
 *   inconsistent. A note (New neuron, Split needed) can go beside a Merge or
 *   Not a merge: the row lingers (below), so the verdict can still be added.
 *
 *   LINGER. A row that has just been judged stays in the list, showing its
 *   verdict, for LINGER_MS before a "not reviewed" filter drops it, so the
 *   reviewer can see what they chose and change it. It leaves only when the
 *   tab removes it (see Linger.due), which the tab holds off while the
 *   pointer is over the list: rows must not move under the pointer.
 */

/**
 * Can a reviewer act on this row? Only when both merge points are known: without
 * merge_sink and merge_source the two sides cannot be bound, so no verdict or
 * merge can be recorded, and the row is not listed. A compact all-neurons row
 * (`lite`) carries no merge points; its index already left such rows out.
 */
export function isActionable(c: {
  _lite?: boolean;
  merge_sink?: unknown;
  merge_source?: unknown;
}): boolean {
  return !!c._lite || (!!c.merge_sink && !!c.merge_source);
}

/** How long a judged row stays listed. */
export const LINGER_MS = 60_000;

/** What a row's control did; "unstage" is taking it back out of the staged list. */
export type RowChoice =
  | "merge"
  | "no_merge"
  | "unsure"
  | "new_neuron"
  | "split_needed"
  | "stage"
  | "unstage";

/**
 * Should the list move on to the next row after this choice?
 *
 * Every choice does, when the option is on, except taking a row back out
 * of the staged list (that is a correction, not a decision). Never in a
 * frozen staged list (Stage all), where the view shows the whole proposal,
 * nor while Merge staged runs.
 */
export function shouldAdvance(
  choice: RowChoice,
  state: { enabled: boolean; frozenStage: boolean; batchRunning: boolean },
): boolean {
  if (!state.enabled || state.frozenStage || state.batchRunning) return false;
  return choice !== "unstage";
}

/**
 * The row to move on to from `rows[at]`: the first one after it that is not
 * skipped, else the first one before it. undefined when there is none.
 */
export function nextRow<T>(
  rows: readonly T[],
  at: number,
  skip: (row: T) => boolean,
): T | undefined {
  if (at < 0 || at >= rows.length) return undefined;
  for (let i = at + 1; i < rows.length; ++i) if (!skip(rows[i])) return rows[i];
  for (let i = 0; i < at; ++i) if (!skip(rows[i])) return rows[i];
  return undefined;
}

/** Rows kept listed after a verdict, by row key, with when each may leave. */
export class Linger {
  private until = new Map<string, number>();

  constructor(private ms = LINGER_MS) {}

  /** Keep `key` listed until `now + ms` (restarted by a second verdict). */
  add(key: string, now: number) {
    this.until.set(key, now + this.ms);
  }

  /** Still listed: until the tab removes it, even past its time. */
  has(key: string): boolean {
    return this.until.has(key);
  }

  /** Keys whose time is up at `now`. */
  due(now: number): string[] {
    const out: string[] = [];
    for (const [key, t] of this.until) if (t <= now) out.push(key);
    return out;
  }

  /** Remove these keys; true if any was listed. */
  remove(keys: Iterable<string>): boolean {
    let any = false;
    for (const key of keys) any = this.until.delete(key) || any;
    return any;
  }

  /** When the next key is due, or undefined if none is listed. */
  nextDue(): number | undefined {
    let next: number | undefined;
    for (const t of this.until.values()) {
      if (next === undefined || t < next) next = t;
    }
    return next;
  }

  get size() {
    return this.until.size;
  }

  clear() {
    this.until.clear();
  }
}
