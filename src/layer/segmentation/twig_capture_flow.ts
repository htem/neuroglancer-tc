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
 *   ADVANCE. Every verdict on a row (Merge, Not a merge, Unsure, adding it
 *   to the staged list) moves on to the next row when the "next" option is
 *   on -- not Merge alone, which reviewers found inconsistent. The notes
 *   about one cell (New neuron, Split needed) stay on the row: they go
 *   beside a Merge or Not a merge, which then moves on.
 *
 *   LINGER. A row that has just been judged stays in the list, showing its
 *   verdict, for LINGER_MS before a "not reviewed" filter drops it, so the
 *   reviewer can see what they chose and change it. It leaves only when the
 *   tab removes it (see Linger.due), which the tab holds off while the
 *   pointer is over the list: rows must not move under the pointer.
 */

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
 * Every verdict does, when the option is on. Not taking a row back out of
 * the staged list (a correction), nor a note about one cell (New neuron,
 * Split needed), which usually goes beside a Merge or Not a merge on the
 * same row. Never in a frozen staged list (Stage all), where the view shows
 * the whole proposal, nor while Merge staged runs.
 */
export function shouldAdvance(
  choice: RowChoice,
  state: { enabled: boolean; frozenStage: boolean; batchRunning: boolean },
): boolean {
  if (!state.enabled || state.frozenStage || state.batchRunning) return false;
  return !STAY_CHOICES.includes(choice);
}

/** Choices after which the list stays on the row. */
const STAY_CHOICES: readonly RowChoice[] = [
  "unstage",
  "new_neuron",
  "split_needed",
];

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
