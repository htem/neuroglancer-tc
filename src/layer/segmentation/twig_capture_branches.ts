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
 * Orphan-first chains as branches, for both Twig Capture lists (one
 * fragment's own list and the All list).
 *
 * An orphan-first result grows a seed one merge at a time: a fragment joins
 * the seed, a second joins THAT fragment, and so on. Each candidate names the
 * object it attaches to in `parent_root` (the seed itself for level 1), and
 * its merge points lie on the contact with that parent, not with the seed.
 * So a deeper row only makes sense below its parent, can only be merged once
 * the parent is, and stops mattering once the parent is rejected.
 *
 * Every row is keyed by its result file as well as its id: the All list
 * holds the candidates of every seed, and segment ids repeat across files.
 * All ids are strings (64-bit).
 */

export interface BranchRow {
  target_segment_id: string;
  /** The object this candidate attaches to (orphan-first only). */
  parent_root?: string;
  /** Ancestry depth from the seed (1 = attaches to the seed). */
  depth?: number;
  /** The hop (orphan-first) or level (in-browser) it was found on. */
  hop?: number;
  /** Orphan-first only: the walk merged this row (it is on the chain). */
  accepted?: boolean;
  /** In-browser only: the suggestion it attaches to, past level 1. */
  via_root?: string;
  /** The result file the row came from. */
  _file?: string;
  /** The seed (orphan-first) or neuron the file is about. */
  _root?: string;
}

/** A row's place in the lineage index: its file and segment id. */
export function branchKey(file: string | undefined, segment: string): string {
  return `${file ?? ""}#${segment}`;
}

/**
 * Attaches to something other than its own seed: a level-2 or deeper row,
 * whose merge needs its parent merged first.
 */
export function isDeeperRow(c: BranchRow): boolean {
  return (
    c.parent_root !== undefined &&
    c.parent_root !== "" &&
    c.parent_root !== c._root
  );
}

/**
 * Level 1: found on the first hop, against the neuron (or seed) alone, so its
 * merge_sink lies there. Twig Capture lists only these. A deeper row attaches
 * to another suggestion, or was scored with earlier hops already merged in;
 * Twig Linkage shows those.
 */
export function isLevelOne(c: BranchRow): boolean {
  return (c.hop ?? 1) <= 1 && !c.via_root && !isDeeperRow(c);
}

/**
 * What Twig Capture lists. A chained (orphan-first) file: the accepted chain,
 * every hop of it, so the walk from the seed can be merged in order. Any
 * other file: level 1.
 */
export function isListed(c: BranchRow): boolean {
  // an older file or table does not say: level 1, as before
  return c.parent_root && c.accepted !== undefined ? c.accepted : isLevelOne(c);
}

/** Every chain link of a set of rows, for looking up a row's ancestors. */
export interface Lineage<T extends BranchRow> {
  /** file -> (segment -> the segment it attaches to). */
  parents: Map<string, Map<string, string>>;
  /** branchKey -> every row for that segment in that file. */
  rows: Map<string, T[]>;
}

/**
 * Index rows by file and segment. A segment can be listed more than once in
 * one file (a report row, then the hop that merged it); the row with a depth,
 * i.e. the merged one, decides its parent.
 */
export function buildLineage<T extends BranchRow>(
  rows: readonly T[],
): Lineage<T> {
  const parents = new Map<string, Map<string, string>>();
  const byKey = new Map<string, T[]>();
  const fromMerged = new Set<string>();
  for (const r of rows) {
    const file = r._file ?? "";
    const key = branchKey(file, r.target_segment_id);
    let list = byKey.get(key);
    if (list === undefined) byKey.set(key, (list = []));
    list.push(r);
    if (!r.parent_root) continue;
    let m = parents.get(file);
    if (m === undefined) parents.set(file, (m = new Map()));
    const merged = r.depth != null;
    if (!m.has(r.target_segment_id) || (merged && !fromMerged.has(key))) {
      m.set(r.target_segment_id, r.parent_root);
      if (merged) fromMerged.add(key);
    }
  }
  return { parents, rows: byKey };
}

/**
 * The segments a row hangs from, nearest first, up to (not including) the
 * seed. Stops at a cycle rather than looping.
 */
export function ancestorsOf(
  c: BranchRow,
  parents: Map<string, string> | undefined,
): string[] {
  const out: string[] = [];
  const seen = new Set<string>([c.target_segment_id]);
  let cur = c.parent_root;
  while (cur && !seen.has(cur) && cur !== c._root) {
    seen.add(cur);
    out.push(cur);
    cur = parents?.get(cur);
  }
  return out;
}

/**
 * Every segment on a row's branch: the seed, each ancestor in order, then the
 * row itself.
 */
export function branchIds(
  c: BranchRow,
  parents: Map<string, string> | undefined,
  seed: string | undefined,
): string[] {
  const out = [c.target_segment_id, ...ancestorsOf(c, parents)];
  if (seed && !out.includes(seed)) out.push(seed);
  return out.reverse();
}

/** The nearest ancestor `rejected` says no to, if any. */
export function rejectedAncestor(
  c: BranchRow,
  parents: Map<string, string> | undefined,
  rejected: (segment: string) => boolean,
): string | undefined {
  return ancestorsOf(c, parents).find(rejected);
}

/**
 * Rows in branch order: each row directly after its parent row (and that
 * row's earlier children), siblings in their given order. A row whose parent
 * is not among `rows` stays where it was. Rows with no chain at all are
 * returned as they are.
 */
export function groupBranches<T extends BranchRow>(rows: readonly T[]): T[] {
  if (!rows.some(isDeeperRow)) return rows.slice();
  // The first listed row of each segment is the one children go under.
  const head = new Map<string, T>();
  for (const r of rows) {
    const key = branchKey(r._file, r.target_segment_id);
    if (!head.has(key)) head.set(key, r);
  }
  const children = new Map<T, T[]>();
  const tops: T[] = [];
  for (const r of rows) {
    const parent = isDeeperRow(r)
      ? head.get(branchKey(r._file, r.parent_root!))
      : undefined;
    if (parent === undefined || parent === r) {
      tops.push(r);
      continue;
    }
    let list = children.get(parent);
    if (list === undefined) children.set(parent, (list = []));
    list.push(r);
  }
  const out: T[] = [];
  const done = new Set<T>();
  const emit = (r: T) => {
    if (done.has(r)) return;
    done.add(r);
    out.push(r);
    for (const k of children.get(r) ?? []) emit(k);
  };
  for (const r of tops) emit(r);
  // A cycle of parents has no top: keep its rows rather than dropping them.
  for (const r of rows) emit(r);
  return out;
}

/**
 * Rows as drop-downs: a row under a parent row is shown only when every row
 * above it on its branch is `open`. Returns the rows to show, in the order
 * given (groupBranches first), and for each row with rows under it how many
 * there are, shown or not.
 */
export function foldBranches<T extends BranchRow>(
  rows: readonly T[],
  open: (c: T) => boolean,
): { shown: T[]; below: Map<T, number> } {
  const below = new Map<T, number>();
  if (!rows.some(isDeeperRow)) return { shown: rows.slice(), below };
  const head = new Map<string, T>();
  for (const r of rows) {
    const key = branchKey(r._file, r.target_segment_id);
    if (!head.has(key)) head.set(key, r);
  }
  const parentOf = (r: T) => {
    const p = isDeeperRow(r)
      ? head.get(branchKey(r._file, r.parent_root!))
      : undefined;
    return p === r ? undefined : p;
  };
  const shown: T[] = [];
  for (const r of rows) {
    let visible = true;
    const seen = new Set<T>([r]);
    for (
      let p = parentOf(r);
      p !== undefined && !seen.has(p);
      p = parentOf(p)
    ) {
      seen.add(p);
      below.set(p, (below.get(p) ?? 0) + 1);
      if (!open(p)) visible = false;
    }
    if (visible) shown.push(r);
  }
  return { shown, below };
}

/**
 * The rows of whole branches only, in branch order (groupBranches first):
 * a deeper row is kept when its parent is already merged (`parentJoined`)
 * or is kept itself, so a merge run never reaches a row before its parent.
 */
export function wholeBranches<T extends BranchRow>(
  rows: readonly T[],
  parentJoined: (c: T) => boolean,
): T[] {
  const kept = new Set<string>();
  const out: T[] = [];
  for (const r of groupBranches(rows)) {
    if (isDeeperRow(r)) {
      const parentKey = branchKey(r._file, r.parent_root!);
      if (!kept.has(parentKey) && !parentJoined(r)) continue;
    }
    kept.add(branchKey(r._file, r.target_segment_id));
    out.push(r);
  }
  return out;
}

/**
 * The rows below `c` in `rows`: its children, their children, and so on.
 */
export function descendantsOf<T extends BranchRow>(
  c: T,
  rows: readonly T[],
): T[] {
  const below = new Set<string>([branchKey(c._file, c.target_segment_id)]);
  const out = new Set<T>();
  let grew = true;
  while (grew) {
    grew = false;
    for (const r of rows) {
      if (r === c || out.has(r) || !isDeeperRow(r)) continue;
      if (below.has(branchKey(r._file, r.parent_root!))) {
        out.add(r);
        below.add(branchKey(r._file, r.target_segment_id));
        grew = true;
      }
    }
  }
  return [...out];
}
