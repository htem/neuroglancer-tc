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
 * Twig Linkage chains: the list's entries, built from a result's rows.
 *
 * A row of an orphan-first file (run_twigcapture_v2_orph.py) is one LINK:
 * its candidate joined to `parent_root`, with `prob_merge` the probability
 * of that link. A CHAIN is the path from the seed (the orphan) through each
 * link to where the branch ends -- the cell it reaches, for the file's
 * `path_to_cell` (candidate ids, seed side first). In-browser chained
 * results (chainFromLocal) have the same shape: level-2+ rows carry their
 * via_root as parent_root, level-1 rows attach to the neuron, which plays
 * the seed.
 *
 * One chain per branch end: every listed row that no other listed row hangs
 * from. Its links are the row's whole ancestry, back to the seed, even where
 * an ancestor is filtered out of the list -- a chain with a hole in it
 * cannot be shown.
 */

export interface ChainRow {
  id: string;
  target_segment_id: string;
  parent_root?: string;
  prob_merge: number;
  is_cell?: boolean;
  depth?: number;
}

export interface Chain<T extends ChainRow> {
  /** Stable while the file is open: the id of the row it ends on. */
  key: string;
  /** The orphan (or neuron) the chain starts from. */
  seed: string;
  /** Seed side first; each joins its segment to the one before. */
  links: T[];
  /** Product of the links' probabilities. */
  probability: number;
  /** Ends on a catalogued cell. */
  reachesCell: boolean;
  /** The file's own path_to_cell. */
  isCellPath: boolean;
}

/**
 * The ancestry of `row`, seed side first, through `byTarget` (rows by the
 * segment they propose). Stops at the seed, at a parent no row proposes,
 * and at a loop in a malformed file.
 */
export function ancestry<T extends ChainRow>(
  row: T,
  byTarget: ReadonlyMap<string, T>,
  seed: string | undefined,
): T[] {
  const out: T[] = [row];
  const seen = new Set<string>([row.target_segment_id]);
  let cur = row.parent_root;
  while (cur !== undefined && cur !== seed && !seen.has(cur)) {
    const parent = byTarget.get(cur);
    if (parent === undefined) break;
    seen.add(cur);
    out.push(parent);
    cur = parent.parent_root;
  }
  return out.reverse();
}

/**
 * Rows by the segment they propose. A segment proposed twice (two hops
 * found it) keeps the row the walk accepted -- the one with a `depth` --
 * as run_twigcapture_v2_orph.py does when it computes path_probability.
 */
export function rowsByTarget<T extends ChainRow>(rows: readonly T[]) {
  const m = new Map<string, T>();
  for (const r of rows) {
    const had = m.get(r.target_segment_id);
    if (had === undefined || (had.depth === undefined && r.depth !== undefined))
      m.set(r.target_segment_id, r);
  }
  return m;
}

function makeChain<T extends ChainRow>(
  links: T[],
  seed: string,
  isCellPath: boolean,
): Chain<T> {
  const last = links[links.length - 1];
  return {
    key: last.id,
    seed,
    links,
    probability: links.reduce((p, l) => p * l.prob_merge, 1),
    reachesCell: last.is_cell === true || isCellPath,
    isCellPath,
  };
}

/**
 * The chains to list.
 *
 * `all` is every row of the file (for ancestry), `shown` the rows that pass
 * the filters, in the order the sort control gave them; chains keep that
 * order, by the row each ends on. The file's path to the cell comes first,
 * whenever any of its links is listed.
 */
export function buildChains<T extends ChainRow>(
  all: readonly T[],
  shown: readonly T[],
  seed: string,
  pathToCell?: readonly string[],
): Chain<T>[] {
  const byTarget = rowsByTarget(all);
  const out: Chain<T>[] = [];
  const shownSet = new Set(shown);
  let onCellPath = new Set<T>();

  if (pathToCell !== undefined && pathToCell.length > 0) {
    const byId = new Map(all.map((r) => [r.id, r]));
    const links: T[] = [];
    for (const x of pathToCell) {
      const r = byId.get(x) ?? byTarget.get(x);
      if (r === undefined) {
        links.length = 0;
        break;
      }
      links.push(r);
    }
    if (links.some((l) => shownSet.has(l))) {
      out.push(makeChain(links, seed, true));
      onCellPath = new Set(links);
    }
  }

  // A listed row is a branch end unless a listed row hangs from it. A row
  // on the path to the cell is in that chain already.
  const parents = new Set<string>();
  for (const r of shown) if (r.parent_root) parents.add(r.parent_root);
  for (const r of shown) {
    if (parents.has(r.target_segment_id) || onCellPath.has(r)) continue;
    out.push(makeChain(ancestry(r, byTarget, seed), seed, false));
  }
  return out;
}

/** One line of a chain's drop-down. */
export type ChainElement<T extends ChainRow> =
  | { kind: "orphan"; segment: string }
  | {
      kind: "hop" | "cell";
      /** 1 for the link that touches the seed. */
      index: number;
      segment: string;
      /** The segment this link joins it to. */
      parent: string;
      /** The merge probability of this link. */
      prob: number;
      row: T;
    };

/**
 * The drop-down's lines, in order: the orphan, then hop 1, hop 2, ... with
 * each link's own probability; the last is "cell" when the chain reaches one.
 */
export function chainElements<T extends ChainRow>(
  chain: Chain<T>,
): ChainElement<T>[] {
  const out: ChainElement<T>[] = [{ kind: "orphan", segment: chain.seed }];
  chain.links.forEach((row, i) => {
    const last = i === chain.links.length - 1;
    out.push({
      kind: last && chain.reachesCell ? "cell" : "hop",
      index: i + 1,
      segment: row.target_segment_id,
      parent:
        row.parent_root ??
        (i === 0 ? chain.seed : chain.links[i - 1].target_segment_id),
      prob: row.prob_merge,
      row,
    });
  });
  return out;
}

/** Every segment of a chain, seed first: what showing it displays. */
export function chainSegments(chain: Chain<ChainRow>): string[] {
  const out: string[] = [];
  for (const s of [chain.seed, ...chain.links.map((l) => l.target_segment_id)])
    if (s && !out.includes(s)) out.push(s);
  return out;
}
