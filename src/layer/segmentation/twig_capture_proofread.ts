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
 * Is a cell already marked as proofread? Read live from the dataset's CAVE
 * proofreading tables, so the review tab can label both sides of a pair.
 *
 * Merging a candidate that is itself a proofread cell joins two finished
 * neurons, which is almost always wrong; a proofread neuron gaining a
 * fragment is the normal case. Either way the reviewer should know.
 *
 * The tables are `proofreading_boolstatus_user`: one row per mark, with
 * `valid_id` the root the mark was made on and `pt_root_id` that point's
 * root now. Queried at "now" by the root ids the tab shows:
 *   - valid_id == root: proofread, and unchanged since;
 *   - valid_id != root: proofread once, but the cell has been edited since.
 * CAVE refuses the whole query if any root in it is out of date (merged or
 * split since inference): "Some root_ids passed are not valid at the query
 * timestamp: [...]". Those ids are dropped, marked `outdated`, and the query
 * is repeated without them.
 *
 * Aedes has no proofreading table in CAVE (its status is in SeaTable), so
 * it gets no label.
 */

import type { DecisionStore } from "#src/layer/segmentation/twig_capture_decisions.js";

/**
 * Where each project records proofreading: datastack -> [CAVE table, what a
 * mark in it means], weakest first. Add a project here to give it labels.
 */
export const PROOFREAD_TABLES: Record<string, readonly [string, string][]> = {
  brain_and_nerve_cord: [["backbone_proofread", "backbone proofread"]],
  kronauer_ant: [["backbone_proofread", "backbone proofread"]],
  // FANC's cell-info table (neuron_information) carries no proofreading
  // status; these tables do. proofreading_status_table_v0 is the Tuthill
  // lab's older compilation, weaker than an explicit first pass.
  fanc_production_mar2021: [
    ["proofreading_status_table_v0", "proofread (status v0)"],
    ["proofread_first_pass", "first-pass proofread"],
    ["proofread_second_pass", "second-pass proofread"],
  ],
};

export function proofreadTables(
  datastack: string | undefined,
): readonly [string, string][] {
  return datastack === undefined ? [] : (PROOFREAD_TABLES[datastack] ?? []);
}

export interface ProofreadMark {
  /** Labels of the tables that mark this root, e.g. ["first pass"]. */
  labels: string[];
  /**
   * Recorded as new_neuron in twig_capture_decisions. Shown as "new neuron"
   * only while no proofreading table marks it; once one does, its label wins.
   */
  newNeuron?: boolean;
  /** Some mark was made on this very root (valid_id == root). */
  current: boolean;
  /**
   * The root is no longer a root at "now" (merged or split since inference),
   * so its status cannot be read under this id.
   */
  outdated?: boolean;
  /**
   * Set when an outdated root was followed to the cell's root today (through
   * one of its supervoxels) and the marks were read there instead.
   */
  now?: string;
}

/** Ids per query: a filter_in list, kept well under URL/body limits. */
const CHUNK = 500;

/**
 * Proofread marks for `roots`. Every root asked about is in the result:
 * `labels` is empty when no table marks it.
 */
export async function fetchProofread(
  store: DecisionStore,
  datastack: string,
  roots: readonly string[],
): Promise<Map<string, ProofreadMark>> {
  const out = new Map<string, ProofreadMark>();
  for (const r of roots) out.set(r, { labels: [], current: false });
  const timestamp = new Date().toISOString();
  for (const [table, label] of proofreadTables(datastack)) {
    for (let i = 0; i < roots.length; i += CHUNK) {
      let chunk = roots
        .slice(i, i + CHUNK)
        .filter((r) => !out.get(r)!.outdated);
      // Each retry drops at least one id, so this ends.
      while (chunk.length > 0) {
        try {
          // Built by hand: the ids are above 2^53.
          const rows = await store.liveQuery(
            table,
            timestamp,
            `,"filter_in_dict":{"${table}":{"pt_root_id":[${chunk.join(",")}]}}`,
          );
          for (const row of rows) applyRow(out, row, label);
          break;
        } catch (e) {
          const bad = outdatedRoots(String(e)).filter((r) => chunk.includes(r));
          if (bad.length === 0) throw e;
          for (const r of bad) out.get(r)!.outdated = true;
          chunk = chunk.filter((r) => !bad.includes(r));
        }
      }
    }
  }
  return out;
}

/** The ids in CAVE's "not valid at the query timestamp: [a b c]" error. */
export function outdatedRoots(message: string): string[] {
  const m = /not valid at the query timestamp:\s*\[([\d\s,]+)\]/.exec(message);
  return m === null ? [] : (m[1].match(/\d+/g) ?? []);
}

/** Fold one table row into the marks. Exported for tests. */
export function applyRow(
  out: Map<string, ProofreadMark>,
  row: { [k: string]: unknown },
  label: string,
) {
  // The live endpoint returns booleans as Postgres text: "t" / "f".
  if (row.proofread === false || row.proofread === "f") return;
  const root = String(row.pt_root_id ?? "");
  const mark = out.get(root);
  if (mark === undefined) return;
  if (!mark.labels.includes(label)) mark.labels.push(label);
  // No valid_id at all: nothing says it was made on an older version.
  if (row.valid_id == null || String(row.valid_id) === root) {
    mark.current = true;
  }
}

/**
 * Short text for a mark, naming what was checked: "backbone proofread",
 * "not backbone proofread", "second-pass proofread (edited since)".
 */
/** Proofread by a table, or recorded as a new neuron: a cell of its own. */
export function isKnownCell(mark: ProofreadMark | undefined): boolean {
  return mark !== undefined && (mark.labels.length > 0 || !!mark.newNeuron);
}

export function proofreadText(mark: ProofreadMark, datastack?: string): string {
  if (mark.outdated && mark.now === undefined) return "root out of date";
  if (mark.labels.length === 0) {
    if (mark.newNeuron) return "new neuron";
    const all = proofreadTables(datastack).map(([, label]) => label);
    return all.length === 1 ? `not ${all[0]}` : "not proofread";
  }
  // The strongest mark says the most; a weaker one under it adds nothing.
  const order = proofreadTables(datastack).map(([, label]) => label);
  const best = [...mark.labels].sort(
    (a, b) => order.indexOf(b) - order.indexOf(a),
  )[0];
  return best + (mark.current ? "" : " (edited since)");
}
