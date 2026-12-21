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
 * The catalog-wide candidate table behind the tab's ALL-NEURONS view.
 *
 * A catalog can hold thousands of result files and gigabytes of JSON (BANC:
 * 3,745 files, 9 GB, 1.56M candidates), which no browser can load to list
 * "every candidate above p". scripts/make_results_index.py therefore writes
 * candidates.json.gz beside index.json: one compact row per candidate of the
 * LATEST run of each root, with only what the list shows, filters and sorts
 * on. Merge endpoints and synapse windows are not in it -- the tab fetches a
 * neuron's own result file when one of its rows is acted on.
 *
 * Format (version 1), columnar so it gzips well:
 *   { version, generated, n, files: [{file, root_id, timestamp, dataset}],
 *     f, id, seg, p, l2, size, contact, mito, syn, xyz, gap? }
 * where every array has length n and `f` indexes `files`. `gap` (1/0) is
 * optional and newer: 1 when the candidate was found only through the
 * runner's --contact_gap (it does not touch the neuron at 32 nm). A table
 * without it reads as no gap rows. `hop`, `dep` and `par` are optional and
 * newer still, for orphan-first files: the candidate's hop, its depth from
 * the seed and its parent_root (null on neuron-first rows). `acc` (1/0), with
 * them: the walk merged the row, so it is on the chain Twig Capture lists. A table without
 * them lists orphan-first rows without their chains. `pc` and `pl` are
 * optional too (v2.5, 2026-12-17): the CNN's pred_local and the L2 tree's
 * pred_l2 (null where the tree did not score the row). `p` is still the
 * score the run decided on. Ids are strings: they exceed 2^53.
 */

export const CANDIDATE_TABLE_FILE = "candidates.json.gz";

/**
 * A run's time, sortable as text: the _YYYYMMDD_HHMMSS stamp in its file
 * name, else the header timestamp's digits in the same shape.
 */
export function runStamp(e: { file: string; timestamp?: string }): string {
  const m = /_(\d{8}_\d{6})\.json$/.exec(e.file);
  if (m) return m[1];
  const d = (e.timestamp ?? "").replace(/\D/g, "");
  return d.length >= 14 ? `${d.slice(0, 8)}_${d.slice(8, 14)}` : "";
}

/**
 * Catalog entries with each root's runs newest first, roots in the order
 * they first appear. The tabs open the FIRST entry for a root, so this is
 * what makes "type a root id" open its latest run whatever order the index
 * was written in (make_orph_index.py wrote file-name order until
 * 2026-12-17, so a re-run seed opened its oldest run).
 */
export function newestFirstPerRoot<
  T extends { file: string; root_id: string; timestamp?: string },
>(entries: readonly T[]): T[] {
  const byRoot = new Map<string, T[]>();
  for (const e of entries) {
    const list = byRoot.get(e.root_id);
    if (list === undefined) byRoot.set(e.root_id, [e]);
    else list.push(e);
  }
  const out: T[] = [];
  for (const list of byRoot.values()) {
    list.sort((a, b) =>
      runStamp(a) < runStamp(b) ? 1 : runStamp(a) > runStamp(b) ? -1 : 0,
    );
    out.push(...list);
  }
  return out;
}

export interface TableFile {
  file: string;
  root_id: string;
  timestamp?: string;
  dataset?: string;
}

/**
 * One candidate from the table. Field names match the result-file candidate,
 * so a row can be listed by the same code; `_file` and `_root` say which
 * neuron's file it came from.
 */
export interface TableCandidate {
  id: string;
  target_segment_id: string;
  prob_merge: number;
  /** v2.5 tables only: the CNN's probability. */
  pred_local?: number;
  /** v2.5 tables only: the L2 tree's; null where it did not score the row. */
  pred_l2?: number | null;
  num_l2_nodes: number;
  cand_size_um3: number | null;
  contact_voxels: number | null;
  likely_mito: boolean;
  /** Found only through --contact_gap: does not touch the neuron at 32 nm. */
  gap_contact: boolean;
  cand_synapses_total: number | null;
  /** Places the candidate touches the neuron; null in older tables. */
  contact_sites_found: number | null;
  /** Mean EM brightness over the candidate; null in older tables. */
  cand_em_mean: number | null;
  /** Share of the candidate's surface on the neuron; null in older tables. */
  enclosure: number | null;
  coordinate_nm: [number, number, number];
  /** Orphan-first only: the hop, depth and parent of the chain link. */
  hop?: number;
  depth?: number;
  parent_root?: string;
  /** Orphan-first only: on the accepted chain. */
  accepted?: boolean;
  _file: string;
  _root: string;
  /** Not a full result-file record: act on it via the neuron's file. */
  _lite: true;
}

export interface CandidateTable {
  generated?: string;
  files: TableFile[];
  rows: TableCandidate[];
}

/** gzip magic: 1f 8b. */
function isGzip(bytes: Uint8Array): boolean {
  return bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
}

/**
 * Bytes -> parsed JSON, decompressing if they are still gzip.
 *
 * Checked by content, not by headers: a server that sends the .gz as an
 * opaque file (radagast: application/octet-stream) leaves it compressed, while
 * one that adds Content-Encoding: gzip has the browser decompress it already.
 */
export async function decodeTableBytes(bytes: Uint8Array): Promise<unknown> {
  let text: string;
  if (isGzip(bytes)) {
    // Response rather than Blob.stream(): both work in browsers, and this one
    // also in the test environment (jsdom's Blob has no stream()).
    const stream = new Response(bytes as BodyInit).body!.pipeThrough(
      new DecompressionStream("gzip"),
    );
    text = await new Response(stream).text();
  } else {
    text = new TextDecoder().decode(bytes);
  }
  return JSON.parse(text);
}

/** The table's parallel arrays -> one object per candidate. */
export function rowsFromTable(obj: unknown): CandidateTable {
  const t = obj as { [k: string]: any };
  if (t === null || typeof t !== "object" || !Array.isArray(t.files)) {
    throw new Error("not a candidates table (no files array)");
  }
  if (t.version !== 1) {
    throw new Error(`unsupported candidates table version ${t.version}`);
  }
  const files: TableFile[] = t.files.map((f: any) => ({
    file: String(f.file),
    root_id: String(f.root_id),
    timestamp: f.timestamp ?? undefined,
    dataset: f.dataset ?? undefined,
  }));
  const n = Array.isArray(t.f) ? t.f.length : 0;
  for (const k of ["id", "seg", "p", "l2", "xyz"]) {
    if (!Array.isArray(t[k]) || t[k].length !== n) {
      throw new Error(`candidates table column ${k} is missing or short`);
    }
  }
  const col = (k: string, i: number) =>
    Array.isArray(t[k]) ? (t[k][i] ?? null) : null;
  const rows: TableCandidate[] = new Array(n);
  for (let i = 0; i < n; ++i) {
    const file = files[t.f[i]];
    const xyz = t.xyz[i];
    const hop = col("hop", i);
    const dep = col("dep", i);
    const par = col("par", i);
    const acc = col("acc", i);
    const pc = col("pc", i);
    rows[i] = {
      id: String(t.id[i]),
      target_segment_id: String(t.seg[i]),
      prob_merge: Number(t.p[i] ?? 0),
      num_l2_nodes: Number(t.l2[i] ?? 0),
      cand_size_um3: col("size", i),
      contact_voxels: col("contact", i),
      likely_mito: col("mito", i) === 1,
      gap_contact: col("gap", i) === 1,
      cand_synapses_total: col("syn", i),
      contact_sites_found: col("sites", i),
      cand_em_mean: col("em", i),
      enclosure: col("enc", i),
      coordinate_nm: Array.isArray(xyz) ? [xyz[0], xyz[1], xyz[2]] : [0, 0, 0],
      ...(hop == null ? {} : { hop: Number(hop) }),
      ...(dep == null ? {} : { depth: Number(dep) }),
      ...(par == null || par === "" ? {} : { parent_root: String(par) }),
      ...(acc == null ? {} : { accepted: acc === 1 }),
      ...(pc == null ? {} : { pred_local: Number(pc) }),
      // Present (possibly null) only in a v2.5 table: null = not L2-scored.
      ...(Array.isArray(t.pl) ? { pred_l2: col("pl", i) } : {}),
      _file: file?.file ?? "",
      _root: file?.root_id ?? "",
      _lite: true,
    };
  }
  return { generated: t.generated, files, rows };
}

/**
 * Fetch a catalog's candidate table, or undefined when it has none (an older
 * catalog, or one indexed with --no-candidates).
 */
export async function fetchCandidateTable(
  base: string,
  force = false,
): Promise<CandidateTable | undefined> {
  const response = await fetch(
    base + CANDIDATE_TABLE_FILE,
    force ? { cache: "reload" } : {},
  );
  if (response.status === 404) return undefined;
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  return rowsFromTable(await decodeTableBytes(bytes));
}

/** The candidate fields that take a min-max range filter. */
export const RANGE_KEYS = ["l2", "syn", "sites", "contact", "em"] as const;
export type RangeKey = (typeof RANGE_KEYS)[number];
/** [min, max]; null = no bound on that side. */
export type Range = [number | null, number | null];

export function emptyRanges(): Record<RangeKey, Range> {
  return {
    l2: [null, null],
    syn: [null, null],
    sites: [null, null],
    contact: [null, null],
    em: [null, null],
  };
}

/** The value a range filter reads from a candidate. */
export function rangeValue(
  c: {
    num_l2_nodes?: number | null;
    cand_synapses_total?: number | null;
    contact_sites_found?: number | null;
    contact_voxels?: number | null;
    cand_em_mean?: number | null;
  },
  key: RangeKey,
): number | null | undefined {
  switch (key) {
    case "l2":
      return c.num_l2_nodes;
    case "syn":
      return c.cand_synapses_total;
    case "sites":
      return c.contact_sites_found;
    case "contact":
      return c.contact_voxels;
    case "em":
      return c.cand_em_mean;
  }
}

/**
 * `min <= v <= max`, either side optional. A missing value (a run without
 * synapse counts, an older table without sites) passes only when there is no
 * min, so asking for "at least" never shows rows that were not measured.
 */
export function passesRange(
  v: number | null | undefined,
  min: number | null,
  max: number | null,
): boolean {
  if (v === null || v === undefined || Number.isNaN(v)) return min === null;
  if (min !== null && v < min) return false;
  if (max !== null && v > max) return false;
  return true;
}
