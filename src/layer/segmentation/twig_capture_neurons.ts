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
 * Neuron annotations for the catalog, so a reviewer can pick neurons by what
 * they are (cell type, class, proofreading status ...) rather than by root id.
 *
 * They come from each project's SeaTable, but never from the browser: a
 * SeaTable token in the page would be a token handed to every reviewer.
 * scripts/make_seatable_meta.py reads the table on the cluster and writes
 * neurons.json beside index.json, holding only these fields and only for the
 * catalog's neurons, keyed by the catalog's root ids:
 *
 *   { version: 1, generated, dataset, source, fields: [...],
 *     neurons: { <root>: { cell_type?, super_class?, cell_class?,
 *                          status?: [..], flow? } } }
 *
 * The file is optional. Without it the tab falls back to the public service
 * below, and without that it has no neuron filters, exactly as before.
 */

export const NEURON_META_FILE = "neurons.json";

/** Filterable fields, in the order the filter row shows them. */
export const NEURON_FIELDS = [
  "super_class",
  "cell_class",
  "cell_type",
  "status",
  "flow",
] as const;
export type NeuronField = (typeof NEURON_FIELDS)[number];

export const NEURON_FIELD_LABELS: Record<NeuronField, string> = {
  super_class: "super class",
  cell_class: "class",
  cell_type: "type",
  status: "status",
  flow: "flow",
};

/** The filter value that selects neurons with nothing in that field. */
export const BLANK = "(blank)";

export interface NeuronAnnotation {
  cell_type?: string;
  super_class?: string;
  cell_class?: string;
  /** Multi-valued in SeaTable (CRANTb, BANC); a single value for Aedes. */
  status?: string[];
  flow?: string;
}

export interface NeuronMeta {
  generated?: string;
  source?: string;
  /** Where the tab read it from, for the filter row's tooltip. */
  origin?: string;
  /** Which of NEURON_FIELDS this dataset's table has. */
  fields: NeuronField[];
  neurons: Map<string, NeuronAnnotation>;
}

/** Field -> chosen value. An absent or empty field is "any". */
export type NeuronFilters = Partial<Record<NeuronField, string>>;

export function parseNeuronMeta(obj: unknown): NeuronMeta {
  const t = obj as { [k: string]: any };
  if (t === null || typeof t !== "object" || t.version !== 1) {
    throw new Error("not a version-1 neurons.json");
  }
  const fields = (Array.isArray(t.fields) ? t.fields : []).filter(
    (f: unknown): f is NeuronField =>
      (NEURON_FIELDS as readonly unknown[]).includes(f),
  );
  const neurons = new Map<string, NeuronAnnotation>();
  const raw = t.neurons && typeof t.neurons === "object" ? t.neurons : {};
  for (const [root, a] of Object.entries(raw as { [k: string]: any })) {
    if (a === null || typeof a !== "object") continue;
    const rec: NeuronAnnotation = {};
    for (const f of fields) {
      const v = a[f];
      if (f === "status") {
        const list = Array.isArray(v) ? v : typeof v === "string" ? [v] : [];
        rec.status = list.map(String).filter((s: string) => s !== "");
      } else if (typeof v === "string" && v !== "") {
        rec[f] = v;
      }
    }
    neurons.set(String(root), rec);
  }
  return { generated: t.generated, source: t.source, fields, neurons };
}

/* -- the LMB's public read-only view of the same SeaTable ----------------- */

/**
 * The annotations the tab wants are in each project's SeaTable, which the
 * browser cannot read (its token is not a per-table token, so a token in the
 * page is a token handed to every reviewer). The LMB serves a read-only view
 * of them as a Neuroglancer segment property map, holding the token on their
 * side, and answers with `access-control-allow-origin: *`. So where a project
 * is covered, the tab can read the annotations directly and needs no
 * neurons.json generated on the cluster.
 *
 * Partial by nature, in two ways that look alike from here: a neuron may not
 * be annotated yet, and the service keys by the roots of TODAY while a
 * catalog's roots are frozen at its inference run. Measured against the
 * catalogs in use: Aedes 56% of roots, BANC 95%.
 */
export const LMB_ANNOTATIONS =
  "https://flyem.mrc-lmb.cam.ac.uk/transform-service/segmentation_annotations";

/** What to ask the service for, and how to read the answer. */
export interface LmbDataset {
  /** The service's name for the project. */
  dataset: string;
  /**
   * Columns joined into the label template, and the field each becomes. The
   * service builds the label from a template, so one request carries several
   * columns; it has no way to ask for several label columns separately.
   */
  label: [string, Exclude<NeuronField, "status">][];
  /** The column served as tags, if any. Its name differs per project. */
  tag?: string;
  /**
   * A column holding each neuron's root at an older materialisation, indexed
   * as a second key for the same annotation. A catalog's roots are frozen at
   * its inference run, so they are often that older root rather than today's:
   * on the BANC v1.0 catalog, matching on the live root alone finds 92% of
   * the neurons and adding root_888 finds 95%. An alias never displaces a
   * live id, so a collision cannot hide a neuron's own annotation.
   */
  alias?: string;
}

/**
 * Datastack -> what to ask for. The service also offers flywire, fanc and
 * zhengCA3; only projects whose table is known to hold the annotations the
 * tab expects belong here. Schemas differ: Aedes names its status column
 * `status`, BANC names it `banc_status`.
 */
export const LMB_DATASETS: Record<string, LmbDataset> = {
  wclee_aedes_brain: {
    dataset: "aedes",
    label: [
      ["superclass", "super_class"],
      ["class", "cell_class"],
      ["type", "cell_type"],
    ],
    tag: "status",
  },
  brain_and_nerve_cord: {
    dataset: "banc",
    label: [
      ["superclass", "super_class"],
      ["class", "cell_class"],
      ["type", "cell_type"],
    ],
    tag: "banc_status",
    alias: "root_888",
  },
};

const LMB_SEP = "|";
/** The service's empty cell, and its empty tag. */
const LMB_NA = "<NA>";

export function lmbUrl(cfg: LmbDataset): string {
  const columns = cfg.label.map(([column]) => column);
  if (cfg.alias !== undefined) columns.push(cfg.alias);
  const template = columns.map((column) => `{${column}}`).join(LMB_SEP);
  return (
    `${LMB_ANNOTATIONS}/${cfg.dataset}/live/${encodeURIComponent(template)}/` +
    (cfg.tag === undefined ? "" : `${cfg.tag}/`) +
    "info"
  );
}

/**
 * The annotations for a datastack from the LMB service, or undefined when it
 * does not cover that project.
 */
export async function fetchLmbNeuronMeta(
  datastack: string | undefined,
  force = false,
): Promise<NeuronMeta | undefined> {
  const cfg = datastack === undefined ? undefined : LMB_DATASETS[datastack];
  if (cfg === undefined) return undefined;
  const response = await fetch(lmbUrl(cfg), force ? { cache: "reload" } : {});
  if (response.status === 404) return undefined;
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return parseSegmentProperties(await response.json(), cfg);
}

/**
 * One SeaTable status cell, as the service tags it. BANC records a SET of
 * flags in one cell and the service tags the whole joined string, so its
 * 72,975 neurons carry 2,040 distinct tags built from 110 values: splitting
 * them is what makes a filter on one of those values possible at all.
 */
function statusValues(tag: string): string[] {
  return tag
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s !== "" && s !== LMB_NA);
}

/**
 * A Neuroglancer segment property map as the LMB serves it: ids, one label
 * column holding cfg.label (and cfg.alias) joined by LMB_SEP, and one tags
 * column. Exported for tests.
 */
export function parseSegmentProperties(
  obj: unknown,
  cfg: LmbDataset,
): NeuronMeta {
  const inline = (obj as { inline?: { [k: string]: unknown } } | null)?.inline;
  const ids = inline?.ids;
  const properties = inline?.properties;
  if (!Array.isArray(ids) || !Array.isArray(properties)) {
    throw new Error("not a segment property map");
  }
  const prop = (type: string) =>
    properties.find((q: unknown) => (q as { type?: string })?.type === type) as
      | { values?: unknown; tags?: unknown }
      | undefined;
  const labels = prop("label")?.values;
  const tagProp = prop("tags");
  const tags = (Array.isArray(tagProp?.tags) ? tagProp.tags : []).map(String);
  const tagValues = tagProp?.values;
  const neurons = new Map<string, NeuronAnnotation>();
  // Only offer a filter for a column some neuron actually fills: a select
  // whose every choice is "any" is worse than no select.
  const seen = new Set<NeuronField>();
  const aliases: [string, NeuronAnnotation][] = [];
  for (let i = 0; i < ids.length; i++) {
    const rec: NeuronAnnotation = {};
    const parts = String(
      (Array.isArray(labels) ? labels[i] : undefined) ?? "",
    ).split(LMB_SEP);
    cfg.label.forEach(([, field], j) => {
      const value = (parts[j] ?? "").trim();
      if (value === "" || value === LMB_NA) return;
      rec[field] = value;
      seen.add(field);
    });
    const mine = Array.isArray(tagValues) ? tagValues[i] : undefined;
    const status = (Array.isArray(mine) ? mine : []).flatMap((k: unknown) =>
      statusValues(tags[Number(k)] ?? ""),
    );
    if (status.length > 0) {
      rec.status = status;
      seen.add("status");
    }
    neurons.set(String(ids[i]), rec);
    if (cfg.alias !== undefined) {
      const old = (parts[cfg.label.length] ?? "").trim();
      if (old !== "" && old !== LMB_NA) aliases.push([old, rec]);
    }
  }
  // After every live id, so an alias can only fill a gap, never shadow a
  // neuron's own annotation.
  for (const [old, rec] of aliases) {
    if (!neurons.has(old)) neurons.set(old, rec);
  }
  return {
    source: `SeaTable (${cfg.dataset})`,
    origin: new URL(LMB_ANNOTATIONS).host,
    fields: NEURON_FIELDS.filter((f) => seen.has(f)),
    neurons,
  };
}

/** The catalog's neurons.json, or undefined when it has none. */
export async function fetchNeuronMeta(
  base: string,
  force = false,
): Promise<NeuronMeta | undefined> {
  const response = await fetch(
    base + NEURON_META_FILE,
    force ? { cache: "reload" } : {},
  );
  if (response.status === 404) return undefined;
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return {
    origin: NEURON_META_FILE,
    ...parseNeuronMeta(await response.json()),
  };
}

/** A neuron's values for one field: [] when it has none. */
function valuesOf(a: NeuronAnnotation | undefined, f: NeuronField): string[] {
  if (a === undefined) return [];
  if (f === "status") return a.status ?? [];
  const v = a[f];
  return v === undefined ? [] : [v];
}

/**
 * Does a neuron pass every chosen filter? A neuron with no annotation at all
 * (not in the table yet) fails any filter except BLANK.
 */
export function passesNeuronFilters(
  a: NeuronAnnotation | undefined,
  filters: NeuronFilters,
): boolean {
  for (const f of NEURON_FIELDS) {
    const want = filters[f];
    if (!want) continue;
    const have = valuesOf(a, f);
    if (want === BLANK ? have.length > 0 : !have.includes(want)) return false;
  }
  return true;
}

export function hasNeuronFilters(filters: NeuronFilters): boolean {
  return NEURON_FIELDS.some((f) => !!filters[f]);
}

/**
 * The choices for one field among `roots`, most common first, with how many
 * neurons have each. Counted under the OTHER fields' filters, so every option
 * offered leads to at least one neuron. BLANK is offered when some have none.
 */
export function fieldOptions(
  meta: NeuronMeta,
  field: NeuronField,
  roots: Iterable<string>,
  filters: NeuronFilters,
): [string, number][] {
  const others: NeuronFilters = { ...filters, [field]: undefined };
  const counts = new Map<string, number>();
  let blank = 0;
  for (const root of roots) {
    const a = meta.neurons.get(root);
    if (!passesNeuronFilters(a, others)) continue;
    const vals = valuesOf(a, field);
    if (vals.length === 0) blank++;
    for (const v of vals) counts.set(v, (counts.get(v) ?? 0) + 1);
  }
  const out = [...counts.entries()].sort(
    (x, y) => y[1] - x[1] || x[0].localeCompare(y[0]),
  );
  if (blank > 0) out.push([BLANK, blank]);
  return out;
}

/** A short label for a neuron: its type, else class, else super class. */
export function neuronLabel(a: NeuronAnnotation | undefined): string {
  return a?.cell_type ?? a?.cell_class ?? a?.super_class ?? "";
}

/** Every annotation of a neuron, one per line, for a tooltip. */
export function neuronTooltip(a: NeuronAnnotation | undefined): string {
  if (a === undefined) return "not in SeaTable, or not matched yet";
  return NEURON_FIELDS.map((f) => {
    const v = valuesOf(a, f);
    return v.length ? `${NEURON_FIELD_LABELS[f]}: ${v.join(", ")}` : "";
  })
    .filter((s) => s !== "")
    .join("\n");
}
