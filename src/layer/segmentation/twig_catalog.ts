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
 * Reading a results catalog: a directory served over HTTP that holds one
 * result file per run, and either an index.json or a browsable listing.
 *
 * Shared by the Twig Capture tab (merge results) and the Twig Splitter tab
 * (split results). The two keep separate directories, separate remembered
 * URLs and separate file-name patterns, which is why the storage key and the
 * pattern are parameters here: each pane passes its own and can never read
 * or overwrite the other's.
 */

/**
 * Merge result files: <root>_<YYYYmmdd>_<HHMMSS>.json as run_twigcapture.py
 * writes them, ext_<root>_... as run_twigcapture_walk.py --mode extend does,
 * plus the amp_results_ prefix it used before 2026-09-30,
 * because directories written under the old name are still served. A
 * split_* name does not match.
 */
export const MERGE_RESULT_FILE_PATTERN =
  /^(?:amp_results_|ext_)?(\d+)_(\d{8})_(\d{6})\.json$/;

/** Split result files: split_<root>_<YYYYmmdd>_<HHMMSS>.json. */
export const SPLIT_RESULT_FILE_PATTERN = /^split_(\d+)_(\d{8})_(\d{6})\.json$/;

/** What the Twig Splitter lists: split files, and swap files. */
export const REVIEW_RESULT_FILE_PATTERN =
  /^(?:split_(?=\d+_\d{8}_\d{6}\.json$)|swap_)([A-Za-z0-9_-]+?)_(\d{8})(?:_(\d{6}))?\.json$/;

/** What a file name alone says about a result. */
export interface ListedFile {
  file: string;
  root_id: string;
  timestamp: string;
}

/**
 * Root id and timestamp from a result file name, or undefined when the name
 * is not of that kind. `pattern` captures root, YYYYmmdd and HHMMSS.
 */
export function listedFile(
  file: string,
  pattern: RegExp,
): ListedFile | undefined {
  const m = pattern.exec(file);
  if (m === null) return undefined;
  return {
    file,
    root_id: m[1],
    timestamp:
      `${m[2].slice(0, 4)}-${m[2].slice(4, 6)}-${m[2].slice(6, 8)}` +
      (m[3] === undefined
        ? ""
        : `T${m[3].slice(0, 2)}:${m[3].slice(2, 4)}:${m[3].slice(4, 6)}`),
  };
}

/**
 * Catalog entries recovered from the HTML of a plain directory listing.
 *
 * Takes each link's HREF and never its text: nginx truncates the displayed
 * filename to ~50 characters and appends "..&gt;", so the text of a link to
 * a long result filename reads "648518347555941346_2026093...>" with the
 * extension cut off. The href is always complete.
 *
 * Anything not matching `pattern` is ignored rather than guessed at, which is
 * also what keeps index.json out of the list. Sorted newest-first within a
 * root, matching what the index scripts guarantee, because the panes take
 * the first hit for a root.
 */
export function listingEntries(html: string, pattern: RegExp): ListedFile[] {
  const doc = new DOMParser().parseFromString(html, "text/html");
  const entries: ListedFile[] = [];
  const seen = new Set<string>();
  for (const a of Array.from(doc.querySelectorAll("a[href]"))) {
    const href = a.getAttribute("href") ?? "";
    // Take the last path component: Apache emits absolute hrefs, nginx
    // relative ones, and a query string is used for column sorting.
    // One link at a time: a stray "%" in any href of the page (a file
    // someone named "50%.txt") makes decodeURIComponent throw, and that
    // must cost that link, not the catalog.
    let file: string;
    try {
      file = decodeURIComponent(href.split("?")[0].split("/").pop() ?? "");
    } catch {
      continue;
    }
    const entry = listedFile(file, pattern);
    if (entry === undefined || seen.has(file)) continue;
    seen.add(file);
    entries.push(entry);
  }
  entries.sort((a, b) =>
    a.root_id === b.root_id
      ? b.timestamp.localeCompare(a.timestamp)
      : a.root_id.localeCompare(b.root_id),
  );
  return entries;
}

/** The directory's own autoindex, parsed for result files. */
export async function fetchDirectoryListing(
  base: string,
  pattern: RegExp,
): Promise<ListedFile[]> {
  const response = await fetch(base);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return listingEntries(await response.text(), pattern);
}

/**
 * The `results` array of a parsed index.json. A bare array, or anything
 * else without one, reads as an empty catalog rather than an error.
 */
export function catalogResults(index: unknown): unknown[] {
  const results = (index as { results?: unknown } | null | undefined)?.results;
  return Array.isArray(results) ? results : [];
}

export interface CatalogIndex {
  results: unknown[];
  /** index.json's own `generated` stamp, when it has one. */
  generated?: string;
  /** True when there was no index.json and the listing was parsed instead. */
  fromListing: boolean;
}

/**
 * A catalog's entries: index.json when the directory has one, else its
 * listing.
 *
 * A plain nginx/Apache autoindex is enough to work from, so a directory is
 * usable the moment it is served, before any index script has run over it.
 * The manifest is preferred where it exists, because it carries counts that
 * a file listing cannot.
 *
 * @param force bypass the HTTP cache. index.json is served with an ETag and
 *   no Cache-Control, so a plain fetch may be answered from cache; a reload
 *   button passes true so it cannot return the same stale list.
 */
export async function fetchCatalogIndex(
  base: string,
  force: boolean,
  pattern: RegExp,
): Promise<CatalogIndex> {
  let index: unknown;
  try {
    const response = await fetch(
      base + "index.json",
      force ? { cache: "reload" } : {},
    );
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    index = await response.json();
  } catch {
    return {
      results: await fetchDirectoryListing(base, pattern),
      fromListing: true,
    };
  }
  const generated = (index as { generated?: unknown } | null)?.generated;
  return {
    results: catalogResults(index),
    generated: generated ? String(generated) : undefined,
    fromListing: false,
  };
}

/**
 * The remembered catalog URL. Per browser and, given a dataset key, per
 * dataset: a reviewer who works on BANC and on Aedes must not have one's
 * catalog carried over to the other. localStorage can throw (private
 * windows, blocked site data), so every access is guarded.
 */
export function readStoredCatalogUrl(
  storageKey: string,
  datasetKey: string | undefined,
  fallback: string,
): string {
  try {
    return (
      localStorage.getItem(
        datasetKey !== undefined ? `${storageKey}:${datasetKey}` : storageKey,
      ) ?? fallback
    );
  } catch {
    return fallback;
  }
}

export function storeCatalogUrl(
  storageKey: string,
  datasetKey: string | undefined,
  url: string,
) {
  const key =
    datasetKey !== undefined ? `${storageKey}:${datasetKey}` : storageKey;
  try {
    if (url) localStorage.setItem(key, url);
    else localStorage.removeItem(key);
  } catch {
    // no persistence available; the pane still works for this session
  }
}

/**
 * Replace bare NaN / Infinity / -Infinity tokens with null.
 *
 * Python's json module writes them and accepts them back; JSON.parse throws.
 * Only tokens OUTSIDE strings are touched. Outside a string JSON has no
 * other word that contains them, so finding the letters there is enough.
 *
 * One pass by hand, not a regular expression: a pattern that skips string
 * literals backtracks badly on a file cut off inside a string, which is
 * exactly what a result still being written looks like.
 */
export function scrubNonFinite(text: string): string {
  if (!text.includes("NaN") && !text.includes("Infinity")) return text;
  const n = text.length;
  let out = "";
  let from = 0;
  let i = 0;
  const replace = (length: number) => {
    out += text.slice(from, i) + "null";
    i += length;
    from = i;
  };
  while (i < n) {
    const c = text.charCodeAt(i);
    if (c === 0x22 /* " */) {
      // A string literal: skip to its closing quote, minding escapes.
      for (i++; i < n; i++) {
        const d = text.charCodeAt(i);
        if (d === 0x5c /* backslash */) i++;
        else if (d === 0x22) break;
      }
      i++;
    } else if (c === 0x4e /* N */ && text.startsWith("NaN", i)) {
      replace(3);
    } else if (c === 0x49 /* I */ && text.startsWith("Infinity", i)) {
      replace(8);
    } else if (c === 0x2d /* - */ && text.startsWith("-Infinity", i)) {
      replace(9);
    } else {
      i++;
    }
  }
  return out + text.slice(from);
}
