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
 * Twig Capture hotkeys: one key per choice a row offers, acting on the row
 * being looked at. Kept per browser in localStorage.
 *
 * Keys are named as Neuroglancer names them (KeyboardEventBinder): the
 * event's `code`, lower-cased, after its modifiers in the order control,
 * alt, meta, shift -- "keyj", "shift+keyj", "digit0". Naming them the same
 * way is what lets a key be checked against Neuroglancer's own bindings
 * (neuroglancerAction), so a Twig key never takes one of the viewer's.
 */

import {
  getDefaultGlobalBindings,
  getDefaultPerspectivePanelBindings,
  getDefaultRenderedDataPanelBindings,
  getDefaultSliceViewPanelBindings,
} from "#src/ui/default_input_event_bindings.js";
import type { EventModifierKeyState } from "#src/util/event_action_map.js";
import {
  getEventModifierMask,
  getStrokeIdentifier,
} from "#src/util/event_action_map.js";

export type HotkeyAction =
  | "merge"
  | "no_merge"
  | "unsure"
  | "stage"
  | "new_neuron:source"
  | "new_neuron:sink"
  | "split_needed:source"
  | "split_needed:sink"
  | "undo";

/** Every action, in the order the key editor lists them. */
export const HOTKEY_ACTIONS: readonly {
  action: HotkeyAction;
  label: string;
}[] = [
  { action: "merge", label: "Merge" },
  { action: "no_merge", label: "Not a merge" },
  { action: "unsure", label: "Unsure" },
  { action: "stage", label: "Stage" },
  { action: "new_neuron:source", label: "New neuron: candidate" },
  { action: "new_neuron:sink", label: "New neuron: neuron" },
  { action: "split_needed:source", label: "Split needed: candidate" },
  { action: "split_needed:sink", label: "Split needed: neuron" },
  { action: "undo", label: "Undo / Redo" },
];

/** Action -> key; "" is no key. */
export type HotkeyMap = Record<HotkeyAction, string>;

/**
 * Defaults, all keys Neuroglancer leaves free (see the spec): J join,
 * K keep apart, Q question, P put in the staged list. The rest start unset:
 * Undo is a graph edit, and the per-cell choices are pressed rarely.
 */
export const DEFAULT_HOTKEYS: Readonly<HotkeyMap> = {
  merge: "keyj",
  no_merge: "keyk",
  unsure: "keyq",
  stage: "keyp",
  "new_neuron:source": "",
  "new_neuron:sink": "",
  "split_needed:source": "",
  "split_needed:sink": "",
  undo: "",
};

export const HOTKEYS_STORAGE_KEY = "neuroglancer-twig-capture-hotkeys";

const STROKE = /^(control\+)?(alt\+)?(meta\+)?(shift\+)?[a-z0-9]+$/;

/** Keys that are only modifiers: never a hotkey on their own. */
const MODIFIER_CODE =
  /^(shift|control|alt|meta|os)(left|right)?$|^(capslock|numlock|fn)$/;

/**
 * The key name of a keydown, as Neuroglancer would bind it, or undefined
 * for a press of a modifier alone (or a keydown without a code, which
 * Chrome sends when a datalist suggestion is picked).
 */
export function strokeOf(
  event: EventModifierKeyState & { code?: string },
): string | undefined {
  const code = event.code?.toLowerCase();
  if (!code || MODIFIER_CODE.test(code)) return undefined;
  return getStrokeIdentifier(code, getEventModifierMask(event));
}

/**
 * Read a stored map. Anything unreadable falls back to the defaults, an
 * action the text does not name keeps its default, and a key given to two
 * actions stays with the first in HOTKEY_ACTIONS order.
 */
export function parseHotkeys(text: string | null | undefined): HotkeyMap {
  const map: HotkeyMap = { ...DEFAULT_HOTKEYS };
  if (!text) return map;
  let obj: unknown;
  try {
    obj = JSON.parse(text);
  } catch {
    return map;
  }
  if (obj === null || typeof obj !== "object" || Array.isArray(obj)) {
    return map;
  }
  const given = obj as Record<string, unknown>;
  for (const { action } of HOTKEY_ACTIONS) {
    const v = given[action];
    if (v === "" || (typeof v === "string" && STROKE.test(v))) map[action] = v;
  }
  const seen = new Set<string>();
  for (const { action } of HOTKEY_ACTIONS) {
    const key = map[action];
    if (key === "") continue;
    if (seen.has(key)) map[action] = "";
    else seen.add(key);
  }
  return map;
}

export function readHotkeys(storage?: Pick<Storage, "getItem">): HotkeyMap {
  try {
    return parseHotkeys((storage ?? localStorage).getItem(HOTKEYS_STORAGE_KEY));
  } catch {
    return { ...DEFAULT_HOTKEYS };
  }
}

export function writeHotkeys(
  map: HotkeyMap,
  storage?: Pick<Storage, "setItem">,
) {
  try {
    (storage ?? localStorage).setItem(HOTKEYS_STORAGE_KEY, JSON.stringify(map));
  } catch {
    // kept for this page only
  }
}

/** The action a key is bound to, if any. */
export function actionFor(
  map: HotkeyMap,
  stroke: string,
): HotkeyAction | undefined {
  for (const { action } of HOTKEY_ACTIONS) {
    if (map[action] === stroke) return action;
  }
  return undefined;
}

/** Give `action` this key ("" to clear it); any other action holding it loses it. */
export function assignHotkey(
  map: HotkeyMap,
  action: HotkeyAction,
  stroke: string,
): HotkeyMap {
  const next = { ...map };
  if (stroke !== "") {
    for (const { action: other } of HOTKEY_ACTIONS) {
      if (next[other] === stroke) next[other] = "";
    }
  }
  next[action] = stroke;
  return next;
}

/**
 * The Neuroglancer action a key already triggers, in the viewer or in a data
 * panel, or undefined if it is free. Shift+letter is always taken (tool
 * slots), as are the plain keys bound in default_input_event_bindings.ts.
 */
export function neuroglancerAction(stroke: string): string | undefined {
  for (const map of [
    getDefaultGlobalBindings(),
    getDefaultRenderedDataPanelBindings(),
    getDefaultPerspectivePanelBindings(),
    getDefaultSliceViewPanelBindings(),
  ]) {
    const hit = map.get(`bubble:${stroke}`) ?? map.get(`at:${stroke}`);
    if (hit !== undefined) return hit.action;
  }
  return undefined;
}

/** Keys that are never offered: they edit text, move focus or belong to the browser. */
const RESERVED = new Set([
  "escape",
  "enter",
  "numpadenter",
  "tab",
  "space",
  "backspace",
  "delete",
]);

/** Why a key cannot be used, or undefined if it can. */
export function hotkeyProblem(
  stroke: string,
  takenBy: (stroke: string) => string | undefined = neuroglancerAction,
): string | undefined {
  if (!STROKE.test(stroke)) return "not a key";
  if (/^(control|meta)\+|\+(control|meta)\+/.test(stroke)) {
    return "Ctrl and Cmd combinations belong to the browser";
  }
  const key = stroke.slice(stroke.lastIndexOf("+") + 1);
  if (RESERVED.has(key)) return `${keyLabel(stroke)} is kept for typing`;
  const taken = takenBy(stroke);
  if (taken !== undefined) {
    return `${keyLabel(stroke)} is Neuroglancer's "${taken}"`;
  }
  return undefined;
}

const PUNCTUATION: Record<string, string> = {
  minus: "-",
  equal: "=",
  bracketleft: "[",
  bracketright: "]",
  backslash: "\\",
  semicolon: ";",
  quote: "'",
  backquote: "`",
  comma: ",",
  period: ".",
  slash: "/",
};

/** "shift+keyj" -> "Shift+J", "digit0" -> "0", "" -> "–". */
export function keyLabel(stroke: string): string {
  if (stroke === "") return "–";
  const parts = stroke.split("+");
  const key = parts.pop()!;
  const name =
    PUNCTUATION[key] ??
    (/^key[a-z]$/.test(key)
      ? key.slice(3).toUpperCase()
      : /^digit\d$/.test(key)
        ? key.slice(5)
        : /^numpad\d$/.test(key)
          ? `Num ${key.slice(6)}`
          : /^f\d+$/.test(key)
            ? key.toUpperCase()
            : key.charAt(0).toUpperCase() + key.slice(1));
  const mods = parts.map((m) =>
    m === "control" ? "Ctrl" : m.charAt(0).toUpperCase() + m.slice(1),
  );
  return [...mods, name].join("+");
}

/**
 * Is focus somewhere keys mean text? Then a hotkey must not fire: typing a
 * "j" into the root-id box is not a merge.
 */
export function isTypingTarget(
  target:
    | { tagName?: string; type?: string; isContentEditable?: boolean }
    | null
    | undefined,
): boolean {
  if (!target) return false;
  if (target.isContentEditable) return true;
  const tag = (target.tagName ?? "").toUpperCase();
  if (tag === "TEXTAREA" || tag === "SELECT") return true;
  if (tag !== "INPUT") return false;
  const type = (target.type ?? "text").toLowerCase();
  return !["checkbox", "radio", "button", "submit", "reset", "range"].includes(
    type,
  );
}
