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

import { describe, expect, it } from "vitest";
import {
  actionFor,
  assignHotkey,
  DEFAULT_HOTKEYS,
  HOTKEY_ACTIONS,
  HOTKEYS_STORAGE_KEY,
  hotkeyProblem,
  isTypingTarget,
  keyLabel,
  neuroglancerAction,
  parseHotkeys,
  readHotkeys,
  strokeOf,
  writeHotkeys,
} from "#src/layer/segmentation/twig_capture_hotkeys.js";

const noMods = {
  ctrlKey: false,
  altKey: false,
  metaKey: false,
  shiftKey: false,
};

function memoryStorage() {
  const items = new Map<string, string>();
  return {
    items,
    getItem: (k: string) => items.get(k) ?? null,
    setItem: (k: string, v: string) => void items.set(k, v),
  };
}

describe("strokeOf", () => {
  it("names a key as Neuroglancer does", () => {
    expect(strokeOf({ ...noMods, code: "KeyJ" })).toBe("keyj");
    expect(strokeOf({ ...noMods, shiftKey: true, code: "KeyJ" })).toBe(
      "shift+keyj",
    );
    expect(
      strokeOf({ ...noMods, ctrlKey: true, altKey: true, code: "Digit0" }),
    ).toBe("control+alt+digit0");
  });
  it("ignores modifiers alone and code-less keydowns", () => {
    expect(strokeOf({ ...noMods, shiftKey: true, code: "ShiftLeft" })).toBe(
      undefined,
    );
    expect(strokeOf({ ...noMods, code: "" })).toBe(undefined);
    expect(strokeOf({ ...noMods })).toBe(undefined);
  });
});

describe("parseHotkeys", () => {
  it("gives the defaults for nothing or junk", () => {
    expect(parseHotkeys(null)).toEqual(DEFAULT_HOTKEYS);
    expect(parseHotkeys("not json")).toEqual(DEFAULT_HOTKEYS);
    expect(parseHotkeys("[1,2]")).toEqual(DEFAULT_HOTKEYS);
  });
  it("keeps valid entries and defaults the rest", () => {
    const map = parseHotkeys(
      JSON.stringify({ merge: "keyg", unsure: "", stage: 7, bogus: "keyw" }),
    );
    expect(map.merge).toBe("keyg");
    expect(map.unsure).toBe("");
    expect(map.stage).toBe(DEFAULT_HOTKEYS.stage);
    expect(map.no_merge).toBe(DEFAULT_HOTKEYS.no_merge);
    expect("bogus" in map).toBe(false);
  });
  it("rejects malformed keys", () => {
    expect(parseHotkeys(JSON.stringify({ merge: "Key J" })).merge).toBe(
      DEFAULT_HOTKEYS.merge,
    );
  });
  it("gives a key held twice to the first action only", () => {
    const map = parseHotkeys(
      JSON.stringify({ merge: "keyg", no_merge: "keyg" }),
    );
    expect(map.merge).toBe("keyg");
    expect(map.no_merge).toBe("");
  });
});

describe("storage", () => {
  it("round-trips through storage", () => {
    const s = memoryStorage();
    const map = assignHotkey(DEFAULT_HOTKEYS, "undo", "keyw");
    writeHotkeys(map, s);
    expect(s.items.has(HOTKEYS_STORAGE_KEY)).toBe(true);
    expect(readHotkeys(s)).toEqual(map);
  });
  it("falls back to the defaults when storage throws", () => {
    const broken = {
      getItem: () => {
        throw new Error("blocked");
      },
      setItem: () => {
        throw new Error("blocked");
      },
    };
    expect(readHotkeys(broken)).toEqual(DEFAULT_HOTKEYS);
    expect(() => writeHotkeys(DEFAULT_HOTKEYS, broken)).not.toThrow();
  });
});

describe("assignHotkey / actionFor", () => {
  it("moves a key from the action that held it", () => {
    const map = assignHotkey(DEFAULT_HOTKEYS, "unsure", DEFAULT_HOTKEYS.merge);
    expect(map.unsure).toBe(DEFAULT_HOTKEYS.merge);
    expect(map.merge).toBe("");
    expect(actionFor(map, DEFAULT_HOTKEYS.merge)).toBe("unsure");
  });
  it("clears a key", () => {
    const map = assignHotkey(DEFAULT_HOTKEYS, "merge", "");
    expect(map.merge).toBe("");
    expect(actionFor(map, DEFAULT_HOTKEYS.merge)).toBe(undefined);
  });
  it("does not change the map it is given", () => {
    const before = { ...DEFAULT_HOTKEYS };
    assignHotkey(DEFAULT_HOTKEYS, "merge", "keyw");
    expect(DEFAULT_HOTKEYS).toEqual(before);
  });
});

describe("clashes with Neuroglancer", () => {
  it("knows Neuroglancer's own keys", () => {
    expect(neuroglancerAction("keyx")).toBe("clear-segments");
    expect(neuroglancerAction("keym")).toBe("tool-M");
    expect(neuroglancerAction("shift+keyj")).toBe("tool-J");
    expect(neuroglancerAction("keyz")).toBe("snap");
    expect(neuroglancerAction("digit1")).toBe("toggle-layer-1");
    expect(neuroglancerAction("keyj")).toBe(undefined);
  });
  it("leaves every default free", () => {
    const keys = HOTKEY_ACTIONS.map(({ action }) => DEFAULT_HOTKEYS[action]);
    const problems = keys
      .filter((key) => key !== "")
      .map((key) => [key, hotkeyProblem(key)]);
    expect(problems.filter(([, p]) => p !== undefined)).toEqual([]);
    expect(problems.length).toBeGreaterThan(0);
  });
  it("refuses taken, reserved and browser keys", () => {
    expect(hotkeyProblem("keyx")).toMatch(/clear-segments/);
    expect(hotkeyProblem("space")).toMatch(/typing/);
    expect(hotkeyProblem("enter")).toMatch(/typing/);
    expect(hotkeyProblem("control+keyj")).toMatch(/browser/);
    expect(hotkeyProblem("meta+keyj")).toMatch(/browser/);
    expect(hotkeyProblem("alt+meta+keyj")).toMatch(/browser/);
    expect(hotkeyProblem("keyw")).toBe(undefined);
    expect(hotkeyProblem("digit0")).toBe(undefined);
  });
});

describe("keyLabel", () => {
  it("reads like the keyboard", () => {
    expect(keyLabel("keyj")).toBe("J");
    expect(keyLabel("shift+keyj")).toBe("Shift+J");
    expect(keyLabel("alt+digit0")).toBe("Alt+0");
    expect(keyLabel("semicolon")).toBe(";");
    expect(keyLabel("f2")).toBe("F2");
    expect(keyLabel("")).toBe("–");
  });
});

describe("isTypingTarget", () => {
  it("is true where keys are text", () => {
    expect(isTypingTarget({ tagName: "INPUT", type: "text" })).toBe(true);
    expect(isTypingTarget({ tagName: "INPUT", type: "number" })).toBe(true);
    expect(isTypingTarget({ tagName: "INPUT" })).toBe(true);
    expect(isTypingTarget({ tagName: "TEXTAREA" })).toBe(true);
    expect(isTypingTarget({ tagName: "SELECT" })).toBe(true);
    expect(isTypingTarget({ tagName: "DIV", isContentEditable: true })).toBe(
      true,
    );
  });
  it("is false for buttons, ticks and the page", () => {
    expect(isTypingTarget({ tagName: "INPUT", type: "checkbox" })).toBe(false);
    expect(isTypingTarget({ tagName: "BUTTON" })).toBe(false);
    expect(isTypingTarget({ tagName: "DIV" })).toBe(false);
    expect(isTypingTarget(null)).toBe(false);
  });
});
