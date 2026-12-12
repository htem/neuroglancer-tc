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

import { afterEach, describe, expect, it, vi } from "vitest";
import {
  guardEnterAfterRelease,
  releaseFocusAfterUse,
} from "#src/layer/segmentation/twig_focus.js";

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

describe("releaseFocusAfterUse", () => {
  let panel: HTMLDivElement;
  afterEach(() => panel?.remove());

  function setup<T extends HTMLElement>(child: T): T {
    panel = document.createElement("div");
    panel.appendChild(child);
    document.body.appendChild(panel);
    releaseFocusAfterUse(panel);
    child.focus();
    return child;
  }

  it("lets go of a dropdown once a value is chosen", async () => {
    const select = document.createElement("select");
    select.appendChild(new Option("a"));
    select.appendChild(new Option("b"));
    setup(select);
    expect(document.activeElement).toBe(select);
    select.value = "b";
    select.dispatchEvent(new Event("change", { bubbles: true }));
    await tick();
    expect(document.activeElement).not.toBe(select);
  });

  it("lets go of a text box on Enter, not while typing", async () => {
    const input = setup(document.createElement("input"));
    input.dispatchEvent(
      new KeyboardEvent("keydown", { key: "7", bubbles: true }),
    );
    await tick();
    expect(document.activeElement).toBe(input);
    input.dispatchEvent(
      new KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
    );
    await tick();
    expect(document.activeElement).not.toBe(input);
  });

  it("keeps a text box focused on change (blur already happened)", async () => {
    const input = setup(document.createElement("input"));
    input.dispatchEvent(new Event("change", { bubbles: true }));
    await tick();
    expect(document.activeElement).toBe(input);
  });
});

describe("guardEnterAfterRelease", () => {
  // What the viewer does with a key: a bubble-phase listener on a panel.
  let panel: HTMLDivElement;
  let submitted: string[];
  const press = (target: EventTarget, key: string, repeat = false) =>
    target.dispatchEvent(
      new KeyboardEvent("keydown", {
        key,
        repeat,
        bubbles: true,
        cancelable: true,
      }),
    );
  const setup = () => {
    panel = document.createElement("div");
    panel.tabIndex = -1;
    document.body.appendChild(panel);
    submitted = [];
    panel.addEventListener("keydown", (e) => submitted.push(e.key));
  };
  afterEach(() => {
    // Any other key ends a guard a test left behind.
    press(document.body, "Escape");
    panel?.remove();
    vi.useRealTimers();
  });

  it("swallows the Enter that follows, once the control has let go", async () => {
    setup();
    const input = document.createElement("input");
    panel.appendChild(input);
    releaseFocusAfterUse(panel);
    input.focus();
    press(input, "Enter"); // the commit gesture; the control's own
    await tick();
    expect(document.activeElement).not.toBe(input);
    submitted.length = 0;
    // The key is still down and repeating, now on the viewer's panel.
    press(panel, "Enter", true);
    press(panel, "Enter", true);
    // Or pressed again out of habit.
    press(panel, "Enter");
    expect(submitted).toEqual([]);
  });

  it("lets every other key through, and Enter again after one", () => {
    setup();
    guardEnterAfterRelease();
    press(panel, "x");
    press(panel, "Enter");
    expect(submitted).toEqual(["x", "Enter"]);
  });

  it("ends at a press of the mouse", () => {
    setup();
    guardEnterAfterRelease();
    panel.dispatchEvent(new Event("pointerdown", { bubbles: true }));
    press(panel, "Enter");
    expect(submitted).toEqual(["Enter"]);
  });

  it("ends after about a second, but not while the key is held", () => {
    vi.useFakeTimers();
    setup();
    guardEnterAfterRelease();
    vi.advanceTimersByTime(800);
    press(panel, "Enter", true);
    vi.advanceTimersByTime(800);
    press(panel, "Enter", true); // still the same held key
    expect(submitted).toEqual([]);
    vi.advanceTimersByTime(1100);
    press(panel, "Enter");
    expect(submitted).toEqual(["Enter"]);
  });

  it("does not take an Enter aimed at a form control", () => {
    setup();
    const input = document.createElement("input");
    panel.appendChild(input);
    guardEnterAfterRelease();
    press(input, "Enter");
    expect(submitted).toEqual(["Enter"]);
    // And it is over: the next Enter on the panel is the reviewer's.
    press(panel, "Enter");
    expect(submitted).toEqual(["Enter", "Enter"]);
  });
});
