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

import { afterEach, describe, expect, it } from "vitest";
import { releaseFocusAfterUse } from "#src/layer/segmentation/twig_focus.js";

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
