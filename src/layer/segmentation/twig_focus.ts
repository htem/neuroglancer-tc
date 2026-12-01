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
 * Give the keyboard back to the viewer once a control in a Twig panel has
 * done its job.
 *
 * Neuroglancer drops every shortcut while focus is in a <select> or a text
 * box (KeyboardEventBinder.shouldIgnoreEvent), so that typing into a form
 * does not also fly the camera. The Twig panels are full of both: choose a
 * result file, a filter, or paste a root id, and focus stays there. Then
 * Shift+M (merge), Shift+C (multicut), X, S ... all silently do nothing
 * until the user clicks in the view, which reads as "this build disabled
 * the hotkeys".
 *
 * So: a dropdown or checkbox lets go as soon as its value changes, and a
 * text box lets go on Enter (the commit gesture in these panels). Typing
 * itself is untouched.
 *
 * Letting go has a cost of its own, which guardEnterAfterRelease pays.
 */
export function releaseFocusAfterUse(element: HTMLElement) {
  const release = (target: EventTarget | null) => {
    if (!(target instanceof HTMLElement)) return;
    // After the control's own handlers, which may read or re-render it.
    setTimeout(() => {
      if (document.activeElement !== target) return;
      target.blur();
      guardEnterAfterRelease();
    }, 0);
  };
  element.addEventListener("change", (event) => {
    const { target } = event;
    if (
      target instanceof HTMLSelectElement ||
      (target instanceof HTMLInputElement &&
        (target.type === "checkbox" ||
          target.type === "radio" ||
          target.type === "range"))
    ) {
      release(target);
    }
  });
  element.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && event.target instanceof HTMLInputElement) {
      release(event.target);
    }
  });
}

/** How long after a control let go an Enter still counts as its leftover. */
export const ENTER_GUARD_MS = 1000;

let stopEnterGuard: (() => void) | undefined;

/**
 * Swallow the Enter that follows a control letting go of the keyboard.
 *
 * Once a Twig control has blurred itself, the viewer focuses a data panel
 * again, and there ENTER SUBMITS whatever graph tool is open: a multicut, a
 * merge. An Enter that was meant for the control (pressed out of habit after
 * pasting a root id, or still held down and repeating after committing a
 * text box) would then make a real edit nobody asked for.
 *
 * So for a moment after a programmatic blur, Enter goes nowhere. The guard
 * ends at the first of: about a second, any other key, any press of the
 * mouse, or an Enter aimed at a form control (the reviewer has moved on to
 * that control). A key held down keeps it alive until it is let go.
 *
 * Call it right after any blur() a Twig pane does on the user's behalf.
 */
export function guardEnterAfterRelease(ms = ENTER_GUARD_MS) {
  stopEnterGuard?.();
  let timer: ReturnType<typeof setTimeout> | undefined;
  const stop = () => {
    if (timer !== undefined) clearTimeout(timer);
    window.removeEventListener("keydown", onKey, true);
    window.removeEventListener("pointerdown", stop, true);
    window.removeEventListener("mousedown", stop, true);
    if (stopEnterGuard === stop) stopEnterGuard = undefined;
  };
  const onKey = (event: KeyboardEvent) => {
    const { target } = event;
    if (
      event.key !== "Enter" ||
      target instanceof HTMLInputElement ||
      target instanceof HTMLTextAreaElement ||
      target instanceof HTMLSelectElement ||
      target instanceof HTMLButtonElement
    ) {
      stop();
      return;
    }
    // Capture phase on window: nothing else has seen it yet.
    event.stopImmediatePropagation();
    event.preventDefault();
    if (event.repeat) {
      if (timer !== undefined) clearTimeout(timer);
      timer = setTimeout(stop, ms);
    }
  };
  window.addEventListener("keydown", onKey, true);
  window.addEventListener("pointerdown", stop, true);
  window.addEventListener("mousedown", stop, true);
  timer = setTimeout(stop, ms);
  stopEnterGuard = stop;
}
