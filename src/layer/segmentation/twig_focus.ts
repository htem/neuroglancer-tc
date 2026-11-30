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
 */
export function releaseFocusAfterUse(element: HTMLElement) {
  const release = (target: EventTarget | null) => {
    if (!(target instanceof HTMLElement)) return;
    // After the control's own handlers, which may read or re-render it.
    setTimeout(() => {
      if (document.activeElement === target) target.blur();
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
