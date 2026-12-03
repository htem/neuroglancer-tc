/**
 * @license
 * Copyright 2021 Google Inc.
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

import type { WatchableValueInterface } from "#src/trackable_value.js";
import { animationFrameDebounce } from "#src/util/animation_frame_debounce.js";

/**
 * The browser tab's name for this build. Kept in step with the static title
 * in rspack.config.ts, which is what the tab reads before the viewer loads.
 */
export const APP_TITLE = "neuroglancer - Twig Capture";

/**
 * The tab always names the application, never the state. Upstream prefixed
 * the state's own `title` field, which read "Twig Capture: BANC - neuroglancer
 * - Twig Capture" on a state whose title already carried the app's name. The
 * field is still stored and still editable under Settings; it just no longer
 * reaches the tab.
 */
export function bindTitle(title: WatchableValueInterface<string | undefined>) {
  const debouncedSetTitle = animationFrameDebounce(() => {
    document.title = APP_TITLE;
  });
  const unregisterSignalHandler = title.changed.add(debouncedSetTitle);
  debouncedSetTitle();
  debouncedSetTitle.flush();
  return () => {
    unregisterSignalHandler();
    debouncedSetTitle.cancel();
  };
}
