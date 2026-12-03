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
 * Waiting out a CAVE outage. When the chunkedgraph is down its replies come
 * back as 5xx, or with no CORS headers at all, which the browser reports as
 * "HTTP error 0: Network or CORS error". Neither says anything about the
 * neuron, so a queued run waits and asks again instead of failing.
 */

/** Seconds to wait before each further try: about five minutes in all. */
export const CAVE_RETRY_WAITS_S = [15, 30, 60, 90, 120];

/** True for a failure that says the server is unreachable or unwell. */
export function isCaveOutage(e: unknown): boolean {
  if ((e as any)?.name === "AbortError") return false;
  const status = (e as any)?.status;
  if (typeof status === "number") {
    return status === 0 || status === 429 || status >= 500;
  }
  // fetch itself rejects with a TypeError when the network is gone.
  return e instanceof TypeError;
}

/** What to tell the user when the tries ran out. */
export function caveOutageText(e: unknown): string {
  const status = (e as any)?.status;
  return `CAVE is not answering (${status ? `HTTP ${status}` : "network error"}). Nothing is wrong with this neuron: run it again in a few minutes.`;
}

function sleep(seconds: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const abort = () => {
      clearTimeout(timer);
      reject(new DOMException("cancelled", "AbortError"));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", abort);
      resolve();
    }, seconds * 1000);
    if (signal?.aborted) abort();
    else signal?.addEventListener("abort", abort, { once: true });
  });
}

/**
 * Run `fn`, and while it fails with a CAVE outage wait and run it again.
 * `onWait` hears about each wait. Any other failure, and the outage that
 * outlasts every wait, is thrown as it is.
 */
export async function retryThroughCaveOutage<T>(
  fn: () => Promise<T>,
  options: {
    signal?: AbortSignal;
    onWait?: (seconds: number, attempt: number, of: number, e: unknown) => void;
    waitsS?: number[];
  } = {},
): Promise<T> {
  const waits = options.waitsS ?? CAVE_RETRY_WAITS_S;
  for (let attempt = 0; ; ++attempt) {
    try {
      return await fn();
    } catch (e) {
      if (!isCaveOutage(e) || attempt >= waits.length) throw e;
      options.onWait?.(waits[attempt], attempt + 1, waits.length, e);
      await sleep(waits[attempt], options.signal);
    }
  }
}
