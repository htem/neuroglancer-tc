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
 * The few numpy operations the split pipeline needs, with numpy's exact
 * rounding and tie order. The browser must propose the same cuts as the
 * cluster runner (twigcapture scripts/splitter), and several of its choices
 * sit on ties: a centroid half way between two voxels, graph edges of equal
 * strength.
 */

/** np.round: halves go to the even neighbour. */
export function roundHalfEven(x: number): number {
  const f = Math.floor(x);
  const d = x - f;
  if (d < 0.5) return f;
  if (d > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}

/** Python's round(x, n) for display values (ties are not exact in binary). */
export const roundTo = (x: number, n: number) => Number(x.toFixed(n));

/** Sum of a 1-D array in numpy's pairwise order. */
export function pairwiseSum(
  a: ArrayLike<number>,
  lo = 0,
  n = a.length - lo,
): number {
  if (n < 8) {
    let s = 0;
    for (let i = 0; i < n; ++i) s += a[lo + i];
    return s;
  }
  if (n <= 128) {
    const r = [0, 1, 2, 3, 4, 5, 6, 7].map((k) => a[lo + k]);
    let i = 8;
    for (; i < n - (n % 8); i += 8)
      for (let k = 0; k < 8; ++k) r[k] += a[lo + i + k];
    let s = r[0] + r[1] + (r[2] + r[3]) + (r[4] + r[5] + (r[6] + r[7]));
    for (; i < n; ++i) s += a[lo + i];
    return s;
  }
  let half = n >> 1;
  half -= half % 8;
  return pairwiseSum(a, lo, half) + pairwiseSum(a, lo + half, n - half);
}

/** Median of the values that are not NaN; NaN when there are none. */
export function nanMedian(a: ArrayLike<number>): number {
  const v: number[] = [];
  for (let i = 0; i < a.length; ++i) if (!Number.isNaN(a[i])) v.push(a[i]);
  if (!v.length) return NaN;
  v.sort((x, y) => x - y);
  const h = v.length >> 1;
  return v.length % 2 ? v[h] : (v[h - 1] + v[h]) / 2;
}

/** np.argsort(kind="stable"), ascending, no NaN. */
export function stableArgsort(a: ArrayLike<number>): Int32Array {
  const order = Int32Array.from({ length: a.length }, (_, i) => i);
  // Array.prototype.sort and TypedArray.prototype.sort are stable.
  return order.sort((i, j) => a[i] - a[j] || i - j);
}
