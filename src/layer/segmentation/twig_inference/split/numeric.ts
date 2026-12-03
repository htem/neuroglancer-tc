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

/**
 * np.argsort (its default, unstable "quicksort"), ascending, no NaN: numpy's
 * introsort. The order it gives to EQUAL values decides which of several
 * equally strong edges enter a spanning tree, so it is reproduced, not just
 * any order. numpy uses another algorithm where the CPU has AVX-512 (and
 * numpy 2 also with AVX2): there equal edges can come in another order, and
 * the cluster runner itself then differs between machines.
 */
export function numpyArgsort(v: ArrayLike<number>): Int32Array {
  const n = v.length;
  const a = Int32Array.from({ length: n }, (_, i) => i);
  if (n < 2) return a;
  const swap = (i: number, j: number) => {
    const t = a[i];
    a[i] = a[j];
    a[j] = t;
  };
  const stack: [number, number, number][] = [];
  let pl = 0;
  let pr = n - 1;
  let depth = 2 * (31 - Math.clz32(n));
  for (;;) {
    let heaped = false;
    if (depth < 0) {
      heapArgsort(v, a, pl, pr - pl + 1);
      heaped = true;
    }
    if (!heaped) {
      while (pr - pl > 15) {
        const pm = pl + ((pr - pl) >> 1);
        if (v[a[pm]] < v[a[pl]]) swap(pm, pl);
        if (v[a[pr]] < v[a[pm]]) swap(pr, pm);
        if (v[a[pm]] < v[a[pl]]) swap(pm, pl);
        const vp = v[a[pm]];
        let pi = pl;
        let pj = pr - 1;
        swap(pm, pj);
        for (;;) {
          do ++pi;
          while (v[a[pi]] < vp);
          do --pj;
          while (vp < v[a[pj]]);
          if (pi >= pj) break;
          swap(pi, pj);
        }
        swap(pi, pr - 1);
        --depth;
        // The larger part waits, the smaller one is sorted now.
        if (pi - pl < pr - pi) {
          stack.push([pi + 1, pr, depth]);
          pr = pi - 1;
        } else {
          stack.push([pl, pi - 1, depth]);
          pl = pi + 1;
        }
      }
      for (let pi = pl + 1; pi <= pr; ++pi) {
        const vi = a[pi];
        const vp = v[vi];
        let pj = pi;
        while (pj > pl && vp < v[a[pj - 1]]) {
          a[pj] = a[pj - 1];
          --pj;
        }
        a[pj] = vi;
      }
    }
    const top = stack.pop();
    if (top === undefined) return a;
    [pl, pr, depth] = top;
  }
}

/** numpy's heapsort over a[start, start + n), the introsort's fallback. */
function heapArgsort(
  v: ArrayLike<number>,
  a: Int32Array,
  start: number,
  size: number,
) {
  const o = start - 1; // 1-based indexing, as numpy's
  let n = size;
  for (let l = n >> 1; l > 0; --l) {
    const tmp = a[o + l];
    let i = l;
    for (let j = l << 1; j <= n; ) {
      if (j < n && v[a[o + j]] < v[a[o + j + 1]]) j++;
      if (!(v[tmp] < v[a[o + j]])) break;
      a[o + i] = a[o + j];
      i = j;
      j += j;
    }
    a[o + i] = tmp;
  }
  for (; n > 1; ) {
    const tmp = a[o + n];
    a[o + n] = a[o + 1];
    n--;
    let i = 1;
    for (let j = 2; j <= n; ) {
      if (j < n && v[a[o + j]] < v[a[o + j + 1]]) j++;
      if (!(v[tmp] < v[a[o + j]])) break;
      a[o + i] = a[o + j];
      i = j;
      j += j;
    }
    a[o + i] = tmp;
  }
}
