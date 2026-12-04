// Numeric helpers of the charts (pure): EMA smoothing, aligning series of different x onto
// one x column (uPlot's data shape), cursor lookups.

/**
 * Debiased exponential moving average, TensorBoard style: `weight` 0 returns the input,
 * 0.99 is very smooth. The first points are not biased towards zero.
 */
export function ema(values: ArrayLike<number>, weight: number): number[] {
  const n = values.length;
  const out = new Array<number>(n);
  if (weight <= 0) {
    for (let i = 0; i < n; i++) out[i] = values[i];
    return out;
  }
  const w = Math.min(weight, 0.999);
  let acc = 0;
  let norm = 0;
  for (let i = 0; i < n; i++) {
    acc = acc * w + (1 - w) * values[i];
    norm = norm * w + (1 - w);
    out[i] = acc / norm;
  }
  return out;
}

export interface Column {
  /** Ascending. */
  x: ArrayLike<number>;
  y: ArrayLike<number>;
}

/** Sorts a column by x when it is not already ascending (wall times of merged logs). */
export function sortedColumn(x: number[], y: number[]): Column {
  for (let i = 1; i < x.length; i++) {
    if (x[i] < x[i - 1]) {
      const order = x.map((_, k) => k).sort((a, b) => x[a] - x[b]);
      return { x: order.map((k) => x[k]), y: order.map((k) => y[k]) };
    }
  }
  return { x, y };
}

/** Union of the columns' x values and each column's y on it (`null` where it has no point). */
export function alignColumns(columns: readonly Column[]): { x: number[]; ys: (number | null)[][] } {
  let total = 0;
  for (const c of columns) total += c.x.length;
  const all = new Float64Array(total);
  let at = 0;
  for (const c of columns) {
    for (let i = 0; i < c.x.length; i++) all[at++] = c.x[i];
  }
  all.sort();
  const x: number[] = [];
  for (let i = 0; i < all.length; i++) {
    if (i === 0 || all[i] !== all[i - 1]) x.push(all[i]);
  }
  const ys = columns.map((c) => {
    const out = new Array<number | null>(x.length).fill(null);
    let p = 0;
    const n = c.x.length;
    for (let i = 0; i < x.length && p < n; i++) {
      if (c.x[p] !== x[i]) continue;
      // Repeated x in one column: the last point wins.
      while (p + 1 < n && c.x[p + 1] === x[i]) p++;
      out[i] = c.y[p];
      p++;
    }
    return out;
  });
  return { x, ys };
}

/** The value at `index`, or the closest earlier one when the series has a gap there. */
export function valueAtOrBefore(ys: ArrayLike<number | null | undefined>, index: number): number | null {
  for (let i = Math.min(index, ys.length - 1); i >= 0; i--) {
    const v = ys[i];
    if (v !== null && v !== undefined) return v;
  }
  return null;
}

/** Index of the element of ascending `xs` closest to `x` (-1 when empty). */
export function nearestIndex(xs: ArrayLike<number>, x: number): number {
  const n = xs.length;
  if (n === 0) return -1;
  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  return lo > 0 && Math.abs(xs[lo - 1] - x) <= Math.abs(xs[lo] - x) ? lo - 1 : lo;
}
