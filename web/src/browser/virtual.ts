// Window maths of the virtualized list (pure): fixed-height rows, only the visible ones are in
// the DOM.

export interface RowWindow {
  /** First row to render. */
  start: number;
  /** One past the last row to render. */
  end: number;
}

/** Rows to render for a scroll position, with `overscan` extra rows on each side. */
export function windowRange(scrollTop: number, viewport: number, rowHeight: number, count: number, overscan = 8): RowWindow {
  if (count <= 0 || rowHeight <= 0) return { start: 0, end: 0 };
  const first = Math.floor(Math.max(0, scrollTop) / rowHeight);
  const visible = Math.ceil(Math.max(0, viewport) / rowHeight) + 1;
  const start = Math.max(0, Math.min(count, first - overscan));
  const end = Math.max(start, Math.min(count, first + visible + overscan));
  return { start, end };
}

/** Index of the first row at or below the top edge of the viewport. */
export function firstVisible(scrollTop: number, rowHeight: number, count: number): number {
  if (count <= 0 || rowHeight <= 0) return 0;
  return Math.max(0, Math.min(count - 1, Math.floor(Math.max(0, scrollTop) / rowHeight)));
}

/** The group header in effect at row `index`: the last of `headers` (ascending row indices)
 * at or before it, or -1. */
export function stickyHeader(headers: readonly number[], index: number): number {
  let lo = 0;
  let hi = headers.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (headers[mid] <= index) lo = mid + 1;
    else hi = mid;
  }
  return lo === 0 ? -1 : headers[lo - 1];
}

/**
 * The scroll position that brings row `index` into view (unchanged when it already is).
 * `stickyTop` pixels at the top are covered by the sticky group header.
 */
export function scrollToReveal(index: number, scrollTop: number, viewport: number, rowHeight: number, stickyTop = 0): number {
  const top = index * rowHeight;
  if (top < scrollTop + stickyTop) return Math.max(0, top - stickyTop);
  if (top + rowHeight > scrollTop + viewport) return Math.max(0, top + rowHeight - viewport);
  return scrollTop;
}
