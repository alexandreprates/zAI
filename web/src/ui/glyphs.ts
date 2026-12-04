// 12 px inline SVG glyphs in `currentColor`. Each has its own shape, so colour is never the
// only cue; they replace the emoji of the old viewer.

export type GlyphName =
  | "survived"
  | "caught"
  | "starved"
  | "door"
  | "flag"
  | "pass"
  | "fail"
  | "star"
  | "star-on"
  | "enlarge"
  | "close"
  | "chevron"
  | "back"
  | "search"
  | "link"
  | "play"
  | "pause"
  | "prev"
  | "next"
  | "step-back"
  | "step-fwd"
  | "restart"
  | "fullscreen"
  | "list"
  | "ring";

const S = 'fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"';

const PATHS: Record<GlyphName, string> = {
  survived: '<circle cx="6" cy="6" r="4" fill="currentColor"/>',
  caught: '<path d="M6 1.2 10.8 6 6 10.8 1.2 6Z" fill="currentColor"/>',
  starved: `<circle cx="6" cy="6" r="3.6" ${S}/>`,
  door: `<path d="M3 10.5V1.5h6v9" ${S}/><circle cx="7.3" cy="6.2" r="0.9" fill="currentColor"/>`,
  flag: `<path d="M2.5 11V1.5" ${S}/><path d="M2.5 2h7L7.6 4.5 9.5 7h-7Z" fill="currentColor"/>`,
  pass: `<path d="M2 6.5 4.8 9.2 10 3" ${S}/>`,
  fail: `<path d="M2.5 2.5l7 7M9.5 2.5l-7 7" ${S}/>`,
  star: `<path d="M6 1.3l1.5 3 3.3.5-2.4 2.3.6 3.3L6 8.8 3 10.4l.6-3.3L1.2 4.8l3.3-.5Z" ${S} stroke-width="1.1"/>`,
  "star-on": '<path d="M6 1.3l1.5 3 3.3.5-2.4 2.3.6 3.3L6 8.8 3 10.4l.6-3.3L1.2 4.8l3.3-.5Z" fill="currentColor"/>',
  enlarge: `<path d="M7.2 1.5h3.3v3.3M4.8 10.5H1.5V7.2M10.5 1.5 7 5M1.5 10.5 5 7" ${S}/>`,
  close: `<path d="M2.5 2.5l7 7M9.5 2.5l-7 7" ${S}/>`,
  chevron: `<path d="M2.5 4.5 6 8l3.5-3.5" ${S}/>`,
  back: `<path d="M7.5 2.5 4 6l3.5 3.5" ${S}/>`,
  search: `<circle cx="5.2" cy="5.2" r="3.2" ${S}/><path d="M7.7 7.7 10.5 10.5" ${S}/>`,
  play: '<path d="M3.2 1.8v8.4L10.2 6Z" fill="currentColor"/>',
  pause: '<path d="M3 2h2.2v8H3zM6.8 2H9v8H6.8z" fill="currentColor"/>',
  prev: '<path d="M2 2h1.6v8H2zM10.4 2v8L4.4 6Z" fill="currentColor"/>',
  next: '<path d="M8.4 2H10v8H8.4zM1.6 2v8l6-4Z" fill="currentColor"/>',
  "step-back": `<path d="M9.5 2.5v7L5 6Z" fill="currentColor"/><path d="M3 2.5v7" ${S}/>`,
  "step-fwd": `<path d="M2.5 2.5v7L7 6Z" fill="currentColor"/><path d="M9 2.5v7" ${S}/>`,
  restart: `<path d="M2.2 6a3.8 3.8 0 1 0 1.3-2.9" ${S}/><path d="M2 1.6v2.6h2.6" ${S}/>`,
  fullscreen: `<path d="M1.5 4.5v-3h3M7.5 1.5h3v3M10.5 7.5v3h-3M4.5 10.5h-3v-3" ${S}/>`,
  list: `<path d="M1.5 3h9M1.5 6h9M1.5 9h9" ${S}/>`,
  ring: `<circle cx="6" cy="6" r="4.2" ${S}/><circle cx="6" cy="6" r="1.2" fill="currentColor"/>`,
  link: `<path d="M5 7a2.2 2.2 0 0 0 3.1 0l1.6-1.6a2.2 2.2 0 0 0-3.1-3.1l-.6.6M7 5a2.2 2.2 0 0 0-3.1 0L2.3 6.6a2.2 2.2 0 0 0 3.1 3.1l.6-.6" ${S}/>`,
};

/** A glyph element. With `label` it is announced (`role="img"`, `aria-label`, tooltip);
 * without, it is decorative (`aria-hidden`). */
export function glyph(name: GlyphName, label?: string): SVGSVGElement {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 12 12");
  svg.setAttribute("width", "12");
  svg.setAttribute("height", "12");
  svg.setAttribute("class", `glyph glyph-${name}`);
  svg.innerHTML = PATHS[name];
  if (label) {
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", label);
    const title = document.createElementNS("http://www.w3.org/2000/svg", "title");
    title.textContent = label;
    svg.prepend(title);
  } else {
    svg.setAttribute("aria-hidden", "true");
  }
  return svg;
}
