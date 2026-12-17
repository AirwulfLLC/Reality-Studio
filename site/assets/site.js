"use strict";
// Scroll effects, the films (scrolling plays them; on phones and tablets they play by themselves), the compare slider and the latest release.
// Everyone gets the motion; people whose system asks for less also get a button that stops it.

const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
let stopped = false;
try { stopped = localStorage.getItem("motion") === "off"; } catch { /* storage is blocked: motion it is */ }
const still = calm && stopped;
if (calm) {
  const b = document.createElement("button");
  b.className = "motion";
  b.textContent = still ? "Play animations" : "Stop animations";
  b.addEventListener("click", () => {
    try { localStorage.setItem("motion", still ? "on" : "off"); } catch { return; }
    location.reload();
  });
  document.body.append(b);
}
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
document.documentElement.classList.remove("no-js");
document.documentElement.classList.toggle("still", still);

/** How far the page has scrolled through a pinned section: 0 at its top, 1 when it lets go. */
function progress(section) {
  const r = section.getBoundingClientRect();
  return clamp(-r.top / Math.max(1, r.height - innerHeight));
}

/* ---------- films: short clips without sound that the scroll moves back and forth ---------- */
// Encoded with a key frame every 12 so that any moment shows at once; fetched whole, one after
// the other in page order as soon as the page has loaded.

const flow = matchMedia("(max-aspect-ratio: 1/1), (hover: none) and (pointer: coarse)").matches && !still;
const small = flow || innerWidth < 700 ? "-small" : "";
document.documentElement.classList.toggle("flow", flow);
const frozen = still || navigator.connection?.saveData === true;

class Film {
  constructor(fig) {
    this.version = small ? 6 : fig.dataset.film === "photo" ? 5 : 4;
    this.fig = fig;
    this.at = this.to = 0;
    this.base = `/assets/video/${fig.dataset.film}`;
    this.poster = new Image();
    Object.assign(this.poster, { alt: "", decoding: "async" });
    fig.append(this.poster);
    this.show(frozen ? "last" : "first");
  }
  show(which) { this.poster.src = `${this.base}-${which}${small}.webp?v=${this.version}`; }
  async load() {
    try {
      const answer = await fetch(`${this.base}${small}.mp4?v=${this.version}`);
      if (!answer.ok) throw new Error(answer.status);
      const v = document.createElement("video");
      Object.assign(v, { muted: true, playsInline: true, preload: "auto", src: URL.createObjectURL(await answer.blob()) });
      v.setAttribute("aria-hidden", "true");
      v.addEventListener("loadeddata", () => {
        this.video = v;
        this.fig.append(v);
        if (flow) return this.control();
        v.play().then(() => v.pause()).catch(() => {});  // Safari draws no frame before a first play.
        this.at = this.to;
        this.seek();
      }, { once: true });
      if (!flow) v.addEventListener("seeked", () => this.seek());
    } catch { this.show("last"); }
  }
  /** Phones and tablets: plays while it is in view, rests on its last frame, then starts again. */
  control() {
    const v = this.video, row = document.createElement("div"), button = document.createElement("button"), line = document.createElement("span");
    row.className = "playing";
    button.type = "button";
    row.append(line, button);
    this.fig.after(row);
    let seen = false, held = false, rest = 0;
    const draw = () => {
      const part = v.currentTime / v.duration || 0;
      line.style.setProperty("--at", part.toFixed(4));
      this.onpart?.(part);
      if (!v.paused) requestAnimationFrame(draw);
    };
    const label = () => {
      button.setAttribute("aria-label", held ? "Play the film" : "Pause the film");
      button.innerHTML = held ? '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 1l11 7-11 7z"/></svg>'
        : '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 1h3.5v14H3zM9.5 1H13v14H9.5z"/></svg>';
    };
    const run = () => {
      clearTimeout(rest);
      if (!seen || held) return v.pause();
      if (v.ended) rest = setTimeout(() => { v.currentTime = 0; run(); }, 1800);
      else v.play().catch(e => { if (e.name === "NotAllowedError") { held = true; label(); } });  // Low power mode: a tap plays it.
    };
    v.playbackRate = v.defaultPlaybackRate = 0.8;
    v.addEventListener("play", draw);
    v.addEventListener("ended", run);
    button.addEventListener("click", () => { held = !held; label(); run(); });
    label();
    draw();
    new IntersectionObserver(es => { seen = es.at(-1).isIntersecting; run(); }, { threshold: 0.6 }).observe(this.fig);
  }
  /** Where the film should be, 0 to 1. */
  go(part) {
    this.to = part;
    if (this.video && !this.running) { this.running = true; requestAnimationFrame(() => this.step()); }
  }
  step() {
    const left = this.to - this.at;
    this.at = Math.abs(left) < 5e-4 ? this.to : this.at + left * 0.18;
    this.seek();
    if (this.at === this.to) this.running = false; else requestAnimationFrame(() => this.step());
  }
  /** One seek at a time: the next starts when the last is on screen. */
  seek() {
    const v = this.video, time = this.at * (v.duration - 0.04);
    if (!v.seeking && Math.abs(v.currentTime - time) > 0.016) v.currentTime = time;
  }
}
const heroFilm = new Film(document.querySelector("[data-hero-film]"));
const scenes = [...document.querySelectorAll("[data-scene]")].map(el => ({
  el, film: new Film(el.querySelector("[data-film]")),
  captions: [...el.querySelectorAll(".captions li")].map(li => ({ li, from: +li.dataset.from, to: +li.dataset.to })),
}));

async function loadFilms() {
  for (const film of [heroFilm, ...scenes.map(s => s.film)]) await film.load();
}
if (!frozen) {
  if (document.readyState === "complete") loadFilms();
  else addEventListener("load", loadFilms, { once: true });
}

if (flow) for (const { film, captions } of scenes) {
  film.onpart = part => {
    for (const { li, from, to } of captions) li.classList.toggle("on", part >= from && (part < to || to === 1));
  };
  film.onpart(0);
}

/* ---------- the statement: one word at a time ---------- */

const words = document.querySelector("[data-words]");
if (words) {
  const blue = /^(digital|twin|Any|brand\.|minutes,)$/;
  words.innerHTML = words.textContent.trim().split(/\s+/)
    .map(w => `<span class="w${blue.test(w) ? " blue" : ""}">${w}</span>`).join(" ");
}
const wordEls = words ? [...words.querySelectorAll(".w")] : [];

/* ---------- compare: the line follows the scroll until someone takes it ---------- */

const compare = document.getElementById("compare"), cut = compare.querySelector("input");
let taken = false;
cut.addEventListener("input", () => { taken = true; compare.style.setProperty("--cut", `${cut.value}%`); });
function sweep() {
  if (taken) return;
  const r = compare.getBoundingClientRect(), p = clamp((innerHeight - r.top) / (innerHeight + r.height));
  cut.value = 100 * clamp(1.35 - 1.7 * p, 0.08, 0.92);
  compare.style.setProperty("--cut", `${cut.value}%`);
}

/* ---------- the scroll loop ---------- */

const hero = document.querySelector(".hero"), copy = document.querySelector("[data-hero-copy]");
const statement = document.querySelector(".statement");
let ticking = false;
function onScroll() {
  ticking = false;
  if (flow) {
    const r = statement.getBoundingClientRect(), p = clamp((innerHeight * 0.75 - r.top) / (r.height + innerHeight * 0.15));
    wordEls.forEach((w, k) => w.classList.toggle("on", k < Math.round(p * wordEls.length)));
    sweep();
  } else if (!still) {
    const p = progress(hero);
    copy.style.setProperty("--p", clamp(p * 1.4).toFixed(4));
    heroFilm.fig.style.setProperty("--q", clamp(p * 2.2).toFixed(4));
    const lit = Math.round(progress(statement) * 1.15 * wordEls.length);
    wordEls.forEach((w, k) => w.classList.toggle("on", k < lit));
    heroFilm.go(clamp((p - 0.08) / 0.9));
    for (const { el, film, captions } of scenes) {
      const part = clamp((progress(el) - 0.03) / 0.94);
      film.go(part);
      for (const { li, from, to } of captions) li.classList.toggle("on", part >= from && (part < to || to === 1));
    }
    sweep();
  }
}
addEventListener("scroll", () => { if (!ticking) { ticking = true; requestAnimationFrame(onScroll); } }, { passive: true });
addEventListener("resize", onScroll);
onScroll();

/* ---------- reveals, and numbers that count up ---------- */

function count(b) {
  if (still) return;
  const to = parseFloat(b.dataset.count);
  const start = performance.now();
  const step = now => {
    const t = clamp((now - start) / 1400), e = 1 - (1 - t) ** 3;
    const v = to * e;
    b.textContent = v.toFixed(0);
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
const reveal = new IntersectionObserver(es => es.forEach(e => {
  if (!e.isIntersecting) return;
  e.target.classList.add("seen");
  e.target.querySelectorAll("[data-count]").forEach(count);
  reveal.unobserve(e.target);
}), { threshold: 0.2, rootMargin: "0px 0px -8% 0px" });
document.querySelectorAll("[data-reveal]").forEach(el => reveal.observe(el));

/* ---------- the latest release ---------- */

(async () => {
  try {
    const answer = await fetch("https://api.github.com/repos/MiroRavaProj/Aertak-Reality-Studio/releases/latest",
      { headers: { Accept: "application/vnd.github+json" } });
    if (!answer.ok) return;
    const found = await answer.json();
    const setup = (found.assets || []).find(a => /Setup.*\.exe$/i.test(a.name));
    const date = new Date(found.published_at).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
    const version = String(found.tag_name || "").replace(/^v/, "");
    if (setup) document.querySelectorAll("[data-installer]").forEach(a => (a.href = setup.browser_download_url));
    const mac = (found.assets || []).find(a => /-macos-arm64\.dmg$/i.test(a.name));
    if (mac) document.querySelectorAll("[data-mac]").forEach(a => (a.href = mac.browser_download_url));
    document.querySelectorAll("[data-release]").forEach(p =>
      (p.textContent = `Free. Version ${version}, released ${date}. Windows 10 and 11; Macs with an Apple chip and macOS 26 or later.`));
  } catch { /* the links still lead to the releases page */ }
})();
