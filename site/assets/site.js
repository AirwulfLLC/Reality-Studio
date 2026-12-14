"use strict";
// Scroll effects, the video slots, the compare slider and the latest release.
// Everything shows at once, without motion, for people who ask for reduced motion.

const still = matchMedia("(prefers-reduced-motion: reduce)").matches && !location.search.includes("motion");
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
document.documentElement.classList.remove("no-js");
document.documentElement.classList.toggle("still", still);

/** How far the page has scrolled through a pinned section: 0 at its top, 1 when it lets go. */
function progress(section) {
  const r = section.getBoundingClientRect();
  return clamp(-r.top / Math.max(1, r.height - innerHeight));
}

/* ---------- video slots: the film when it is there, else the poster, else the frame waiting for it ---------- */

async function slot(fig) {
  const src = fig.dataset.video, name = src.split("/").pop();
  let there = false;
  try { there = (await fetch(src, { method: "HEAD" })).ok; } catch { /* offline: show the poster */ }
  if (there) {
    const v = document.createElement("video");
    Object.assign(v, { src, muted: true, loop: true, playsInline: true, preload: "metadata" });
    if (fig.dataset.poster) v.poster = fig.dataset.poster;
    v.setAttribute("aria-label", fig.dataset.about || "");
    fig.append(v);
    if (!still && fig.classList.contains("on")) v.play().catch(() => {});
    return;
  }
  if (fig.dataset.poster) {
    const img = new Image();
    Object.assign(img, { src: fig.dataset.poster, alt: fig.dataset.about || "", decoding: "async" });
    fig.append(img);
    fig.insertAdjacentHTML("beforeend", `<span class="tag">Video slot: ${name}</span>`);
  } else {
    fig.insertAdjacentHTML("beforeend", `<div class="waiting"><b>Video slot: ${name}</b><span></span></div>`);
    fig.querySelector(".waiting span").textContent = fig.dataset.about || "";
  }
}
document.querySelectorAll(".slot[data-video]").forEach(slot);
// The hero film plays only while seen; the step films follow the chapter being read.
new IntersectionObserver(es => es.forEach(e => {
  const v = e.target.querySelector("video");
  if (v && !still) e.isIntersecting ? v.play().catch(() => {}) : v.pause();
}), { threshold: 0.2 }).observe(document.querySelector("[data-hero-film]"));

/* ---------- the statement: one word at a time ---------- */

const words = document.querySelector("[data-words]");
if (words) {
  const blue = /^(graphics|card\.|Any|brand\.|minutes,)$/;
  words.innerHTML = words.textContent.trim().split(/\s+/)
    .map(w => `<span class="w${blue.test(w) ? " blue" : ""}">${w}</span>`).join(" ");
}
const wordEls = words ? [...words.querySelectorAll(".w")] : [];

/* ---------- the steps: the chapter being read decides which film shows ---------- */

const chapters = [...document.querySelectorAll("[data-chapter]")];
const frames = [...document.querySelectorAll("[data-frame]")];
let shown = -1;
function chapterAt() {
  let best = 0, dist = Infinity;
  chapters.forEach((c, k) => {
    const r = c.getBoundingClientRect(), d = Math.abs(r.top + r.height / 2 - innerHeight / 2);
    if (d < dist) { dist = d; best = k; }
  });
  if (best === shown) return;
  shown = best;
  chapters.forEach((c, k) => c.classList.toggle("on", k === best));
  frames.forEach((f, k) => {
    f.classList.toggle("on", k === best);
    const v = f.querySelector("video");
    if (!v || still) return;
    if (k === best) v.play().catch(() => {}); else v.pause();
  });
}

/* ---------- the scroll loop ---------- */

const hero = document.querySelector(".hero"), copy = document.querySelector("[data-hero-copy]");
const film = document.querySelector("[data-hero-film]"), statement = document.querySelector(".statement");
let ticking = false;
function onScroll() {
  ticking = false;
  if (!still) {
    const p = progress(hero);
    copy.style.setProperty("--p", clamp(p * 1.4).toFixed(4));
    film.style.setProperty("--q", clamp(p * 1.9).toFixed(4));
    const lit = Math.round(progress(statement) * 1.15 * wordEls.length);
    wordEls.forEach((w, k) => w.classList.toggle("on", k < lit));
  }
  chapterAt();
}
addEventListener("scroll", () => { if (!ticking) { ticking = true; requestAnimationFrame(onScroll); } }, { passive: true });
addEventListener("resize", onScroll);
onScroll();

/* ---------- reveals, and numbers that count up ---------- */

function count(b) {
  if (still) return;
  const to = parseFloat(b.dataset.count), decimals = +(b.dataset.decimals || 0), unit = b.dataset.unit || "";
  const start = performance.now();
  const step = now => {
    const t = clamp((now - start) / 1400), e = 1 - (1 - t) ** 3;
    const v = to * e;
    b.textContent = "time" in b.dataset ? `${Math.floor(v / 60)} min ${Math.floor(v % 60)} s` : v.toFixed(decimals) + unit;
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

/* ---------- compare ---------- */

const compare = document.getElementById("compare");
if (compare) {
  const input = compare.querySelector("input");
  input.addEventListener("input", () => compare.style.setProperty("--cut", `${input.value}%`));
}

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
    const size = setup ? `, ${Math.round(setup.size / 1048576)} MB` : "";
    document.querySelectorAll("[data-release]").forEach(p =>
      (p.textContent = `Free. Version ${version}, released ${date}${size}. Windows 10 and 11.`));
  } catch { /* the links still lead to the releases page */ }
})();
