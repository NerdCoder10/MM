"use strict";

const $ = (sel) => document.querySelector(sel);
const state = {
  seeds: [],            // [{track_id, title, artists}]
  ratings: {},          // track_id -> "up" | "down"
  shown: new Set(),     // track_ids already shown, for "refine"
  activeIndex: -1,
};

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail?.[0]?.msg || body.detail || `Request failed (${res.status})`);
  return body;
}

function setStatus(text, kind = "loading") {
  const el = $("#status");
  if (!text) { el.hidden = true; return; }
  el.hidden = false;
  el.className = "status" + (kind === "error" ? " error" : "");
  el.innerHTML = (kind === "loading" ? '<div class="spinner"></div>' : "") + `<span>${esc(text)}</span>`;
}

/* ------------------------------------------------------------- search box */
let searchTimer;
$("#q").addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(runSearch, 180);
});
$("#q").addEventListener("keydown", (e) => {
  const items = [...document.querySelectorAll("#suggest li[data-id]")];
  if (!items.length) return;
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    state.activeIndex = (state.activeIndex + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
    items.forEach((li, i) => li.setAttribute("aria-selected", i === state.activeIndex));
  } else if (e.key === "Enter") {
    e.preventDefault();
    (items[state.activeIndex] || items[0]).click();
  } else if (e.key === "Escape") {
    $("#suggest").hidden = true;
  }
});
document.addEventListener("click", (e) => { if (!e.target.closest(".search-wrap")) $("#suggest").hidden = true; });

async function runSearch() {
  const q = $("#q").value.trim();
  const list = $("#suggest");
  if (q.length < 2) { list.hidden = true; return; }
  let hits = [];
  try { hits = await api(`/api/search?q=${encodeURIComponent(q)}`); } catch { /* ignore */ }
  state.activeIndex = -1;
  list.innerHTML = hits.length
    ? hits.map((h) => `<li data-id="${esc(h.track_id)}" role="option">
        <div><div class="s-title">${esc(h.title)}</div><div class="s-artist">${esc(h.artists)}</div></div>
        <div class="s-genre">${esc(h.genres.slice(0, 2).join(", "))}</div></li>`).join("")
    : `<li class="empty">No match in the catalog. Use "Analyze its audio instead" below.</li>`;
  list.hidden = false;
  list.querySelectorAll("li[data-id]").forEach((li, i) => li.addEventListener("click", () => addSeed(hits[i])));
}

function addSeed(song) {
  $("#suggest").hidden = true;
  $("#q").value = "";
  if (state.seeds.some((s) => s.track_id === song.track_id) || state.seeds.length >= 5) return;
  state.seeds.push(song);
  renderSeeds();
}

function renderSeeds() {
  $("#seeds").innerHTML = state.seeds.map((s, i) =>
    `<span class="chip">${esc(s.title)} <span style="color:var(--muted)">· ${esc(s.main_artist || s.artists)}</span>
     <button aria-label="Remove" data-i="${i}">×</button></span>`).join("");
  $("#seeds").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
    state.seeds.splice(+b.dataset.i, 1);
    renderSeeds();
  }));
  $("#go").disabled = state.seeds.length === 0;
  $("#q").placeholder = state.seeds.length ? "Add another song you love (optional)…" : "e.g. Blinding Lights, Smells Like Teen Spirit, Clair de Lune…";
}

/* --------------------------------------------------------------- controls */
const varietyName = (v) => v < 15 ? "Closest matches" : v < 45 ? "Balanced" : v < 75 ? "Varied" : "Adventurous";
$("#count").addEventListener("input", (e) => { $("#count-out").textContent = e.target.value; });
$("#variety").addEventListener("input", (e) => { $("#variety-out").textContent = varietyName(+e.target.value); });

function options() {
  return {
    count: +$("#count").value,
    diversity: +$("#variety").value / 100,
    popularity: $("#pop").value,
    include_seed_artist: !$("#new-artists").checked,
    allow_explicit: !$("#clean").checked,
  };
}

/* ------------------------------------------------------- recommendations */
$("#go").addEventListener("click", () => recommend(false));
$("#refine").addEventListener("click", () => recommend(true));

async function recommend(refine) {
  if (!state.seeds.length) return;
  if (!refine) { state.ratings = {}; state.shown = new Set(); }
  const liked = Object.keys(state.ratings).filter((k) => state.ratings[k] === "up");
  const disliked = Object.keys(state.ratings).filter((k) => state.ratings[k] === "down");
  setStatus(refine ? "Learning from your ratings…" : "Comparing against 78,000 songs…");
  try {
    const data = await api("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        seeds: state.seeds.map((s) => s.track_id), liked, disliked,
        exclude: refine ? [...state.shown] : [], ...options(),
      }),
    });
    setStatus(null);
    renderSeedView(data.seeds[0], data.seeds.length > 1 ? data.seeds.slice(1) : []);
    renderResults(data.results, refine ? liked : []);
  } catch (err) {
    setStatus(err.message, "error");
  }
}

/* --------------------------------------------------------- audio analysis */
$("#by-name").addEventListener("submit", async (e) => {
  e.preventDefault();
  await analyze(() => api("/api/analyze/by-name", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title: $("#bn-title").value, artist: $("#bn-artist").value, count: +$("#count").value }),
  }));
});
$("#upload").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData();
  fd.append("file", $("#file").files[0]);
  fd.append("count", $("#count").value);
  await analyze(() => api("/api/analyze/upload", { method: "POST", body: fd }));
});

async function analyze(call) {
  setStatus("Listening to the audio: rhythm, pitch, voice, timbre… (10–30 s)");
  try {
    const data = await call();
    setStatus(null);
    state.ratings = {}; state.shown = new Set();
    renderSeedView(data.seed, []);
    renderResults(data.results, []);
    $("#refine").hidden = true;
  } catch (err) {
    setStatus(err.message, "error");
  }
}

/* ------------------------------------------------------------- rendering */
const BAR_LABELS = {
  energy: "Energy", danceability: "Danceability", valence: "Happiness (valence)",
  acousticness: "Acoustic", instrumentalness: "Instrumental", speechiness: "Spoken / rap", liveness: "Live feel",
};

function renderSeedView(seed, extra) {
  const p = seed.profile;
  const view = $("#seed-view");
  view.hidden = false;
  const facts = [
    ["Tempo", `${p.tempo} BPM`], ["Key", `${p.key} <span>(${esc(p.camelot)})</span>`], ["Meter", p.time_signature],
    ["Mood", p.mood], ["Voice", p.voice], ["Texture", p.texture], ["Loudness", `${p.loudness} dB`],
  ];
  view.innerHTML = `
    <div class="seed-head">
      ${seed.cover ? `<img src="${esc(seed.cover)}" alt="">` : `<div class="cover-ph" data-cover="${esc(seed.title)}|${esc(seed.main_artist || "")}"></div>`}
      <div>
        <h2>${esc(seed.title)}</h2>
        <div style="color:var(--muted)">${esc(seed.artists)} · ${esc((seed.genres || []).join(", "))}</div>
        ${extra.length ? `<div class="hint">Blended with: ${extra.map((s) => esc(s.title)).join(", ")}</div>` : ""}
        ${seed.estimate_method ? `<div class="hint">Analysed from the audio itself (${seed.estimate_method === "calibrated" ? "calibrated model" : "estimated"})</div>` : ""}
      </div>
    </div>
    <div class="facts">${facts.map(([k, v]) => `<div class="fact"><span>${k}</span><b>${v}</b></div>`).join("")}</div>
    <div class="bars">${Object.entries(p.bars).map(([k, v]) => `
      <div class="bar"><div class="name"><span>${BAR_LABELS[k] || k}</span><span>${Math.round(v * 100)}</span></div>
      <div class="track"><div class="fill" style="width:${Math.round(v * 100)}%"></div></div></div>`).join("")}
    </div>
    ${seed.analysis ? deepAnalysis(seed.analysis) : ""}`;
  fillCover(view.querySelector("[data-cover]"));
}

function deepAnalysis(a) {
  const fmt = (v) => Array.isArray(v) ? "" : (v === null ? "–" : esc(v));
  return `<div class="deep">${Object.entries(a).map(([group, vals]) => `
    <div class="group"><h4>${esc(group)}</h4><dl>
      ${Object.entries(vals).filter(([, v]) => !Array.isArray(v)).map(([k, v]) => `<dt>${esc(k.replaceAll("_", " "))}</dt><dd>${fmt(v)}</dd>`).join("")}
    </dl>
    ${vals.energy_curve ? `<div class="hint">Energy across the clip</div><div class="curve">${vals.energy_curve.map((v) => `<i style="height:${Math.max(4, v * 100)}%"></i>`).join("")}</div>` : ""}
    </div>`).join("")}</div>`;
}

function renderResults(results, keepLiked) {
  $("#results-wrap").hidden = false;
  results.forEach((r) => state.shown.add(r.track_id));
  // Ratings on songs no longer shown are kept: they still steer the next refine.
  $("#results").innerHTML = results.map(cardHtml).join("");
  $("#results").querySelectorAll(".card").forEach((card, i) => wireCard(card, results[i]));
  updateRefine();
  $("#results-wrap").scrollIntoView({ behavior: "smooth", block: "start" });
}

const BREAKDOWN_LABELS = { sound: "Sound", genre: "Genre", tempo: "Tempo", scene: "Language/scene" };

function cardHtml(r) {
  return `<article class="card" data-id="${esc(r.track_id)}">
    <div class="card-top">
      <div class="cover"><div class="cover-ph" data-cover="${esc(r.title)}|${esc(r.main_artist)}"></div>
        <button class="play" disabled aria-label="Play preview">▶</button></div>
      <div class="meta">
        <div class="title" title="${esc(r.title)}">${esc(r.title)}${r.explicit ? " 🅴" : ""}</div>
        <div class="artist">${esc(r.artists)}</div>
        <div class="artist">${esc(r.profile.tempo)} BPM · ${esc(r.profile.key)} · ${esc(r.profile.mood)}</div>
      </div>
      <div class="match">${Math.round(r.match)}%<small>match</small></div>
    </div>
    <div class="why">${r.why.map((w) => `<span>${esc(w)}</span>`).join("")}</div>
    <div class="breakdown">${Object.entries(BREAKDOWN_LABELS).map(([k, label]) => `
      <div>${label}<div class="track"><div class="fill" style="width:${r.breakdown[k]}%"></div></div></div>`).join("")}</div>
    <div class="card-foot"><span>${esc(r.genres.slice(0, 3).join(", "))}</span>
      <div class="rate"><button data-r="up" aria-label="I like this">👍</button><button data-r="down" aria-label="Not for me">👎</button></div>
    </div>
  </article>`;
}

function wireCard(card, r) {
  card.querySelectorAll(".rate button").forEach((b) => b.addEventListener("click", () => {
    const v = b.dataset.r;
    state.ratings[r.track_id] = state.ratings[r.track_id] === v ? undefined : v;
    if (!state.ratings[r.track_id]) delete state.ratings[r.track_id];
    card.classList.toggle("liked", state.ratings[r.track_id] === "up");
    card.classList.toggle("disliked", state.ratings[r.track_id] === "down");
    card.querySelectorAll(".rate button").forEach((x) => x.classList.toggle("on", state.ratings[r.track_id] === x.dataset.r));
    updateRefine();
  }));
  fillCover(card.querySelector("[data-cover]"), card.querySelector(".play"));
}

function updateRefine() {
  $("#refine").hidden = !state.seeds.length || Object.keys(state.ratings).length === 0;
}

/* -------------------------------------------------------- covers & audio */
const mediaCache = new Map();
async function fillCover(ph, playBtn) {
  if (!ph) return;
  const [title, artist] = ph.dataset.cover.split("|");
  const key = ph.dataset.cover;
  if (!mediaCache.has(key)) {
    mediaCache.set(key, api(`/api/media?title=${encodeURIComponent(title)}&artist=${encodeURIComponent(artist)}`).catch(() => ({})));
  }
  const m = await mediaCache.get(key);
  if (m.cover) {
    const img = new Image();
    img.src = m.cover; img.alt = ""; img.loading = "lazy";
    ph.replaceWith(img);
  }
  if (playBtn && m.preview) {
    playBtn.disabled = false;
    playBtn.addEventListener("click", () => togglePlay(playBtn, m.preview));
  }
}

const player = $("#player");
let playingBtn = null;
function togglePlay(btn, url) {
  if (playingBtn === btn && !player.paused) {
    player.pause();
    return;
  }
  if (playingBtn) { playingBtn.textContent = "▶"; playingBtn.classList.remove("playing"); }
  player.src = url;
  player.play();
  playingBtn = btn;
  btn.textContent = "❚❚";
  btn.classList.add("playing");
}
player.addEventListener("pause", () => { if (playingBtn) { playingBtn.textContent = "▶"; playingBtn.classList.remove("playing"); } });
player.addEventListener("ended", () => { if (playingBtn) { playingBtn.textContent = "▶"; playingBtn.classList.remove("playing"); } });

/* ------------------------------------------------------------------ about */
api("/api/about").then((a) => {
  $("#about").textContent = `${a.catalog_size.toLocaleString()} songs · ${a.genres} genres`;
}).catch(() => {});
