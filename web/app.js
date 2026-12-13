"use strict";

const $ = (sel) => document.querySelector(sel);
const state = {
  mode: "song",         // "song" | "vibe"
  seeds: [],            // [{track_id, title, artists, main_artist}]
  ratings: {},          // track_id -> "up" | "down"
  shown: new Set(),     // track_ids already shown, for "refine"
  results: [],          // last results, for export
  activeIndex: -1,
  deepAvailable: false,
};
const SAVED_KEY = "soundmatch.liked";

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = body.detail;
    throw new Error(Array.isArray(d) ? d[0]?.msg : d || `Request failed (${res.status})`);
  }
  return body;
}

function setStatus(text, kind = "loading") {
  const el = $("#status");
  if (!text) { el.hidden = true; return; }
  el.hidden = false;
  el.className = "status" + (kind === "error" ? " error" : "");
  el.innerHTML = (kind === "loading" ? '<div class="spinner"></div>' : "") + `<span>${esc(text)}</span>`;
}

let toastTimer;
function toast(text) {
  const t = $("#toast");
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 2200);
}

/* ------------------------------------------------------------------ tabs */
function setMode(mode) {
  state.mode = mode;
  $("#tab-song").setAttribute("aria-selected", mode === "song");
  $("#tab-vibe").setAttribute("aria-selected", mode === "vibe");
  $("#pane-song").hidden = mode !== "song";
  $("#pane-vibe").hidden = mode !== "vibe";
  $("#other").hidden = mode !== "song";
  $("#new-artists").parentElement.hidden = mode !== "song";
  $("#deep-wrap").hidden = !state.deepAvailable || mode === "vibe";
  updateGo();
}
$("#tab-song").addEventListener("click", () => setMode("song"));
$("#tab-vibe").addEventListener("click", () => setMode("vibe"));
$("#vibe").addEventListener("input", updateGo);
$("#vibe").addEventListener("keydown", (e) => { if (e.key === "Enter" && !$("#go").disabled) go(); });
document.querySelectorAll("#examples button").forEach((b) => b.addEventListener("click", () => {
  $("#vibe").value = b.textContent;
  updateGo();
  go();
}));

function updateGo() {
  $("#go").disabled = state.mode === "song" ? state.seeds.length === 0 : $("#vibe").value.trim().length < 3;
  $("#go").textContent = state.mode === "song" ? "Find similar songs" : "Find songs with this vibe";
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

let searchSeq = 0;
async function runSearch() {
  const q = $("#q").value.trim();
  const list = $("#suggest");
  const seq = ++searchSeq;
  if (q.length < 2) { list.hidden = true; return; }
  let hits = [];
  try { hits = await api(`/api/search?q=${encodeURIComponent(q)}`); } catch { /* ignore */ }
  if (seq !== searchSeq) return;  // a newer search is under way
  renderSuggest(hits, null, q);
  // Songs outside the catalog (newer releases etc.) come from Deezer: slower,
  // so they are added below once they arrive.
  if (q.length < 3) return;
  let outside = [];
  try { outside = await api(`/api/search/outside?q=${encodeURIComponent(q)}&limit=${hits.length >= 5 ? 3 : 5}`); } catch { /* ignore */ }
  if (seq !== searchSeq) return;
  renderSuggest(hits, outside, q);
}

const normTitle = (t) => String(t).toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();

function renderSuggest(hits, outside, q) {
  const list = $("#suggest");
  // A slow answer for text that is no longer in the box (a song was picked,
  // or the box was cleared) must not reopen the list.
  if ($("#q").value.trim() !== q) return;
  state.activeIndex = -1;
  const catalogHtml = hits.map((h) => `<li data-id="${esc(h.track_id)}" role="option">
      <div><div class="s-title">${esc(h.title)}</div><div class="s-artist">${esc(h.artists)}</div></div>
      <div class="s-genre">${esc(h.genres.slice(0, 2).join(", "))}</div></li>`).join("");
  let html = catalogHtml;
  if (outside && outside.length) {
    const outsideHtml = `<li class="s-head">Not in the catalog yet: SoundMatch will listen to it (a few seconds)</li>` +
      outside.map((h) => `<li data-id="dz:${esc(h.deezer_id)}" role="option" class="outside">
      <div class="s-row">${h.cover ? `<img src="${esc(h.cover)}" alt="" loading="lazy">` : ""}
        <div><div class="s-title">${esc(h.title)}</div><div class="s-artist">${esc(h.artists)}</div></div></div>
      <div class="s-genre">listen</div></li>`).join("");
    // A hit song outside the catalog goes first, unless the catalog has a
    // well-known song whose title matches what was typed.
    const nq = normTitle(q);
    const strongCatalog = hits.some((h) => h.popularity >= 40 && normTitle(h.title).startsWith(nq));
    const outsideFirst = outside[0].popular && !strongCatalog;
    html = outsideFirst
      ? outsideHtml + (hits.length ? `<li class="s-head">In the catalog</li>` + catalogHtml : "")
      : catalogHtml + outsideHtml;
  } else if (!hits.length) {
    html = outside === null
      ? `<li class="empty">Searching more songs…</li>`
      : `<li class="empty">No match found. Try "Analyze its audio instead" below.</li>`;
  }
  list.innerHTML = html;
  list.hidden = false;
  list.querySelectorAll("li[data-id]").forEach((li) => li.addEventListener("click", () => {
    const id = li.dataset.id;
    if (id.startsWith("dz:")) {
      const h = outside.find((o) => `dz:${o.deezer_id}` === id);
      searchSeq++;
      $("#suggest").hidden = true;
      $("#q").value = "";
      analyzeOutside(h);
    } else {
      addSeed(hits.find((o) => o.track_id === id));
    }
  }));
}

function addSeed(song) {
  searchSeq++; // drop answers to searches still under way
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
  $("#q").placeholder = state.seeds.length ? "Add another song you love (optional)…" : "e.g. Blinding Lights, Smells Like Teen Spirit, Clair de Lune…";
  updateGo();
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
    same_language: $("#same-lang").checked,
    deep: state.deepAvailable && $("#deep").checked,
  };
}

/* ------------------------------------------------------- recommendations */
$("#go").addEventListener("click", () => go());
$("#refine").addEventListener("click", () => recommend(true));

function go() {
  if (state.mode === "vibe") vibeSearch();
  else recommend(false);
}

async function recommend(refine) {
  if (!state.seeds.length) return;
  if (!refine) { state.ratings = {}; state.shown = new Set(); }
  const liked = Object.keys(state.ratings).filter((k) => state.ratings[k] === "up");
  const disliked = Object.keys(state.ratings).filter((k) => state.ratings[k] === "down");
  const opts = options();
  setStatus(refine ? "Learning from your ratings…"
    : "Comparing against 78,000 songs…");
  try {
    const data = await api("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        seeds: state.seeds.map((s) => s.track_id), liked, disliked,
        exclude: refine ? [...state.shown] : [], ...opts,
      }),
    });
    setStatus(null);
    renderSeedView(data.seeds[0], data.seeds.slice(1));
    renderResults(data.results, "Songs you'll likely love");
    updateUrl({ seeds: state.seeds.map((s) => s.track_id).join(",") });
  } catch (err) {
    setStatus(err.message, "error");
  }
}

async function vibeSearch() {
  const text = $("#vibe").value.trim();
  state.ratings = {}; state.shown = new Set();
  setStatus("Understanding your description…");
  try {
    const data = await api("/api/vibe", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, ...options() }),
    });
    setStatus(null);
    renderVibeView(text, data.interpretation);
    renderResults(data.results, "Songs with this vibe");
    $("#refine").hidden = true;
    updateUrl({ vibe: text });
  } catch (err) {
    setStatus(err.message, "error");
  }
}

/* --------------------------------------------------------- audio analysis */
$("#by-name").addEventListener("submit", async (e) => {
  e.preventDefault();
  await analyze(() => api("/api/analyze/by-name", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title: $("#bn-title").value, artist: $("#bn-artist").value, ...options() }),
  }));
});
$("#upload").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData();
  fd.append("file", $("#file").files[0]);
  fd.append("count", $("#count").value);
  fd.append("deep_listen", options().deep);
  fd.append("artist", $("#up-artist").value.trim());
  await analyze(() => api("/api/analyze/upload", { method: "POST", body: fd }));
});

function analyzeOutside(h) {
  return analyze(() => api("/api/analyze/by-name", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ deezer_id: h.deezer_id, ...options() }),
  }), `Listening to “${h.title}”: rhythm, pitch, voice, timbre…`);
}

async function analyze(call, message) {
  setStatus(message || "Listening to the audio: rhythm, pitch, voice, timbre…");
  try {
    const data = await call();
    setStatus(null);
    // The analysed song is now a seed like any other: it can be blended with
    // more songs, refined with 👍/👎 and shared.
    const s = data.seed;
    if (state.seeds.length >= 5) state.seeds.pop();
    if (!state.seeds.some((x) => x.track_id === s.track_id)) {
      state.seeds.push({ track_id: s.track_id, title: s.title, artists: s.artists, main_artist: s.main_artist });
    }
    renderSeeds();
    if (state.seeds.length > 1) return recommend(false);
    state.ratings = {}; state.shown = new Set();
    renderSeedView(s, []);
    renderResults(data.results, "Songs you'll likely love");
    updateUrl({ seeds: s.track_id });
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
    ["Tempo", `${p.tempo} BPM`], ["Key", `${esc(p.key)} <span>(${esc(p.camelot)})</span>`], ["Meter", esc(p.time_signature)],
    ["Mood", esc(p.mood)], ["Voice", esc(p.voice)], ["Texture", esc(p.texture)], ["Loudness", `${p.loudness} dB`],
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
    <div class="bars">${Object.entries(p.bars).map(([k, v]) => bar(BAR_LABELS[k] || k, v)).join("")}</div>
    ${seed.analysis ? deepAnalysis(seed.analysis) : ""}`;
  fillCover(view.querySelector("[data-cover]"));
}

const bar = (label, v) => `
  <div class="bar"><div class="name"><span>${esc(label)}</span><span>${Math.round(v * 100)}</span></div>
  <div class="track"><div class="fill" style="width:${Math.round(v * 100)}%"></div></div></div>`;

function renderVibeView(text, interp) {
  const view = $("#seed-view");
  view.hidden = false;
  const facts = [["Genres", esc(interp.genres.join(", "))]];
  if (interp.tempo) facts.push(["Tempo", `~${interp.tempo} BPM`]);
  const bars = Object.entries(interp).filter(([k]) => BAR_LABELS[k]);
  view.innerHTML = `
    <h2>“${esc(text)}”</h2>
    <p class="hint" style="margin-bottom:14px">How SoundMatch understood it. Results are then ranked by how well their actual audio fits your words.</p>
    <div class="facts">${facts.map(([k, v]) => `<div class="fact"><span>${k}</span><b>${v}</b></div>`).join("")}</div>
    ${bars.length ? `<div class="bars">${bars.map(([k, v]) => bar(BAR_LABELS[k], v)).join("")}</div>` : ""}`;
}

function deepAnalysis(a) {
  const fmt = (v) => (v === null ? "–" : esc(v));
  return `<div class="deep">${Object.entries(a).map(([group, vals]) => `
    <div class="group"><h4>${esc(group)}</h4><dl>
      ${Object.entries(vals).filter(([, v]) => !Array.isArray(v)).map(([k, v]) => `<dt>${esc(k.replaceAll("_", " "))}</dt><dd>${fmt(v)}</dd>`).join("")}
    </dl>
    ${vals.energy_curve ? `<div class="hint">Energy across the clip</div><div class="curve">${vals.energy_curve.map((v) => `<i style="height:${Math.max(4, v * 100)}%"></i>`).join("")}</div>` : ""}
    </div>`).join("")}</div>`;
}

function renderResults(results, title) {
  state.results = results;
  $("#results-wrap").hidden = false;
  $("#results-title").textContent = title;
  results.forEach((r) => state.shown.add(r.track_id));
  $("#results").innerHTML = results.map(cardHtml).join("");
  $("#results").querySelectorAll(".card").forEach((card, i) => wireCard(card, results[i]));
  updateRefine();
  $("#results-wrap").scrollIntoView({ behavior: "smooth", block: "start" });
}

const BREAKDOWN_LABELS = { sound: "Sound", genre: "Genre", tempo: "Tempo", scene: "Language", deep: "Listening", fans: "Fans" };

function cardHtml(r) {
  const breakdown = Object.entries(BREAKDOWN_LABELS).filter(([k]) => r.breakdown[k] !== undefined);
  return `<article class="card" data-id="${esc(r.track_id)}">
    <div class="card-top">
      <div class="cover">${r.cover
        ? `<img src="${esc(r.cover)}" alt="" loading="lazy">`
        : `<div class="cover-ph" data-cover="${esc(r.title)}|${esc(r.main_artist)}"></div>`}
        <button class="play" aria-label="Play preview">▶</button></div>
      <div class="meta">
        <div class="title" title="${esc(r.title)}">${esc(r.title)}${r.explicit ? " 🅴" : ""}</div>
        <div class="artist">${esc(r.artists)}</div>
        <div class="artist">${esc(r.profile.tempo)} BPM · ${esc(r.profile.key)} · ${esc(r.profile.mood)}</div>
      </div>
      <div class="match">${Math.round(r.match)}%<small>match</small></div>
    </div>
    <div class="why">${r.why.map((w) => `<span>${esc(w)}</span>`).join("")}</div>
    <div class="breakdown">${breakdown.map(([k, label]) => `
      <div>${label}<div class="track"><div class="fill" style="width:${r.breakdown[k]}%"></div></div></div>`).join("")}</div>
    <div class="card-foot">
      <span class="foot-links">${esc(r.genres.slice(0, 2).join(", "))} ·
        <a class="spotify" href="https://open.spotify.com/track/${encodeURIComponent(r.track_id)}" target="_blank" rel="noopener">Spotify ↗</a></span>
      <div class="rate">
        <button class="more-like" title="Find songs like this one">More like this</button>
        <button data-r="up" aria-label="I like this">👍</button><button data-r="down" aria-label="Not for me">👎</button></div>
    </div>
  </article>`;
}

function wireCard(card, r) {
  card.querySelectorAll(".rate button[data-r]").forEach((b) => b.addEventListener("click", () => {
    const v = b.dataset.r;
    if (state.ratings[r.track_id] === v) delete state.ratings[r.track_id];
    else state.ratings[r.track_id] = v;
    const now = state.ratings[r.track_id];
    card.classList.toggle("liked", now === "up");
    card.classList.toggle("disliked", now === "down");
    card.querySelectorAll(".rate button[data-r]").forEach((x) => x.classList.toggle("on", now === x.dataset.r));
    if (now === "up") saveLiked(r); else removeLiked(r.track_id);
    updateRefine();
  }));
  card.querySelector(".more-like").addEventListener("click", () => {
    // Start a new search from this song.
    setMode("song");
    state.seeds = [{ track_id: r.track_id, title: r.title, artists: r.artists, main_artist: r.main_artist }];
    renderSeeds();
    window.scrollTo({ top: 0, behavior: "smooth" });
    recommend(false);
  });
  fillCover(card.querySelector("[data-cover]"));
  const play = card.querySelector(".play");
  play.addEventListener("click", async () => {
    // Preview links expire, so ask for a fresh one only when needed.
    if (!play.dataset.url) {
      const m = await api(`/api/preview/${encodeURIComponent(r.track_id)}`).catch(() => ({}));
      if (!m.preview) { play.disabled = true; toast("No preview available for this song"); return; }
      play.dataset.url = m.preview;
    }
    togglePlay(play, play.dataset.url);
  });
}

function updateRefine() {
  $("#refine").hidden = state.mode !== "song" || !state.seeds.length || Object.keys(state.ratings).length === 0;
}

/* ------------------------------------------------------ export and share */
const lineOf = (r) => `${r.title} — ${r.artists}`;

async function copy(text, done) {
  try { await navigator.clipboard.writeText(text); toast(done); } catch { prompt("Copy this:", text); }
}

$("#export").addEventListener("click", () =>
  copy(state.results.map((r, i) => `${i + 1}. ${lineOf(r)}  https://open.spotify.com/track/${r.track_id}`).join("\n"), "List copied"));
$("#share").addEventListener("click", () => copy(location.href, "Link copied"));
$("#csv").addEventListener("click", () => {
  const q = (s) => `"${String(s).replaceAll('"', '""')}"`;
  const rows = [["title", "artists", "match", "tempo", "key", "genres", "spotify_url"],
    ...state.results.map((r) => [r.title, r.artists, r.match, r.profile.tempo, r.profile.key,
      r.genres.join("; "), `https://open.spotify.com/track/${r.track_id}`])];
  const blob = new Blob([rows.map((row) => row.map(q).join(",")).join("\n")], { type: "text/csv" });
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "soundmatch-playlist.csv" });
  a.click();
  URL.revokeObjectURL(a.href);
});

function updateUrl(params) {
  const url = new URL(location.href);
  url.search = new URLSearchParams(params).toString();
  history.replaceState(null, "", url);
}

/* ---------------------------------------------------------- liked songs */
const loadSaved = () => { try { return JSON.parse(localStorage.getItem(SAVED_KEY)) || []; } catch { return []; } };
const storeSaved = (list) => { localStorage.setItem(SAVED_KEY, JSON.stringify(list.slice(0, 200))); renderSaved(); };

function saveLiked(r) {
  const list = loadSaved().filter((s) => s.track_id !== r.track_id);
  list.unshift({ track_id: r.track_id, title: r.title, artists: r.artists, main_artist: r.main_artist });
  storeSaved(list);
}
function removeLiked(id) { storeSaved(loadSaved().filter((s) => s.track_id !== id)); }

function renderSaved() {
  const list = loadSaved();
  $("#saved-wrap").hidden = list.length === 0;
  $("#saved").innerHTML = list.map((s) => `<li>${esc(s.title)} <span>— ${esc(s.artists)}</span>
      <a class="spotify" href="https://open.spotify.com/track/${encodeURIComponent(s.track_id)}" target="_blank" rel="noopener">Spotify ↗</a>
      <button data-id="${esc(s.track_id)}" aria-label="Remove">×</button></li>`).join("");
  $("#saved").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => removeLiked(b.dataset.id)));
}
$("#saved-copy").addEventListener("click", () => copy(loadSaved().map(lineOf).join("\n"), "List copied"));
$("#saved-clear").addEventListener("click", () => { if (confirm("Clear your liked songs?")) storeSaved([]); });
$("#saved-seed").addEventListener("click", () => {
  setMode("song");
  state.seeds = loadSaved().slice(0, 5);
  renderSeeds();
  recommend(false);
});

/* -------------------------------------------------------- covers & audio */
const mediaCache = new Map();
async function fillCover(ph) {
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
}

const player = $("#player");
let playingBtn = null;
function togglePlay(btn, url) {
  if (playingBtn === btn && !player.paused) { player.pause(); return; }
  resetPlayBtn();
  player.src = url;
  player.play();
  playingBtn = btn;
  btn.textContent = "❚❚";
  btn.classList.add("playing");
}
function resetPlayBtn() { if (playingBtn) { playingBtn.textContent = "▶"; playingBtn.classList.remove("playing"); } }
player.addEventListener("pause", resetPlayBtn);
player.addEventListener("ended", resetPlayBtn);

/* ------------------------------------------------------------------ start */
async function start() {
  renderSaved();
  try {
    const a = await api("/api/about");
    $("#about").textContent = `${a.catalog_size.toLocaleString()} songs · ${a.genres} genres`;
    state.deepAvailable = a.deep_listening;
  } catch { /* keep defaults */ }
  if (!state.deepAvailable) $("#tab-vibe").hidden = true;
  setMode("song");

  // Restore a shared link: ?seeds=id1,id2 or ?vibe=text
  const params = new URLSearchParams(location.search);
  if (params.get("vibe") && state.deepAvailable) {
    setMode("vibe");
    $("#vibe").value = params.get("vibe");
    updateGo();
    vibeSearch();
  } else if (params.get("deezer") && /^\d+$/.test(params.get("deezer"))) {
    // From the Identify page: a song outside the catalog.
    analyzeOutside({ deezer_id: Number(params.get("deezer")), title: params.get("title") || "this song" });
  } else if (params.get("seeds")) {
    const ids = params.get("seeds").split(",").slice(0, 5);
    const songs = await Promise.all(ids.map((id) => api(`/api/track/${encodeURIComponent(id)}`).catch(() => null)));
    state.seeds = songs.filter(Boolean);
    renderSeeds();
    if (state.seeds.length) recommend(false);
  }
}
start();
