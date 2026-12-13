"use strict";
const $ = (s) => document.querySelector(s);
const MAX_SECONDS = 15;
const QUICK_CHECKS = [4, 7, 10]; // seconds at which to try an early match

async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = `Something went wrong (${res.status}).`;
    try { msg = (await res.json()).detail || msg; } catch { /* not json */ }
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return res.json();
}

function setStatus(text, isError = false) {
  const el = $("#id-status");
  el.hidden = !text;
  el.textContent = text || "";
  el.classList.toggle("error", isError);
}

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

/* --------------------------------------------------------- recording */
let recorder = null, stopTimer = null, audioCtx = null, rafId = null, micStream = null;

function releaseMic() {
  micStream?.getTracks().forEach((t) => t.stop());
  micStream = null;
}

async function startListening() {
  if (!navigator.mediaDevices?.getUserMedia) {
    setStatus("This browser can't record audio. Upload a recording instead.", true);
    return;
  }
  let stream = micStream?.active ? micStream : null;
  if (!stream) try {
    // Turn off the browser's own voice processing: it is built for calls and
    // would treat music as noise.
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  } catch {
    setStatus("Microphone access was refused. Allow it in the browser, or upload a recording.", true);
    if (autoOn) stopAuto();
    return;
  }
  micStream = stream;
  const chunks = [];
  const type = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/mp4"].find((t) => MediaRecorder.isTypeSupported?.(t));
  recorder = new MediaRecorder(stream, type ? { mimeType: type } : undefined);
  recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  recorder.onstop = () => {
    if (!autoOn) releaseMic(); // auto mode keeps the microphone open between checks
    cancelAnimationFrame(rafId);
    audioCtx?.close();
    $("#level").style.width = "0";
    setListening(false);
    const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
    const name = "recording." + (blob.type.includes("mp4") ? "m4a" : blob.type.includes("ogg") ? "ogg" : "webm");
    identify(blob, name).then(autoNext);
  };
  recorder.start(500);
  setListening(true);
  showLevel(stream);
  const started = Date.now();
  const checks = [...QUICK_CHECKS];
  let checking = false;
  stopTimer = setInterval(() => {
    const elapsed = (Date.now() - started) / 1000;
    const left = MAX_SECONDS - Math.floor(elapsed);
    $(".listen-label").textContent = `Listening… ${left}s`;
    if (left <= 0) return stopListening();
    // Shazam-style: try what has been heard so far, stop once it's certain.
    if (!checking && checks.length && elapsed >= checks[0]) {
      checks.shift();
      checking = true;
      quickCheck(new Blob(chunks, { type: recorder.mimeType || "audio/webm" }))
        .then((sure) => { if (sure && recorder?.state === "recording") stopListening(); })
        .finally(() => { checking = false; });
    }
  }, 250);
}

async function quickCheck(blob) {
  const fd = new FormData();
  fd.append("file", blob, "partial.webm");
  try {
    const res = await fetch("/api/identify/quick", { method: "POST", body: fd });
    return res.ok && (await res.json()).sure;
  } catch {
    return false; // keep listening
  }
}

function stopListening() {
  clearInterval(stopTimer);
  if (recorder && recorder.state !== "inactive") recorder.stop();
}

function setListening(on) {
  $("#listen").classList.toggle("on", on);
  $(".listen-label").textContent = on ? `Listening… ${MAX_SECONDS}s` : "Tap to listen";
  if (on) setStatus(null);
}

function showLevel(stream) {
  try {
    audioCtx = new AudioContext();
    const an = audioCtx.createAnalyser();
    an.fftSize = 1024;
    audioCtx.createMediaStreamSource(stream).connect(an);
    const buf = new Float32Array(an.fftSize);
    const tick = () => {
      an.getFloatTimeDomainData(buf);
      const rms = Math.sqrt(buf.reduce((a, x) => a + x * x, 0) / buf.length);
      $("#level").style.width = `${Math.min(100, rms * 400)}%`;
      rafId = requestAnimationFrame(tick);
    };
    tick();
  } catch { /* level meter is optional */ }
}

$("#listen").addEventListener("click", () => {
  if (autoWaiting()) return stopAuto();
  if (recorder?.state === "recording") {
    if (autoOn) stopAuto();
    stopListening();
  } else {
    autoOn = $("#auto").checked;
    autoLast = null;
    startListening();
  }
});

$("#upload-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const f = $("#upload").files[0];
  if (f) identify(f, f.name);
});

/* --------------------------------------------------------- identify */
async function identify(blob, name) {
  setStatus("Filtering out background noise and matching sound fingerprints…");
  $("#noise").hidden = true;
  $("#matches-wrap").hidden = true;
  const fd = new FormData();
  fd.append("file", blob, name);
  fd.append("hint", $("#hint").value.trim());
  try {
    const data = await api("/api/identify", { method: "POST", body: fd });
    setStatus(null);
    renderNoise(data.noise, data.seconds);
    renderMatches(data);
    return data;
  } catch (err) {
    setStatus(err.message, true);
    return null;
  }
}

function renderNoise(n, seconds) {
  const el = $("#noise");
  let level = n.level;
  // The level measures steady noise; on-and-off sounds (talking, a dog) are
  // named by the classifier instead.
  if (level === "clean" && n.background.length) level = "some noise";
  const levelText = { clean: "Clean recording", "some noise": "Some background noise", noisy: "Noisy recording", "very noisy": "Very noisy recording" }[level] || level;
  const sounds = n.background.map((b) =>
    `<li><b>${esc(b.label)}</b>${b.confidence ? ` <span class="muted">${Math.round(b.confidence * 100)}%</span>` : ""}</li>`).join("");
  el.innerHTML = `
    <div class="noise-head">
      <span class="badge level-${esc(level.replace(" ", "-"))}">${esc(levelText)}</span>
      <span class="muted">${seconds}s recorded · music about ${n.snr_db >= 0 ? esc(n.snr_db) + " dB above" : esc(-n.snr_db) + " dB below"} the steady background noise</span>
    </div>
    ${sounds ? `<p>Background sounds heard and filtered out before matching:</p><ul class="noise-list">${sounds}</ul>`
             : `<p class="muted">No distinct background sound identified${n.level === "clean" ? "" : "; steady noise was still filtered out"}.</p>`}`;
  el.hidden = false;
}

function confidenceLabel(c) {
  if (c.kind === "fingerprint") return c.confidence >= 0.8 ? "Match" : c.confidence >= 0.5 ? "Likely match" : "Possible match";
  if (c.kind === "words") return "Fits your words";
  if (c.kind === "heard") return "Fits the words sung";
  if (c.kind === "service") return c.confidence >= 0.5 ? `Match (${c.service})` : `Possible match (${c.service})`;
  if (c.kind === "hummed") return `Fits the tune (${c.service})`;
  return "Sounds like";
}

function card(c, extra = "") {
  const q = `${c.artists} ${c.title}`;
  const similar = c.in_catalog
    ? `/?seeds=${encodeURIComponent(c.track_id)}`
    : c.deezer_id ? `/?deezer=${encodeURIComponent(c.deezer_id)}&title=${encodeURIComponent(c.title)}` : "";
  const li = document.createElement("li");
  li.className = "idm";
  li.innerHTML = `
    <div class="idm-main">
      ${c.cover ? `<img class="idm-cover" src="${esc(c.cover)}" alt="" loading="lazy">` : `<div class="idm-cover"></div>`}
      <div class="idm-text">
        <div class="idm-title">${esc(c.title)}</div>
        <div class="muted">${esc(c.artists)}</div>
        ${extra}
      </div>
    </div>
    <div class="idm-actions">
      ${c.deezer_id ? `<button class="btn small" data-act="preview">▶ 30 s preview</button>` : ""}
      <button class="btn small" data-act="youtube">▶ YouTube</button>
      ${similar ? `<a class="btn small ghost" href="${similar}" target="_blank" rel="noopener">Find similar songs</a>` : ""}
    </div>
    <div class="player" hidden></div>`;
  li.querySelector("[data-act=preview]")?.addEventListener("click", (e) => playPreview(li, c, e.currentTarget));
  li.querySelector("[data-act=youtube]").addEventListener("click", (e) => showYouTube(li, q, e.currentTarget));
  return li;
}

function renderMatches(data) {
  const wrap = $("#matches-wrap"), list = $("#matches");
  list.innerHTML = "";
  const c = data.candidates;
  $("#matches-title").textContent = data.found ? "We found it" : c.length ? "Possible songs" : "No match yet";
  $("#matches-sub").textContent = data.found
    ? "Best match first; other possibilities below. Use the previews to check."
    : c.length
      ? "No exact fingerprint match. These are the closest candidates: play the previews to check. Fingerprints cover a 30-second part of each song, usually from the middle. A chorus repeats, so listening again during the chorus, or typing words you heard above, helps most."
      : "Nothing matched. Try again during the chorus (fingerprints cover a 30-second part of each song, usually from the middle, and a chorus repeats), closer to the speaker, or type words you heard.";
  if (!data.found && data.heard) {
    const p = document.createElement("p");
    p.className = "heard muted";
    p.textContent = `Words heard: \u201c${data.heard}\u201d. Songs with these lyrics are listed below.`;
    $("#matches-sub").appendChild(p);
  }
  c.forEach((m, i) => {
    const pct = Math.round(m.confidence * 100);
    const extra = `
      <div class="conf"><span class="badge kind-${esc(m.kind)}">${esc(confidenceLabel(m))}</span>
        <span class="idm-bar"><span style="width:${Math.max(4, pct)}%"></span></span><span class="muted">${pct}%</span></div>
      <div class="why muted">${esc(m.why)}${m.at_s != null && m.kind === "fingerprint" ? ` · at ${esc(m.at_s)}s into the preview` : ""}</div>`;
    const li = card(m, extra);
    if (i === 0 && data.found) li.classList.add("best");
    if (i === 1 && data.found) {
      const h = document.createElement("li");
      h.className = "others-title";
      h.textContent = "Not it? Other possibilities";
      list.appendChild(h);
    }
    list.appendChild(li);
  });
  wrap.hidden = false;
  if (data.found && c[0]) remember(c[0]);
  // Open the best match's video right away when we're sure.
  if (data.found && c[0] && !autoOn) list.firstElementChild.querySelector("[data-act=youtube]").click();
}

/* --------------------------------------------------------- previews */
let currentAudio = null;
async function playPreview(li, c, btn) {
  if (currentAudio && !currentAudio.paused && currentAudio.dataset.id === String(c.deezer_id)) {
    currentAudio.pause();
    btn.textContent = "▶ 30 s preview";
    return;
  }
  currentAudio?.pause();
  document.querySelectorAll("[data-act=preview]").forEach((b) => (b.textContent = "▶ 30 s preview"));
  try {
    const { preview } = await api(`/api/deezer-preview/${encodeURIComponent(c.deezer_id)}`);
    currentAudio = new Audio(preview);
    currentAudio.dataset.id = String(c.deezer_id);
    currentAudio.onended = () => (btn.textContent = "▶ 30 s preview");
    await currentAudio.play();
    btn.textContent = "❚❚ Pause";
  } catch (err) {
    btn.textContent = "No preview";
  }
}

async function showYouTube(li, query, btn) {
  const box = li.querySelector(".player");
  if (!box.hidden && box.dataset.loaded) { box.hidden = true; box.innerHTML = ""; delete box.dataset.loaded; return; }
  btn.disabled = true;
  try {
    const vids = await api(`/api/youtube?q=${encodeURIComponent(query)}&limit=3`);
    if (!vids.length) {
      box.innerHTML = `<a href="https://www.youtube.com/results?search_query=${encodeURIComponent(query)}" target="_blank" rel="noopener">Search YouTube for this song ↗</a>`;
    } else {
      const v = vids[0];
      const others = vids.slice(1).map((o) => `<button class="link" data-v="${esc(o.id)}">${esc(o.title || "Other video")}</button>`).join(" · ");
      box.innerHTML = `
        <div class="yt"><iframe src="https://www.youtube-nocookie.com/embed/${esc(v.id)}?autoplay=0&rel=0" title="${esc(v.title)}"
          allow="accelerometer; autoplay; clipboard-write; compute-pressure; encrypted-media; gyroscope; picture-in-picture" allowfullscreen loading="lazy"></iframe></div>
        <p class="hint"><a class="yt-open" href="https://www.youtube.com/watch?v=${esc(v.id)}" target="_blank" rel="noopener">Open on YouTube ↗</a>
          <span class="muted">(if the video says it's unavailable here, the label only allows playing it on YouTube)</span>
          ${others ? `<br>Other videos: ${others}` : ""}</p>`;
      box.querySelectorAll("[data-v]").forEach((b) => b.addEventListener("click", () => {
        box.querySelector("iframe").src = `https://www.youtube-nocookie.com/embed/${b.dataset.v}?autoplay=1&rel=0`;
        box.querySelector(".yt-open").href = `https://www.youtube.com/watch?v=${b.dataset.v}`;
      }));
    }
    box.dataset.loaded = "1";
    box.hidden = false;
  } catch {
    box.innerHTML = `<a href="https://www.youtube.com/results?search_query=${encodeURIComponent(query)}" target="_blank" rel="noopener">Search YouTube for this song ↗</a>`;
    box.hidden = false;
  } finally {
    btn.disabled = false;
  }
}

/* --------------------------------------------------------- text search */
$("#find-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = $("#find").value.trim();
  const list = $("#found");
  if (q.length < 2) return;
  list.innerHTML = `<li class="muted">Searching…</li>`;
  try {
    const hits = await api(`/api/find?q=${encodeURIComponent(q)}&limit=10`);
    list.innerHTML = hits.length ? "" : `<li class="muted">Nothing found. Try fewer or different words.</li>`;
    hits.forEach((h) => list.appendChild(card(h,
      (h.lyrics ? `<div class="small"><span class="badge kind-words">Matches the lyrics you typed</span></div>` : "")
      + (h.in_catalog ? "" : `<div class="muted small">Not in the catalog yet: SoundMatch will listen to it</div>`))));
  } catch (err) {
    list.innerHTML = `<li class="muted">${esc(err.message)}</li>`;
  }
});

/* --------------------------------------------------------- recent finds */
const HISTORY_KEY = "soundmatch-identified";
const HISTORY_MAX = 30;

function loadHistory() {
  try { return JSON.parse(localStorage.getItem(HISTORY_KEY)) || []; } catch { return []; }
}

function remember(c) {
  const keep = ["title", "artists", "cover", "deezer_id", "track_id", "in_catalog"];
  const item = Object.fromEntries(keep.map((k) => [k, c[k]]));
  item.at = Date.now();
  const list = [item, ...loadHistory().filter((h) => h.deezer_id !== c.deezer_id)].slice(0, HISTORY_MAX);
  try { localStorage.setItem(HISTORY_KEY, JSON.stringify(list)); } catch { /* storage full or blocked */ }
  renderHistory();
}

function ago(ms) {
  const m = Math.round((Date.now() - ms) / 60000);
  if (m < 1) return "just now";
  if (m < 60) return `${m} min ago`;
  const h = Math.round(m / 60);
  if (h < 24) return `${h} h ago`;
  const d = Math.round(h / 24);
  return d === 1 ? "yesterday" : `${d} days ago`;
}

function renderHistory() {
  const items = loadHistory();
  $("#history-wrap").hidden = !items.length;
  const list = $("#history");
  list.innerHTML = "";
  items.forEach((h) => list.appendChild(card(h, `<div class="muted small">Identified ${esc(ago(h.at))}</div>`)));
}

$("#history-clear").addEventListener("click", () => {
  localStorage.removeItem(HISTORY_KEY);
  renderHistory();
});
renderHistory();

/* --------------------------------------------------------- auto mode */
// Like Shazam's Auto: keep listening and log every song that plays. After a
// sure match, wait a while (songs last minutes) before listening again.
const AUTO_PAUSE_FOUND = 30, AUTO_PAUSE_MISSED = 2; // seconds
let autoOn = false, autoLast = null, autoTimer = null, autoCount = 0;

const autoWaiting = () => autoTimer !== null;

function autoNext(data) {
  if (!autoOn) return;
  const top = data?.found ? data.candidates[0] : null;
  if (top && top.deezer_id !== autoLast) {
    autoLast = top.deezer_id;
    autoCount += 1;
    autoLog(`Heard ${top.title} by ${top.artists}. ${autoCount} song${autoCount > 1 ? "s" : ""} so far, saved under Your recent finds.`);
  } else if (!top) {
    autoLog(autoCount ? `${autoCount} song${autoCount > 1 ? "s" : ""} found so far. Still listening…` : "Nothing certain yet. Still listening…");
  }
  let wait = top ? AUTO_PAUSE_FOUND : AUTO_PAUSE_MISSED;
  $("#listen").classList.add("waiting");
  const tick = () => {
    if (!autoOn) return;
    if (wait <= 0) {
      autoTimer = null;
      $("#listen").classList.remove("waiting");
      startListening();
      return;
    }
    $(".listen-label").textContent = `Auto · next in ${wait}s`;
    wait -= 1;
    autoTimer = setTimeout(tick, 1000);
  };
  tick();
}

function autoLog(text) {
  const el = $("#auto-log");
  el.textContent = text;
  el.hidden = false;
}

function stopAuto() {
  autoOn = false;
  clearTimeout(autoTimer);
  autoTimer = null;
  $("#listen").classList.remove("waiting");
  $(".listen-label").textContent = "Tap to listen";
  if (recorder?.state !== "recording") releaseMic();
  if (autoCount) autoLog(`Stopped. ${autoCount} song${autoCount > 1 ? "s" : ""} found, saved under Your recent finds.`);
  autoCount = 0;
}

$("#auto").addEventListener("change", (e) => {
  if (!e.target.checked && autoOn) {
    stopAuto();
    if (recorder?.state === "recording") stopListening();
  }
});

/* ------------------------------------------------ recognition services */
api("/api/identify/info").then((info) => {
  if (!info?.services?.length) return;
  const names = info.services.join(" and ");
  const hint = $("#listen-hint");
  hint.textContent = "Listens for up to 15 seconds and stops as soon as it is sure (tap again to stop). " +
    "Longer is better in a noisy room. It recognises recorded songs, including the words sung, and any part of a song through " +
    names + (info.humming ? "; you can also hum or sing the tune." : "; humming and whistling can't be identified yet.") +
    ` Recordings this site can't recognise by itself (up to 15 seconds) are sent to ${names} to check.`;
}).catch(() => {});
