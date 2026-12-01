// HELIOSEARCH web UI (P2a.10). Uses the legacy HTTP contract of the API (spec 9.2):
//   POST /api/search, GET /api/context/{frame_id}, GET /media/keyframes/..., GET /healthz.
// Everything that comes from the API (ids, warnings, messages) is written with textContent.
// This file stays ASCII-only (English-only rule); symbols come from inline SVG in index.html.

"use strict";

// ------------------------------------------------------------------ config
function resolveApiBase() {
  const fromQuery = new URLSearchParams(window.location.search).get("api");
  const configured = window.HELIO_CONFIG ? window.HELIO_CONFIG.apiBase : undefined;
  if (!fromQuery && configured === "") return window.location.origin; // same origin (nginx proxy)
  const candidate = fromQuery || configured || "";
  try {
    const url = new URL(candidate);
    if (url.protocol === "http:" || url.protocol === "https:") return url.origin;
  } catch (err) {
    console.error("Invalid API base URL", err);
  }
  return "http://127.0.0.1:8000";
}

const API_BASE = resolveApiBase();
const PLACEHOLDER =
  "data:image/svg+xml;utf8," +
  encodeURIComponent(
    '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="90"><rect width="100%" height="100%" fill="#e4e7ec"/></svg>'
  );

const store = {
  get(key, fallback) {
    try {
      const v = window.localStorage.getItem(`helio.${key}`);
      return v === null ? fallback : v;
    } catch (err) {
      return fallback;
    }
  },
  set(key, value) {
    try {
      window.localStorage.setItem(`helio.${key}`, value);
    } catch (err) {
      /* storage may be blocked; the setting simply is not remembered */
    }
  },
};

// ------------------------------------------------------------------ helpers
const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function mediaUrl(path) {
  if (!path) return PLACEHOLDER;
  return path.startsWith("http") ? path : `${API_BASE}${path}`;
}

function formatTime(ms) {
  const total = Math.floor((ms || 0) / 1000);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = String(total % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

function imageEl(src, alt) {
  const img = el("img");
  img.src = src;
  img.alt = alt || "";
  img.loading = "lazy";
  img.decoding = "async";
  img.onerror = () => {
    img.onerror = null;
    img.src = PLACEHOLDER;
  };
  return img;
}

let toastTimer = null;
function toast(text) {
  const t = $("toast");
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    t.hidden = true;
  }, 2200);
}

// ------------------------------------------------------------------ state
const state = {
  results: [],
  view: store.get("view", "grid"),
  active: -1,
  busy: false,
};

// ------------------------------------------------------------------ theme, size, view
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  store.set("theme", theme);
}
applyTheme(store.get("theme", window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
$("themeBtn").addEventListener("click", () => {
  applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
});

const sizeRange = $("sizeRange");
function applySize(px) {
  document.documentElement.style.setProperty("--thumb", `${px}px`);
  store.set("thumb", String(px));
}
sizeRange.value = store.get("thumb", "200");
applySize(sizeRange.value);
sizeRange.addEventListener("input", () => applySize(sizeRange.value));

document.querySelectorAll(".seg").forEach((btn) => {
  btn.addEventListener("click", () => setView(btn.dataset.view));
});
function setView(view) {
  state.view = view;
  store.set("view", view);
  document.querySelectorAll(".seg").forEach((b) => {
    const on = b.dataset.view === view;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", String(on));
  });
  if (state.results.length) renderResults();
}
setView(state.view);

// ------------------------------------------------------------------ API status
async function checkApi() {
  const dot = $("apiDot");
  const label = $("apiLabel");
  label.textContent = API_BASE.replace(/^https?:\/\//, "");
  try {
    const res = await fetch(`${API_BASE}/healthz`, { cache: "no-store" });
    dot.className = `api-dot ${res.ok ? "ok" : "down"}`;
    dot.title = res.ok ? "API is up" : `API answered ${res.status}`;
  } catch (err) {
    dot.className = "api-dot down";
    dot.title = "API unreachable";
  }
}
checkApi();

// ------------------------------------------------------------------ search
const form = $("searchForm");
const resultsEl = $("results");

form.addEventListener("submit", (e) => {
  e.preventDefault();
  runSearch(new FormData(form));
});

$("mainQuery").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    form.requestSubmit();
  }
});

$("nextQueries").addEventListener("input", () => {
  const n = $("nextQueries").value.split("\n").filter((l) => l.trim()).length;
  $("nextCount").hidden = n === 0;
  $("nextCount").textContent = String(n);
});

$("expandedPrompt").addEventListener("change", () => {
  $("useExpandedPrompt").value = $("expandedPrompt").checked ? "true" : "false";
});

$("resetBtn").addEventListener("click", () => {
  form.reset();
  clearImage();
  selectedObjects.clear();
  renderObjects();
  $("nextCount").hidden = true;
  $("useExpandedPrompt").value = "true";
  $("requireAll").value = "false";
  $("mainQuery").focus();
});

function showSkeleton() {
  const grid = el("div", "grid");
  for (let i = 0; i < 12; i += 1) {
    const card = el("div", "card skeleton");
    card.append(el("div", "thumb"));
    const body = el("div", "card-body");
    body.append(el("span"));
    card.append(body);
    grid.append(card);
  }
  resultsEl.replaceChildren(grid);
}

async function runSearch(formData, label) {
  if (state.busy) return;
  const hasText = (formData.get("query") || "").trim() || (formData.get("next_q") || "").trim();
  const image = formData.get("image");
  const hasImage = image && image.size > 0;
  if (!hasText && !hasImage) {
    toast("Type a description or add an image.");
    return;
  }
  if (!hasImage) formData.delete("image");

  state.busy = true;
  $("searchBtn").disabled = true;
  $("warnings").hidden = true;
  $("queryEcho").hidden = true;
  $("summary").textContent = "Searching...";
  closeDrawer();
  showSkeleton();
  $("sidebar").classList.remove("open");

  const started = performance.now();
  try {
    const res = await fetch(`${API_BASE}/api/search`, { method: "POST", body: formData });
    const data = await res.json();
    const seconds = (performance.now() - started) / 1000;
    if (!res.ok || data.status !== "ok") {
      showError(data.message || `HTTP ${res.status}`, data.trace_id);
      return;
    }
    state.results = data.results || [];
    renderSummary(data, seconds, label);
    renderWarnings(data.warnings || []);
    renderResults();
  } catch (err) {
    console.error(err);
    showError(`Cannot reach the API at ${API_BASE}.`);
  } finally {
    state.busy = false;
    $("searchBtn").disabled = false;
  }
}

function showError(message, traceId) {
  state.results = [];
  $("summary").textContent = "Search failed.";
  const box = $("warnings");
  box.className = "alert error";
  box.replaceChildren(el("div", "", traceId ? `${message} (trace ${traceId})` : message));
  box.hidden = false;
  resultsEl.replaceChildren();
}

function renderSummary(data, seconds, label) {
  const summary = $("summary");
  const videos = new Set(state.results.map((r) => r.video_id)).size;
  summary.replaceChildren(
    el("strong", "", `${state.results.length} keyframes`),
    document.createTextNode(` in ${videos} videos - ${seconds.toFixed(2)} s`),
    document.createTextNode(label ? ` - ${label}` : "")
  );

  const echo = $("queryEcho");
  echo.replaceChildren();
  if (data.translated_query) {
    echo.append(document.createTextNode("Searched as "), el("code", "", data.translated_query));
    echo.hidden = false;
  }
}

function renderWarnings(warnings) {
  const box = $("warnings");
  if (!warnings.length) {
    box.hidden = true;
    return;
  }
  box.className = "alert";
  const list = el("ul");
  warnings.forEach((w) => list.append(el("li", "", w)));
  const body = el("div", "", "Some sources were skipped or failed:");
  body.append(list);
  box.replaceChildren(body);
  box.hidden = false;
}

function card(r, index) {
  const node = el("div", "card");
  node.tabIndex = 0;
  node.dataset.index = String(index);
  node.setAttribute("role", "button");
  node.setAttribute("aria-label", `${r.frame_id} at ${formatTime(r.timestamp_ms)}`);

  const thumb = el("div", "thumb");
  thumb.append(imageEl(mediaUrl(r.url), r.frame_id), el("span", "rank", `#${index + 1}`), el("span", "time", formatTime(r.timestamp_ms)));

  const body = el("div", "card-body");
  const score = el("div", "score");
  const bar = el("div", "score-bar");
  const fill = el("span");
  const top = state.results.length ? state.results[0].combined_score || 1 : 1;
  fill.style.width = `${Math.max(4, Math.min(100, ((r.combined_score || 0) / top) * 100))}%`;
  bar.append(fill);
  score.append(bar, document.createTextNode(Number(r.combined_score || 0).toFixed(3)));
  body.append(el("span", "card-video", r.video_id), score);

  node.append(thumb, body);
  node.addEventListener("click", () => openDrawer(index));
  node.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      openDrawer(index);
    }
  });
  return node;
}

function renderResults() {
  if (!state.results.length) {
    const empty = el("div", "empty-state");
    empty.append(el("h2", "", "No results"), el("p", "", "Try other words, fewer details, or an image."));
    resultsEl.replaceChildren(empty);
    return;
  }
  if (state.view === "videos") {
    const groups = new Map();
    state.results.forEach((r, i) => {
      if (!groups.has(r.video_id)) groups.set(r.video_id, []);
      groups.get(r.video_id).push([r, i]);
    });
    const rows = [];
    groups.forEach((items, videoId) => {
      const row = el("section", "video-row");
      const head = el("header");
      head.append(el("h3", "", videoId), el("span", "", `${items.length} keyframes - best #${items[0][1] + 1}`));
      const strip = el("div", "strip");
      items
        .slice()
        .sort((a, b) => (a[0].timestamp_ms || 0) - (b[0].timestamp_ms || 0))
        .forEach(([r, i]) => strip.append(card(r, i)));
      row.append(head, strip);
      rows.push(row);
    });
    resultsEl.replaceChildren(...rows);
  } else {
    const grid = el("div", "grid");
    state.results.forEach((r, i) => grid.append(card(r, i)));
    resultsEl.replaceChildren(grid);
  }
  highlightActive();
}

// ------------------------------------------------------------------ inspector drawer
const drawer = $("drawer");
const scrim = $("scrim");

function highlightActive() {
  document.querySelectorAll(".card.active").forEach((c) => c.classList.remove("active"));
  if (state.active >= 0) {
    document.querySelectorAll(`.card[data-index="${state.active}"]`).forEach((c) => c.classList.add("active"));
  }
}

function setHero(src, frameId) {
  $("drawerImg").src = src;
  $("drawerImg").alt = frameId;
}

function renderMeta(r) {
  const meta = $("drawerMeta");
  const rows = [
    ["Video", r.video_id],
    ["Time", `${formatTime(r.timestamp_ms)} (${r.timestamp_ms} ms)`],
    ["Keyframe", r.keyframe_id],
    ["Score", Number(r.combined_score || 0).toFixed(4)],
  ];
  Object.entries(r.components || {}).forEach(([name, value]) => rows.push([name, Number(value).toFixed(4)]));
  meta.replaceChildren();
  rows.forEach(([k, v]) => meta.append(el("dt", "", k), el("dd", "", v)));
}

function openDrawer(index) {
  const r = state.results[index];
  if (!r) return;
  state.active = index;
  $("drawerRank").textContent = `Result ${index + 1} of ${state.results.length}`;
  $("drawerTitle").textContent = r.frame_id;
  setHero(mediaUrl(r.url), r.frame_id);
  renderMeta(r);
  $("prevBtn").disabled = index === 0;
  $("nextBtn").disabled = index === state.results.length - 1;
  drawer.classList.add("open");
  drawer.setAttribute("aria-hidden", "false");
  scrim.hidden = false;
  highlightActive();
  loadContext(r.frame_id);
}

function closeDrawer() {
  drawer.classList.remove("open");
  drawer.setAttribute("aria-hidden", "true");
  scrim.hidden = true;
  state.active = -1;
  highlightActive();
}

$("closeDrawer").addEventListener("click", closeDrawer);
scrim.addEventListener("click", closeDrawer);
$("prevBtn").addEventListener("click", () => openDrawer(state.active - 1));
$("nextBtn").addEventListener("click", () => openDrawer(state.active + 1));

document.addEventListener("keydown", (e) => {
  if (!drawer.classList.contains("open")) return;
  const typing = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName);
  if (e.key === "Escape") closeDrawer();
  else if (!typing && e.key === "ArrowLeft" && state.active > 0) openDrawer(state.active - 1);
  else if (!typing && e.key === "ArrowRight" && state.active < state.results.length - 1) openDrawer(state.active + 1);
});

let contextRequest = 0;
async function loadContext(frameId) {
  const grid = $("contextGrid");
  const ticket = (contextRequest += 1);
  grid.replaceChildren(el("p", "field-hint", "Loading nearby frames..."));
  try {
    const res = await fetch(`${API_BASE}/api/context/${encodeURIComponent(frameId)}`);
    const data = await res.json();
    if (ticket !== contextRequest) return;
    if (!res.ok || data.status !== "ok" || !data.neighbors.length) {
      grid.replaceChildren(el("p", "field-hint", data.message || "No nearby frames."));
      return;
    }
    grid.replaceChildren();
    data.neighbors.slice(0, 25).forEach((n) => {
      const cell = el("button", "context-cell");
      cell.type = "button";
      const ms = Number((n.frame_id || "").split("_").pop());
      cell.title = `${n.frame_id} (${formatTime(ms)})`;
      cell.append(imageEl(mediaUrl(n.url), n.frame_id), el("span", "", formatTime(ms)));
      if (n.frame_id === frameId) cell.classList.add("current");
      cell.addEventListener("click", () => {
        grid.querySelectorAll(".context-cell").forEach((c) => c.classList.remove("current"));
        cell.classList.add("current");
        setHero(mediaUrl(n.url), n.frame_id);
        $("drawerTitle").textContent = n.frame_id;
      });
      grid.append(cell);
    });
  } catch (err) {
    console.error(err);
    if (ticket === contextRequest) grid.replaceChildren(el("p", "field-hint", `Cannot reach the API at ${API_BASE}.`));
  }
}

$("copyBtn").addEventListener("click", async () => {
  const id = $("drawerTitle").textContent;
  try {
    await navigator.clipboard.writeText(id);
    toast(`Copied ${id}`);
  } catch (err) {
    toast("Copy is not allowed here.");
  }
});

$("similarBtn").addEventListener("click", async () => {
  const id = $("drawerTitle").textContent;
  try {
    const blob = await (await fetch($("drawerImg").src)).blob();
    const data = new FormData();
    data.append("image", new File([blob], `${id}.webp`, { type: blob.type || "image/webp" }));
    data.append("topk", $("topk").value);
    runSearch(data, `similar to ${id}`);
  } catch (err) {
    console.error(err);
    toast("Could not load this frame.");
  }
});

// ------------------------------------------------------------------ image query
const dropZone = $("dropZone");
const uploadInput = $("uploadImage");

function showImage(file) {
  $("previewImg").src = URL.createObjectURL(file);
  $("fileName").textContent = file.name;
  $("dropEmpty").hidden = true;
  $("dropPreview").hidden = false;
}

function clearImage() {
  uploadInput.value = "";
  $("dropEmpty").hidden = false;
  $("dropPreview").hidden = true;
}

dropZone.addEventListener("click", (e) => {
  if (!e.target.closest("#removeImage")) uploadInput.click();
});
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    uploadInput.click();
  }
});
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (!file || !file.type.startsWith("image/")) {
    toast("That is not an image.");
    return;
  }
  uploadInput.files = e.dataTransfer.files;
  showImage(file);
});
uploadInput.addEventListener("change", () => {
  if (uploadInput.files[0]) showImage(uploadInput.files[0]);
});
$("removeImage").addEventListener("click", (e) => {
  e.stopPropagation();
  clearImage();
});

// ------------------------------------------------------------------ object picker
const selectedObjects = new Set();
let objectOptions = [];

function renderObjects() {
  const filter = $("objectSearch").value.trim().toLowerCase();
  const list = $("objectList");
  list.replaceChildren();
  objectOptions
    .filter(([name]) => !filter || name.toLowerCase().includes(filter))
    .forEach(([name, count]) => {
      const opt = el("button", selectedObjects.has(name) ? "option selected" : "option");
      opt.type = "button";
      opt.append(el("span", "", name), el("small", "", count));
      opt.addEventListener("click", () => {
        if (selectedObjects.has(name)) selectedObjects.delete(name);
        else selectedObjects.add(name);
        renderObjects();
      });
      list.append(opt);
    });

  const chips = $("objectChips");
  chips.replaceChildren();
  selectedObjects.forEach((name) => {
    const chip = el("span", "chip", name);
    const remove = el("button", "", "x");
    remove.type = "button";
    remove.setAttribute("aria-label", `Remove ${name}`);
    remove.addEventListener("click", () => {
      selectedObjects.delete(name);
      renderObjects();
    });
    chip.append(remove);
    chips.append(chip);
  });
  $("objectFilters").value = Array.from(selectedObjects).join("\n");
}

async function loadObjectList() {
  try {
    const lines = (await (await fetch("object_list.csv")).text()).trim().split("\n");
    const rows = lines[0].toLowerCase().includes("object") ? lines.slice(1) : lines;
    objectOptions = rows
      .map((line) => line.split(","))
      .filter(([name]) => name && name.trim())
      .map(([name, count]) => [name.trim(), (count || "").trim()]);
    renderObjects();
  } catch (err) {
    console.error("Failed to load object_list.csv", err);
  }
}
$("objectSearch").addEventListener("input", renderObjects);
$("requireAllCheckbox").addEventListener("change", () => {
  $("requireAll").value = $("requireAllCheckbox").checked ? "true" : "false";
});
loadObjectList();

// ------------------------------------------------------------------ mobile sidebar
$("menuBtn").addEventListener("click", () => $("sidebar").classList.toggle("open"));
