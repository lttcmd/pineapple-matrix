// Round 0 Dealing page (standalone, does not touch main app.js)

const RANKS = "23456789TJQKA";
// IMPORTANT: Must match backend.poker.cards.card_id_to_card:
//   suit = cid // 13
//   rankIdx = cid % 13   (0..12 => 2..A)
// (Glyph choice is cosmetic; suit index must be consistent.)
const SUITS = ["♠", "♥", "♦", "♣"];

function cardToLabel(cid) {
  const id = Number(cid);
  const suitIdx = Math.floor(id / 13); // 0..3
  const rankIdx = id % 13; // 0..12
  return { rank: RANKS[rankIdx], suit: SUITS[suitIdx], suitIdx };
}

function makeCardEl(cid, { small = false } = {}) {
  const c = cardToLabel(cid);
  const el = document.createElement("div");
  el.className = small ? "card" : "dealtCard";

  const r = document.createElement("div");
  r.className = "rank";
  r.textContent = c.rank;

  const s = document.createElement("div");
  s.className = `suit s${c.suitIdx}`;
  s.textContent = c.suit;

  el.appendChild(r);
  el.appendChild(s);
  return el;
}

function clearNode(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function fmt(obj) {
  return JSON.stringify(obj, null, 2);
}

function cidToPretty(cid) {
  const c = cardToLabel(cid);
  return `${c.rank}${c.suit}`;
}

function idsToPretty(ids) {
  return (ids || []).map((x) => cidToPretty(x));
}

async function postJson(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${url} ${res.status}: ${txt}`);
  }
  return await res.json();
}

const els = {
  status: document.getElementById("status"),
  seedInput: document.getElementById("seedInput"),
  seedBtn: document.getElementById("seedBtn"),
  randomBtn: document.getElementById("randomBtn"),
  solveBtn: document.getElementById("solveBtn"),
  clearBtn: document.getElementById("clearBtn"),
  selectedCards: document.getElementById("selectedCards"),
  selectedHint: document.getElementById("selectedHint"),
  deckGrid: document.getElementById("deckGrid"),
  rowTop: document.getElementById("rowTop"),
  rowMiddle: document.getElementById("rowMiddle"),
  rowBottom: document.getElementById("rowBottom"),
  statsText: document.getElementById("statsText"),
  copyStatsBtn: document.getElementById("copyStatsBtn"),
  manualLoadBtn: document.getElementById("manualLoadBtn"),
  manualResetBtn: document.getElementById("manualResetBtn"),
  manualPool: document.getElementById("manualPool"),
  manualTop: document.getElementById("manualTop"),
  manualMiddle: document.getElementById("manualMiddle"),
  manualBottom: document.getElementById("manualBottom"),
  manualHint: document.getElementById("manualHint"),
  candidateList: document.getElementById("candidateList"),
  addAcceptableBtn: document.getElementById("addAcceptableBtn"),
  clearAcceptableBtn: document.getElementById("clearAcceptableBtn"),
  saveFeedbackBtn: document.getElementById("saveFeedbackBtn"),
  noneTop9Btn: document.getElementById("noneTop9Btn"),
  feedbackNote: document.getElementById("feedbackNote"),
  feedbackHint: document.getElementById("feedbackHint"),
  acceptableList: document.getElementById("acceptableList"),
  acceptableCount: document.getElementById("acceptableCount"),
};

let selected = [];
let lastSolveResponse = null;
const MAX_ACCEPTABLE = 3;
/** @type {{ top:number[], middle:number[], bottom:number[], source: string, idx?: number }[]} */
let acceptable = [];

function _sortNums(arr) {
  return (arr || []).map(Number).sort((a, b) => a - b);
}

function placementKey(p) {
  return JSON.stringify({
    top: _sortNums(p.top),
    middle: _sortNums(p.middle),
    bottom: _sortNums(p.bottom),
  });
}

function updateAcceptableUI() {
  const n = acceptable.length;
  if (els.acceptableCount) els.acceptableCount.textContent = `Acceptable: ${n} / ${MAX_ACCEPTABLE}`;

  if (els.clearAcceptableBtn) els.clearAcceptableBtn.disabled = n === 0;
  if (els.saveFeedbackBtn) els.saveFeedbackBtn.disabled = n === 0;
  if (els.noneTop9Btn) els.noneTop9Btn.disabled = !lastSolveResponse;

  // enable "Add acceptable" only when manual placement is complete
  if (els.addAcceptableBtn) els.addAcceptableBtn.disabled = !manualIsComplete();

  // render pills
  if (els.acceptableList) {
    clearNode(els.acceptableList);
    acceptable.forEach((a, i) => {
      const pill = document.createElement("div");
      pill.className = "acceptablePill";
      const label = a.source === "candidate" ? `#${Number(a.idx) + 1}` : "Manual";
      const txt = document.createElement("div");
      txt.textContent = `${label}: T ${idsToPretty(a.top).join(" ")} | M ${idsToPretty(a.middle).join(" ")} | B ${idsToPretty(a.bottom).join(" ")}`;
      const rm = document.createElement("button");
      rm.type = "button";
      rm.textContent = "×";
      rm.title = "Remove";
      rm.addEventListener("click", (e) => {
        e.stopPropagation();
        acceptable = acceptable.filter((_, j) => j !== i);
        syncCandidateSelectionClasses();
        updateAcceptableUI();
      });
      pill.appendChild(txt);
      pill.appendChild(rm);
      els.acceptableList.appendChild(pill);
    });
  }

  // hint copy
  if (els.feedbackHint) {
    if (!lastSolveResponse) els.feedbackHint.textContent = "";
    else if (acceptable.length === 0) els.feedbackHint.textContent = "Click 1–3 candidates to mark acceptable (blue).";
    else els.feedbackHint.textContent = "";
  }
}

function syncCandidateSelectionClasses() {
  if (!els.candidateList) return;
  const keys = new Set(acceptable.filter((a) => a.source === "candidate").map((a) => placementKey(a)));
  els.candidateList.querySelectorAll(".candItem").forEach((item) => {
    const idx = Number(item.dataset.idx);
    const c = (lastSolveResponse?.top_candidates || [])[idx];
    if (!c) return;
    const k = placementKey({ top: c.top || [], middle: c.middle || [], bottom: c.bottom || [] });
    if (keys.has(k)) item.classList.add("selected");
    else item.classList.remove("selected");
  });
}

function setStatus(msg) {
  els.status.textContent = msg || "";
}

function renderSelected() {
  clearNode(els.selectedCards);
  selected.forEach((cid) => {
    const el = makeCardEl(cid, { small: false });
    els.selectedCards.appendChild(el);
  });
  els.selectedHint.textContent = `Selected: ${selected.length} / 5`;
  els.solveBtn.disabled = selected.length !== 5;
}

function renderBoard({ top, middle, bottom }) {
  const fillRow = (node, cap, arr) => {
    clearNode(node);
    for (let i = 0; i < cap; i++) {
      const slot = document.createElement("div");
      slot.className = "slot";
      if (i < arr.length) {
        const card = makeCardEl(arr[i], { small: false });
        card.className = "slotCard";
        slot.appendChild(card);
      }
      node.appendChild(slot);
    }
  };
  fillRow(els.rowTop, 3, top || []);
  fillRow(els.rowMiddle, 5, middle || []);
  fillRow(els.rowBottom, 5, bottom || []);
}

function renderStats(res) {
  // res is Round0SolveResponse
  lastSolveResponse = res;
  acceptable = [];
  const placementIds = {
    top: res.place_top,
    middle: res.place_middle,
    bottom: res.place_bottom,
  };
  const placementPretty = {
    top: idsToPretty(res.place_top),
    middle: idsToPretty(res.place_middle),
    bottom: idsToPretty(res.place_bottom),
  };
  const payload = {
    dealt5: res.dealt5,
    dealt5_pretty: idsToPretty(res.dealt5),
    placement: placementIds,
    placement_pretty: placementPretty,
    score_total: res.score_total,
    terms: res.terms,
    hard_flags: res.hard_flags,
    order: res.order,
    plans: res.plans,
    shape: res.shape,
    alloc: {
      ...(res.alloc || {}),
      top_cards_pretty: idsToPretty(res.alloc?.top_cards || []),
      detail: (res.alloc?.detail || []).map((d) => ({
        ...d,
        card_pretty: cidToPretty(d.card),
      })),
    },
    top_candidates:
      res.top_candidates?.slice(0, 10).map((c) => ({
        ...c,
        top_pretty: idsToPretty(c.top || []),
        middle_pretty: idsToPretty(c.middle || []),
        bottom_pretty: idsToPretty(c.bottom || []),
      })) ?? [],
  };
  els.statsText.value = fmt(payload);
  renderCandidateList(res);
  enableManualControls(true);
  // Default manual to "pool only" for editing; user can also load solver placement.
  manualResetToPool(res.dealt5);
  updateAcceptableUI();
}

function enableManualControls(enabled) {
  if (els.manualLoadBtn) els.manualLoadBtn.disabled = !enabled;
  if (els.manualResetBtn) els.manualResetBtn.disabled = !enabled;
}

function manualGetPlacement() {
  const read = (node) =>
    Array.from(node.querySelectorAll("[data-cid]")).map((n) => Number(n.dataset.cid));
  return {
    top: read(els.manualTop),
    middle: read(els.manualMiddle),
    bottom: read(els.manualBottom),
    pool: read(els.manualPool),
  };
}

function manualIsComplete() {
  if (!lastSolveResponse) return false;
  const p = manualGetPlacement();
  const all = [...p.top, ...p.middle, ...p.bottom, ...p.pool];
  if (all.length !== 5) return false;
  const set = new Set(all);
  if (set.size !== 5) return false;
  const dealt = new Set((lastSolveResponse.dealt5 || []).map(Number));
  if (dealt.size !== 5) return false;
  for (const x of set) if (!dealt.has(x)) return false;
  // caps
  if (p.top.length > 3) return false;
  return p.pool.length === 0;
}

function setManualHint() {
  if (!els.manualHint) return;
  if (!lastSolveResponse) {
    els.manualHint.textContent = "";
    return;
  }
  const p = manualGetPlacement();
  const placed = p.top.length + p.middle.length + p.bottom.length;
  const ok = manualIsComplete();
  els.manualHint.textContent = ok
    ? "Manual placement complete (5/5 placed). You can Save as correct."
    : `Place cards: ${placed}/5 (pool ${p.pool.length}/5).`;
}

function makeDraggableMini(cid) {
  const el = makeMiniCardEl(cid);
  el.draggable = true;
  el.dataset.cid = String(cid);
  el.addEventListener("dragstart", (e) => {
    e.dataTransfer.setData("text/plain", String(cid));
    e.dataTransfer.effectAllowed = "move";
  });
  return el;
}

function clearManualAreas() {
  [els.manualPool, els.manualTop, els.manualMiddle, els.manualBottom].forEach((n) => {
    if (n) clearNode(n);
  });
}

function manualResetToPool(dealt5) {
  if (!els.manualPool) return;
  clearManualAreas();
  (dealt5 || []).forEach((cid) => els.manualPool.appendChild(makeDraggableMini(cid)));
  setManualHint();
  updateAcceptableUI();
}

function manualLoadFromSolver() {
  if (!lastSolveResponse) return;
  clearManualAreas();
  // Fill from solver placement
  (lastSolveResponse.place_top || []).forEach((cid) => els.manualTop.appendChild(makeDraggableMini(cid)));
  (lastSolveResponse.place_middle || []).forEach((cid) => els.manualMiddle.appendChild(makeDraggableMini(cid)));
  (lastSolveResponse.place_bottom || []).forEach((cid) => els.manualBottom.appendChild(makeDraggableMini(cid)));
  setManualHint();
  updateAcceptableUI();
}

function wireManualDnD() {
  const zones = [
    { node: els.manualPool, cap: 5 },
    { node: els.manualTop, cap: 3 },
    { node: els.manualMiddle, cap: 5 },
    { node: els.manualBottom, cap: 5 },
  ];
  zones.forEach(({ node, cap }) => {
    if (!node) return;
    node.addEventListener("dragover", (e) => {
      e.preventDefault();
      e.dataTransfer.dropEffect = "move";
    });
    node.addEventListener("drop", (e) => {
      e.preventDefault();
      const cid = Number(e.dataTransfer.getData("text/plain"));
      if (!Number.isFinite(cid)) return;
      // enforce cap
      if (node !== els.manualPool && node.querySelectorAll("[data-cid]").length >= cap) return;
      // move existing element if present
      const existing = document.querySelector(`.miniCard[data-cid="${cid}"]`);
      if (existing) existing.remove();
      node.appendChild(makeDraggableMini(cid));
      setManualHint();
      updateAcceptableUI();
    });
  });
}

function makeMiniCardEl(cid) {
  const el = makeCardEl(cid, { small: true });
  el.classList.add("miniCard");
  return el;
}

function renderCandidateList(res) {
  if (!els.candidateList) return;
  clearNode(els.candidateList);
  const cands = res.top_candidates || [];
  if (cands.length === 0) {
    acceptable = [];
    updateAcceptableUI();
    return;
  }
  updateAcceptableUI();

  cands.slice(0, 10).forEach((c, idx) => {
    const item = document.createElement("div");
    item.className = "candItem";
    item.dataset.idx = String(idx);

    const hdr = document.createElement("div");
    hdr.className = "candHdr";
    hdr.textContent = `#${idx + 1}  score=${Number(c.score_total).toFixed(3)}`;

    const rows = document.createElement("div");
    rows.className = "candRows";

    const mkRow = (label, ids) => {
      const row = document.createElement("div");
      row.className = "candRow";
      const lab = document.createElement("div");
      lab.className = "candLab";
      lab.textContent = label;
      const cards = document.createElement("div");
      cards.className = "candCards";
      (ids || []).forEach((cid) => cards.appendChild(makeMiniCardEl(cid)));
      row.appendChild(lab);
      row.appendChild(cards);
      return row;
    };

    rows.appendChild(mkRow("T", c.top || []));
    rows.appendChild(mkRow("M", c.middle || []));
    rows.appendChild(mkRow("B", c.bottom || []));

    item.appendChild(hdr);
    item.appendChild(rows);

    item.addEventListener("click", () => {
      if (!lastSolveResponse) return;
      const p = { top: c.top || [], middle: c.middle || [], bottom: c.bottom || [] };
      const k = placementKey(p);
      const exists = acceptable.findIndex((a) => placementKey(a) === k);
      if (exists >= 0) {
        acceptable = acceptable.filter((_, j) => j !== exists);
      } else {
        if (acceptable.length >= MAX_ACCEPTABLE) {
          setStatus(`Max ${MAX_ACCEPTABLE} acceptable selections.`);
          return;
        }
        acceptable = acceptable.concat([{ ...p, source: "candidate", idx }]);
      }
      syncCandidateSelectionClasses();
      updateAcceptableUI();
    });

    els.candidateList.appendChild(item);
  });

  // Uncertainty hint: small margin between #1 and #2
  syncCandidateSelectionClasses();
  // Keep the uncertainty hint only when nothing is selected yet.
  if (acceptable.length === 0) {
    if (cands.length >= 2) {
      const margin = Number(cands[0].score_total) - Number(cands[1].score_total);
      if (isFinite(margin) && margin < 0.5) els.feedbackHint.textContent = `Uncertain case (margin=${margin.toFixed(3)}). Great to label.`;
      else els.feedbackHint.textContent = "Click 1–3 candidates to mark acceptable (blue).";
    } else {
      els.feedbackHint.textContent = "Click 1–3 candidates to mark acceptable (blue).";
    }
  }
}

async function saveFeedback() {
  if (!lastSolveResponse) return;
  if (acceptable.length === 0) {
    setStatus("Select 1–3 acceptable candidates first.");
    return;
  }
  const note = String(els.feedbackNote.value || "");
  setStatus("Saving feedback…");
  await postJson("/round0/feedback", {
    dealt5: lastSolveResponse.dealt5,
    acceptable: acceptable.map((a) => ({ top: a.top || [], middle: a.middle || [], bottom: a.bottom || [] })),
    note,
  });
  setStatus("Saved feedback.");
}

async function saveNoneTop9() {
  if (!lastSolveResponse) return;
  const note = String(els.feedbackNote.value || "");
  setStatus("Saving feedback (none in top 9)…");
  await postJson("/round0/feedback", {
    dealt5: lastSolveResponse.dealt5,
    acceptable: [],
    none_in_top9: true,
    note,
  });
  setStatus("Saved feedback.");
}

function renderDeck() {
  clearNode(els.deckGrid);
  // Render as 4 rows (one per suit), 13 ranks across.
  // Must match backend mapping: cid = suitIdx*13 + rankIdx.
  for (let suitIdx = 0; suitIdx < 4; suitIdx++) {
    for (let rankIdx = 0; rankIdx < 13; rankIdx++) {
      const cid = suitIdx * 13 + rankIdx;
      const el = makeCardEl(cid, { small: true });
      el.classList.add("card");
      el.dataset.cid = String(cid);
      el.addEventListener("click", () => toggleSelect(cid));
      els.deckGrid.appendChild(el);
    }
  }
  syncDeckSelectedClasses();
}

function syncDeckSelectedClasses() {
  const set = new Set(selected);
  els.deckGrid.querySelectorAll(".card").forEach((node) => {
    const cid = Number(node.dataset.cid);
    if (set.has(cid)) node.classList.add("selected");
    else node.classList.remove("selected");
  });
}

function toggleSelect(cid) {
  setStatus("");
  const idx = selected.indexOf(cid);
  if (idx >= 0) {
    selected.splice(idx, 1);
  } else {
    if (selected.length >= 5) return;
    selected.push(cid);
  }
  renderSelected();
  syncDeckSelectedClasses();
}

async function solveSelected() {
  if (selected.length !== 5) return;
  setStatus("Solving…");
  const res = await postJson("/round0/solve", { cards: selected, top_k: 10 });
  setStatus("Solved.");
  renderBoard({ top: res.place_top, middle: res.place_middle, bottom: res.place_bottom });
  renderStats(res);
}

async function randomAndSolve() {
  setStatus("Dealing…");
  // Generate a new seed every time (but also write it into the input for reproducibility).
  let seed = 0;
  try {
    const buf = new Uint32Array(1);
    crypto.getRandomValues(buf);
    seed = Number(buf[0] >>> 0);
  } catch (_e) {
    seed = (Date.now() ^ (Math.random() * 0xffffffff)) >>> 0;
  }
  els.seedInput.value = String(seed);
  // Use the shared Initial5DealRequest schema for seed, but endpoint ignores rollouts here.
  const res = await postJson("/round0/random", { n_rollouts: 0, rollout_top_k: 10, seed, foul_lambda: 0.0 });
  selected = res.dealt5.slice(0, 5);
  renderSelected();
  syncDeckSelectedClasses();
  setStatus(`Solved (random seed=${seed}).`);
  renderBoard({ top: res.place_top, middle: res.place_middle, bottom: res.place_bottom });
  renderStats(res);
}

async function seedAndSolve() {
  setStatus("Dealing…");
  const seed = Number(els.seedInput.value || 0);
  const res = await postJson("/round0/random", { n_rollouts: 0, rollout_top_k: 10, seed, foul_lambda: 0.0 });
  selected = res.dealt5.slice(0, 5);
  renderSelected();
  syncDeckSelectedClasses();
  setStatus(`Solved (seed=${seed}).`);
  renderBoard({ top: res.place_top, middle: res.place_middle, bottom: res.place_bottom });
  renderStats(res);
}

function clearAll() {
  selected = [];
  renderSelected();
  syncDeckSelectedClasses();
  renderBoard({ top: [], middle: [], bottom: [] });
  els.statsText.value = "";
  setStatus("");
}

els.solveBtn.addEventListener("click", () => solveSelected().catch((e) => setStatus(String(e))));
els.seedBtn.addEventListener("click", () => seedAndSolve().catch((e) => setStatus(String(e))));
els.randomBtn.addEventListener("click", () => randomAndSolve().catch((e) => setStatus(String(e))));
els.clearBtn.addEventListener("click", clearAll);
els.copyStatsBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(els.statsText.value || "");
    setStatus("Copied.");
  } catch (e) {
    setStatus("Copy failed (browser blocked clipboard).");
  }
});

if (els.saveFeedbackBtn) {
  els.saveFeedbackBtn.addEventListener("click", () => saveFeedback().catch((e) => setStatus(String(e))));
}

if (els.noneTop9Btn) {
  els.noneTop9Btn.addEventListener("click", () => saveNoneTop9().catch((e) => setStatus(String(e))));
}

if (els.clearAcceptableBtn) {
  els.clearAcceptableBtn.addEventListener("click", () => {
    acceptable = [];
    syncCandidateSelectionClasses();
    updateAcceptableUI();
  });
}

if (els.addAcceptableBtn) {
  els.addAcceptableBtn.addEventListener("click", () => {
    if (!manualIsComplete()) return;
    const p = manualGetPlacement();
    const placement = { top: p.top, middle: p.middle, bottom: p.bottom };
    const k = placementKey(placement);
    if (acceptable.findIndex((a) => placementKey(a) === k) >= 0) {
      setStatus("That placement is already marked acceptable.");
      return;
    }
    if (acceptable.length >= MAX_ACCEPTABLE) {
      setStatus(`Max ${MAX_ACCEPTABLE} acceptable selections.`);
      return;
    }
    acceptable = acceptable.concat([{ ...placement, source: "manual" }]);
    syncCandidateSelectionClasses();
    updateAcceptableUI();
  });
}

function isTypingTarget(t) {
  if (!t) return false;
  const el = /** @type {HTMLElement} */ (t);
  const tag = (el.tagName || "").toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select") return true;
  if (el.isContentEditable) return true;
  return false;
}

// Hotkeys for faster labeling:
// - "1": new random hand (Random + Set)
// - "2": submit feedback (Save acceptable)
document.addEventListener("keydown", (e) => {
  if (e.repeat) return;
  if (isTypingTarget(e.target)) return;
  if (e.key === "1") {
    e.preventDefault();
    // avoid accidentally carrying notes forward
    if (els.feedbackNote) els.feedbackNote.value = "";
    randomAndSolve().catch((err) => setStatus(String(err)));
  } else if (e.key === "2") {
    e.preventDefault();
    if (!lastSolveResponse) {
      setStatus("No hand yet. Press 1 for a random hand.");
      return;
    }
    saveFeedback().catch((err) => setStatus(String(err)));
  }
});

if (els.manualLoadBtn) els.manualLoadBtn.addEventListener("click", () => manualLoadFromSolver());
if (els.manualResetBtn) els.manualResetBtn.addEventListener("click", () => lastSolveResponse && manualResetToPool(lastSolveResponse.dealt5));
wireManualDnD();

renderDeck();
renderSelected();
renderBoard({ top: [], middle: [], bottom: [] });
enableManualControls(false);

