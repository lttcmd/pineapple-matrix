// Multi-round labeling page (single board) for R0 -> R1 -> R2

const RANKS = "23456789TJQKA";
const SUITS = ["♠", "♥", "♦", "♣"];

function cardToLabel(cid) {
  const id = Number(cid);
  const suitIdx = Math.floor(id / 13);
  const rankIdx = id % 13;
  return { rank: RANKS[rankIdx], suit: SUITS[suitIdx], suitIdx };
}

function cidToPretty(cid) {
  const c = cardToLabel(cid);
  return `${c.rank}${c.suit}`;
}

function idsToPretty(ids) {
  return (ids || []).map((x) => cidToPretty(x));
}

function makeCardEl(cid, { small = false, draggable = false } = {}) {
  const c = cardToLabel(cid);
  const el = document.createElement("div");
  el.className = small ? "card miniCard" : "slotCard";
  el.dataset.cid = String(cid);

  const r = document.createElement("div");
  r.className = "rank";
  r.textContent = c.rank;
  const s = document.createElement("div");
  s.className = `suit s${c.suitIdx}`;
  s.textContent = c.suit;
  el.appendChild(r);
  el.appendChild(s);

  if (draggable) {
    el.draggable = true;
    el.addEventListener("dragstart", (e) => {
      e.dataTransfer.setData("text/plain", String(cid));
      e.dataTransfer.effectAllowed = "move";
    });
  }
  return el;
}

function clearNode(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function fmt(obj) {
  return JSON.stringify(obj, null, 2);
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

function randomSeed() {
  let seed = 0;
  try {
    const buf = new Uint32Array(1);
    crypto.getRandomValues(buf);
    seed = Number(buf[0] >>> 0);
  } catch (_e) {
    seed = (Date.now() ^ (Math.random() * 0xffffffff)) >>> 0;
  }
  return seed;
}

const els = {
  status: document.getElementById("status"),
  seedInput: document.getElementById("seedInput"),
  randomSeedBtn: document.getElementById("randomSeedBtn"),
  clearAllBtn: document.getElementById("clearAllBtn"),

  rowTop: document.getElementById("rowTop"),
  rowMiddle: document.getElementById("rowMiddle"),
  rowBottom: document.getElementById("rowBottom"),

  discardTray: document.getElementById("discardTray"),

  // R0
  r0GenerateBtn: document.getElementById("r0GenerateBtn"),
  r0NoneBtn: document.getElementById("r0NoneBtn"),
  r0SubmitBtn: document.getElementById("r0SubmitBtn"),
  r0Note: document.getElementById("r0Note"),

  // R1
  r1GenerateBtn: document.getElementById("r1GenerateBtn"),
  r1NoneBtn: document.getElementById("r1NoneBtn"),
  r1SubmitBtn: document.getElementById("r1SubmitBtn"),
  r1Hint: document.getElementById("r1Hint"),
  r1Note: document.getElementById("r1Note"),

  // R2
  r2GenerateBtn: document.getElementById("r2GenerateBtn"),
  r2NoneBtn: document.getElementById("r2NoneBtn"),
  r2SubmitBtn: document.getElementById("r2SubmitBtn"),
  r2Hint: document.getElementById("r2Hint"),
  r2Note: document.getElementById("r2Note"),

  // Candidates
  candTitle: document.getElementById("candTitle"),
  candidateList: document.getElementById("candidateList"),

  debugText: document.getElementById("debugText"),
  copyDebugBtn: document.getElementById("copyDebugBtn"),
};

function setStatus(msg) {
  els.status.textContent = msg || "";
}

// ---- State ----

let stage = "r0"; // r0 | r1 | r2

let locked = { top: [], middle: [], bottom: [], discard: [] };

// "current round" deal ids and where they currently are
let dealIds = []; // current round cards (5 for r0, 3 for r1/r2)
/** @type {Record<number, 'top'|'middle'|'bottom'|'pool'|'discard'>} */
let loc = {};

let r0_dealt5 = [];
let r0_candidates = [];
let r1_board_before = null;
let r1_candidates = [];
let r2_board_before = null;
let r2_candidates = [];

let appliedIdx = null; // currently applied candidate index (or null if manual)

function setStage(s) {
  stage = s;
  els.candTitle.textContent = stage === "r0" ? "Round 0 candidates" : stage === "r1" ? "Round 1 candidates" : "Round 2 candidates";
  renderCandidates();
  updateUI();
}

function boardNow() {
  // locked + current deal cards placed on rows
  const t = [...(locked.top || [])];
  const m = [...(locked.middle || [])];
  const b = [...(locked.bottom || [])];
  for (const cid of dealIds) {
    const where = loc[cid];
    if (where === "top") t.push(cid);
    else if (where === "middle") m.push(cid);
    else if (where === "bottom") b.push(cid);
  }
  return { top: t, middle: m, bottom: b, discard: [...(locked.discard || [])] };
}

function capForRow(row) {
  return row === "top" ? 3 : 5;
}

function canDropToRow(row, cid) {
  // Only allow moving current deal cards
  if (!dealIds.includes(cid)) return false;
  if (loc[cid] === row) return true;
  const cur = boardNow();
  const cap = capForRow(row);
  const arr = row === "top" ? cur.top : row === "middle" ? cur.middle : cur.bottom;
  if (arr.length >= cap) return false;
  // also ensure we don't exceed with this placement (since cid not yet in arr if moving)
  return true;
}

function ensureDnDZone(node, onDropCid) {
  node.addEventListener("dragover", (e) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = "move";
  });
  node.addEventListener("drop", (e) => {
    e.preventDefault();
    const cid = Number(e.dataTransfer.getData("text/plain"));
    if (!Number.isFinite(cid)) return;
    onDropCid(cid);
  });
}

function renderBoard() {
  const cur = boardNow();

  const fill = (node, row, cap) => {
    clearNode(node);
    for (let i = 0; i < cap; i++) {
      const slot = document.createElement("div");
      slot.className = "slot";
      ensureDnDZone(slot, (cid) => {
        if (!canDropToRow(row, cid)) return;
        loc[cid] = row;
        appliedIdx = null;
        updateUI();
      });

      const arr = row === "top" ? cur.top : row === "middle" ? cur.middle : cur.bottom;
      if (i < arr.length) {
        const cid = arr[i];
        const isMovable = dealIds.includes(cid);
        const card = makeCardEl(cid, { small: false, draggable: isMovable });
        slot.appendChild(card);
      }

      node.appendChild(slot);
    }
  };

  fill(els.rowTop, "top", 3);
  fill(els.rowMiddle, "middle", 5);
  fill(els.rowBottom, "bottom", 5);
}

function renderTrays() {
  clearNode(els.discardTray);

  // Discard tray: shows full discard pile + current round cards not on board.
  // Drop behavior:
  // - Round0: dropping a deal card here means "pool" (since no discard yet)
  // - Round1/2: dropping toggles discard <-> pool, enforcing exactly 1 discard.
  ensureDnDZone(els.discardTray, (cid) => {
    if (!dealIds.includes(cid)) return;
    if (stage === "r0") {
      loc[cid] = "pool";
    } else {
      const cur = loc[cid] || "pool";
      if (cur === "discard") {
        loc[cid] = "pool";
      } else {
        // ensure only one discard: move any existing discard back to pool
        for (const other of dealIds) {
          if (other !== cid && (loc[other] || "pool") === "discard") loc[other] = "pool";
        }
        loc[cid] = "discard";
      }
    }
    appliedIdx = null;
    updateUI();
  });

  // Render current-round cards not on board (pool + discard)
  for (const cid of dealIds) {
    const where = loc[cid] || "pool";
    if (where === "top" || where === "middle" || where === "bottom") continue;
    const mini = makeCardEl(cid, { small: true, draggable: true });
    mini.classList.add("miniCard");
    if (where === "discard") mini.classList.add("trayDiscarded");
    els.discardTray.appendChild(mini);
  }

  // Render locked discards (not draggable) after current-round cards
  for (const cid of locked.discard || []) {
    const mini = makeCardEl(cid, { small: true, draggable: false });
    mini.classList.add("miniCard", "trayLockedDiscard");
    els.discardTray.appendChild(mini);
  }
}

function currentRoundValid() {
  if (stage === "r0") {
    // all 5 placed (no pool)
    const all = dealIds.map((cid) => loc[cid] || "pool");
    const ok = all.every((x) => x === "top" || x === "middle" || x === "bottom");
    return { ok, why: ok ? "" : "Place all 5 cards onto the board." };
  }

  // r1/r2: exactly 2 placed + 1 discarded
  const counts = { top: 0, middle: 0, bottom: 0, pool: 0, discard: 0 };
  for (const cid of dealIds) counts[loc[cid] || "pool"]++;
  if (counts.pool !== 0) return { ok: false, why: "Move all 3 cards (2 to board, 1 to discard)." };
  if (counts.discard !== 1) return { ok: false, why: "Need exactly 1 card in discard." };
  const placed = counts.top + counts.middle + counts.bottom;
  if (placed !== 2) return { ok: false, why: "Need exactly 2 cards placed on the board." };
  return { ok: true, why: "" };
}

function manualAsAcceptable() {
  if (stage === "r0") {
    const p = { top: [], middle: [], bottom: [] };
    for (const cid of dealIds) {
      const w = loc[cid];
      if (w === "top") p.top.push(cid);
      else if (w === "middle") p.middle.push(cid);
      else if (w === "bottom") p.bottom.push(cid);
    }
    return p;
  }
  // r1/r2 action
  const a = { place_top: [], place_middle: [], place_bottom: [], discard_card: null, score: null, idx: null };
  for (const cid of dealIds) {
    const w = loc[cid];
    if (w === "top") a.place_top.push(cid);
    else if (w === "middle") a.place_middle.push(cid);
    else if (w === "bottom") a.place_bottom.push(cid);
    else if (w === "discard") a.discard_card = cid;
  }
  return a;
}

function applyCandidate(idx) {
  appliedIdx = idx;
  // reset all current cards to pool
  for (const cid of dealIds) loc[cid] = "pool";

  if (stage === "r0") {
    const c = r0_candidates[idx];
    if (!c) return;
    (c.top || []).forEach((cid) => (loc[Number(cid)] = "top"));
    (c.middle || []).forEach((cid) => (loc[Number(cid)] = "middle"));
    (c.bottom || []).forEach((cid) => (loc[Number(cid)] = "bottom"));
  } else if (stage === "r1") {
    const a = r1_candidates[idx];
    if (!a) return;
    (a.place_top || []).forEach((cid) => (loc[Number(cid)] = "top"));
    (a.place_middle || []).forEach((cid) => (loc[Number(cid)] = "middle"));
    (a.place_bottom || []).forEach((cid) => (loc[Number(cid)] = "bottom"));
    if (typeof a.discard_card === "number") loc[Number(a.discard_card)] = "discard";
  } else {
    const a = r2_candidates[idx];
    if (!a) return;
    (a.place_top || []).forEach((cid) => (loc[Number(cid)] = "top"));
    (a.place_middle || []).forEach((cid) => (loc[Number(cid)] = "middle"));
    (a.place_bottom || []).forEach((cid) => (loc[Number(cid)] = "bottom"));
    if (typeof a.discard_card === "number") loc[Number(a.discard_card)] = "discard";
  }
}

function renderCandidates() {
  clearNode(els.candidateList);

  const cands = stage === "r0" ? r0_candidates : stage === "r1" ? r1_candidates : r2_candidates;
  (cands || []).slice(0, 9).forEach((c, idx) => {
    const item = document.createElement("div");
    item.className = "candItem";

    const hdr = document.createElement("div");
    hdr.className = "candHdr";

    const label = document.createElement("span");
    const score = stage === "r0" ? Number(c.score_total) : Number(c.score);
    label.textContent = ` #${idx + 1} score=${score.toFixed(3)}`;
    hdr.appendChild(label);

    const rows = document.createElement("div");
    rows.className = "candRows";

    const mkRow = (lab, ids, cap) => {
      const row = document.createElement("div");
      row.className = "candRow";
      const l = document.createElement("div");
      l.className = "candLab";
      l.textContent = lab;
      const cards = document.createElement("div");
      cards.className = "candCards";
      const arr = ids || [];
      arr.forEach((cid) => {
        const m = makeCardEl(cid, { small: true, draggable: false });
        m.classList.add("miniCard");
        cards.appendChild(m);
      });
      const need = Math.max(0, Number(cap || 0) - arr.length);
      for (let i = 0; i < need; i++) {
        const ph = document.createElement("div");
        ph.className = "miniCard miniPlaceholder";
        cards.appendChild(ph);
      }
      row.appendChild(l);
      row.appendChild(cards);
      return row;
    };

    if (stage === "r0") {
      rows.appendChild(mkRow("T", c.top || [], 3));
      rows.appendChild(mkRow("M", c.middle || [], 5));
      rows.appendChild(mkRow("B", c.bottom || [], 5));
    } else {
      // show resulting board after action.
      // IMPORTANT: start from LOCKED board only (not the live boardNow),
      // otherwise currently-applied deal cards get duplicated in previews.
      const base = { top: locked.top || [], middle: locked.middle || [], bottom: locked.bottom || [] };
      const t = [...base.top, ...(c.place_top || [])];
      const m = [...base.middle, ...(c.place_middle || [])];
      const b = [...base.bottom, ...(c.place_bottom || [])];
      rows.appendChild(mkRow("T", t, 3));
      rows.appendChild(mkRow("M", m, 5));
      rows.appendChild(mkRow("B", b, 5));
      rows.appendChild(mkRow("D", typeof c.discard_card === "number" ? [c.discard_card] : [], 1));
    }

    item.appendChild(hdr);
    item.appendChild(rows);

    item.addEventListener("click", () => {
      applyCandidate(idx);
      updateUI();
    });

    if (appliedIdx === idx) item.classList.add("selected");

    els.candidateList.appendChild(item);
  });
}

function updateUI() {
  renderBoard();
  renderTrays();
  renderCandidates();

  const placedLocked = locked.top.length + locked.middle.length + locked.bottom.length;

  // Enable round generate buttons (only in that stage and only when not currently dealing)
  els.r1GenerateBtn.disabled = !(stage === "r1" && placedLocked === 5 && dealIds.length === 0);
  els.r2GenerateBtn.disabled = !(stage === "r2" && placedLocked === 7 && dealIds.length === 0);

  // Validity + enabling
  const v = currentRoundValid();

  if (stage === "r0") {
    els.r0SubmitBtn.disabled = !v.ok;
  } else if (stage === "r1") {
    els.r1SubmitBtn.disabled = !v.ok;
    els.r1Hint.textContent = v.ok ? "" : v.why;
  } else {
    els.r2SubmitBtn.disabled = !v.ok;
    els.r2Hint.textContent = v.ok ? "" : v.why;
  }

  // None preferred buttons: enable when a candidate is selected
  els.r0NoneBtn.disabled = !(stage === "r0" && appliedIdx != null);
  els.r1NoneBtn.disabled = !(stage === "r1" && appliedIdx != null);
  els.r2NoneBtn.disabled = !(stage === "r2" && appliedIdx != null);

  els.debugText.value = fmt({
    stage,
    locked,
    dealIds,
    loc,
    appliedIdx,
  });
}

// ---- Actions ----

async function r0Generate() {
  setStatus("Generating Round0…");
  setStage("r0");
  const seed = Number(els.seedInput.value || 0);
  const res = await postJson("/round0/random", { n_rollouts: 0, rollout_top_k: 10, seed, foul_lambda: 0.0 });
  r0_dealt5 = res.dealt5 || [];
  r0_candidates = (res.top_candidates || []).slice(0, 9);
  locked = { top: [], middle: [], bottom: [], discard: [] };
  dealIds = [...r0_dealt5];
  loc = {};
  for (const cid of dealIds) loc[cid] = "pool";
  if (r0_candidates[0]) applyCandidate(0);
  setStatus("Round0 ready.");
  updateUI();
}

async function r0SubmitLock() {
  const v = currentRoundValid();
  if (!v.ok) {
    setStatus(v.why);
    return;
  }
  const chosen =
    appliedIdx != null && stage === "r0" && r0_candidates[appliedIdx]
      ? { top: r0_candidates[appliedIdx].top || [], middle: r0_candidates[appliedIdx].middle || [], bottom: r0_candidates[appliedIdx].bottom || [] }
      : manualAsAcceptable();
  setStatus("Submitting Round0…");
  const note = String(els.r0Note.value || "");
  await postJson("/round0/feedback", {
    dealt5: r0_dealt5,
    acceptable: [{ top: chosen.top || [], middle: chosen.middle || [], bottom: chosen.bottom || [] }],
    note,
  });

  // lock current board arrangement (what's on the board now)
  const cur = boardNow();
  locked = { top: cur.top, middle: cur.middle, bottom: cur.bottom, discard: [] };
  dealIds = [];
  loc = {};
  appliedIdx = null;
  setStage("r1");
  setStatus("Round0 submitted + locked. Ready for Round1 generate.");
  updateUI();
}

async function r1Generate() {
  if (locked.top.length + locked.middle.length + locked.bottom.length !== 5) return;
  setStage("r1");
  setStatus("Generating Round1…");
  const seed = Number(els.seedInput.value || 0);
  r1_board_before = { top: [...locked.top], middle: [...locked.middle], bottom: [...locked.bottom], discard: [...locked.discard] };
  const dealRes = await postJson("/round1/deal", { ...r1_board_before, seed });
  dealIds = [...(dealRes.deal3 || [])];
  loc = {};
  for (const cid of dealIds) loc[cid] = "pool";
  const sol = await postJson("/round1/solve", { ...r1_board_before, deal: dealIds, top_k: 10 });
  r1_candidates = (sol.top_candidates || []).slice(0, 9);
  // apply best action
  if (r1_candidates[0]) applyCandidate(0);
  setStatus("Round1 ready.");
  updateUI();
}

async function r1SubmitLock() {
  const v = currentRoundValid();
  if (!v.ok) {
    setStatus(v.why);
    return;
  }
  if (!r1_board_before) {
    setStatus("Round1 not generated yet.");
    return;
  }
  const chosen =
    appliedIdx != null && stage === "r1" && r1_candidates[appliedIdx]
      ? r1_candidates[appliedIdx]
      : manualAsAcceptable();
  setStatus("Submitting Round1…");
  const note = String(els.r1Note.value || "");
  await postJson("/round1/feedback", {
    board: r1_board_before,
    deal: dealIds,
    acceptable: [
      {
        place_top: chosen.place_top || [],
        place_middle: chosen.place_middle || [],
        place_bottom: chosen.place_bottom || [],
        discard_card: typeof chosen.discard_card === "number" ? chosen.discard_card : null,
        score: typeof chosen.score === "number" ? chosen.score : null,
        idx: typeof chosen.idx === "number" ? chosen.idx : null,
      },
    ],
    note,
  });

  // lock current applied board
  const cur = boardNow();
  // commit discard for this round
  const discCid = dealIds.find((cid) => loc[cid] === "discard");
  locked = {
    top: cur.top,
    middle: cur.middle,
    bottom: cur.bottom,
    discard: [...locked.discard, ...(typeof discCid === "number" ? [discCid] : [])],
  };
  dealIds = [];
  loc = {};
  appliedIdx = null;
  setStage("r2");
  setStatus("Round1 submitted + locked. Ready for Round2 generate.");
  updateUI();
}

async function r2Generate() {
  if (locked.top.length + locked.middle.length + locked.bottom.length !== 7) return;
  setStage("r2");
  setStatus("Generating Round2…");
  const seed = Number(els.seedInput.value || 0);
  r2_board_before = { top: [...locked.top], middle: [...locked.middle], bottom: [...locked.bottom], discard: [...locked.discard] };
  const dealRes = await postJson("/round2/deal", { ...r2_board_before, seed });
  dealIds = [...(dealRes.deal3 || [])];
  loc = {};
  for (const cid of dealIds) loc[cid] = "pool";
  const sol = await postJson("/round2/solve", { ...r2_board_before, deal: dealIds, top_k: 10 });
  r2_candidates = (sol.top_candidates || []).slice(0, 9);
  if (r2_candidates[0]) applyCandidate(0);
  setStatus("Round2 ready.");
  updateUI();
}

async function r2SubmitLock() {
  const v = currentRoundValid();
  if (!v.ok) {
    setStatus(v.why);
    return;
  }
  if (!r2_board_before) {
    setStatus("Round2 not generated yet.");
    return;
  }
  const chosen =
    appliedIdx != null && stage === "r2" && r2_candidates[appliedIdx]
      ? r2_candidates[appliedIdx]
      : manualAsAcceptable();
  setStatus("Submitting Round2…");
  const note = String(els.r2Note.value || "");
  await postJson("/round2/feedback", {
    board: r2_board_before,
    deal: dealIds,
    acceptable: [
      {
        place_top: chosen.place_top || [],
        place_middle: chosen.place_middle || [],
        place_bottom: chosen.place_bottom || [],
        discard_card: typeof chosen.discard_card === "number" ? chosen.discard_card : null,
        score: typeof chosen.score === "number" ? chosen.score : null,
        idx: typeof chosen.idx === "number" ? chosen.idx : null,
      },
    ],
    note,
  });

  const cur = boardNow();
  const discCid = dealIds.find((cid) => loc[cid] === "discard");
  locked = {
    top: cur.top,
    middle: cur.middle,
    bottom: cur.bottom,
    discard: [...locked.discard, ...(typeof discCid === "number" ? [discCid] : [])],
  };
  dealIds = [];
  loc = {};
  appliedIdx = null;
  setStatus("Round2 submitted + locked.");
  updateUI();
}

function clearAll() {
  locked = { top: [], middle: [], bottom: [], discard: [] };
  dealIds = [];
  loc = {};
  r0_dealt5 = [];
  r0_candidates = [];
  r1_board_before = null;
  r1_candidates = [];
  r2_board_before = null;
  r2_candidates = [];
  appliedIdx = null;
  els.r0Note.value = "";
  els.r1Note.value = "";
  els.r2Note.value = "";
  setStage("r0");
  setStatus("");
  updateUI();
}

// ---- Wire events ----

els.randomSeedBtn.addEventListener("click", () => {
  els.seedInput.value = String(randomSeed());
});

els.clearAllBtn.addEventListener("click", clearAll);

els.r0GenerateBtn.addEventListener("click", () => r0Generate().catch((e) => setStatus(String(e))));
els.r0SubmitBtn.addEventListener("click", () => r0SubmitLock().catch((e) => setStatus(String(e))));
els.r0NoneBtn.addEventListener("click", () => {
  appliedIdx = null;
  setStatus("No preferred candidate (Round0). Using manual board.");
  updateUI();
});

els.r1GenerateBtn.addEventListener("click", () => r1Generate().catch((e) => setStatus(String(e))));
els.r1SubmitBtn.addEventListener("click", () => r1SubmitLock().catch((e) => setStatus(String(e))));
els.r1NoneBtn.addEventListener("click", () => {
  appliedIdx = null;
  setStatus("No preferred candidate (Round1). Using manual action.");
  updateUI();
});

els.r2GenerateBtn.addEventListener("click", () => r2Generate().catch((e) => setStatus(String(e))));
els.r2SubmitBtn.addEventListener("click", () => r2SubmitLock().catch((e) => setStatus(String(e))));
els.r2NoneBtn.addEventListener("click", () => {
  appliedIdx = null;
  setStatus("No preferred candidate (Round2). Using manual action.");
  updateUI();
});

els.copyDebugBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(els.debugText.value || "");
    setStatus("Copied.");
  } catch {
    setStatus("Copy failed (browser blocked clipboard).");
  }
});

// init
setStage("r0");
updateUI();

