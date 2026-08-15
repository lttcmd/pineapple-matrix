const RANKS = "23456789TJQKA";
const SUITS = ["♠", "♥", "♦", "♣"];

function cardToLabel(cid) {
  const id = Number(cid);
  const suitIdx = Math.floor(id / 13);
  const rankIdx = id % 13;
  return { rank: RANKS[rankIdx], suit: SUITS[suitIdx], suitIdx };
}

function cardToText(cid) {
  const c = cardToLabel(cid);
  return `${c.rank}${c.suit}`;
}

function formatCardList(ids) {
  if (!ids || !ids.length) return "-";
  return ids.map((cid) => cardToText(cid)).join(" ");
}

function formatBoardBlock(label, board) {
  const lines = [];
  lines.push(`${label} board`);
  lines.push(`Top: ${formatCardList(board.top)}`);
  lines.push(`Middle: ${formatCardList(board.middle)}`);
  lines.push(`Bottom: ${formatCardList(board.bottom)}`);
  return lines.join("\n");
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
    attachTouchDrag(el, cid);
  }
  return el;
}

function makeMiniCardEl(cid) {
  return makeCardEl(cid, { small: true });
}

function clearNode(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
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
  seedInput: document.getElementById("seedInput"),
  acceptBtn: document.getElementById("acceptBtn"),
  nextHandBtn: document.getElementById("nextHandBtn"),
  status: document.getElementById("status"),
  roundLabel: document.getElementById("roundLabel"),
  dealLabel: document.getElementById("dealLabel"),
  dealTray: document.getElementById("dealTray"),
  discardTray: document.getElementById("discardTray"),
  playerTop: document.getElementById("playerTop"),
  playerMiddle: document.getElementById("playerMiddle"),
  playerBottom: document.getElementById("playerBottom"),
  botTop: document.getElementById("botTop"),
  botMiddle: document.getElementById("botMiddle"),
  botBottom: document.getElementById("botBottom"),
  playerScoreWrap: document.getElementById("playerScoreWrap"),
  botScoreWrap: document.getElementById("botScoreWrap"),
  scoreHint: document.getElementById("scoreHint"),
  playerScore: document.getElementById("playerScore"),
  botScore: document.getElementById("botScore"),
  playerTotal: document.getElementById("playerTotal"),
  botTotal: document.getElementById("botTotal"),
  endMessage: document.getElementById("endMessage"),
  botLog: document.getElementById("botLog"),
  fbToggleBtn: document.getElementById("fbToggleBtn"),
  fbWindow: document.getElementById("fbWindow"),
  fbWindowBar: document.getElementById("fbWindowBar"),
  fbWindowClose: document.getElementById("fbWindowClose"),
  // Feedback panel elements
  fbRoundSelect: document.getElementById("fbRoundSelect"),
  fbDealWrap: document.getElementById("fbDealWrap"),
  fbDeal: document.getElementById("fbDeal"),
  fbBotActionBoard: document.getElementById("fbBotActionBoard"),
  fbCandWrap: document.getElementById("fbCandWrap"),
  fbCandList: document.getElementById("fbCandList"),
  fbNoneTop9Btn: document.getElementById("fbNoneTop9Btn"),
  fbClearBtn: document.getElementById("fbClearBtn"),
  fbSaveBtn: document.getElementById("fbSaveBtn"),
  fbHint: document.getElementById("fbHint"),
  fbNote: document.getElementById("fbNote"),
  fbAcceptableWrap: document.getElementById("fbAcceptableWrap"),
  fbAcceptableCount: document.getElementById("fbAcceptableCount"),
  fbAcceptableList: document.getElementById("fbAcceptableList"),
};

function setStatus(msg) {
  els.status.textContent = msg || "";
}

let handIndex = 0;
let round = 0;
let dealIds = [];
let loc = {};
let botRevealed = false;
let dealsByRound = { 0: [], 1: [], 2: [], 3: [], 4: [] };
const MAX_HANDS = 100;
let runningPlayerTotal = 0;
let runningBotTotal = 0;
let handsPlayed = 0;
let touchDragCid = null;
let touchGhostEl = null;
let gameOver = false;
let botDecisionLog = [];
let currentHandSeed = 0;

// ── Fantasy Land state ────────────────────────────────────────────────────────
let playerFlNext = false;
let botFlNext = false;
let flExcludeCards = [];

function isFantasyLand(top) {
  if (!top || top.length !== 3) return false;
  const ranks = top.map((cid) => cid % 13);
  const r = ranks.slice().sort((a, b) => a - b);
  if (r[0] === r[1] && r[1] === r[2]) return true;
  if ((r[0] === r[1] || r[1] === r[2]) && r[1] >= 10) return true;
  return false;
}

function showFlBanner(msg) {
  const el = document.getElementById("flBanner");
  if (!el) return;
  el.textContent = msg;
  el.classList.remove("hidden");
}

function hideFlBanner() {
  const el = document.getElementById("flBanner");
  if (el) el.classList.add("hidden");
}

// Feedback panel state
let fbAcceptable = [];
let fbSelectedRound = null;
const MAX_FB_ACCEPTABLE = 3;

const player = { top: [], middle: [], bottom: [], discard: [] };
const bot = { top: [], middle: [], bottom: [], discard: [] };

function randomSeed() {
  return Math.floor(Math.random() * 1_000_000_000);
}

function setNewHandSeed() {
  currentHandSeed = randomSeed();
}

function currentSeed() {
  return currentHandSeed;
}

function syncSeedInput() {
  els.seedInput.value = String(currentHandSeed);
}

function seedFor(roundIdx, { botSeed = false } = {}) {
  const base = currentSeed();
  const offset = botSeed ? 100000 : 0;
  return base + handIndex * 100 + roundIdx + offset;
}

function boardNow() {
  const t = [...player.top];
  const m = [...player.middle];
  const b = [...player.bottom];
  for (const cid of dealIds) {
    const where = loc[cid];
    if (where === "top") t.push(cid);
    else if (where === "middle") m.push(cid);
    else if (where === "bottom") b.push(cid);
  }
  return { top: t, middle: m, bottom: b, discard: [...player.discard] };
}

function cloneBoard(b) {
  return {
    top: [...(b.top || [])],
    middle: [...(b.middle || [])],
    bottom: [...(b.bottom || [])],
    discard: [...(b.discard || [])],
  };
}

function handId() {
  const seed = currentSeed();
  return `seed${seed}-hand${handIndex}`;
}

function applyBotAction(board, action) {
  const next = cloneBoard(board);
  (action.place_top || []).forEach((cid) => next.top.push(cid));
  (action.place_middle || []).forEach((cid) => next.middle.push(cid));
  (action.place_bottom || []).forEach((cid) => next.bottom.push(cid));
  if (typeof action.discard_card === "number") next.discard.push(action.discard_card);
  return next;
}

function rankLabel(rank) {
  const labels = { 14: "A", 13: "K", 12: "Q", 11: "J", 10: "T" };
  if (labels[rank]) return labels[rank];
  return String(rank);
}

function parseRepeatedRank(desc, count) {
  const m = desc.match(/\(([^)]+)\)/);
  if (!m) return null;
  const s = m[1];
  if (s.includes(",")) {
    const parts = s.split(",").map((x) => Number(x.trim())).filter((x) => Number.isFinite(x));
    return parts.length ? parts[0] : null;
  }
  if (s.length % count !== 0) return null;
  const chunk = s.length / count;
  const v = Number(s.slice(0, chunk));
  return Number.isFinite(v) ? v : null;
}

function formatTopDesc(desc) {
  if (!desc) return "High";
  if (desc.startsWith("pair(")) {
    const r = parseRepeatedRank(desc, 2);
    return r ? `Pair ${rankLabel(r)}'s` : "Pair";
  }
  if (desc.startsWith("trips(")) {
    const r = parseRepeatedRank(desc, 3);
    return r ? `Trip ${rankLabel(r)}'s` : "Trips";
  }
  if (desc.startsWith("high(")) {
    const r = parseRepeatedRank(desc, 3);
    return r ? `High ${rankLabel(r)}` : "High Card";
  }
  return desc;
}

function formatFiveDesc(desc) {
  if (!desc) return "";
  const map = {
    full_house: "Full House",
    straight_flush: "Straight Flush",
    royal_flush: "Royal Flush",
  };
  if (map[desc]) return map[desc];
  return String(desc)
    .split("_")
    .map((s) => (s ? s[0].toUpperCase() + s.slice(1) : s))
    .join(" ");
}

function formatSigned(value) {
  if (typeof value !== "number" || Number.isNaN(value)) return "+0";
  return value >= 0 ? `+${value}` : `${value}`;
}

function rowPoint(rowWins, who, row) {
  if (!rowWins) return 0;
  return rowWins[row] === who ? 1 : 0;
}

function buildScoreHtml(score, vs, who) {
  const lines = [];
  lines.push(`<div class="scoreLine"><span>${formatTopDesc(score.top_desc)} |</span><span>+${score.top_royalty}</span></div>`);
  lines.push(`<div class="scoreLine"><span>${formatFiveDesc(score.middle_desc)} |</span><span>+${score.middle_royalty}</span></div>`);
  lines.push(`<div class="scoreLine"><span>${formatFiveDesc(score.bottom_desc)} |</span><span>+${score.bottom_royalty}</span></div>`);

  const rowWins = vs?.detail?.row_wins || {};
  lines.push(`<div class="scoreLine"><span>Top |</span><span>+${rowPoint(rowWins, who, "top")}</span></div>`);
  lines.push(`<div class="scoreLine"><span>Middle |</span><span>+${rowPoint(rowWins, who, "middle")}</span></div>`);
  lines.push(`<div class="scoreLine"><span>Bottom |</span><span>+${rowPoint(rowWins, who, "bottom")}</span></div>`);
  lines.push(`<div class="scoreLine"><span>SCOOP BONUS |</span><span>+${vs?.[who]?.scoop ? 3 : 0}</span></div>`);
  const total = (score?.score || 0) + (vs?.[who]?.total || 0);
  lines.push(`<div class="scoreLine"><span>TOTAL |</span><span>${formatSigned(total)}</span></div>`);
  return lines.join("");
}

function updateRunningTotals() {
  if (!els.playerTotal || !els.botTotal) return;
  const n = Math.max(1, handsPlayed);
  const pAvg = (runningPlayerTotal / n).toFixed(2);
  const bAvg = (runningBotTotal / n).toFixed(2);
  els.playerTotal.textContent = `${formatSigned(runningPlayerTotal)} (avg ${pAvg})`;
  els.botTotal.textContent = `${formatSigned(runningBotTotal)} (avg ${bAvg})`;
  els.playerTotal.classList.remove("isWinner", "isLoser");
  els.botTotal.classList.remove("isWinner", "isLoser");
  if (runningPlayerTotal > runningBotTotal) {
    els.playerTotal.classList.add("isWinner");
    els.botTotal.classList.add("isLoser");
  } else if (runningBotTotal > runningPlayerTotal) {
    els.botTotal.classList.add("isWinner");
    els.playerTotal.classList.add("isLoser");
  }
}

function appendBotLog(text) {
  if (!els.botLog) return;
  if (els.botLog.textContent) {
    els.botLog.textContent += `\n\n${text}`;
  } else {
    els.botLog.textContent = text;
  }
}

function formatBotDecisionEntry(entry) {
  const lines = [];
  lines.push(`Round ${entry.round}`);
  lines.push(`Deal: ${JSON.stringify(entry.deal)}`);
  lines.push(`Action: ${JSON.stringify(entry.action)}`);
  lines.push(`Top Candidate: ${JSON.stringify(entry.topCandidate, null, 2)}`);
  return lines.join("\n");
}

function flushBotLogForHand(handLabel, entries, totalsText = "") {
  if (!entries.length) return;
  const header = `Hand ${handLabel}`;
  const body = entries.map(formatBotDecisionEntry).join("\n\n");
  const footer = totalsText ? `\n\n${totalsText}` : "";
  appendBotLog(`${header}\n${body}${footer}`);
}

function createTouchGhost(cid) {
  const ghost = makeCardEl(cid, { small: false, draggable: false });
  ghost.classList.add("dragGhost");
  return ghost;
}

function positionTouchGhost(ghost, touch) {
  const size = ghost.getBoundingClientRect();
  const x = touch.clientX - size.width / 2;
  const y = touch.clientY - size.height / 2;
  ghost.style.transform = `translate(${x}px, ${y}px)`;
}

function clearTouchGhost() {
  if (touchGhostEl && touchGhostEl.parentNode) {
    touchGhostEl.parentNode.removeChild(touchGhostEl);
  }
  touchGhostEl = null;
  touchDragCid = null;
}

function attachTouchDrag(el, cid) {
  el.addEventListener(
    "touchstart",
    (e) => {
      if (!dealIds.includes(cid)) return;
      if (touchDragCid !== null) return;
      touchDragCid = cid;
      touchGhostEl = createTouchGhost(cid);
      document.body.appendChild(touchGhostEl);
      positionTouchGhost(touchGhostEl, e.touches[0]);
      e.preventDefault();
    },
    { passive: false }
  );

  el.addEventListener(
    "touchmove",
    (e) => {
      if (touchDragCid !== cid || !touchGhostEl) return;
      positionTouchGhost(touchGhostEl, e.touches[0]);
      e.preventDefault();
    },
    { passive: false }
  );

  el.addEventListener(
    "touchend",
    (e) => {
      if (touchDragCid !== cid) return;
      const touch = e.changedTouches[0];
      const target = document.elementFromPoint(touch.clientX, touch.clientY);
      const dropTarget = target ? target.closest("[data-drop]") : null;
      if (dropTarget) {
        const drop = dropTarget.dataset.drop;
        handleDropTo(drop, cid);
      }
      clearTouchGhost();
      updateUI();
      e.preventDefault();
    },
    { passive: false }
  );
}

function capForRow(row) {
  return row === "top" ? 3 : 5;
}

function canDropToRow(row, cid) {
  if (!dealIds.includes(cid)) return false;
  if (loc[cid] === row) return true;
  const cur = boardNow();
  const cap = capForRow(row);
  const arr = row === "top" ? cur.top : row === "middle" ? cur.middle : cur.bottom;
  return arr.length < cap;
}

function handleDropTo(drop, cid) {
  if (!dealIds.includes(cid)) return;
  if (drop === "pool") {
    loc[cid] = "pool";
    return;
  }
  if (drop === "discard") {
    if (round === 0) {
      loc[cid] = "pool";
      return;
    }
    for (const other of dealIds) {
      if (other !== cid && (loc[other] || "pool") === "discard") loc[other] = "pool";
    }
    loc[cid] = "discard";
    return;
  }
  if (drop === "top" || drop === "middle" || drop === "bottom") {
    if (!canDropToRow(drop, cid)) return;
    loc[cid] = drop;
  }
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

function renderPlayerBoard() {
  const cur = boardNow();
  const fill = (node, row, cap) => {
    clearNode(node);
    for (let i = 0; i < cap; i++) {
      const slot = document.createElement("div");
      slot.className = "slot";
      slot.dataset.drop = row;
      ensureDnDZone(slot, (cid) => {
        handleDropTo(row, cid);
        updateUI();
      });
      const arr = row === "top" ? cur.top : row === "middle" ? cur.middle : cur.bottom;
      if (i < arr.length) {
        const cid = arr[i];
        const movable = dealIds.includes(cid);
        slot.appendChild(makeCardEl(cid, { draggable: movable }));
      }
      node.appendChild(slot);
    }
  };
  fill(els.playerTop, "top", 3);
  fill(els.playerMiddle, "middle", 5);
  fill(els.playerBottom, "bottom", 5);
}

// Bot board always shows cards (no hidden-until-reveal behaviour in training mode)
function renderBotBoard() {
  const fill = (node, ids, cap) => {
    clearNode(node);
    for (let i = 0; i < cap; i++) {
      const slot = document.createElement("div");
      slot.className = "slot";
      if (i < ids.length) {
        slot.appendChild(makeCardEl(ids[i], { draggable: false }));
      } else {
        const ph = document.createElement("div");
        ph.className = "slotPlaceholder";
        slot.appendChild(ph);
      }
      node.appendChild(slot);
    }
  };
  fill(els.botTop, bot.top, 3);
  fill(els.botMiddle, bot.middle, 5);
  fill(els.botBottom, bot.bottom, 5);
}

function renderDealTray() {
  clearNode(els.dealTray);
  els.dealTray.dataset.drop = "pool";
  ensureDnDZone(els.dealTray, (cid) => {
    handleDropTo("pool", cid);
    updateUI();
  });
  for (const cid of dealIds) {
    const where = loc[cid] || "pool";
    if (where !== "pool") continue;
    const card = makeCardEl(cid, { small: false, draggable: true });
    els.dealTray.appendChild(card);
  }
}

function renderDiscardTray() {
  clearNode(els.discardTray);
  els.discardTray.dataset.drop = "discard";
  ensureDnDZone(els.discardTray, (cid) => {
    handleDropTo("discard", cid);
    updateUI();
  });

  for (const cid of dealIds) {
    const where = loc[cid] || "pool";
    if (where !== "discard") continue;
    const mini = makeCardEl(cid, { small: true, draggable: true });
    mini.classList.add("miniCard", "trayDiscarded");
    els.discardTray.appendChild(mini);
  }

  for (const cid of player.discard) {
    const mini = makeCardEl(cid, { small: true, draggable: false });
    mini.classList.add("miniCard", "trayLockedDiscard");
    els.discardTray.appendChild(mini);
  }
}

function currentRoundValid() {
  if (dealIds.length === 0) {
    return { ok: false, why: "Deal cards first." };
  }
  if (round === 0) {
    const all = dealIds.map((cid) => loc[cid] || "pool");
    const ok = all.every((x) => x === "top" || x === "middle" || x === "bottom");
    return { ok, why: ok ? "" : "Place all 5 cards onto the board." };
  }

  const counts = { top: 0, middle: 0, bottom: 0, pool: 0, discard: 0 };
  for (const cid of dealIds) counts[loc[cid] || "pool"]++;
  const placed = counts.top + counts.middle + counts.bottom;
  if (placed !== 2) return { ok: false, why: "Need exactly 2 cards placed on the board." };
  if (counts.discard > 1) return { ok: false, why: "Only 1 discard allowed." };
  if (counts.pool + counts.discard !== 1) {
    return { ok: false, why: "Keep exactly 1 card unplaced (auto-discard on accept)." };
  }
  return { ok: true, why: "" };
}

function updateLabels() {
  els.roundLabel.textContent = `Round ${round}`;
  const cards = round === 0 ? 5 : 3;
  els.dealLabel.textContent = `Round ${round} deal (${cards} cards)`;
}

function updateUI() {
  updateLabels();
  renderPlayerBoard();
  renderBotBoard();
  renderDealTray();
  renderDiscardTray();

  const v = currentRoundValid();
  els.acceptBtn.disabled = !v.ok || botRevealed || gameOver;
  if (els.acceptBtn) {
    if (v.ok && !botRevealed && !gameOver) {
      els.acceptBtn.classList.add("isReady");
    } else {
      els.acceptBtn.classList.remove("isReady");
    }
  }
  els.nextHandBtn.disabled = !botRevealed || gameOver;
}

async function dealRound() {
  if (gameOver) return;
  if (handIndex >= MAX_HANDS) {
    setStatus("Reached 10 hands. Press refresh to reset.");
    return;
  }
  syncSeedInput();
  setStatus(`Dealing Round ${round}...`);
  if (round === 0) {
    const res = await postJson("/round0/random", {
      n_rollouts: 0,
      rollout_top_k: 10,
      seed: seedFor(0),
      foul_lambda: 0.0,
    });
    dealIds = [...(res.dealt5 || [])];
  } else if (round === 1) {
    const excl = [...player.discard, ...flExcludeCards];
    const res = await postJson("/round1/deal", { top: player.top, middle: player.middle, bottom: player.bottom, discard: excl, seed: seedFor(1) });
    dealIds = [...(res.deal3 || [])];
  } else if (round === 2) {
    const excl = [...player.discard, ...flExcludeCards];
    const res = await postJson("/round2/deal", { top: player.top, middle: player.middle, bottom: player.bottom, discard: excl, seed: seedFor(2) });
    dealIds = [...(res.deal3 || [])];
  } else if (round === 3) {
    const excl = [...player.discard, ...flExcludeCards];
    const res = await postJson("/round3/deal", { top: player.top, middle: player.middle, bottom: player.bottom, discard: excl, seed: seedFor(3) });
    dealIds = [...(res.deal3 || [])];
  } else if (round === 4) {
    const excl = [...player.discard, ...flExcludeCards];
    const res = await postJson("/round4/deal", { top: player.top, middle: player.middle, bottom: player.bottom, discard: excl, seed: seedFor(4) });
    dealIds = [...(res.deal3 || [])];
  }

  dealsByRound[round] = [...dealIds];
  loc = {};
  for (const cid of dealIds) loc[cid] = "pool";
  setStatus(`Round ${round} deal ready.`);
  updateUI();
}

async function logLivePlayRound(payload) {
  try {
    await postJson("/live_play/feedback", payload);
  } catch (err) {
    setStatus(String(err));
  }
}

function getBotRolloutN() {
  const el = document.getElementById("botStrength");
  return el ? parseInt(el.value, 10) : 0;
}

async function computeBotRound(roundIdx, deal, botBefore) {
  const rolloutN = getBotRolloutN();

  if (roundIdx === 0) {
    const sol = await postJson("/round0/solve", {
      cards: deal,
      top_k: 9,
      n_rollouts: rolloutN,
      rollout_top_k: Math.min(6, Math.max(1, Math.ceil(rolloutN / 10))),
      foul_lambda: 12.0,
      seed: currentSeed(),
    });
    const action = {
      place_top: sol.place_top || [],
      place_middle: sol.place_middle || [],
      place_bottom: sol.place_bottom || [],
      discard_card: null,
    };
    const botAfter = applyBotAction(botBefore, action);
    return { action, candidates: sol.top_candidates || [], botAfter };
  }

  if (rolloutN > 0) {
    // Use /autoplace for rollout-backed decisions on rounds 1-4.
    const sol = await postJson("/autoplace", {
      top: botBefore.top || [],
      middle: botBefore.middle || [],
      bottom: botBefore.bottom || [],
      discard: botBefore.discard || [],
      deal,
      rollout_n: rolloutN,
      rollout_top_k: Math.min(8, Math.max(1, Math.ceil(rolloutN / 8))),
      foul_lambda: 18.0,
      strict_late_dead: roundIdx >= 3,
      dead_lambda: 60.0,
      opponent_cards: [...(player.top || []), ...(player.middle || []), ...(player.bottom || [])],
    });
    const action = {
      place_top: sol.place_top || [],
      place_middle: sol.place_middle || [],
      place_bottom: sol.place_bottom || [],
      discard_card: sol.discard_card ?? null,
    };
    const botAfter = applyBotAction(botBefore, action);
    return { action, candidates: [{ ...action, score: sol.score }], botAfter };
  }

  // Heuristic-only fallback (fast mode).
  const sol = await postJson(`/round${roundIdx}/solve`, { ...botBefore, deal, top_k: 9 });
  const action = (sol.top_candidates || [])[0] || {
    place_top: [],
    place_middle: [],
    place_bottom: [],
    discard_card: null,
  };
  const botAfter = applyBotAction(botBefore, action);
  return { action, candidates: sol.top_candidates || [], botAfter };
}

async function acceptRound() {
  const v = currentRoundValid();
  if (!v.ok) {
    setStatus(v.why);
    return;
  }
  const deal = [...dealIds];
  const playerBefore = cloneBoard(player);
  const botBefore = cloneBoard(bot);

  const cur = boardNow();
  player.top = cur.top;
  player.middle = cur.middle;
  player.bottom = cur.bottom;

  let playerAction = {};
  let discardCid = null;
  if (round > 0) {
    let discCid = dealIds.find((cid) => loc[cid] === "discard");
    if (typeof discCid !== "number") {
      discCid = dealIds.find((cid) => (loc[cid] || "pool") === "pool");
    }
    if (typeof discCid === "number") {
      player.discard.push(discCid);
      discardCid = discCid;
    }
    playerAction = {
      place_top: dealIds.filter((cid) => loc[cid] === "top"),
      place_middle: dealIds.filter((cid) => loc[cid] === "middle"),
      place_bottom: dealIds.filter((cid) => loc[cid] === "bottom"),
      discard_card: discardCid,
    };
  } else {
    playerAction = {
      top: [...player.top],
      middle: [...player.middle],
      bottom: [...player.bottom],
    };
  }

  const rolloutN = getBotRolloutN();
  if (rolloutN > 0) {
    setStatus(`Bot is thinking... (${rolloutN} rollouts)`);
  } else {
    setStatus("Bot deciding (heuristic)...");
  }
  const botRound = await computeBotRound(round, deal, botBefore);
  bot.top = botRound.botAfter.top;
  bot.middle = botRound.botAfter.middle;
  bot.bottom = botRound.botAfter.bottom;
  bot.discard = botRound.botAfter.discard;

  // Store full round history including all candidates and bot board before for feedback
  botDecisionLog.push({
    round,
    deal,
    action: botRound.action,
    topCandidate: (botRound.candidates || [])[0] || null,
    allCandidates: botRound.candidates || [],
    botBefore: cloneBoard(botBefore),
  });

  dealIds = [];
  loc = {};
  if (round < 4) {
    const payload = {
      hand_id: handId(),
      hand_index: handIndex,
      round,
      seed: currentSeed(),
      deal,
      player_before: playerBefore,
      player_action: playerAction,
      player_after: cloneBoard(player),
      bot_before: botBefore,
      bot_action: botRound.action,
      bot_after: cloneBoard(bot),
      bot_candidates: { top_k: 9, items: botRound.candidates },
    };
    await logLivePlayRound(payload);
    round += 1;
    // Refresh feedback panel after each round
    refreshFbRoundSelector();
    setStatus(`Round ${round - 1} locked. Dealing Round ${round}...`);
    await dealRound();
  } else {
    setStatus("Round 4 locked. Revealing bot...");
    const scores = await revealBotAndScore();
    const pHand = (scores?.player?.score || 0) + (scores?.vs?.player?.total || 0);
    const bHand = (scores?.bot?.score || 0) + (scores?.vs?.bot?.total || 0);
    const totalsText = [
      `Hand score: Player ${formatSigned(pHand)} | Bot ${formatSigned(bHand)}`,
      `Running total: Player ${formatSigned(runningPlayerTotal)} | Bot ${formatSigned(runningBotTotal)}`,
      "",
      formatBoardBlock("Player", player),
      "",
      formatBoardBlock("Bot", bot),
    ].join("\n");
    flushBotLogForHand(handId(), botDecisionLog, totalsText);
    botDecisionLog = [];
    // Refresh feedback panel after round 4 as well
    refreshFbRoundSelector();
    const payload = {
      hand_id: handId(),
      hand_index: handIndex,
      round,
      seed: currentSeed(),
      deal,
      player_before: playerBefore,
      player_action: playerAction,
      player_after: cloneBoard(player),
      bot_before: botBefore,
      bot_action: botRound.action,
      bot_after: cloneBoard(bot),
      bot_candidates: { top_k: 9, items: botRound.candidates },
      player_score: scores?.player || null,
      bot_score: scores?.bot || null,
      match_score: scores?.vs || null,
      per_hand_score: { player: pHand, bot: bHand },
      running_total: { player: runningPlayerTotal, bot: runningBotTotal },
      final_boards: { player: cloneBoard(player), bot: cloneBoard(bot) },
    };
    await logLivePlayRound(payload);
  }
  updateUI();
}

async function revealBotAndScore() {
  botRevealed = true;

  const playerScore = await postJson("/score", {
    top: player.top,
    middle: player.middle,
    bottom: player.bottom,
  });
  const botScore = await postJson("/score", {
    top: bot.top,
    middle: bot.middle,
    bottom: bot.bottom,
  });

  const vsScore = await postJson("/score_vs", {
    player_top: player.top,
    player_middle: player.middle,
    player_bottom: player.bottom,
    bot_top: bot.top,
    bot_middle: bot.middle,
    bot_bottom: bot.bottom,
  });

  els.playerScore.innerHTML = buildScoreHtml(playerScore, vsScore, "player");
  els.botScore.innerHTML = buildScoreHtml(botScore, vsScore, "bot");

  els.playerScoreWrap.classList.remove("hidden");
  els.botScoreWrap.classList.remove("hidden");
  els.scoreHint.classList.add("hidden");

  const pHand = (playerScore?.score || 0) + (vsScore?.player?.total || 0);
  const bHand = (botScore?.score || 0) + (vsScore?.bot?.total || 0);
  runningPlayerTotal += pHand;
  runningBotTotal += bHand;
  handsPlayed += 1;

  // Detect FL for next hand
  playerFlNext = !playerScore.foul && isFantasyLand(player.top);
  botFlNext = !botScore.foul && isFantasyLand(bot.top);

  const flMsg = [];
  if (playerFlNext) flMsg.push("🌴 Player (bot) earned Fantasy Land next hand!");
  if (botFlNext) flMsg.push("🌴 Bot earned Fantasy Land next hand!");
  if (flMsg.length) showFlBanner(flMsg.join("  "));

  updateRunningTotals();

  if (handIndex >= MAX_HANDS - 1) {
    gameOver = true;
    if (els.endMessage) els.endMessage.classList.remove("hidden");
  }

  updateUI();
  return { player: playerScore, bot: botScore, vs: vsScore };
}

async function runFlHand() {
  // Both bots auto-play FL hands using /fl/solve + normal rounds
  const setup = await postJson("/fl/deal_setup", {
    seed: currentSeed(),
    player_has_fl: playerFlNext,
    bot_has_fl: botFlNext,
  });

  flExcludeCards = [];

  // Handle player FL
  if (playerFlNext) {
    const fl14 = setup.player_fl_cards;
    flExcludeCards = [...fl14];
    setStatus("🌴 Player (bot) in FL — auto-solving...");
    const sol = await postJson("/fl/solve", { cards: fl14 });
    player.top = sol.top;
    player.middle = sol.middle;
    player.bottom = sol.bottom;
    player.discard = [sol.discard];
    showFlBanner(`🌴 Player FL: ${sol.total_royalties} royalties (Top:${sol.top_royalty} Mid:${sol.middle_royalty} Bot:${sol.bottom_royalty})`);
    playerFlNext = false;
  }

  // Handle bot FL
  if (botFlNext) {
    const fl14 = setup.bot_fl_cards;
    flExcludeCards = [...flExcludeCards, ...fl14];
    setStatus("🌴 Bot in FL — auto-solving...");
    const sol = await postJson("/fl/solve", { cards: fl14 });
    bot.top = sol.top;
    bot.middle = sol.middle;
    bot.bottom = sol.bottom;
    bot.discard = [sol.discard];
    showFlBanner(`${document.getElementById("flBanner")?.textContent || ""}  🌴 Bot FL: ${sol.total_royalties} royalties`);
    botFlNext = false;
  }

  // Non-FL sides play their normal 5 rounds
  const needPlayerRounds = player.top.length === 0;
  const needBotRounds = bot.top.length === 0;

  async function runNormalSide(isPlayer) {
    const board = isPlayer ? player : bot;
    const isBotSeed = !isPlayer;
    // Round 0
    const r0cards = isPlayer ? setup.player_initial5 : setup.bot_initial5;
    if (r0cards && r0cards.length === 5) {
      const sol0 = await postJson("/round0/solve", {
        cards: r0cards, top_k: 6, n_rollouts: 0, foul_lambda: 8.0, seed: currentSeed(),
      });
      const act0 = (sol0.top_candidates || [])[0] || { place_top: [], place_middle: [], place_bottom: [] };
      board.top = [...act0.place_top];
      board.middle = [...act0.place_middle];
      board.bottom = [...act0.place_bottom];
      board.discard = [];
    }
    // Rounds 1-4
    for (let r = 1; r <= 4; r++) {
      const excl = [...board.discard, ...flExcludeCards];
      const dealRes = await postJson(`/round${r}/deal`, {
        top: board.top, middle: board.middle, bottom: board.bottom, discard: excl,
        seed: seedFor(r, { botSeed: isBotSeed }),
      });
      const sol = await postJson(`/round${r}/solve`, {
        top: board.top, middle: board.middle, bottom: board.bottom, discard: board.discard,
        deal: dealRes.deal3, top_k: 5,
      });
      const act = (sol.top_candidates || [])[0] || { place_top: [], place_middle: [], place_bottom: [], discard_card: null };
      const next = {
        top: [...board.top, ...(act.place_top || [])],
        middle: [...board.middle, ...(act.place_middle || [])],
        bottom: [...board.bottom, ...(act.place_bottom || [])],
        discard: [...board.discard, ...(act.discard_card != null ? [act.discard_card] : [])],
      };
      board.top = next.top; board.middle = next.middle; board.bottom = next.bottom; board.discard = next.discard;
    }
    if (isPlayer) { player.top = board.top; player.middle = board.middle; player.bottom = board.bottom; player.discard = board.discard; }
    else { bot.top = board.top; bot.middle = board.middle; bot.bottom = board.bottom; bot.discard = board.discard; }
  }

  if (needPlayerRounds) await runNormalSide(true);
  if (needBotRounds) await runNormalSide(false);

  // Reveal and score
  setStatus("FL hand complete — scoring...");
  const scores = await revealBotAndScore();
  const pHand = (scores?.player?.score || 0) + (scores?.vs?.player?.total || 0);
  const bHand = (scores?.bot?.score || 0) + (scores?.vs?.bot?.total || 0);
  const totalsText = [
    `FL Hand: Player ${formatSigned(pHand)} | Bot ${formatSigned(bHand)}`,
    `Running: Player ${formatSigned(runningPlayerTotal)} | Bot ${formatSigned(runningBotTotal)}`,
    "", formatBoardBlock("Player", player), "", formatBoardBlock("Bot", bot),
  ].join("\n");
  flushBotLogForHand(handId(), botDecisionLog, totalsText);
  botDecisionLog = [];
  updateUI();
}

function nextHand() {
  if (gameOver) return;
  round = 0;
  dealIds = [];
  loc = {};
  player.top = [];
  player.middle = [];
  player.bottom = [];
  player.discard = [];
  bot.top = [];
  bot.middle = [];
  bot.bottom = [];
  bot.discard = [];
  botRevealed = false;
  dealsByRound = { 0: [], 1: [], 2: [], 3: [], 4: [] };
  botDecisionLog = [];
  flExcludeCards = [];
  handIndex += 1;
  setNewHandSeed();
  syncSeedInput();
  els.playerScoreWrap.classList.add("hidden");
  els.botScoreWrap.classList.add("hidden");
  els.playerScore.innerHTML = "";
  els.botScore.innerHTML = "";
  els.scoreHint.classList.remove("hidden");
  // Reset feedback panel for the new hand
  resetFeedbackPanel();
  if (handIndex >= MAX_HANDS) {
    setStatus("Finished 10 hands.");
  } else {
    setStatus("");
  }
  updateUI();
  if (handIndex < MAX_HANDS) {
    const hasFL = playerFlNext || botFlNext;
    if (hasFL) {
      runFlHand().catch((e) => setStatus(String(e)));
    } else {
      hideFlBanner();
      dealRound().catch((e) => setStatus(String(e)));
    }
  }
}

// ─── Feedback Panel ────────────────────────────────────────────────────────────

function fbActionKey(a, roundNum) {
  if (roundNum === 0) {
    return JSON.stringify({ top: (a.top || []).slice().sort(), middle: (a.middle || []).slice().sort(), bottom: (a.bottom || []).slice().sort() });
  }
  return JSON.stringify({
    place_top: (a.place_top || []).slice().sort(),
    place_middle: (a.place_middle || []).slice().sort(),
    place_bottom: (a.place_bottom || []).slice().sort(),
    discard_card: a.discard_card ?? null,
  });
}

function resetFeedbackPanel() {
  fbAcceptable = [];
  fbSelectedRound = null;
  if (els.fbRoundSelect) {
    clearNode(els.fbRoundSelect);
    const ph = document.createElement("option");
    ph.value = "";
    ph.textContent = "-- play a round first --";
    els.fbRoundSelect.appendChild(ph);
  }
  if (els.fbDealWrap) els.fbDealWrap.style.display = "none";
  if (els.fbCandWrap) els.fbCandWrap.style.display = "none";
  if (els.fbAcceptableWrap) els.fbAcceptableWrap.style.display = "none";
  if (els.fbNote) els.fbNote.value = "";
  updateFbUI();
}

function refreshFbRoundSelector() {
  if (!els.fbRoundSelect) return;
  const prevVal = els.fbRoundSelect.value;
  clearNode(els.fbRoundSelect);

  const ph = document.createElement("option");
  ph.value = "";
  ph.textContent = "-- select a completed round --";
  els.fbRoundSelect.appendChild(ph);

  botDecisionLog.forEach((entry) => {
    const opt = document.createElement("option");
    opt.value = String(entry.round);
    opt.textContent = `Round ${entry.round}`;
    els.fbRoundSelect.appendChild(opt);
  });

  // Auto-select the most recently completed round
  if (botDecisionLog.length > 0) {
    const latest = botDecisionLog[botDecisionLog.length - 1];
    els.fbRoundSelect.value = String(latest.round);
    loadFbForRound(latest.round);
  } else if (prevVal) {
    els.fbRoundSelect.value = prevVal;
  }
}

function loadFbForRound(roundNum) {
  fbSelectedRound = roundNum;
  fbAcceptable = [];

  const entry = botDecisionLog.find((e) => e.round === roundNum);
  if (!entry) {
    if (els.fbDealWrap) els.fbDealWrap.style.display = "none";
    if (els.fbCandWrap) els.fbCandWrap.style.display = "none";
    updateFbUI();
    return;
  }

  renderFbDeal(entry);
  renderFbBotAction(entry);
  renderFbCandidates(entry);
  updateFbUI();
}

function renderFbDeal(entry) {
  if (!els.fbDeal || !els.fbDealWrap) return;
  clearNode(els.fbDeal);
  (entry.deal || []).forEach((cid) => {
    els.fbDeal.appendChild(makeMiniCardEl(cid));
  });
  els.fbDealWrap.style.display = "";
}

function renderFbBotAction(entry) {
  if (!els.fbBotActionBoard) return;
  const act = entry.action || {};
  const rn = entry.round;

  if (rn === 0) {
    const t = formatCardList(act.place_top);
    const m = formatCardList(act.place_middle);
    const b = formatCardList(act.place_bottom);
    els.fbBotActionBoard.innerHTML =
      `<span style="color:var(--muted);">T:</span> ${t} &nbsp; ` +
      `<span style="color:var(--muted);">M:</span> ${m} &nbsp; ` +
      `<span style="color:var(--muted);">B:</span> ${b}`;
  } else {
    const before = entry.botBefore || {};
    const fullTop = [...(before.top || []), ...(act.place_top || [])];
    const fullMid = [...(before.middle || []), ...(act.place_middle || [])];
    const fullBot = [...(before.bottom || []), ...(act.place_bottom || [])];
    const disc = typeof act.discard_card === "number" ? cardToText(act.discard_card) : "-";
    els.fbBotActionBoard.innerHTML =
      `<span style="color:var(--muted);">T:</span> ${formatCardList(fullTop)} &nbsp; ` +
      `<span style="color:var(--muted);">M:</span> ${formatCardList(fullMid)} &nbsp; ` +
      `<span style="color:var(--muted);">B:</span> ${formatCardList(fullBot)} &nbsp; ` +
      `<span style="color:var(--muted);">D:</span> ${disc}`;
  }
}

function fbCandScore(cand, roundNum) {
  if (roundNum === 0) return Number(cand.score_total ?? cand.score ?? 0);
  return Number(cand.score ?? 0);
}

function renderFbCandidates(entry) {
  if (!els.fbCandList || !els.fbCandWrap) return;
  clearNode(els.fbCandList);

  const cands = entry.allCandidates || [];
  const rn = entry.round;
  const before = entry.botBefore || {};

  if (!cands.length) {
    els.fbCandWrap.style.display = "none";
    return;
  }

  cands.slice(0, 9).forEach((cand, idx) => {
    const item = document.createElement("div");
    item.className = "candItem";
    item.dataset.idx = String(idx);

    const score = fbCandScore(cand, rn);
    const hdr = document.createElement("div");
    hdr.className = "candHdr";
    hdr.textContent = `#${idx + 1}  score=${score.toFixed(3)}`;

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

    if (rn === 0) {
      rows.appendChild(mkRow("T", cand.top || []));
      rows.appendChild(mkRow("M", cand.middle || []));
      rows.appendChild(mkRow("B", cand.bottom || []));
    } else {
      const fullTop = [...(before.top || []), ...(cand.place_top || [])];
      const fullMid = [...(before.middle || []), ...(cand.place_middle || [])];
      const fullBot = [...(before.bottom || []), ...(cand.place_bottom || [])];
      rows.appendChild(mkRow("T", fullTop));
      rows.appendChild(mkRow("M", fullMid));
      rows.appendChild(mkRow("B", fullBot));

      const discRow = document.createElement("div");
      discRow.className = "candRow";
      const dl = document.createElement("div");
      dl.className = "candLab";
      dl.textContent = "D";
      const dv = document.createElement("div");
      dv.className = "candCards";
      if (typeof cand.discard_card === "number") dv.appendChild(makeMiniCardEl(cand.discard_card));
      discRow.appendChild(dl);
      discRow.appendChild(dv);
      rows.appendChild(discRow);
    }

    item.appendChild(hdr);
    item.appendChild(rows);

    item.addEventListener("click", () => {
      const key = fbActionKey(cand, rn);
      const exists = fbAcceptable.findIndex((x) => fbActionKey(x, rn) === key);
      if (exists >= 0) {
        fbAcceptable = fbAcceptable.filter((_, j) => j !== exists);
      } else {
        if (fbAcceptable.length >= MAX_FB_ACCEPTABLE) {
          setStatus(`Max ${MAX_FB_ACCEPTABLE} acceptable selections.`);
          return;
        }
        fbAcceptable = fbAcceptable.concat([{ ...cand, _fbIdx: idx }]);
      }
      syncFbCandSelectionClasses();
      updateFbUI();
    });

    els.fbCandList.appendChild(item);
  });

  syncFbCandSelectionClasses();
  els.fbCandWrap.style.display = "";
}

function syncFbCandSelectionClasses() {
  if (!els.fbCandList) return;
  const items = els.fbCandList.querySelectorAll(".candItem");
  items.forEach((item, idx) => {
    const cands = (fbSelectedRound !== null && botDecisionLog.find((e) => e.round === fbSelectedRound)?.allCandidates) || [];
    const cand = cands[idx];
    if (!cand) return;
    const key = fbActionKey(cand, fbSelectedRound);
    const isSelected = fbAcceptable.some((x) => fbActionKey(x, fbSelectedRound) === key);
    item.classList.toggle("selected", isSelected);
  });
}

function updateFbUI() {
  const hasEntry = fbSelectedRound !== null && botDecisionLog.some((e) => e.round === fbSelectedRound);
  const hasSelection = fbAcceptable.length > 0;

  if (els.fbNoneTop9Btn) els.fbNoneTop9Btn.disabled = !hasEntry;
  if (els.fbClearBtn) els.fbClearBtn.disabled = !hasSelection;
  if (els.fbSaveBtn) els.fbSaveBtn.disabled = !hasEntry || (!hasSelection);
  if (els.fbHint) {
    if (!hasEntry) {
      els.fbHint.textContent = "Select a completed round to give feedback.";
    } else if (!hasSelection) {
      els.fbHint.textContent = "Click 1–3 candidates to mark acceptable (blue).";
    } else {
      els.fbHint.textContent = `${fbAcceptable.length} action${fbAcceptable.length > 1 ? "s" : ""} marked acceptable.`;
    }
  }

  if (els.fbAcceptableCount) {
    els.fbAcceptableCount.textContent = `Selected: ${fbAcceptable.length} / ${MAX_FB_ACCEPTABLE}`;
  }
  if (els.fbAcceptableWrap) {
    els.fbAcceptableWrap.style.display = hasSelection ? "" : "none";
  }
  if (els.fbAcceptableList && hasSelection) {
    clearNode(els.fbAcceptableList);
    fbAcceptable.forEach((a, i) => {
      const row = document.createElement("div");
      row.className = "acceptableItem";
      row.style.cssText = "font-size:12px; color:var(--muted); padding:2px 0;";
      const rn = fbSelectedRound;
      if (rn === 0) {
        row.textContent = `#${i + 1}: T[${formatCardList(a.top)}] M[${formatCardList(a.middle)}] B[${formatCardList(a.bottom)}]`;
      } else {
        const disc = typeof a.discard_card === "number" ? cardToText(a.discard_card) : "-";
        row.textContent = `#${i + 1}: +T[${formatCardList(a.place_top)}] +M[${formatCardList(a.place_middle)}] +B[${formatCardList(a.place_bottom)}] D:${disc}`;
      }
      els.fbAcceptableList.appendChild(row);
    });
  }
}

async function saveFbFeedback(noneInTop9 = false) {
  if (fbSelectedRound === null) return;
  const entry = botDecisionLog.find((e) => e.round === fbSelectedRound);
  if (!entry) return;

  const note = String(els.fbNote?.value || "");
  const rn = fbSelectedRound;

  setStatus("Saving feedback…");
  try {
    if (rn === 0) {
      const acceptable = noneInTop9 ? [] : fbAcceptable.map((a) => ({
        top: a.top || [],
        middle: a.middle || [],
        bottom: a.bottom || [],
      }));
      await postJson("/round0/feedback", {
        dealt5: entry.deal,
        acceptable,
        none_in_top9: noneInTop9,
        note,
      });
    } else {
      const acceptable = noneInTop9 ? [] : fbAcceptable.map((a) => ({
        place_top: a.place_top || [],
        place_middle: a.place_middle || [],
        place_bottom: a.place_bottom || [],
        discard_card: a.discard_card ?? null,
        score: a.score ?? null,
        idx: a._fbIdx ?? null,
      }));
      await postJson(`/round${rn}/feedback`, {
        board: entry.botBefore,
        deal: entry.deal,
        acceptable,
        none_in_top9: noneInTop9,
        note,
      });
    }
    setStatus(`Feedback saved for Round ${rn}.`);
    if (els.fbNote) els.fbNote.value = "";
    fbAcceptable = [];
    syncFbCandSelectionClasses();
    updateFbUI();
  } catch (err) {
    setStatus(String(err));
  }
}

// ─── Floating window drag ──────────────────────────────────────────────────────

(function initFbWindowDrag() {
  const win = els.fbWindow;
  const bar = els.fbWindowBar;
  if (!win || !bar) return;

  let dragging = false;
  let ox = 0, oy = 0;

  bar.addEventListener("mousedown", (e) => {
    if (e.target === els.fbWindowClose) return;
    dragging = true;
    const rect = win.getBoundingClientRect();
    ox = e.clientX - rect.left;
    oy = e.clientY - rect.top;
    // Switch from right-anchored to left-anchored so movement is predictable
    win.style.right = "auto";
    win.style.left = rect.left + "px";
    win.style.top = rect.top + "px";
    e.preventDefault();
  });

  document.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    let nx = e.clientX - ox;
    let ny = e.clientY - oy;
    // Keep inside viewport
    nx = Math.max(0, Math.min(nx, window.innerWidth - win.offsetWidth));
    ny = Math.max(0, Math.min(ny, window.innerHeight - 40));
    win.style.left = nx + "px";
    win.style.top = ny + "px";
  });

  document.addEventListener("mouseup", () => { dragging = false; });
})();

// ─── Floating window toggle ────────────────────────────────────────────────────

function setFbWindowOpen(open) {
  if (!els.fbWindow || !els.fbToggleBtn) return;
  if (open) {
    els.fbWindow.classList.add("fbOpen");
    els.fbToggleBtn.classList.add("fbOpen");
    els.fbToggleBtn.textContent = "Feedback ✕";
  } else {
    els.fbWindow.classList.remove("fbOpen");
    els.fbToggleBtn.classList.remove("fbOpen");
    els.fbToggleBtn.textContent = "Feedback ↗";
  }
}

// ─── Event listeners ───────────────────────────────────────────────────────────

syncSeedInput();
els.acceptBtn.addEventListener("click", () => acceptRound().catch((e) => setStatus(String(e))));
els.nextHandBtn.addEventListener("click", nextHand);

if (els.fbToggleBtn) {
  els.fbToggleBtn.addEventListener("click", () => {
    setFbWindowOpen(!els.fbWindow.classList.contains("fbOpen"));
  });
}

if (els.fbWindowClose) {
  els.fbWindowClose.addEventListener("click", () => setFbWindowOpen(false));
}

if (els.fbRoundSelect) {
  els.fbRoundSelect.addEventListener("change", () => {
    const val = els.fbRoundSelect.value;
    if (val === "") {
      fbSelectedRound = null;
      fbAcceptable = [];
      if (els.fbDealWrap) els.fbDealWrap.style.display = "none";
      if (els.fbCandWrap) els.fbCandWrap.style.display = "none";
      updateFbUI();
    } else {
      loadFbForRound(Number(val));
    }
  });
}

if (els.fbSaveBtn) {
  els.fbSaveBtn.addEventListener("click", () => saveFbFeedback(false).catch((e) => setStatus(String(e))));
}

if (els.fbNoneTop9Btn) {
  els.fbNoneTop9Btn.addEventListener("click", () => saveFbFeedback(true).catch((e) => setStatus(String(e))));
}

if (els.fbClearBtn) {
  els.fbClearBtn.addEventListener("click", () => {
    fbAcceptable = [];
    syncFbCandSelectionClasses();
    updateFbUI();
  });
}

// ─── Init ──────────────────────────────────────────────────────────────────────

updateUI();
updateRunningTotals();
resetFeedbackPanel();
if (els.endMessage) els.endMessage.classList.add("hidden");
setNewHandSeed();
syncSeedInput();
dealRound().catch((e) => setStatus(String(e)));
