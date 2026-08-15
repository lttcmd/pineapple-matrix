// Bot vs Bot viewer — watch the value-net policy in action, step by step.
"use strict";

const RANKS = "23456789TJQKA";
const SUITS = ["♠", "♥", "♦", "♣"];

function cardToLabel(cid) {
  const id = Number(cid);
  return { rank: RANKS[id % 13], suit: SUITS[Math.floor(id / 13)], suitIdx: Math.floor(id / 13) };
}
function cardToText(cid) {
  const c = cardToLabel(cid);
  return `${c.rank}${c.suit}`;
}
function formatList(ids) {
  return (ids || []).map(cardToText).join(" ");
}
function formatSigned(v) {
  return v >= 0 ? `+${v}` : `${v}`;
}
function fmtPct(n, d) {
  if (!d) return "—";
  return `${((n / d) * 100).toFixed(1)}%`;
}
function fmtAvg(tot, d) {
  if (!d) return "—";
  return (tot / d).toFixed(2);
}

async function postJson(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${url} ${res.status}: ${await res.text()}`);
  return res.json();
}

// ── Card rendering ────────────────────────────────────────────────────────────

function makeCardEl(cid, small = false) {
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
  return el;
}

function renderSlots(containerId, cards, maxSlots) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.innerHTML = "";
  for (let i = 0; i < maxSlots; i++) {
    const slot = document.createElement("div");
    slot.className = "bvbSlot";
    if (i < cards.length) slot.appendChild(makeCardEl(cards[i]));
    el.appendChild(slot);
  }
}

function renderDealt(containerId, cards) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.innerHTML = "";
  for (const cid of cards) el.appendChild(makeCardEl(cid, true));
}

// ── State ─────────────────────────────────────────────────────────────────────

const botA = { top: [], middle: [], bottom: [], discard: [] };
const botB = { top: [], middle: [], bottom: [], discard: [] };
let round = -1; // -1 = idle, 0..4 = in hand
let handSeed = 0;
let handIndex = 0;
let handActive = false;

// Deck for this hand — shared so no card overlaps
let handDeck = [];

// Stats
const stats = {
  hands: 0,
  totalA: 0, totalB: 0,
  royA: 0, royB: 0,
  foulA: 0, foulB: 0,
  flA: 0, flB: 0,
};

// FL for next hand
let aFlNext = false;
let bFlNext = false;

function isFantasyLand(top) {
  if (!top || top.length !== 3) return false;
  const ranks = top.map((cid) => cid % 13).sort((a, b) => a - b);
  if (ranks[0] === ranks[1] && ranks[1] === ranks[2]) return true;  // trips
  if ((ranks[0] === ranks[1] || ranks[1] === ranks[2]) && ranks[1] >= 10) return true; // QQ+
  return false;
}

// ── UI helpers ────────────────────────────────────────────────────────────────

const $ = (id) => document.getElementById(id);

function setStatus(msg) { $("status").textContent = msg || ""; }

function setButtons(state) {
  // state: "idle" | "in_hand" | "round_done" | "hand_done"
  $("dealBtn").disabled = state !== "idle";
  $("playFullBtn").disabled = state !== "idle";
  $("nextRoundBtn").disabled = state !== "round_done";
  $("playAllBtn").disabled = state !== "round_done";
  $("nextHandBtn").disabled = state !== "hand_done";
}

function updateRoundLabel() {
  const rl = $("roundLabel");
  if (round < 0) { rl.textContent = "Idle"; return; }
  if (round <= 4) rl.textContent = `Round ${round}`;
  else rl.textContent = "Hand Complete";
}

function renderBoards() {
  renderSlots("aTop", botA.top, 3);
  renderSlots("aMiddle", botA.middle, 5);
  renderSlots("aBottom", botA.bottom, 5);
  renderSlots("bTop", botB.top, 3);
  renderSlots("bMiddle", botB.middle, 5);
  renderSlots("bBottom", botB.bottom, 5);
}

function clearBoards() {
  for (const id of ["aTop","aMiddle","aBottom","bTop","bMiddle","bBottom"]) {
    const el = $(id);
    if (el) el.innerHTML = "";
  }
  for (const id of ["aDealt","bDealt","aDiscard","bDiscard"]) {
    const el = $(id);
    if (el) el.innerHTML = "";
  }
  $("aDiscardWrap").style.display = "none";
  $("bDiscardWrap").style.display = "none";
  $("aScoreBlock").style.display = "none";
  $("bScoreBlock").style.display = "none";
  $("scoreTagA").textContent = "";
  $("scoreTagB").textContent = "";
  $("flBanner").style.display = "none";
}

function appendLog(text, cls = "") {
  const log = $("actionLog");
  if (!log) return;
  const line = document.createElement("div");
  line.className = "bvbLogLine" + (cls ? ` ${cls}` : "");
  line.textContent = text;
  log.appendChild(line);
  log.scrollTop = log.scrollHeight;
}

function clearLog() {
  const log = $("actionLog");
  if (log) log.innerHTML = "";
}

function updateStats() {
  const n = stats.hands;
  $("statHands").textContent = n;
  $("statAvgA").textContent = fmtAvg(stats.totalA, n);
  $("statAvgB").textContent = fmtAvg(stats.totalB, n);
  $("statRoyA").textContent = fmtAvg(stats.royA, n);
  $("statRoyB").textContent = fmtAvg(stats.royB, n);
  const foulA = $("statFoulA");
  foulA.textContent = fmtPct(stats.foulA, n);
  foulA.className = "bvbStatVal " + (stats.foulA / Math.max(1, n) > 0.15 ? "statBad" : "");
  const foulB = $("statFoulB");
  foulB.textContent = fmtPct(stats.foulB, n);
  foulB.className = "bvbStatVal " + (stats.foulB / Math.max(1, n) > 0.15 ? "statBad" : "");
  $("statFlA").textContent = fmtPct(stats.flA, n);
  $("statFlB").textContent = fmtPct(stats.flB, n);

  const totA = $("statTotA");
  const totB = $("statTotB");
  totA.textContent = formatSigned(stats.totalA);
  totB.textContent = formatSigned(stats.totalB);
  totA.className = "bvbStatVal statA" + (stats.totalA >= stats.totalB ? " statGood" : "");
  totB.className = "bvbStatVal statB" + (stats.totalB >= stats.totalA ? " statGood" : "");
}

// ── Deck management ───────────────────────────────────────────────────────────
// Both bots receive the SAME cards each round — that's OFC Pineapple.
// They compete on placement strategy, not card luck.

function shuffledDeck(seed) {
  const deck = Array.from({ length: 52 }, (_, i) => i);
  let s = seed;
  function rand() {
    s = (s * 1664525 + 1013904223) & 0xffffffff;
    return (s >>> 0) / 4294967296;
  }
  for (let i = 51; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [deck[i], deck[j]] = [deck[j], deck[i]];
  }
  return deck;
}

// ── Bot decision logic ────────────────────────────────────────────────────────
// P1 = Model (heuristic + vnet reranking), P2 = Heuristic only

async function botDecideRound0A(cards) {
  // P1 (Model): /round0/solve → use vnet-reranked sol.place_top/middle/bottom
  const sol = await postJson("/round0/solve", {
    cards,
    top_k: 8,
    n_rollouts: 0,
    foul_lambda: 8.0,
    seed: handSeed,
  });
  return { top: sol.place_top || [], middle: sol.place_middle || [], bottom: sol.place_bottom || [], discard: null, score: sol.score_total };
}

async function botDecideRound0B(cards) {
  // P2 (Heuristic): /round0/solve → use top_candidates[0] (heuristic order, no vnet)
  const sol = await postJson("/round0/solve", {
    cards,
    top_k: 8,
    n_rollouts: 0,
    foul_lambda: 8.0,
    seed: handSeed + 100000,
  });
  const best = (sol.top_candidates || [])[0] || { top: [], middle: [], bottom: [] };
  return { top: best.top || [], middle: best.middle || [], bottom: best.bottom || [], discard: null, score: best.score_total };
}

async function botDecideRoundA(roundIdx, deal, board) {
  // P1 (Model): /autoplace with rollout_n=0 → heuristic + vnet reranking, no rollouts
  const sol = await postJson("/autoplace", {
    top: board.top,
    middle: board.middle,
    bottom: board.bottom,
    discard: board.discard,
    deal,
    rollout_n: 0,
    rollout_top_k: 5,
    foul_lambda: 5.0,
    strict_late_dead: roundIdx >= 3,
    dead_lambda: 60.0,
    rollout_seed: handSeed,
    opponent_cards: [...(botB.top || []), ...(botB.middle || []), ...(botB.bottom || [])],
  });
  return {
    place_top: sol.place_top || [],
    place_middle: sol.place_middle || [],
    place_bottom: sol.place_bottom || [],
    discard_card: sol.discard_card ?? null,
    score: sol.score,
  };
}

async function botDecideRoundB(roundIdx, deal, board) {
  // P2 (Heuristic): /roundN/solve → heuristic only, no vnet
  const sol = await postJson(`/round${roundIdx}/solve`, {
    ...board, deal, top_k: 5,
  });
  return (sol.top_candidates || [])[0] || { place_top: [], place_middle: [], place_bottom: [], discard_card: null };
}

function applyAction0(board, action) {
  board.top = [...action.top];
  board.middle = [...action.middle];
  board.bottom = [...action.bottom];
  board.discard = [];
}

function applyAction(board, action) {
  board.top = [...board.top, ...(action.place_top || [])];
  board.middle = [...board.middle, ...(action.place_middle || [])];
  board.bottom = [...board.bottom, ...(action.place_bottom || [])];
  if (action.discard_card != null) board.discard = [...board.discard, action.discard_card];
}

// ── Deal from shared deck ensuring no overlaps ────────────────────────────────

let deckCursor = 0;

function dealFromDeck(n) {
  const cards = handDeck.slice(deckCursor, deckCursor + n);
  deckCursor += n;
  return cards;
}

// ── Scoring ───────────────────────────────────────────────────────────────────

async function scoreHand(top, middle, bottom) {
  return postJson("/score", { top, middle, bottom });
}

async function scoreVs(aBoard, bBoard) {
  return postJson("/score_vs", {
    player_top: aBoard.top,
    player_middle: aBoard.middle,
    player_bottom: aBoard.bottom,
    bot_top: bBoard.top,
    bot_middle: bBoard.middle,
    bot_bottom: bBoard.bottom,
  });
}

function buildScoreHtml(sc, vs, who) {
  if (!sc) return "";
  const lines = [];
  if (sc.foul) {
    lines.push(`<div class="scoreLine"><span>FOUL</span><span>-</span></div>`);
  } else {
    if (sc.top_royalty) lines.push(`<div class="scoreLine"><span>Top royalty</span><span>+${sc.top_royalty}</span></div>`);
    if (sc.middle_royalty) lines.push(`<div class="scoreLine"><span>Mid royalty</span><span>+${sc.middle_royalty}</span></div>`);
    if (sc.bottom_royalty) lines.push(`<div class="scoreLine"><span>Bot royalty</span><span>+${sc.bottom_royalty}</span></div>`);
    lines.push(`<div class="scoreLine"><span>Royalties</span><span>${formatSigned(sc.score || 0)}</span></div>`);
  }
  if (vs && vs[who]) {
    const vw = vs[who];
    if (vw.row_wins) lines.push(`<div class="scoreLine"><span>Row wins</span><span>${formatSigned(vw.row_wins)}</span></div>`);
    if (vw.scoop) lines.push(`<div class="scoreLine"><span>Scoop</span><span>+3</span></div>`);
    const netVs = (vw.row_wins || 0) + (vw.scoop ? 3 : 0);
    if (netVs) lines.push(`<div class="scoreLine"><span>1v1 net</span><span>${formatSigned(netVs)}</span></div>`);
  }
  const total = (sc.score || 0) + (vs?.[who]?.total || 0);
  lines.push(`<div class="scoreLine" style="font-weight:700;margin-top:4px;"><span>TOTAL</span><span>${formatSigned(total)}</span></div>`);
  return lines.join("");
}

function addHistoryRow(handNum, aBoard, bBoard, aScore, bScore, aFL, bFL) {
  const body = $("historyBody");
  if (!body) return;
  const row = document.createElement("div");
  row.className = "bvbHistRow";

  const aTotal = (aScore?.score || 0);
  const bTotal = (bScore?.score || 0);
  const aFl = aFL ? '<span class="flBadge">FL</span>' : "";
  const bFl = bFL ? '<span class="flBadge">FL</span>' : "";
  const aFoul = aScore?.foul ? "<span style='color:#e07070;'>FOUL</span>" : "";
  const bFoul = bScore?.foul ? "<span style='color:#e07070;'>FOUL</span>" : "";

  row.innerHTML = `
    <div>${handNum}</div>
    <div style="font-size:0.65rem;">${formatList(aBoard.top)} | ${formatList(aBoard.middle)} | ${formatList(aBoard.bottom)}</div>
    <div style="font-size:0.65rem;">${formatList(bBoard.top)} | ${formatList(bBoard.middle)} | ${formatList(bBoard.bottom)}</div>
    <div>${aFoul || formatSigned(aTotal)}</div>
    <div>${bFoul || formatSigned(bTotal)}</div>
    <div>${aFl}</div>
    <div>${bFl}</div>
  `;
  body.insertBefore(row, body.firstChild);
}

// ── FL hand handler ───────────────────────────────────────────────────────────

async function runFlHand() {
  const bothFl = aFlNext && bFlNext;

  const setup = await postJson("/fl/deal_setup", {
    seed: handSeed,
    player_has_fl: aFlNext,
    bot_has_fl: bFlNext,
    shared_fl: true, // both bots get same 14 FL cards when both are in FL
  });

  const flExclude = [];

  if (aFlNext) {
    const fl14 = setup.player_fl_cards;
    flExclude.push(...fl14);
    if (bothFl) {
      appendLog(`🌴 Both bots in Fantasy Land — same ${fl14.length} cards dealt`, "logCenter");
    } else {
      appendLog(`🌴 P1 Model in Fantasy Land (${fl14.length} cards)`, "logA");
    }
    const sol = await postJson("/fl/solve", { cards: fl14 });
    botA.top = [...sol.top];
    botA.middle = [...sol.middle];
    botA.bottom = [...sol.bottom];
    botA.discard = [sol.discard];
    appendLog(`P1 FL: ${sol.total_royalties} roy — Top:${sol.top_royalty} Mid:${sol.middle_royalty} Bot:${sol.bottom_royalty}`, "logA");
    aFlNext = false;
  }

  if (bFlNext) {
    // When both in FL with shared_fl=true, bot_fl_cards == player_fl_cards (same 14)
    const fl14 = setup.bot_fl_cards;
    if (!bothFl) {
      flExclude.push(...fl14); // only exclude if different cards from A's FL set
      appendLog(`🌴 P2 Heuristic in Fantasy Land (${fl14.length} cards)`, "logB");
    }
    const sol = await postJson("/fl/solve", { cards: fl14 });
    botB.top = [...sol.top];
    botB.middle = [...sol.middle];
    botB.bottom = [...sol.bottom];
    botB.discard = [sol.discard];
    appendLog(`P2 FL: ${sol.total_royalties} roy — Top:${sol.top_royalty} Mid:${sol.middle_royalty} Bot:${sol.bottom_royalty}`, "logB");
    bFlNext = false;
  }

  // Both non-FL sides get the SAME shared cards each round
  const sharedInitial5 = setup.player_initial5.length ? setup.player_initial5 : setup.bot_initial5;

  // Pre-deal 4 rounds of 3 shared cards (excluding FL cards)
  const flUsed = new Set([...flExclude, ...sharedInitial5]);
  const flDeckShuffled = shuffledDeck(handSeed + 9999);
  const flRoundCards = {};
  let flPos = 0;
  for (let r = 1; r <= 4; r++) {
    const deal3 = [];
    while (deal3.length < 3 && flPos < 52) {
      const c = flDeckShuffled[flPos++];
      if (!flUsed.has(c)) { deal3.push(c); flUsed.add(c); }
    }
    flRoundCards[r] = deal3;
  }

  async function runNormal(isA) {
    const board = isA ? botA : botB;
    if (!sharedInitial5 || sharedInitial5.length === 0) return;

    const act0 = isA ? await botDecideRound0A(sharedInitial5) : await botDecideRound0B(sharedInitial5);
    applyAction0(board, act0);
    appendLog(`${isA ? "P1" : "P2"} R0: T[${formatList(act0.top)}] M[${formatList(act0.middle)}] B[${formatList(act0.bottom)}]`, isA ? "logA" : "logB");

    for (let r = 1; r <= 4; r++) {
      const deal3 = flRoundCards[r];
      const act = isA ? await botDecideRoundA(r, deal3, board) : await botDecideRoundB(r, deal3, board);
      applyAction(board, act);
      const discStr = act.discard_card != null ? ` D:${cardToText(act.discard_card)}` : "";
      appendLog(`${isA ? "P1" : "P2"} R${r}: +T[${formatList(act.place_top)}] +M[${formatList(act.place_middle)}] +B[${formatList(act.place_bottom)}]${discStr}`, isA ? "logA" : "logB");
    }
  }

  if (botA.top.length === 0) await runNormal(true);
  if (botB.top.length === 0) await runNormal(false);

  renderBoards();
  await finishHand();
}

// ── Core round logic ──────────────────────────────────────────────────────────

let dealtThisRound = []; // SAME cards for both bots each round

async function playRound() {
  if (round === 0) {
    // Both bots get the SAME 5 cards — OFC Pineapple rule
    const cards = dealFromDeck(5);
    dealtThisRound = cards;

    setStatus("Bots deciding round 0...");
    const [actA, actB] = await Promise.all([
      botDecideRound0A(cards),
      botDecideRound0B(cards),
    ]);
    applyAction0(botA, actA);
    applyAction0(botB, actB);

    const scoreA = actA.score != null ? ` (${actA.score?.toFixed(1)})` : "";
    const scoreB = actB.score != null ? ` (${actB.score?.toFixed(1)})` : "";
    appendLog(`Dealt: ${formatList(cards)}`, "");
    appendLog(`P1 → T[${formatList(actA.top)}] M[${formatList(actA.middle)}] B[${formatList(actA.bottom)}]${scoreA}`, "logA");
    appendLog(`P2 → T[${formatList(actB.top)}] M[${formatList(actB.middle)}] B[${formatList(actB.bottom)}]${scoreB}`, "logB");
  } else {
    // Both bots get the SAME 3 cards each round
    const cards = dealFromDeck(3);
    dealtThisRound = cards;

    setStatus(`Bots deciding round ${round}...`);
    const [actA, actB] = await Promise.all([
      botDecideRoundA(round, cards, botA),
      botDecideRoundB(round, cards, botB),
    ]);
    applyAction(botA, actA);
    applyAction(botB, actB);

    const dA = actA.discard_card != null ? ` D:${cardToText(actA.discard_card)}` : "";
    const dB = actB.discard_card != null ? ` D:${cardToText(actB.discard_card)}` : "";
    const sA = actA.score != null ? ` (${actA.score?.toFixed(1)})` : "";
    const sB = actB.score != null ? ` (${actB.score?.toFixed(1)})` : "";
    appendLog(`Dealt: ${formatList(cards)}`, "");
    appendLog(`P1 → +T[${formatList(actA.place_top)}] +M[${formatList(actA.place_middle)}] +B[${formatList(actA.place_bottom)}]${dA}${sA}`, "logA");
    appendLog(`P2 → +T[${formatList(actB.place_top)}] +M[${formatList(actB.place_middle)}] +B[${formatList(actB.place_bottom)}]${dB}${sB}`, "logB");

    if (actA.discard_card != null) {
      $("aDiscardWrap").style.display = "";
      renderDealt("aDiscard", botA.discard);
    }
    if (actB.discard_card != null) {
      $("bDiscardWrap").style.display = "";
      renderDealt("bDiscard", botB.discard);
    }
  }

  renderBoards();
  renderDealt("aDealt", dealtThisRound);
  renderDealt("bDealt", dealtThisRound);
  renderDealt("sharedDealCards", dealtThisRound);
  $("roundDesc").textContent = `Round ${round} — same ${dealtThisRound.length} cards dealt to both bots`;
}

async function finishHand() {
  setStatus("Scoring...");
  const [aScore, bScore, vs] = await Promise.all([
    scoreHand(botA.top, botA.middle, botA.bottom),
    scoreHand(botB.top, botB.middle, botB.bottom),
    scoreVs(botA, botB),
  ]);

  const aHand = (aScore?.score || 0) + (vs?.player?.total || 0);
  const bHand = (bScore?.score || 0) + (vs?.bot?.total || 0);

  const aFL = !aScore.foul && isFantasyLand(botA.top);
  const bFL = !bScore.foul && isFantasyLand(botB.top);

  // Update stats
  stats.hands += 1;
  stats.totalA += aHand;
  stats.totalB += bHand;
  stats.royA += aScore.foul ? 0 : (aScore.score || 0);
  stats.royB += bScore.foul ? 0 : (bScore.score || 0);
  if (aScore.foul) stats.foulA += 1;
  if (bScore.foul) stats.foulB += 1;
  if (aFL) stats.flA += 1;
  if (bFL) stats.flB += 1;

  // Store FL state for next hand
  aFlNext = aFL;
  bFlNext = bFL;

  // Score displays
  $("aScoreBlock").style.display = "";
  $("aScoreBlock").innerHTML = buildScoreHtml(aScore, vs, "player");
  $("bScoreBlock").style.display = "";
  $("bScoreBlock").innerHTML = buildScoreHtml(bScore, vs, "bot");

  $("scoreTagA").textContent = `Hand: ${formatSigned(aHand)}${aFL ? " 🌴" : ""}${aScore.foul ? " FOUL" : ""}`;
  $("scoreTagB").textContent = `Hand: ${formatSigned(bHand)}${bFL ? " 🌴" : ""}${bScore.foul ? " FOUL" : ""}`;

  appendLog(`── Hand ${stats.hands} result ──`, "logScore");
  appendLog(`P1: ${formatSigned(aHand)} royalties ${formatSigned(aScore.score || 0)}${aScore.foul ? " (FOUL)" : ""}${aFL ? " 🌴FL" : ""}`, "logA");
  appendLog(`P2: ${formatSigned(bHand)} royalties ${formatSigned(bScore.score || 0)}${bScore.foul ? " (FOUL)" : ""}${bFL ? " 🌴FL" : ""}`, "logB");
  appendLog(`P1 vs P2: ${formatSigned(aHand)} vs ${formatSigned(bHand)}`, "logScore");

  // FL banner
  const flMsg = [];
  if (aFL) flMsg.push("🌴 P1 Model earned Fantasy Land!");
  if (bFL) flMsg.push("🌴 P2 Heuristic earned Fantasy Land!");
  if (flMsg.length) {
    $("flBanner").textContent = flMsg.join("  ");
    $("flBanner").style.display = "";
  }

  addHistoryRow(stats.hands, botA, botB, aScore, bScore, aFL, bFL);
  updateStats();
  setStatus(`Hand ${stats.hands} complete — P1: ${formatSigned(aHand)}, P2: ${formatSigned(bHand)}`);
  setButtons("hand_done");
  round = 5;
}

// ── Public controls ───────────────────────────────────────────────────────────

async function dealHand() {
  if (handActive) return;
  handActive = true;
  round = 0;
  handSeed = Math.floor(Math.random() * 1_000_000_000);
  handIndex += 1;

  // Reset boards
  botA.top = []; botA.middle = []; botA.bottom = []; botA.discard = [];
  botB.top = []; botB.middle = []; botB.bottom = []; botB.discard = [];

  clearBoards();
  clearLog();
  appendLog(`Hand #${handIndex} — seed ${handSeed}`);

  const hasFL = aFlNext || bFlNext;

  if (hasFL) {
    setStatus("Setting up Fantasy Land hand...");
    setButtons("in_hand");
    try {
      await runFlHand();
    } catch (e) {
      setStatus(`Error: ${e.message}`);
    } finally {
      handActive = false;
    }
    return;
  }

  // Build shared deck (5+5+3*4+3*4 = 10+24 = 34 cards min needed for 2 bots)
  handDeck = shuffledDeck(handSeed);
  deckCursor = 0;

  setStatus("Playing round 0...");
  setButtons("in_hand");
  updateRoundLabel();
  try {
    await playRound();
    round = 1;
    updateRoundLabel();

    if (round < 5) {
      setButtons("round_done");
      setStatus("Round 0 done — press NEXT ROUND or PLAY ALL");
    }
  } catch (e) {
    setStatus(`Error: ${e.message}`);
    setButtons("idle");
    handActive = false;
  }
}

async function nextRound() {
  if (!handActive || round >= 5) return;
  setButtons("in_hand");
  try {
    await playRound();
    round += 1;
    updateRoundLabel();

    if (round > 4) {
      await finishHand();
      handActive = false;
    } else {
      setButtons("round_done");
      setStatus(`Round ${round - 1} done — press NEXT ROUND or PLAY ALL`);
    }
  } catch (e) {
    setStatus(`Error: ${e.message}`);
    setButtons("idle");
    handActive = false;
  }
}

async function playAll() {
  if (!handActive) return;
  while (round <= 4) {
    setButtons("in_hand");
    try {
      await playRound();
      round += 1;
      updateRoundLabel();
    } catch (e) {
      setStatus(`Error: ${e.message}`);
      setButtons("idle");
      handActive = false;
      return;
    }
  }
  await finishHand();
  handActive = false;
}

function nextHand() {
  handActive = false;
  round = -1;
  $("flBanner").style.display = "none";
  updateRoundLabel();
  $("roundDesc").textContent = aFlNext || bFlNext
    ? "🌴 FL next hand! Press DEAL HAND."
    : "Press DEAL HAND or DEAL + PLAY ALL to start";
  setButtons("idle");
  setStatus("");
}

// ── Event listeners ───────────────────────────────────────────────────────────

$("dealBtn").addEventListener("click", () => dealHand().catch((e) => setStatus(String(e))));
$("playFullBtn").addEventListener("click", async () => {
  try {
    await dealHand();
    await playAll();
  } catch (e) {
    setStatus(String(e));
  }
});
$("nextRoundBtn").addEventListener("click", () => nextRound().catch((e) => setStatus(String(e))));
$("playAllBtn").addEventListener("click", () => playAll().catch((e) => setStatus(String(e))));
$("nextHandBtn").addEventListener("click", nextHand);

// Init
setButtons("idle");
updateStats();
$("roundDesc").textContent = "Press DEAL HAND or DEAL + PLAY ALL to start";
