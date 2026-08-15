const RANKS = "23456789TJQKA";
const SUITS = ["♠", "♥", "♦", "♣"];

const isHeuristicMode = new URLSearchParams(location.search).get("mode") === "heuristic";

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
  autoSolveFlBtn: document.getElementById("autoSolveFlBtn"),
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
  ratingPanel: document.getElementById("ratingPanel"),
  ratingCandidateList: document.getElementById("ratingCandidateList"),
  ratingPanelStats: document.getElementById("ratingPanelStats"),
  ratingPanelClose: document.getElementById("ratingPanelClose"),
  feedbackBtn: document.getElementById("feedbackBtn"),
};

function setStatus(msg) {
  els.status.textContent = msg || "";
}

// ── Human feedback rating panel ──────────────────────────────────────────────
let _feedbackSessionCount = 0;  // count of ratings this session

// Snapshot of the last bot decision — lets user open feedback panel at any time
let lastBotRoundContext = null;  // { round, deal, botBefore, candidates, action }

// Convert candidate action + board to a short text description
function describeCandidateAction(candidate, botBefore) {
  const top    = candidate.place_top    || candidate.top    || [];
  const mid    = candidate.place_middle || candidate.middle || [];
  const bot    = candidate.place_bottom || candidate.bottom || [];
  const disc   = candidate.discard_card != null ? [candidate.discard_card] : [];
  const parts  = [];
  if (top.length)  parts.push(`Top: ${top.map(cardToText).join(" ")}`);
  if (mid.length)  parts.push(`Mid: ${mid.map(cardToText).join(" ")}`);
  if (bot.length)  parts.push(`Bot: ${bot.map(cardToText).join(" ")}`);
  if (disc.length) parts.push(`Disc: ${disc.map(cardToText).join(" ")}`);
  return parts.join("  ") || "(no placement)";
}

async function submitRating(candidate, botBefore, roundIdx, rating, comment, rowEl, btnEl) {
  // Optimistically mark rated
  const prev = rowEl.querySelector(".ratingBtn.rated");
  if (prev) prev.classList.remove("rated");
  if (btnEl) btnEl.classList.add("rated");

  const payload = {
    top:          botBefore.top    || [],
    middle:       botBefore.middle || [],
    bottom:       botBefore.bottom || [],
    discard:      botBefore.discard || [],
    round_idx:    roundIdx,
    place_top:    candidate.place_top    || candidate.top    || [],
    place_middle: candidate.place_middle || candidate.middle || [],
    place_bottom: candidate.place_bottom || candidate.bottom || [],
    discard_card: candidate.discard_card ?? null,
    opp_top:    (player.top    || []),
    opp_middle: (player.middle || []),
    opp_bottom: (player.bottom || []),
    rating,
    comment,
    hand_id: handId(),
  };
  try {
    const res = await postJson("/feedback/rate_candidate", payload);
    if (res.ok) {
      _feedbackSessionCount++;
      if (els.ratingPanelStats) {
        els.ratingPanelStats.textContent = `${_feedbackSessionCount} rated this session`;
      }
    }
  } catch (e) {
    console.warn("Rating submit failed:", e);
  }
}

async function saveHandNote(roundIdx, deal, botBefore, comment) {
  const payload = {
    hand_id:   handId(),
    round_idx: roundIdx,
    deal:      deal || [],
    bot_top:    botBefore.top    || [],
    bot_middle: botBefore.middle || [],
    bot_bottom: botBefore.bottom || [],
    player_top:    player.top    || [],
    player_middle: player.middle || [],
    player_bottom: player.bottom || [],
    comment,
  };
  try {
    await postJson("/feedback/save_note", payload);
    _feedbackSessionCount++;
    if (els.ratingPanelStats) {
      els.ratingPanelStats.textContent = `${_feedbackSessionCount} rated this session`;
    }
  } catch (e) {
    console.warn("Note save failed:", e);
  }
}

function buildRatingRow(candidate, botBefore, roundIdx, isChosen, idx) {
  const row = document.createElement("div");
  row.className = "ratingCandidateRow" + (isChosen ? " botChosen" : "");

  // Label
  const label = document.createElement("div");
  label.className = "ratingCandidateLabel";
  const heuristicBest = idx === 0 && !isChosen
    ? `<span style="font-size:0.8em;color:#a9b0bf;opacity:0.7;">(heuristic #1)</span>` : "";
  label.innerHTML = `<span>#${idx + 1}</span>` +
    (isChosen ? `<span class="ratingCandidateBotBadge">BOT PLAYED</span>` : heuristicBest) +
    (candidate.score != null
      ? `<span class="ratingCandidateScore">score: ${(+candidate.score).toFixed(2)}</span>`
      : "");
  row.appendChild(label);

  // Placement description
  const placement = document.createElement("div");
  placement.className = "ratingCandidatePlacement";
  placement.textContent = describeCandidateAction(candidate, botBefore);
  row.appendChild(placement);

  // Rating buttons
  const btnRow = document.createElement("div");
  btnRow.className = "ratingBtnRow";
  const ratings = [
    { id: "great",    label: "⭐⭐ Great" },
    { id: "good",     label: "⭐ Good" },
    { id: "ok",       label: "OK" },
    { id: "bad",      label: "👎 Bad" },
    { id: "terrible", label: "💀 Terrible" },
  ];
  for (const r of ratings) {
    const btn = document.createElement("button");
    btn.className = "ratingBtn";
    btn.dataset.rating = r.id;
    btn.textContent = r.label;

    // Track pending comment
    let pendingComment = "";

    btn.addEventListener("click", async () => {
      // Show comment box after rating
      commentWrap.classList.add("visible");
      commentInput.focus();
      await submitRating(candidate, botBefore, roundIdx, r.id, pendingComment, row, btn);
    });
    btnRow.appendChild(btn);
  }
  row.appendChild(btnRow);

  // Optional comment area
  const commentWrap = document.createElement("div");
  commentWrap.className = "ratingCommentWrap";
  const commentInput = document.createElement("input");
  commentInput.type = "text";
  commentInput.className = "ratingCommentInput";
  commentInput.placeholder = "Add a comment (e.g. 'foul risk in r4')...";
  const commentSend = document.createElement("button");
  commentSend.className = "ratingCommentSend";
  commentSend.textContent = "↵";
  commentSend.title = "Save comment";
  commentSend.addEventListener("click", async () => {
    const ratedBtn = row.querySelector(".ratingBtn.rated");
    const rating = ratedBtn ? ratedBtn.dataset.rating : "ok";
    await submitRating(candidate, botBefore, roundIdx, rating, commentInput.value, row, ratedBtn);
    commentWrap.classList.remove("visible");
    commentInput.value = "";
  });
  commentInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") commentSend.click();
    if (e.key === "Escape") { commentWrap.classList.remove("visible"); commentInput.value = ""; }
  });
  commentWrap.appendChild(commentInput);
  commentWrap.appendChild(commentSend);
  row.appendChild(commentWrap);

  return row;
}

function showRatingPanel(candidates, botBefore, roundIdx, chosenAction, deal) {
  if (!els.ratingPanel || !els.ratingCandidateList) return;
  clearNode(els.ratingCandidateList);

  if (!candidates || candidates.length === 0) return;

  // Header title shows which round and what was dealt
  const panelTitle = els.ratingPanel.querySelector(".ratingPanelTitle");
  if (panelTitle) {
    const dealText = deal && deal.length ? `  Deal: ${deal.map(cardToText).join(" ")}` : "";
    panelTitle.textContent = `Round ${roundIdx} Feedback${dealText}`;
  }

  // General note textarea (top of panel body)
  const noteRow = document.createElement("div");
  noteRow.className = "ratingNoteRow";
  const noteInput = document.createElement("textarea");
  noteInput.className = "ratingNoteInput";
  noteInput.placeholder = `Round ${roundIdx} notes — describe what went wrong or right (e.g. "bot should protect bottom flush draw here instead")`;
  noteInput.rows = 3;
  const noteSend = document.createElement("button");
  noteSend.className = "ratingCommentSend ratingNoteSend";
  noteSend.textContent = "Save note";
  noteSend.addEventListener("click", async () => {
    const txt = noteInput.value.trim();
    if (!txt) return;
    await saveHandNote(roundIdx, deal || [], botBefore, txt);
    noteSend.textContent = "Saved ✓";
    noteSend.disabled = true;
    noteInput.value = "";
    setTimeout(() => { noteSend.textContent = "Save note"; noteSend.disabled = false; }, 2000);
  });
  noteInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) noteSend.click();
  });
  noteRow.appendChild(noteInput);
  noteRow.appendChild(noteSend);
  els.ratingCandidateList.appendChild(noteRow);

  // Divider
  const div = document.createElement("div");
  div.style.cssText = "border-top:1px solid #2a3240;margin:4px 0;";
  els.ratingCandidateList.appendChild(div);

  // Find which candidate actually matches what the bot played by comparing
  // all three rows as sorted card sets — avoids badging the wrong candidate
  // when the value net reranks and picks something other than heuristic #1.
  function rowKey(arr) { return JSON.stringify((arr || []).slice().sort((a,b) => a-b)); }
  const actTop = rowKey(chosenAction.place_top || chosenAction.top);
  const actMid = rowKey(chosenAction.place_middle || chosenAction.middle);
  const actBot = rowKey(chosenAction.place_bottom || chosenAction.bottom);

  let chosenIdx = 0;  // fallback to first if no exact match found
  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i];
    if (rowKey(c.place_top || c.top)    === actTop &&
        rowKey(c.place_middle || c.middle) === actMid &&
        rowKey(c.place_bottom || c.bottom) === actBot) {
      chosenIdx = i;
      break;
    }
  }

  for (let i = 0; i < candidates.length; i++) {
    els.ratingCandidateList.appendChild(buildRatingRow(candidates[i], botBefore, roundIdx, i === chosenIdx, i));
  }

  if (els.ratingPanelStats) {
    els.ratingPanelStats.textContent = _feedbackSessionCount
      ? `${_feedbackSessionCount} rated this session`
      : "";
  }
  els.ratingPanel.classList.remove("hidden");
}

function hideRatingPanel() {
  if (els.ratingPanel) els.ratingPanel.classList.add("hidden");
}

// Close button
if (els.ratingPanelClose) {
  els.ratingPanelClose.addEventListener("click", hideRatingPanel);
}

// Persistent Feedback button — re-opens panel for the last bot decision at any time
if (els.feedbackBtn) {
  els.feedbackBtn.addEventListener("click", () => {
    if (lastBotRoundContext) {
      showRatingPanel(
        lastBotRoundContext.candidates,
        lastBotRoundContext.botBefore,
        lastBotRoundContext.round,
        lastBotRoundContext.action,
        lastBotRoundContext.deal,
      );
    }
  });
}

// ── End human feedback ────────────────────────────────────────────────────────

let handIndex = 0;
let round = 0; // 0..4
let dealIds = [];
let loc = {};
let botRevealed = false;
let dealsByRound = { 0: [], 1: [], 2: [], 3: [], 4: [] };
const MAX_HANDS = 100;
let runningPlayerTotal = 0;
let runningBotTotal = 0;
let handsPlayed = 0; // tracks total hands (including FL) for avg display
let touchDragCid = null;
let touchGhostEl = null;
let gameOver = false;
let botDecisionLog = [];
let currentHandSeed = 0;

// ── Fantasy Land state ────────────────────────────────────────────────────────
let playerFlNext = false;   // player earned FL this hand → gets FL next hand
let botFlNext = false;      // bot earned FL this hand → gets FL next hand
let inFlRound = false;      // currently resolving an FL hand
let flExcludeCards = [];    // FL player's 14 cards (excluded from non-FL player deals)

function isFantasyLand(top) {
  // QQ+ pair or trips on top = Fantasy Land
  if (!top || top.length !== 3) return false;
  const ranks = top.map((cid) => cid % 13); // 0=2 .. 10=Q, 11=K, 12=A
  const r = ranks.slice().sort((a, b) => a - b);
  if (r[0] === r[1] && r[1] === r[2]) return true; // trips
  if ((r[0] === r[1] || r[1] === r[2]) && r[1] >= 10) return true; // QQ+(rank idx 10,11,12)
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
  if (who === "player") {
    lines.push(`<div class="scoreLine"><span>${formatTopDesc(score.top_desc)} |</span><span>+${score.top_royalty}</span></div>`);
    lines.push(
      `<div class="scoreLine"><span>${formatFiveDesc(score.middle_desc)} |</span><span>+${score.middle_royalty}</span></div>`
    );
    lines.push(
      `<div class="scoreLine"><span>${formatFiveDesc(score.bottom_desc)} |</span><span>+${score.bottom_royalty}</span></div>`
    );
  } else {
    lines.push(`<div class="scoreLine"><span>${formatTopDesc(score.top_desc)} |</span><span>+${score.top_royalty}</span></div>`);
    lines.push(
      `<div class="scoreLine"><span>${formatFiveDesc(score.middle_desc)} |</span><span>+${score.middle_royalty}</span></div>`
    );
    lines.push(
      `<div class="scoreLine"><span>${formatFiveDesc(score.bottom_desc)} |</span><span>+${score.bottom_royalty}</span></div>`
    );
  }

  const rowWins = vs?.detail?.row_wins || {};
  lines.push(`<div class="scoreLine"><span>Top |</span><span>+${rowPoint(rowWins, who, "top")}</span></div>`);
  lines.push(`<div class="scoreLine"><span>Middle |</span><span>+${rowPoint(rowWins, who, "middle")}</span></div>`);
  lines.push(`<div class="scoreLine"><span>Bottom |</span><span>+${rowPoint(rowWins, who, "bottom")}</span></div>`);
  lines.push(
    `<div class="scoreLine"><span>SCOOP BONUS |</span><span>+${vs?.[who]?.scoop ? 3 : 0}</span></div>`
  );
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

function renderBotBoard() {
  const fill = (node, ids, cap) => {
    clearNode(node);
    for (let i = 0; i < cap; i++) {
      const slot = document.createElement("div");
      slot.className = "slot";
      if (i < ids.length) {
        // Always show placed cards — progressive reveal as rounds complete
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

  // Update round badge
  const placed = bot.top.length + bot.middle.length + bot.bottom.length;
  const badge = document.getElementById("botRoundBadge");
  if (badge) {
    if (placed === 0) badge.textContent = "waiting...";
    else if (placed <= 5) badge.textContent = `after R0 (${placed}/13)`;
    else if (placed <= 7) badge.textContent = `after R1 (${placed}/13)`;
    else if (placed <= 9) badge.textContent = `after R2 (${placed}/13)`;
    else if (placed <= 11) badge.textContent = `after R3 (${placed}/13)`;
    else badge.textContent = `complete ✓`;
  }

  // Show latest discard
  const discardLabel = document.getElementById("botDiscardLabel");
  if (discardLabel) {
    if (bot.discard && bot.discard.length > 0) {
      const lastDiscard = bot.discard[bot.discard.length - 1];
      discardLabel.textContent = `Discarded: ${formatCardList([lastDiscard])}`;
    } else {
      discardLabel.textContent = "";
    }
  }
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

  // Fantasy Land: 14 cards dealt, must place 3+5+5=13 and discard exactly 1
  if (inFlRound && playerFlNext) {
    const counts = { top: 0, middle: 0, bottom: 0, pool: 0, discard: 0 };
    for (const cid of dealIds) counts[loc[cid] || "pool"]++;
    if (counts.top !== 3) return { ok: false, why: `FL: Place exactly 3 cards on top (have ${counts.top}).` };
    if (counts.middle !== 5) return { ok: false, why: `FL: Place exactly 5 cards on middle (have ${counts.middle}).` };
    if (counts.bottom !== 5) return { ok: false, why: `FL: Place exactly 5 cards on bottom (have ${counts.bottom}).` };
    if (counts.discard !== 1) return { ok: false, why: `FL: Discard exactly 1 card (have ${counts.discard}).` };
    return { ok: true, why: "" };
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
  if (inFlRound && playerFlNext) {
    els.roundLabel.textContent = "🌴 Fantasy Land";
    els.dealLabel.textContent = "FL deal (14 cards — place 3+5+5, discard 1)";
  } else {
    els.roundLabel.textContent = `Round ${round}`;
    const cards = round === 0 ? 5 : 3;
    els.dealLabel.textContent = `Round ${round} deal (${cards} cards)`;
  }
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

async function initFlHand() {
  // Called at start of a hand when player or bot has FL.
  // Deals cards from a shared deck ensuring no overlaps.
  const setup = await postJson("/fl/deal_setup", {
    seed: currentSeed(),
    player_has_fl: playerFlNext,
    bot_has_fl: botFlNext,
  });

  flExcludeCards = [];

  if (playerFlNext) {
    // Player FL: show all 14 cards for player to arrange
    const fl14 = setup.player_fl_cards;
    flExcludeCards = [...fl14];
    dealIds = [...fl14];
    loc = {};
    for (const cid of dealIds) loc[cid] = "pool";

    // Bot plays normally — set bot initial5 from setup
    const botDeal = setup.bot_initial5;
    const rolloutN = getBotRolloutN();
    setStatus("Bot deciding round 0...");
    const botRound0 = await computeBotRound(0, botDeal, { top: [], middle: [], bottom: [], discard: [] });
    bot.top = botRound0.botAfter.top;
    bot.middle = botRound0.botAfter.middle;
    bot.bottom = botRound0.botAfter.bottom;
    bot.discard = botRound0.botAfter.discard;

    setStatus("🌴 FANTASY LAND! Place all 14 cards (3 top, 5 middle, 5 bottom, 1 discard). Or click Auto-Solve FL.");
    if (els.autoSolveFlBtn) els.autoSolveFlBtn.style.display = "";
    inFlRound = true;
    updateUI();
    return; // Player still needs to place cards; Accept button finishes FL
  }

  if (botFlNext) {
    // Bot FL: auto-solve using /fl/solve, then player plays normally
    const fl14 = setup.bot_fl_cards;
    flExcludeCards = [...fl14];

    setStatus("🌴 Bot is in Fantasy Land! Solving...");
    const sol = await postJson("/fl/solve", { cards: fl14 });
    bot.top = sol.top;
    bot.middle = sol.middle;
    bot.bottom = sol.bottom;
    bot.discard = [sol.discard];

    // Player's initial5 from setup
    dealIds = [...setup.player_initial5];
    loc = {};
    for (const cid of dealIds) loc[cid] = "pool";

    inFlRound = false; // Player plays normally after this point
    showFlBanner(`🌴 Bot is in Fantasy Land! (${sol.total_royalties} royalties) Bot board set. You play normally.`);
    setStatus("Bot FL resolved. Your Round 0 deal ready.");
    updateUI();
    return;
  }
}

async function autoSolvePlayerFl() {
  const fl14 = dealIds.filter((cid) => true); // all current deal cards
  if (fl14.length !== 14) {
    setStatus("Need exactly 14 cards for FL auto-solve.");
    return;
  }
  setStatus("Solving Fantasy Land...");
  try {
    const sol = await postJson("/fl/solve", { cards: fl14 });
    // Apply solution to loc
    loc = {};
    for (const cid of fl14) loc[cid] = "pool";
    for (const cid of sol.top) loc[cid] = "top";
    for (const cid of sol.middle) loc[cid] = "middle";
    for (const cid of sol.bottom) loc[cid] = "bottom";
    loc[sol.discard] = "discard";
    setStatus(`🌴 FL auto-solved! ${sol.total_royalties} royalties (Top:${sol.top_royalty} Mid:${sol.middle_royalty} Bot:${sol.bottom_royalty})`);
    updateUI();
  } catch (err) {
    setStatus(`FL solve error: ${err.message}`);
  }
}

async function dealRound() {
  if (gameOver) return;
  if (handIndex >= MAX_HANDS) {
    setStatus("Reached 10 hands. Press refresh to reset.");
    return;
  }
  syncSeedInput();
  setStatus(`Dealing Round ${round}...`);

  // When a partner has FL, their 14 cards must be excluded from our deals.
  const flExcluded = flExcludeCards.length ? [...player.discard, ...flExcludeCards] : [...player.discard];

  if (round === 0) {
    // In FL hands, round-0 deal uses player_initial5 from the FL setup (already in player state).
    // Just render what's already in dealIds if set by initFlHand, else normal deal.
    if (dealIds.length === 0) {
      const res = await postJson("/round0/random", {
        n_rollouts: 0,
        rollout_top_k: 10,
        seed: seedFor(0),
        foul_lambda: 0.0,
      });
      dealIds = [...(res.dealt5 || [])];
    }
  } else if (round === 1) {
    const res = await postJson("/round1/deal", { top: player.top, middle: player.middle, bottom: player.bottom, discard: flExcluded, seed: seedFor(1) });
    dealIds = [...(res.deal3 || [])];
  } else if (round === 2) {
    const res = await postJson("/round2/deal", { top: player.top, middle: player.middle, bottom: player.bottom, discard: flExcluded, seed: seedFor(2) });
    dealIds = [...(res.deal3 || [])];
  } else if (round === 3) {
    const res = await postJson("/round3/deal", { top: player.top, middle: player.middle, bottom: player.bottom, discard: flExcluded, seed: seedFor(3) });
    dealIds = [...(res.deal3 || [])];
  } else if (round === 4) {
    const res = await postJson("/round4/deal", { top: player.top, middle: player.middle, bottom: player.bottom, discard: flExcluded, seed: seedFor(4) });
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
  const rolloutN = isHeuristicMode ? 0 : getBotRolloutN();

  if (roundIdx === 0) {
    const sol = await postJson("/round0/solve", {
      cards: deal,
      top_k: 9,
      n_rollouts: rolloutN,
      rollout_top_k: Math.min(15, Math.max(1, Math.ceil(rolloutN / 10))),
      foul_lambda: 12.0,
      seed: currentSeed(),
    });
    let action;
    if (isHeuristicMode) {
      // Heuristic mode: use the top heuristic candidate (no vnet reranking)
      const best = (sol.top_candidates || [])[0] || {};
      action = {
        place_top: best.top || [],
        place_middle: best.middle || [],
        place_bottom: best.bottom || [],
        discard_card: null,
      };
    } else {
      // Model mode: use vnet-reranked result
      action = {
        place_top: sol.place_top || [],
        place_middle: sol.place_middle || [],
        place_bottom: sol.place_bottom || [],
        discard_card: null,
      };
    }
    const botAfter = applyBotAction(botBefore, action);
    return { action, candidates: sol.top_candidates || [], botAfter };
  }

  if (!isHeuristicMode && rolloutN > 0) {
    // Model mode with rollouts: /autoplace with rollout backing.
    const sol = await postJson("/autoplace", {
      top: botBefore.top || [],
      middle: botBefore.middle || [],
      bottom: botBefore.bottom || [],
      discard: botBefore.discard || [],
      deal,
      rollout_n: rolloutN,
      rollout_top_k: Math.min(20, Math.max(1, Math.ceil(rolloutN / 6))),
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

  // Heuristic-only (fast mode or heuristic mode): /roundN/solve, no vnet.
  // For round 4: pass the player's complete board as opponent info so the solver
  // uses GTO-exact 1v1 net scoring instead of solo royalties.
  let solvePayload = { ...botBefore, deal, top_k: 9 };
  if (roundIdx === 4 && player && player.top && player.top.length === 3
      && player.middle && player.middle.length === 5
      && player.bottom && player.bottom.length === 5) {
    solvePayload = {
      ...solvePayload,
      opp_top: [...player.top],
      opp_middle: [...player.middle],
      opp_bottom: [...player.bottom],
    };
  }
  const sol = await postJson(`/round${roundIdx}/solve`, solvePayload);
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

  // ── Fantasy Land accept: player has placed all 14 cards ────────────────────
  if (inFlRound && playerFlNext) {
    const cur = boardNow();
    player.top = cur.top;
    player.middle = cur.middle;
    player.bottom = cur.bottom;
    const discCid = dealIds.find((cid) => loc[cid] === "discard");
    if (typeof discCid === "number") player.discard.push(discCid);

    // Hide FL UI
    inFlRound = false;
    playerFlNext = false;
    if (els.autoSolveFlBtn) els.autoSolveFlBtn.style.display = "none";
    dealIds = [];
    loc = {};

    // Bot now needs to play its normal 5 rounds (round 0-4) against our FL board.
    // Bot's round 0 was already played in initFlHand; now run rounds 1-4.
    setStatus("Bot completing rounds 1-4...");
    for (let r = 1; r <= 4; r++) {
      const botExcluded = [...bot.discard, ...flExcludeCards];
      const dealRes = await postJson(`/round${r}/deal`, {
        top: bot.top, middle: bot.middle, bottom: bot.bottom, discard: botExcluded, seed: seedFor(r, { botSeed: true }),
      });
      const botDeal3 = dealRes.deal3;
      const botRound = await computeBotRound(r, botDeal3, cloneBoard(bot));
      bot.top = botRound.botAfter.top;
      bot.middle = botRound.botAfter.middle;
      bot.bottom = botRound.botAfter.bottom;
      bot.discard = botRound.botAfter.discard;
    }

    setStatus("FL hand complete! Revealing bot...");
    const scores = await revealBotAndScore();
    const pHand = (scores?.player?.score || 0) + (scores?.vs?.player?.total || 0);
    const bHand = (scores?.bot?.score || 0) + (scores?.vs?.bot?.total || 0);
    const totalsText = [
      `FL Hand: Player ${formatSigned(pHand)} | Bot ${formatSigned(bHand)}`,
      `Running total: Player ${formatSigned(runningPlayerTotal)} | Bot ${formatSigned(runningBotTotal)}`,
      "", formatBoardBlock("Player (FL)", player), "", formatBoardBlock("Bot", bot),
    ].join("\n");
    flushBotLogForHand(handId(), botDecisionLog, totalsText);
    botDecisionLog = [];
    updateUI();
    return;
  }
  // ── End FL accept ──────────────────────────────────────────────────────────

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
  if (isHeuristicMode) {
    setStatus("Bot deciding (heuristic only)...");
  } else if (rolloutN > 0) {
    setStatus(`Bot is thinking... (${rolloutN} rollouts)`);
  } else {
    setStatus("Bot deciding (model)...");
  }
  const botRound = await computeBotRound(round, deal, botBefore);
  bot.top = botRound.botAfter.top;
  bot.middle = botRound.botAfter.middle;
  bot.bottom = botRound.botAfter.bottom;
  bot.discard = botRound.botAfter.discard;
  botDecisionLog.push({
    round,
    deal,
    action: botRound.action,
    topCandidate: (botRound.candidates || [])[0] || null,
  });

  // Store context for the persistent Feedback button (lets user re-open anytime)
  lastBotRoundContext = {
    round,
    deal,
    botBefore: { ...botBefore },
    candidates: botRound.candidates || [],
    action: botRound.action,
  };

  // Show rating panel with top-9 candidates so user can rate any of them
  if (botRound.candidates && botRound.candidates.length > 0) {
    showRatingPanel(botRound.candidates, botBefore, round, botRound.action, deal);
  }

  dealIds = [];
  loc = {};
  // Hide rating panel when we move to the next round
  hideRatingPanel();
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

  els.playerScore.innerHTML = [
    buildScoreHtml(playerScore, vsScore, "player"),
  ].join("");
  els.botScore.innerHTML = [
    buildScoreHtml(botScore, vsScore, "bot"),
  ].join("");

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
  if (playerFlNext) flMsg.push("🌴 You earned Fantasy Land next hand!");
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
  inFlRound = false;
  flExcludeCards = [];
  handIndex += 1;
  setNewHandSeed();
  syncSeedInput();
  els.playerScoreWrap.classList.add("hidden");
  els.botScoreWrap.classList.add("hidden");
  els.playerScore.innerHTML = "";
  els.botScore.innerHTML = "";
  els.scoreHint.classList.remove("hidden");
  if (els.autoSolveFlBtn) els.autoSolveFlBtn.style.display = "none";
  if (handIndex >= MAX_HANDS) {
    setStatus("Finished 10 hands.");
  } else {
    setStatus("");
  }
  updateUI();
  if (handIndex < MAX_HANDS) {
    const hasFL = playerFlNext || botFlNext;
    if (hasFL) {
      initFlHand().then(() => {
        // If bot has FL (and player doesn't), player now needs to play normally
        if (botFlNext && !playerFlNext) {
          botFlNext = false;
          dealRound().catch((e) => setStatus(String(e)));
        }
      }).catch((e) => setStatus(String(e)));
    } else {
      hideFlBanner();
      dealRound().catch((e) => setStatus(String(e)));
    }
  }
}

syncSeedInput();
els.acceptBtn.addEventListener("click", () => acceptRound().catch((e) => setStatus(String(e))));
els.nextHandBtn.addEventListener("click", nextHand);
if (els.autoSolveFlBtn) {
  els.autoSolveFlBtn.addEventListener("click", () => autoSolvePlayerFl().catch((e) => setStatus(String(e))));
}

updateUI();
updateRunningTotals();
if (els.endMessage) els.endMessage.classList.add("hidden");
setNewHandSeed();
syncSeedInput();
dealRound().catch((e) => setStatus(String(e)));

// Check if value net model is loaded
(async () => {
  const modelEl = document.getElementById("modelStatus");
  if (!modelEl) return;
  try {
    const res = await fetch("/model_status");
    const data = await res.json();
    if (data.loaded) {
      const ckpt = data.checkpoint || "value_net.pt";
      const isBest = ckpt.includes("best");
      modelEl.textContent = `🧠 ${ckpt} (μ=${data.score_mean}, σ=${data.score_std})`;
      modelEl.style.background = isBest ? "#1a3a1a" : "#2a3a1a";
      modelEl.style.color = isBest ? "#6f6" : "#af6";
      modelEl.style.borderColor = isBest ? "#2a6a2a" : "#4a6a2a";
    } else {
      modelEl.textContent = "🧠 No model (heuristic only)";
      modelEl.style.background = "#3a2a1a";
      modelEl.style.color = "#fa6";
      modelEl.style.borderColor = "#6a4a2a";
    }
  } catch {
    modelEl.textContent = "🧠 Model unknown";
  }
})();
