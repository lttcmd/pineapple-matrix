// Round 3 Placement page (standalone)

const RANKS = "23456789TJQKA";
// Must match backend.poker.cards.card_id_to_card (suitIdx = cid//13, rankIdx = cid%13)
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

function makeCardEl(cid, { small = false } = {}) {
  const c = cardToLabel(cid);
  const el = document.createElement("div");
  el.className = small ? "card miniCard" : "dealtCard";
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
  autoR1Btn: document.getElementById("autoR1Btn"),
  autoR2Btn: document.getElementById("autoR2Btn"),
  dealBtn: document.getElementById("dealBtn"),
  solveBtn: document.getElementById("solveBtn"),
  clearBtn: document.getElementById("clearBtn"),
  rowTop: document.getElementById("rowTop"),
  rowMiddle: document.getElementById("rowMiddle"),
  rowBottom: document.getElementById("rowBottom"),
  discardCards: document.getElementById("discardCards"),
  dealCards: document.getElementById("dealCards"),
  prevTop: document.getElementById("prevTop"),
  prevMiddle: document.getElementById("prevMiddle"),
  prevBottom: document.getElementById("prevBottom"),
  prevDiscard: document.getElementById("prevDiscard"),
  candidateList: document.getElementById("candidateList"),
  feedbackRound: document.getElementById("feedbackRound"),
  feedbackRoundHint: document.getElementById("feedbackRoundHint"),
  statsText: document.getElementById("statsText"),
  copyStatsBtn: document.getElementById("copyStatsBtn"),
  clearAcceptableBtn: document.getElementById("clearAcceptableBtn"),
  saveFeedbackBtn: document.getElementById("saveFeedbackBtn"),
  noneTop9Btn: document.getElementById("noneTop9Btn"),
  feedbackHint: document.getElementById("feedbackHint"),
  acceptableList: document.getElementById("acceptableList"),
  acceptableCount: document.getElementById("acceptableCount"),
  feedbackNote: document.getElementById("feedbackNote"),
};

function setStatus(msg) {
  els.status.textContent = msg || "";
}

// Board state (after Round 2 auto placement)
let board = { top: [], middle: [], bottom: [], discard: [] };
let deal3 = [];
let lastSolve = null;

const MAX_ACCEPTABLE = 3;
let acceptable = [];
let activeIdx = null; // index into lastSolve.top_candidates

// ---- Multi-stage feedback state (so you can stop at any round) ----
let feedbackRound = "r3"; // r0|r1|r2|r3
let r0State = null; // { dealt5, top_candidates }
let r1State = null; // { board_before, deal3, solve }
let r2State = null; // { board_before, deal3, solve }
let r3State = null; // { board_before, deal3, solve }

function actionKeyForRound(round, a) {
  const norm = (arr) => (arr || []).map(Number).sort((x, y) => x - y);
  if (round === "r0") {
    return JSON.stringify({ t: norm(a.top), m: norm(a.middle), b: norm(a.bottom) });
  }
  return JSON.stringify({
    pt: norm(a.place_top),
    pm: norm(a.place_middle),
    pb: norm(a.place_bottom),
    d: typeof a.discard_card === "number" ? Number(a.discard_card) : null,
  });
}

function renderBoard({ top, middle, bottom }, { targetTop, targetMid, targetBot } = {}) {
  const fillRow = (node, cap, arr) => {
    clearNode(node);
    for (let i = 0; i < cap; i++) {
      const slot = document.createElement("div");
      slot.className = "slot";
      if (i < (arr || []).length) {
        const card = makeCardEl(arr[i], { small: false });
        card.className = "slotCard";
        slot.appendChild(card);
      }
      node.appendChild(slot);
    }
  };
  fillRow(targetTop || els.rowTop, 3, top || []);
  fillRow(targetMid || els.rowMiddle, 5, middle || []);
  fillRow(targetBot || els.rowBottom, 5, bottom || []);
}

function renderDiscardPile() {
  if (!els.discardCards) return;
  clearNode(els.discardCards);
  (board.discard || []).forEach((cid) => els.discardCards.appendChild(makeCardEl(cid, { small: true })));
}

function renderDeal() {
  clearNode(els.dealCards);
  (deal3 || []).forEach((cid) => els.dealCards.appendChild(makeCardEl(cid, { small: false })));
  const placed = board.top.length + board.middle.length + board.bottom.length;
  // Round 3 starts after Round 2 has placed 2 cards: 7 -> 9 cards on board.
  els.solveBtn.disabled = !(deal3 && deal3.length === 3 && placed === 9);
}

function renderContextPanels() {
  // Main board + discard + deal tray should reflect the currently selected feedbackRound context,
  // NOT the live board after autoplay has advanced.
  const ctx = getFeedbackCtx();
  if (!ctx) {
    // Fall back to live board/deal state.
    renderBoard(board);
    renderDiscardPile();
    renderDeal();
    return;
  }

  if (feedbackRound === "r0") {
    // "Last board" before R0 is empty; show empty board, show dealt5 in the Deal tray.
    renderBoard({ top: [], middle: [], bottom: [] });
    // No discards exist yet at R0.
    if (els.discardCards) clearNode(els.discardCards);
    clearNode(els.dealCards);
    (r0State?.dealt5 || []).forEach((cid) => els.dealCards.appendChild(makeCardEl(cid, { small: false })));
  } else {
    renderBoard(ctx.baseBoard);
    if (els.discardCards) {
      clearNode(els.discardCards);
      (ctx.baseBoard.discard || []).forEach((cid) => els.discardCards.appendChild(makeCardEl(cid, { small: true })));
    }
    clearNode(els.dealCards);
    (ctx.deal3 || []).forEach((cid) => els.dealCards.appendChild(makeCardEl(cid, { small: false })));
  }
}

function renderPreview() {
  if (!lastSolve || activeIdx == null) {
    renderBoard({ top: [], middle: [], bottom: [] }, { targetTop: els.prevTop, targetMid: els.prevMiddle, targetBot: els.prevBottom });
    els.prevDiscard.textContent = "";
    return;
  }
  const a = (lastSolve.top_candidates || [])[Number(activeIdx)];
  if (!a) return;
  const ctx = getFeedbackCtx();
  if (!ctx) return;
  if (feedbackRound === "r0") {
    // Round0 candidates are full placements.
    renderBoard({ top: a.top || [], middle: a.middle || [], bottom: a.bottom || [] }, { targetTop: els.prevTop, targetMid: els.prevMiddle, targetBot: els.prevBottom });
    els.prevDiscard.textContent = "";
  } else {
    const after = {
      top: [...(ctx.baseBoard.top || []), ...(a.place_top || [])],
      middle: [...(ctx.baseBoard.middle || []), ...(a.place_middle || [])],
      bottom: [...(ctx.baseBoard.bottom || []), ...(a.place_bottom || [])],
    };
    renderBoard(after, { targetTop: els.prevTop, targetMid: els.prevMiddle, targetBot: els.prevBottom });
    els.prevDiscard.textContent = typeof a.discard_card === "number" ? `Discard: ${cidToPretty(a.discard_card)}` : "Discard: (none)";
  }
}

function syncCandidateSelectionClasses() {
  if (!els.candidateList || !lastSolve) return;
  const selectedKeys = new Set(acceptable.map((a) => actionKeyForRound(feedbackRound, a)));
  els.candidateList.querySelectorAll(".candItem").forEach((item) => {
    const idx = Number(item.dataset.idx);
    const a = (lastSolve.top_candidates || [])[idx];
    if (!a) return;
    const k = actionKeyForRound(feedbackRound, a);
    item.classList.toggle("selected", selectedKeys.has(k));
  });
}

function updateAcceptableUI() {
  const n = acceptable.length;
  if (els.acceptableCount) els.acceptableCount.textContent = `Acceptable: ${n} / ${MAX_ACCEPTABLE}`;
  if (els.clearAcceptableBtn) els.clearAcceptableBtn.disabled = n === 0;
  if (els.saveFeedbackBtn) els.saveFeedbackBtn.disabled = n === 0 || !lastSolve;
  if (els.noneTop9Btn) els.noneTop9Btn.disabled = !lastSolve;

  if (els.acceptableList) {
    clearNode(els.acceptableList);
    acceptable.forEach((a, i) => {
      const pill = document.createElement("div");
      pill.className = "acceptablePill";
      const txt = document.createElement("div");
      if (feedbackRound === "r0") {
        const idx = typeof a.idx === "number" ? `#${a.idx + 1}` : "?";
        txt.textContent = `${idx}: T ${idsToPretty(a.top).join(" ")} | M ${idsToPretty(a.middle).join(" ")} | B ${idsToPretty(a.bottom).join(" ")}`;
      } else {
        const idx = typeof a.idx === "number" ? `#${a.idx + 1}` : "?";
        txt.textContent = `${idx}: T ${idsToPretty(a.place_top).join(" ")} | M ${idsToPretty(a.place_middle).join(" ")} | B ${idsToPretty(
          a.place_bottom
        ).join(" ")} | D ${typeof a.discard_card === "number" ? cidToPretty(a.discard_card) : "—"}`;
      }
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

  if (els.feedbackHint) {
    if (!lastSolve) els.feedbackHint.textContent = "";
    else if (acceptable.length === 0) els.feedbackHint.textContent = "Click 1–3 candidates below to mark acceptable (blue).";
    else els.feedbackHint.textContent = "";
  }
}

function renderCandidateList(res) {
  if (!els.candidateList) return;
  clearNode(els.candidateList);
  const cands = res.top_candidates || [];
  if (!cands.length) return;

  cands.slice(0, 9).forEach((a, idx) => {
    const item = document.createElement("div");
    item.className = "candItem";
    item.dataset.idx = String(idx);

    const hdr = document.createElement("div");
    hdr.className = "candHdr";
    const score = feedbackRound === "r0" ? Number(a.score_total ?? a.score ?? 0) : Number(a.score ?? 0);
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
      (ids || []).forEach((cid) => cards.appendChild(makeCardEl(cid, { small: true })));
      row.appendChild(lab);
      row.appendChild(cards);
      return row;
    };

    const ctx = getFeedbackCtx();
    if (feedbackRound === "r0") {
      rows.appendChild(mkRow("T", a.top || []));
      rows.appendChild(mkRow("M", a.middle || []));
      rows.appendChild(mkRow("B", a.bottom || []));
    } else {
      const base = (ctx && ctx.baseBoard) || { top: [], middle: [], bottom: [] };
      const fullTop = [...(base.top || []), ...(a.place_top || [])];
      const fullMid = [...(base.middle || []), ...(a.place_middle || [])];
      const fullBot = [...(base.bottom || []), ...(a.place_bottom || [])];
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
      if (typeof a.discard_card === "number") dv.appendChild(makeCardEl(a.discard_card, { small: true }));
      discRow.appendChild(dl);
      discRow.appendChild(dv);
      rows.appendChild(discRow);
    }

    item.appendChild(hdr);
    item.appendChild(rows);

    item.addEventListener("click", () => {
      if (!lastSolve) return;
      activeIdx = idx;
      renderPreview();

      const k = actionKeyForRound(feedbackRound, a);
      const exists = acceptable.findIndex((x) => actionKeyForRound(feedbackRound, x) === k);
      if (exists >= 0) {
        acceptable = acceptable.filter((_, j) => j !== exists);
      } else {
        if (acceptable.length >= MAX_ACCEPTABLE) {
          setStatus(`Max ${MAX_ACCEPTABLE} acceptable selections.`);
          return;
        }
        acceptable = acceptable.concat([{ ...a, idx }]);
      }
      syncCandidateSelectionClasses();
      updateAcceptableUI();
    });

    els.candidateList.appendChild(item);
  });

  syncCandidateSelectionClasses();
}

function getFeedbackCtx() {
  if (feedbackRound === "r0") {
    if (!r0State) return null;
    return { round: "r0", solve: r0State, baseBoard: { top: [], middle: [], bottom: [] } };
  }
  if (feedbackRound === "r1") {
    if (!r1State) return null;
    return { round: "r1", solve: r1State.solve, baseBoard: r1State.board_before, deal3: r1State.deal3 };
  }
  if (feedbackRound === "r2") {
    if (!r2State) return null;
    return { round: "r2", solve: r2State.solve, baseBoard: r2State.board_before, deal3: r2State.deal3 };
  }
  if (feedbackRound === "r3") {
    if (!r3State) return null;
    return { round: "r3", solve: r3State.solve, baseBoard: r3State.board_before, deal3: r3State.deal3 };
  }
  return null;
}

function refreshFeedbackRoundUI() {
  if (els.feedbackRound) els.feedbackRound.value = feedbackRound;
  const ctx = getFeedbackCtx();
  const avail = !!ctx;
  if (els.saveFeedbackBtn) els.saveFeedbackBtn.disabled = !avail || acceptable.length === 0 || !lastSolve;
  if (els.noneTop9Btn) els.noneTop9Btn.disabled = !avail || !lastSolve;
  if (els.feedbackRoundHint) {
    if (!avail) els.feedbackRoundHint.textContent = "(no data yet)";
    else els.feedbackRoundHint.textContent = "";
  }
}

function setFeedbackRound(round) {
  feedbackRound = round || "r3";
  acceptable = [];
  activeIdx = null;
  const ctx = getFeedbackCtx();
  lastSolve = ctx ? ctx.solve : null;
  if (lastSolve && lastSolve.top_candidates && lastSolve.top_candidates.length) activeIdx = 0;
  renderContextPanels();
  renderCandidateList(lastSolve || { top_candidates: [] });
  renderPreview();
  updateAcceptableUI();
  refreshFeedbackRoundUI();
}

function applyActionToBoard(action) {
  board = {
    ...board,
    top: [...board.top, ...(action.place_top || [])],
    middle: [...board.middle, ...(action.place_middle || [])],
    bottom: [...board.bottom, ...(action.place_bottom || [])],
    discard: [...(board.discard || []), ...(typeof action.discard_card === "number" ? [action.discard_card] : [])],
  };
}

async function setRound0FromSeed(seed) {
  setStatus("Dealing Round 0…");
  const res = await postJson("/round0/random", { n_rollouts: 0, rollout_top_k: 10, seed, foul_lambda: 0.0 });
  r0State = { dealt5: res.dealt5 || [], top_candidates: res.top_candidates || [] };
  board = {
    top: res.place_top || [],
    middle: res.place_middle || [],
    bottom: res.place_bottom || [],
    discard: [],
    dealt5: res.dealt5 || [],
  };
  deal3 = [];
  lastSolve = null;
  acceptable = [];
  activeIdx = null;
  if (els.feedbackNote) els.feedbackNote.value = "";

  renderBoard(board);
  renderContextPanels();
  renderPreview();
  clearNode(els.candidateList);
  els.autoR1Btn.disabled = !(board.top.length + board.middle.length + board.bottom.length === 5);
  els.autoR2Btn.disabled = true;
  els.dealBtn.disabled = true;
  els.solveBtn.disabled = true;
  els.statsText.value = fmt({ round0: { dealt5_pretty: idsToPretty(board.dealt5 || []), board_after_r0: board } });
  updateAcceptableUI();
  setStatus(`Ready. (seed=${seed})`);
  // Default to Round0 feedback right after generating.
  setFeedbackRound("r0");
}

async function autoRound1() {
  if (board.top.length + board.middle.length + board.bottom.length !== 5) return;
  setStatus("Auto Round 1…");
  const seed = Number(els.seedInput.value || 0);
  const boardBefore = { top: [...board.top], middle: [...board.middle], bottom: [...board.bottom], discard: [...(board.discard || [])] };
  const dealRes = await postJson("/round1/deal", { top: board.top, middle: board.middle, bottom: board.bottom, discard: board.discard || [], seed });
  const d3 = dealRes.deal3 || [];
  const sol = await postJson("/round1/solve", { top: board.top, middle: board.middle, bottom: board.bottom, discard: board.discard || [], deal: d3, top_k: 10 });
  r1State = { board_before: boardBefore, deal3: d3, solve: sol };
  const best = (sol.top_candidates || [])[0];
  if (!best) throw new Error("No Round 1 candidate returned.");
  applyActionToBoard(best);

  deal3 = [];
  lastSolve = null;
  acceptable = [];
  activeIdx = null;

  renderBoard(board);
  renderContextPanels();
  renderPreview();
  clearNode(els.candidateList);
  els.autoR1Btn.disabled = true;
  els.autoR2Btn.disabled = !(board.top.length + board.middle.length + board.bottom.length === 7);
  els.dealBtn.disabled = true;
  els.solveBtn.disabled = true;
  els.statsText.value = fmt({
    round1_auto: {
      deal3: d3,
      deal3_pretty: idsToPretty(d3),
      best,
      board_after_r1: { top: board.top, middle: board.middle, bottom: board.bottom, discard: board.discard || [] },
    },
  });
  updateAcceptableUI();
  setStatus("Round 1 applied. Ready for Round 2.");
  // After applying, default feedback view to Round1 so you can stop and label it.
  setFeedbackRound("r1");
}

async function autoRound2() {
  if (board.top.length + board.middle.length + board.bottom.length !== 7) return;
  setStatus("Auto Round 2…");
  const seed = Number(els.seedInput.value || 0);
  const boardBefore = { top: [...board.top], middle: [...board.middle], bottom: [...board.bottom], discard: [...(board.discard || [])] };
  const dealRes = await postJson("/round2/deal", { top: board.top, middle: board.middle, bottom: board.bottom, discard: board.discard || [], seed });
  const d3 = dealRes.deal3 || [];
  const sol = await postJson("/round2/solve", { top: board.top, middle: board.middle, bottom: board.bottom, discard: board.discard || [], deal: d3, top_k: 10 });
  r2State = { board_before: boardBefore, deal3: d3, solve: sol };
  const best = (sol.top_candidates || [])[0];
  if (!best) throw new Error("No Round 2 candidate returned.");
  applyActionToBoard(best);

  deal3 = [];
  lastSolve = null;
  acceptable = [];
  activeIdx = null;

  renderBoard(board);
  renderContextPanels();
  renderPreview();
  clearNode(els.candidateList);
  els.autoR2Btn.disabled = true;
  els.dealBtn.disabled = !(board.top.length + board.middle.length + board.bottom.length === 9);
  els.solveBtn.disabled = true;
  els.statsText.value = fmt({
    round2_auto: {
      deal3: d3,
      deal3_pretty: idsToPretty(d3),
      best,
      board_after_r2: { top: board.top, middle: board.middle, bottom: board.bottom, discard: board.discard || [] },
    },
  });
  updateAcceptableUI();
  setStatus("Round 2 applied. Ready for Round 3.");
  // After applying, default feedback view to Round2 so you can stop and label it.
  setFeedbackRound("r2");
}

async function dealRound3() {
  if (board.top.length + board.middle.length + board.bottom.length !== 9) return;
  setStatus("Dealing Round 3…");
  const res = await postJson("/round3/deal", { top: board.top, middle: board.middle, bottom: board.bottom, discard: board.discard || [], seed: Number(els.seedInput.value || 0) });
  deal3 = res.deal3 || [];
  renderContextPanels();
  setStatus("Solving Round 3…");
  await solveRound3();
}

async function solveRound3() {
  if (!(deal3 && deal3.length === 3)) return;
  const boardBefore = { top: [...board.top], middle: [...board.middle], bottom: [...board.bottom], discard: [...(board.discard || [])] };
  const res = await postJson("/round3/solve", {
    top: board.top,
    middle: board.middle,
    bottom: board.bottom,
    discard: board.discard || [],
    deal: deal3,
    top_k: 10,
  });
  lastSolve = res;
  r3State = { board_before: boardBefore, deal3: [...deal3], solve: res };
  acceptable = [];
  activeIdx = 0;
  renderContextPanels();
  renderCandidateList(res);
  renderPreview();
  els.statsText.value = fmt({
    board_before: { top: board.top, middle: board.middle, bottom: board.bottom, discard: board.discard || [] },
    deal3,
    deal3_pretty: idsToPretty(deal3),
    top_candidates: (res.top_candidates || []).slice(0, 10).map((a) => ({
      ...a,
      place_top_pretty: idsToPretty(a.place_top || []),
      place_middle_pretty: idsToPretty(a.place_middle || []),
      place_bottom_pretty: idsToPretty(a.place_bottom || []),
      discard_pretty: typeof a.discard_card === "number" ? cidToPretty(a.discard_card) : null,
    })),
  });
  updateAcceptableUI();
  setStatus("Solved.");
  setFeedbackRound("r3");
}

async function saveFeedback() {
  const ctx = getFeedbackCtx();
  if (!ctx || !lastSolve || acceptable.length === 0) return;
  const note = String(els.feedbackNote.value || "");
  setStatus("Saving feedback…");
  if (ctx.round === "r0") {
    await postJson("/round0/feedback", {
      dealt5: (r0State && r0State.dealt5) || [],
      acceptable: acceptable.map((a) => ({
        top: a.top || [],
        middle: a.middle || [],
        bottom: a.bottom || [],
      })),
      note,
    });
  } else if (ctx.round === "r1") {
    await postJson("/round1/feedback", {
      board: ctx.baseBoard,
      deal: ctx.deal3,
      acceptable: acceptable.map((a) => ({
        place_top: a.place_top || [],
        place_middle: a.place_middle || [],
        place_bottom: a.place_bottom || [],
        discard_card: typeof a.discard_card === "number" ? a.discard_card : null,
        score: typeof a.score === "number" ? a.score : null,
        idx: typeof a.idx === "number" ? a.idx : null,
      })),
      note,
    });
  } else if (ctx.round === "r2") {
    await postJson("/round2/feedback", {
      board: ctx.baseBoard,
      deal: ctx.deal3,
      acceptable: acceptable.map((a) => ({
        place_top: a.place_top || [],
        place_middle: a.place_middle || [],
        place_bottom: a.place_bottom || [],
        discard_card: typeof a.discard_card === "number" ? a.discard_card : null,
        score: typeof a.score === "number" ? a.score : null,
        idx: typeof a.idx === "number" ? a.idx : null,
      })),
      note,
    });
  } else {
    await postJson("/round3/feedback", {
      board: ctx.baseBoard,
      deal: ctx.deal3,
      acceptable: acceptable.map((a) => ({
        place_top: a.place_top || [],
        place_middle: a.place_middle || [],
        place_bottom: a.place_bottom || [],
        discard_card: typeof a.discard_card === "number" ? a.discard_card : null,
        score: typeof a.score === "number" ? a.score : null,
        idx: typeof a.idx === "number" ? a.idx : null,
      })),
      note,
    });
  }
  setStatus("Saved feedback.");
}

async function saveNoneTop9() {
  const ctx = getFeedbackCtx();
  if (!ctx || !lastSolve) return;
  const note = String(els.feedbackNote.value || "");
  setStatus("Saving feedback (none in top 9)…");
  if (ctx.round === "r0") {
    await postJson("/round0/feedback", {
      dealt5: (r0State && r0State.dealt5) || [],
      acceptable: [],
      none_in_top9: true,
      note,
    });
  } else if (ctx.round === "r1") {
    await postJson("/round1/feedback", { board: ctx.baseBoard, deal: ctx.deal3, acceptable: [], none_in_top9: true, note });
  } else if (ctx.round === "r2") {
    await postJson("/round2/feedback", { board: ctx.baseBoard, deal: ctx.deal3, acceptable: [], none_in_top9: true, note });
  } else {
    await postJson("/round3/feedback", { board: ctx.baseBoard, deal: ctx.deal3, acceptable: [], none_in_top9: true, note });
  }
  setStatus("Saved feedback.");
}

function clearAll() {
  board = { top: [], middle: [], bottom: [], discard: [] };
  deal3 = [];
  lastSolve = null;
  acceptable = [];
  activeIdx = null;
  r0State = null;
  r1State = null;
  r2State = null;
  r3State = null;
  renderBoard(board);
  renderContextPanels();
  renderPreview();
  clearNode(els.candidateList);
  els.statsText.value = "";
  if (els.feedbackNote) els.feedbackNote.value = "";
  els.autoR1Btn.disabled = true;
  els.autoR2Btn.disabled = true;
  els.dealBtn.disabled = true;
  els.solveBtn.disabled = true;
  updateAcceptableUI();
  setStatus("");
  setFeedbackRound("r3");
}

els.seedBtn.addEventListener("click", () => setRound0FromSeed(Number(els.seedInput.value || 0)).catch((e) => setStatus(String(e))));
els.randomBtn.addEventListener("click", () => {
  let seed = 0;
  try {
    const buf = new Uint32Array(1);
    crypto.getRandomValues(buf);
    seed = Number(buf[0] >>> 0);
  } catch (_e) {
    seed = (Date.now() ^ (Math.random() * 0xffffffff)) >>> 0;
  }
  els.seedInput.value = String(seed);
  setRound0FromSeed(seed).catch((e) => setStatus(String(e)));
});
els.autoR1Btn.addEventListener("click", () => autoRound1().catch((e) => setStatus(String(e))));
els.autoR2Btn.addEventListener("click", () => autoRound2().catch((e) => setStatus(String(e))));
els.dealBtn.addEventListener("click", () => dealRound3().catch((e) => setStatus(String(e))));
els.solveBtn.addEventListener("click", () => solveRound3().catch((e) => setStatus(String(e))));
els.clearBtn.addEventListener("click", clearAll);
els.copyStatsBtn.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(els.statsText.value || "");
    setStatus("Copied.");
  } catch {
    setStatus("Copy failed (browser blocked clipboard).");
  }
});
els.saveFeedbackBtn.addEventListener("click", () => saveFeedback().catch((e) => setStatus(String(e))));
if (els.noneTop9Btn) els.noneTop9Btn.addEventListener("click", () => saveNoneTop9().catch((e) => setStatus(String(e))));
els.clearAcceptableBtn.addEventListener("click", () => {
  acceptable = [];
  syncCandidateSelectionClasses();
  updateAcceptableUI();
});

if (els.feedbackRound) {
  els.feedbackRound.addEventListener("change", () => {
    setFeedbackRound(String(els.feedbackRound.value || "r3"));
  });
}

// initial render
renderBoard(board);
renderContextPanels();
renderPreview();
updateAcceptableUI();
refreshFeedbackRoundUI();

