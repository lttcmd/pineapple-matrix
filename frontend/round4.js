// Round 4 Placement page (final round, exact royalty scoring)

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
  autoR1Btn: document.getElementById("autoR1Btn"),
  autoR2Btn: document.getElementById("autoR2Btn"),
  autoR3Btn: document.getElementById("autoR3Btn"),
  dealBtn: document.getElementById("dealBtn"),
  solveBtn: document.getElementById("solveBtn"),
  clearBtn: document.getElementById("clearBtn"),
  rowTop: document.getElementById("rowTop"),
  rowMiddle: document.getElementById("rowMiddle"),
  rowBottom: document.getElementById("rowBottom"),
  topInput: document.getElementById("topInput"),
  middleInput: document.getElementById("middleInput"),
  bottomInput: document.getElementById("bottomInput"),
  discardInput: document.getElementById("discardInput"),
  dealInput: document.getElementById("dealInput"),
  dealCards: document.getElementById("dealCards"),
  candidateList: document.getElementById("candidateList"),
};

function setStatus(msg) {
  els.status.textContent = msg || "";
}

let board = { top: [], middle: [], bottom: [], discard: [] };

function parseIds(text) {
  if (!text || !text.trim()) return [];
  return text
    .split(",")
    .map((x) => x.trim())
    .filter(Boolean)
    .map((x) => Number(x))
    .filter((x) => Number.isFinite(x));
}

function getBoardInputs() {
  return {
    top: parseIds(els.topInput.value),
    middle: parseIds(els.middleInput.value),
    bottom: parseIds(els.bottomInput.value),
    discard: parseIds(els.discardInput.value),
  };
}

function setBoardInputs(b) {
  els.topInput.value = (b.top || []).join(", ");
  els.middleInput.value = (b.middle || []).join(", ");
  els.bottomInput.value = (b.bottom || []).join(", ");
  els.discardInput.value = (b.discard || []).join(", ");
  renderBoard(b);
}

function renderBoard({ top, middle, bottom }, { targetTop, targetMid, targetBot } = {}) {
  const fillRow = (node, cap, arr) => {
    if (!node) return;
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

function renderDealCards(ids) {
  clearNode(els.dealCards);
  (ids || []).forEach((cid) => els.dealCards.appendChild(makeCardEl(cid, { small: false })));
}

function createBoardEl({ top, middle, bottom }) {
  const boardEl = document.createElement("div");
  boardEl.className = "board candBoard";

  const mkRow = (cap, arr, slotsClass) => {
    const row = document.createElement("div");
    row.className = "boardRow";
    const slots = document.createElement("div");
    slots.className = `slots ${slotsClass}`;
    for (let i = 0; i < cap; i++) {
      const slot = document.createElement("div");
      slot.className = "slot";
      if (i < (arr || []).length) {
        const card = makeCardEl(arr[i], { small: false });
        card.className = "slotCard";
        slot.appendChild(card);
      }
      slots.appendChild(slot);
    }
    row.appendChild(slots);
    return row;
  };

  boardEl.appendChild(mkRow(3, top || [], "slotsTop"));
  boardEl.appendChild(mkRow(5, middle || [], "slotsMiddle"));
  boardEl.appendChild(mkRow(5, bottom || [], "slotsBottom"));
  return boardEl;
}

function renderCandidates(cands) {
  clearNode(els.candidateList);
  (cands || []).slice(0, 6).forEach((c, idx) => {
    const item = document.createElement("div");
    item.className = "candItem round4Cand";

    const title = document.createElement("div");
    title.className = "candHdr";
    title.textContent = `#${idx + 1} score=${c.score} royalties=${c.total_royalties} foul=${c.foul ? "yes" : "no"}`;

    const fullTop = [...(board.top || []), ...(c.place_top || [])];
    const fullMid = [...(board.middle || []), ...(c.place_middle || [])];
    const fullBot = [...(board.bottom || []), ...(c.place_bottom || [])];
    const boardEl = createBoardEl({ top: fullTop, middle: fullMid, bottom: fullBot });

    const discRow = document.createElement("div");
    discRow.className = "candRow";
    const dl = document.createElement("div");
    dl.className = "candLab";
    dl.textContent = "D";
    const dv = document.createElement("div");
    dv.className = "candCards";
    if (typeof c.discard_card === "number") dv.appendChild(makeCardEl(c.discard_card, { small: true }));
    discRow.appendChild(dl);
    discRow.appendChild(dv);

    const meta = document.createElement("div");
    meta.className = "candMeta";
    meta.textContent = `Top ${c.top_desc} (+${c.top_royalty}), Middle ${c.middle_desc} (+${c.middle_royalty}), Bottom ${c.bottom_desc} (+${c.bottom_royalty})`;

    item.appendChild(title);
    item.appendChild(boardEl);
    item.appendChild(discRow);
    item.appendChild(meta);
    els.candidateList.appendChild(item);
  });
}

function applyActionToBoard(action) {
  board = {
    ...board,
    top: [...board.top, ...(action.place_top || [])],
    middle: [...board.middle, ...(action.place_middle || [])],
    bottom: [...board.bottom, ...(action.place_bottom || [])],
    discard: [...(board.discard || []), ...(typeof action.discard_card === "number" ? [action.discard_card] : [])],
  };
  renderBoard(board);
}

function syncBoardFromInputs() {
  board = getBoardInputs();
  renderBoard(board);
}

async function setRound0FromSeed() {
  setStatus("Dealing Round 0…");
  const seed = Number(els.seedInput.value || 0);
  const res = await postJson("/round0/random", { n_rollouts: 0, rollout_top_k: 10, seed, foul_lambda: 0.0 });
  board = {
    top: res.place_top || [],
    middle: res.place_middle || [],
    bottom: res.place_bottom || [],
    discard: [],
  };
  setBoardInputs(board);
  els.dealInput.value = "";
  renderDealCards([]);
  setStatus("Round 0 applied. Ready for Round 1.");
}

async function autoRound1() {
  board = getBoardInputs();
  const placed = board.top.length + board.middle.length + board.bottom.length;
  if (placed !== 5) throw new Error("Round 1 needs 5 cards placed.");
  setStatus("Auto Round 1…");
  const seed = Number(els.seedInput.value || 0);
  const dealRes = await postJson("/round1/deal", { ...board, seed });
  const d3 = dealRes.deal3 || [];
  const sol = await postJson("/round1/solve", { ...board, deal: d3, top_k: 10 });
  const best = (sol.top_candidates || [])[0];
  if (!best) throw new Error("No Round 1 candidate returned.");
  applyActionToBoard(best);
  setBoardInputs(board);
  els.dealInput.value = "";
  renderDealCards([]);
  setStatus("Round 1 applied. Ready for Round 2.");
}

async function autoRound2() {
  board = getBoardInputs();
  const placed = board.top.length + board.middle.length + board.bottom.length;
  if (placed !== 7) throw new Error("Round 2 needs 7 cards placed.");
  setStatus("Auto Round 2…");
  const seed = Number(els.seedInput.value || 0);
  const dealRes = await postJson("/round2/deal", { ...board, seed });
  const d3 = dealRes.deal3 || [];
  const sol = await postJson("/round2/solve", { ...board, deal: d3, top_k: 10 });
  const best = (sol.top_candidates || [])[0];
  if (!best) throw new Error("No Round 2 candidate returned.");
  applyActionToBoard(best);
  setBoardInputs(board);
  els.dealInput.value = "";
  renderDealCards([]);
  setStatus("Round 2 applied. Ready for Round 3.");
}

async function autoRound3() {
  board = getBoardInputs();
  const placed = board.top.length + board.middle.length + board.bottom.length;
  if (placed !== 9) throw new Error("Round 3 needs 9 cards placed.");
  setStatus("Auto Round 3…");
  const seed = Number(els.seedInput.value || 0);
  const dealRes = await postJson("/round3/deal", { ...board, seed });
  const d3 = dealRes.deal3 || [];
  const sol = await postJson("/round3/solve", { ...board, deal: d3, top_k: 10 });
  const best = (sol.top_candidates || [])[0];
  if (!best) throw new Error("No Round 3 candidate returned.");
  applyActionToBoard(best);
  setBoardInputs(board);
  els.dealInput.value = "";
  renderDealCards([]);
  setStatus("Round 3 applied. Ready for Round 4.");
}

async function dealRound4() {
  setStatus("Dealing Round 4…");
  const seed = Number(els.seedInput.value || 0);
  board = getBoardInputs();
  const res = await postJson("/round4/deal", { ...board, seed });
  const deal3 = res.deal3 || [];
  els.dealInput.value = deal3.join(", ");
  renderDealCards(deal3);
  setStatus("Deal ready.");
}

async function solveRound4() {
  setStatus("Solving Round 4…");
  board = getBoardInputs();
  const deal3 = parseIds(els.dealInput.value);
  if (deal3.length !== 3) throw new Error("Deal must contain exactly 3 card ids.");
  const res = await postJson("/round4/solve", { ...board, deal: deal3, top_k: 0 });
  renderCandidates(res.top_candidates || []);
  setStatus(`Solved. ${res.top_candidates.length} candidates.`);
}

function clearAll() {
  board = { top: [], middle: [], bottom: [], discard: [] };
  els.topInput.value = "";
  els.middleInput.value = "";
  els.bottomInput.value = "";
  els.discardInput.value = "";
  els.dealInput.value = "";
  clearNode(els.dealCards);
  clearNode(els.candidateList);
  renderBoard(board);
  setStatus("");
}

els.seedBtn.addEventListener("click", () => setRound0FromSeed().catch((e) => setStatus(String(e))));
els.autoR1Btn.addEventListener("click", () => autoRound1().catch((e) => setStatus(String(e))));
els.autoR2Btn.addEventListener("click", () => autoRound2().catch((e) => setStatus(String(e))));
els.autoR3Btn.addEventListener("click", () => autoRound3().catch((e) => setStatus(String(e))));
els.dealBtn.addEventListener("click", () => dealRound4().catch((e) => setStatus(String(e))));
els.solveBtn.addEventListener("click", () => solveRound4().catch((e) => setStatus(String(e))));
els.clearBtn.addEventListener("click", () => clearAll());
els.topInput.addEventListener("input", syncBoardFromInputs);
els.middleInput.addEventListener("input", syncBoardFromInputs);
els.bottomInput.addEventListener("input", syncBoardFromInputs);
els.discardInput.addEventListener("input", syncBoardFromInputs);

// initial render
renderBoard(board);
