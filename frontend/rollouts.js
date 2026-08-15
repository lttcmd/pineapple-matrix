// Rollouts page: R0 top-10 boards -> R1 top-10 actions for each

const RANKS = "23456789TJQKA";
// Must match backend.poker.cards.card_id_to_card (suitIdx = cid//13, rankIdx = cid%13)
const SUITS = ["♠", "♥", "♦", "♣"];

function cardToLabel(cid) {
  const id = Number(cid);
  const suitIdx = Math.floor(id / 13);
  const rankIdx = id % 13;
  return { rank: RANKS[rankIdx], suit: SUITS[suitIdx], suitIdx };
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
  randomBtn: document.getElementById("randomBtn"),
  genR1Btn: document.getElementById("genR1Btn"),
  clearBtn: document.getElementById("clearBtn"),
  dealt5Cards: document.getElementById("dealt5Cards"),
  r0Grid: document.getElementById("r0Grid"),
  dealCards: document.getElementById("dealCards"),
  r1Wrap: document.getElementById("r1Wrap"),
};

function setStatus(msg) {
  els.status.textContent = msg || "";
}

/** @type {{ seed: number, dealt5: number[], r0Candidates: {top:number[],middle:number[],bottom:number[],score_total:number}[] } | null} */
let r0State = null;
/** @type {number[]} */
let deal3 = [];
/** @type {{ top:number[], middle:number[], bottom:number[], discard:number[], deal3:number[], top_candidates:any[] }[]} */
let r1Results = [];
let selectedR0Idx = 0;

function renderDealt5() {
  if (!els.dealt5Cards) return;
  clearNode(els.dealt5Cards);
  if (!r0State?.dealt5?.length) return;
  r0State.dealt5.forEach((cid) => els.dealt5Cards.appendChild(makeCardEl(cid, { small: false })));
}

function renderDeal3() {
  clearNode(els.dealCards);
  (deal3 || []).forEach((cid) => els.dealCards.appendChild(makeCardEl(cid, { small: false })));
}

function mkRow(label, ids) {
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
}

function renderR0Grid() {
  clearNode(els.r0Grid);
  if (!r0State) return;
  const cands = r0State.r0Candidates || [];
  cands.forEach((c, idx) => {
    const item = document.createElement("div");
    item.className = "candItem";
    item.dataset.r0idx = String(idx);
    item.classList.toggle("selected", idx === selectedR0Idx);

    const hdr = document.createElement("div");
    hdr.className = "candHdr";
    hdr.textContent = `#${idx + 1}  score=${Number(c.score_total).toFixed(3)}`;

    const rows = document.createElement("div");
    rows.className = "candRows";
    rows.appendChild(mkRow("T", c.top || []));
    rows.appendChild(mkRow("M", c.middle || []));
    rows.appendChild(mkRow("B", c.bottom || []));

    item.appendChild(hdr);
    item.appendChild(rows);
    item.addEventListener("click", () => {
      selectedR0Idx = idx;
      renderR0Grid();
      renderR1All();
      const block = els.r1Wrap?.querySelector(`.rolloutsBlock[data-r0idx="${idx}"]`);
      if (block) block.scrollIntoView({ behavior: "smooth", block: "start" });
    });
    els.r0Grid.appendChild(item);
  });
}

function renderR1All() {
  clearNode(els.r1Wrap);
  if (!r0State || !deal3?.length) return;

  const wrapGrid = document.createElement("div");
  wrapGrid.className = "rolloutsR1BigGrid";

  const cands = r0State.r0Candidates || [];
  cands.forEach((r0, i) => {
    const block = document.createElement("div");
    block.className = "rolloutsBlock";
    block.dataset.r0idx = String(i);
    block.classList.toggle("selected", i === selectedR0Idx);

    const hdr = document.createElement("div");
    hdr.className = "rolloutsBlockHdr";
    hdr.textContent = `R0 #${i + 1}`;

    const r0Rows = document.createElement("div");
    r0Rows.className = "candRows";
    r0Rows.appendChild(mkRow("T", r0.top || []));
    r0Rows.appendChild(mkRow("M", r0.middle || []));
    r0Rows.appendChild(mkRow("B", r0.bottom || []));

    const r1 = r1Results[i];
    const r1Grid = document.createElement("div");
    r1Grid.className = "rolloutsR1Grid";

    if (r1?.top_candidates?.length) {
      (r1.top_candidates || []).slice(0, 10).forEach((a, j) => {
        const item = document.createElement("div");
        item.className = "candItem";
        item.style.cursor = "default";

        const ch = document.createElement("div");
        ch.className = "candHdr";
        ch.textContent = `#${j + 1}  score=${Number(a.score).toFixed(3)}`;

        const rows = document.createElement("div");
        rows.className = "candRows";

        const fullTop = [...(r0.top || []), ...(a.place_top || [])];
        const fullMid = [...(r0.middle || []), ...(a.place_middle || [])];
        const fullBot = [...(r0.bottom || []), ...(a.place_bottom || [])];
        rows.appendChild(mkRow("T", fullTop));
        rows.appendChild(mkRow("M", fullMid));
        rows.appendChild(mkRow("B", fullBot));
        rows.appendChild(mkRow("D", typeof a.discard_card === "number" ? [a.discard_card] : []));

        item.appendChild(ch);
        item.appendChild(rows);
        r1Grid.appendChild(item);
      });
    } else {
      const hint = document.createElement("div");
      hint.className = "hint";
      hint.textContent = "No Round 1 results yet.";
      r1Grid.appendChild(hint);
    }

    block.appendChild(hdr);
    const body = document.createElement("div");
    body.className = "rolloutsBlockBody";
    body.appendChild(r0Rows);
    body.appendChild(r1Grid);
    block.appendChild(body);
    wrapGrid.appendChild(block);
  });

  els.r1Wrap.appendChild(wrapGrid);
}

async function generateRound0FromSeed(seed) {
  setStatus("Generating Round 0…");
  const res = await postJson("/round0/random", { n_rollouts: 0, rollout_top_k: 10, seed, foul_lambda: 0.0 });
  const r0Candidates =
    (res.top_candidates || []).slice(0, 10).map((c) => ({
      top: c.top || [],
      middle: c.middle || [],
      bottom: c.bottom || [],
      score_total: Number(c.score_total ?? c.score ?? 0),
    })) ?? [];

  r0State = { seed: Number(seed), dealt5: res.dealt5 || [], r0Candidates };
  deal3 = [];
  r1Results = [];
  selectedR0Idx = 0;

  renderDealt5();
  renderDeal3();
  renderR0Grid();
  renderR1All();
  els.genR1Btn.disabled = r0Candidates.length === 0;
  setStatus(`Round 0 ready. (seed=${seed})`);
}

async function generateRound1All() {
  if (!r0State || !r0State.r0Candidates?.length) return;
  const seed = Number(els.seedInput.value || 0);
  setStatus("Dealing Round 1…");

  // Deal once (all Round0 candidates share the same dealt5 set).
  const base = r0State.r0Candidates[0];
  const dealRes = await postJson("/round1/deal", { top: base.top, middle: base.middle, bottom: base.bottom, discard: [], seed });
  deal3 = dealRes.deal3 || [];
  renderDeal3();

  setStatus("Solving Round 1 for 10 Round 0 boards…");
  const solves = await Promise.all(
    r0State.r0Candidates.slice(0, 10).map((b) =>
      postJson("/round1/solve", { top: b.top, middle: b.middle, bottom: b.bottom, discard: [], deal: deal3, top_k: 10 })
    )
  );
  r1Results = solves;
  renderR1All();
  setStatus("Done.");
}

function clearAll() {
  r0State = null;
  deal3 = [];
  r1Results = [];
  selectedR0Idx = 0;
  clearNode(els.r0Grid);
  if (els.dealt5Cards) clearNode(els.dealt5Cards);
  clearNode(els.dealCards);
  clearNode(els.r1Wrap);
  els.genR1Btn.disabled = true;
  setStatus("");
}

els.seedBtn.addEventListener("click", () => generateRound0FromSeed(Number(els.seedInput.value || 0)).catch((e) => setStatus(String(e))));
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
  generateRound0FromSeed(seed).catch((e) => setStatus(String(e)));
});
els.genR1Btn.addEventListener("click", () => generateRound1All().catch((e) => setStatus(String(e))));
els.clearBtn.addEventListener("click", clearAll);

renderDeal3();

