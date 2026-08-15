(() => {
  const deckGridEl = document.getElementById("deckGrid");
  const selectedCountEl = document.getElementById("selectedCount");
  const resetBtn = document.getElementById("resetBtn");
  const calcBtn = document.getElementById("calcBtn");
  const statusEl = document.getElementById("status");

  const totalRoyEl = document.getElementById("totalRoy");
  const topRoyEl = document.getElementById("topRoy");
  const midRoyEl = document.getElementById("midRoy");
  const botRoyEl = document.getElementById("botRoy");
  const topDescEl = document.getElementById("topDesc");
  const midDescEl = document.getElementById("midDesc");
  const botDescEl = document.getElementById("botDesc");
  const discardLabelEl = document.getElementById("discardLabel");

  const rowTopEl = document.getElementById("rowTop");
  const rowMiddleEl = document.getElementById("rowMiddle");
  const rowBottomEl = document.getElementById("rowBottom");

  const SUIT_CHARS = ["♠", "♥", "♦", "♣"];
  const RANK_LABELS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"];

  /** @type {Set<number>} */
  const selected = new Set();
  /** @type {{top:number[], middle:number[], bottom:number[], discard:number|null}|null} */
  let lastSolution = null;

  function cardIdToLabel(cardId) {
    const suit = Math.floor(cardId / 13);
    const rankIdx = cardId % 13;
    return `${RANK_LABELS[rankIdx]}${SUIT_CHARS[suit]}`;
  }

  function isRedSuit(cardId) {
    const suit = Math.floor(cardId / 13);
    return suit === 1 || suit === 2; // hearts/diamonds
  }

  function setStatus(text) {
    statusEl.textContent = text || "";
  }

  function renderCount() {
    selectedCountEl.textContent = String(selected.size);
    calcBtn.disabled = selected.size !== 14;
  }

  function clearResult() {
    lastSolution = null;
    totalRoyEl.textContent = "—";
    topRoyEl.textContent = "—";
    midRoyEl.textContent = "—";
    botRoyEl.textContent = "—";
    topDescEl.textContent = "—";
    midDescEl.textContent = "—";
    botDescEl.textContent = "—";
    discardLabelEl.textContent = "—";
    renderBoard([], [], [], null);
  }

  function renderBoard(top, middle, bottom, discard) {
    const makeSlot = (cid) => {
      const wrap = document.createElement("div");
      wrap.className = "slot";
      const el = document.createElement("div");
      el.className = "slotCard";
      if (cid == null) {
        el.style.opacity = "0.55";
        el.innerHTML = `<div class="rank">—</div>`;
        wrap.appendChild(el);
        return wrap;
      }
      const lab = cardIdToLabel(cid);
      const rank = lab.slice(0, 1);
      const suit = lab.slice(1);
      el.innerHTML = `
        <div class="rank">${rank}</div>
        <div class="suit ${isRedSuit(cid) ? "s1" : "s0"}">${suit}</div>
      `;
      wrap.appendChild(el);
      return wrap;
    };

    rowTopEl.innerHTML = "";
    rowMiddleEl.innerHTML = "";
    rowBottomEl.innerHTML = "";

    for (let i = 0; i < 3; i++) rowTopEl.appendChild(makeSlot(top[i] ?? null));
    for (let i = 0; i < 5; i++) rowMiddleEl.appendChild(makeSlot(middle[i] ?? null));
    for (let i = 0; i < 5; i++) rowBottomEl.appendChild(makeSlot(bottom[i] ?? null));

    // mark discard label text separately; the deck grid will highlight it too
    if (typeof discard === "number") {
      discardLabelEl.textContent = `${cardIdToLabel(discard)} (id ${discard})`;
    }
  }

  function renderDeck() {
    deckGridEl.innerHTML = "";
    for (let suit = 0; suit < 4; suit++) {
      for (let rankIdx = 0; rankIdx < 13; rankIdx++) {
        const cid = suit * 13 + rankIdx;
        const el = document.createElement("div");
        el.className = "card";
        el.dataset.cid = String(cid);

        el.innerHTML = `
          <div class="rank">${RANK_LABELS[rankIdx]}</div>
          <div class="suit s${suit}">${SUIT_CHARS[suit]}</div>
        `;

        el.addEventListener("click", () => toggleSelect(cid));
        deckGridEl.appendChild(el);
      }
    }
    syncDeckClasses();
  }

  function syncDeckClasses() {
    const discard = lastSolution?.discard ?? null;
    for (const el of deckGridEl.querySelectorAll(".card")) {
      const cid = Number(el.dataset.cid);
      el.classList.toggle("selected", selected.has(cid));
      el.classList.toggle("discard", discard === cid);
      el.classList.toggle(
        "usedElsewhere",
        lastSolution != null &&
          (lastSolution.top.includes(cid) || lastSolution.middle.includes(cid) || lastSolution.bottom.includes(cid))
      );
    }
  }

  function toggleSelect(cid) {
    if (selected.has(cid)) {
      selected.delete(cid);
    } else {
      if (selected.size >= 14) return;
      selected.add(cid);
    }
    setStatus("");
    clearResult();
    renderCount();
    syncDeckClasses();
  }

  async function calculate() {
    if (selected.size !== 14) return;
    setStatus("Calculating best set…");
    calcBtn.disabled = true;
    try {
      const cards = Array.from(selected);
      const res = await fetch("/fl/solve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ cards }),
      });
      if (!res.ok) {
        const txt = await res.text();
        throw new Error(txt || `HTTP ${res.status}`);
      }
      const data = await res.json();
      lastSolution = {
        top: data.top,
        middle: data.middle,
        bottom: data.bottom,
        discard: data.discard,
      };
      totalRoyEl.textContent = String(data.total_royalties);
      topRoyEl.textContent = String(data.top_royalty);
      midRoyEl.textContent = String(data.middle_royalty);
      botRoyEl.textContent = String(data.bottom_royalty);
      topDescEl.textContent = data.top_desc;
      midDescEl.textContent = data.middle_desc;
      botDescEl.textContent = data.bottom_desc;

      renderBoard(data.top, data.middle, data.bottom, data.discard);
      syncDeckClasses();
      setStatus("Done.");
    } catch (e) {
      setStatus(`Error: ${e && e.message ? e.message : String(e)}`);
    } finally {
      renderCount();
    }
  }

  function reset() {
    selected.clear();
    setStatus("");
    clearResult();
    renderCount();
    syncDeckClasses();
  }

  resetBtn.addEventListener("click", reset);
  calcBtn.addEventListener("click", calculate);

  renderDeck();
  clearResult();
  renderCount();
})();

