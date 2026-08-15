(() => {
  const gridTopEl = document.getElementById("gridTop");
  const gridMiddleEl = document.getElementById("gridMiddle");
  const gridBottomEl = document.getElementById("gridBottom");
  const gridDiscardEl = document.getElementById("gridDiscard");
  const slotsTopEl = document.getElementById("slotsTop");
  const slotsMiddleEl = document.getElementById("slotsMiddle");
  const slotsBottomEl = document.getElementById("slotsBottom");
  const dealtWrapEl = document.getElementById("dealtWrap");
  const dealtCardsEl = document.getElementById("dealtCards");
  const recTextEl = document.getElementById("recText");
  const finalScoreEl = document.getElementById("finalScore");
  const tooltipEl = document.getElementById("tooltip");
  const statusEl = document.getElementById("status");
  const clearAllBtn = document.getElementById("clearAllBtn");
  const clearAllBtn2 = document.getElementById("clearAllBtn2");
  const deal0Btn = document.getElementById("deal0Btn");
  const deal0RolloutsInput = document.getElementById("deal0Rollouts");
  const deal0TopKInput = document.getElementById("deal0TopK");
  const strictLateDeadInput = document.getElementById("strictLateDead");
  const deadLambdaInput = document.getElementById("deadLambda");
  const dealBtn = document.getElementById("dealBtn");
  const dealAutoBtn = document.getElementById("dealAutoBtn");
  const regenBtn = document.getElementById("regenBtn");
  const samplesInput = document.getElementById("samplesInput");
  const copyRecBtn = document.getElementById("copyRecBtn");
  const rankingTopEl = document.getElementById("rankingTop");
  const rankingMiddleEl = document.getElementById("rankingMiddle");
  const rankingBottomEl = document.getElementById("rankingBottom");
  const copyTopBtn = document.getElementById("copyTopBtn");
  const copyMiddleBtn = document.getElementById("copyMiddleBtn");
  const copyBottomBtn = document.getElementById("copyBottomBtn");

  const SUIT_CHARS = ["♠", "♥", "♦", "♣"];
  const RANK_LABELS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"];

  // Board state: fixed-size slots per row. null = empty.
  /** @type {{top:(number|null)[], middle:(number|null)[], bottom:(number|null)[]}} */
  let board = { top: [null, null, null], middle: [null, null, null, null, null], bottom: [null, null, null, null, null] };
  /** @type {number[]} */
  let discard = [];
  /** @type {number[]} */
  let dealt = [];
  let recommendation = "(no recommendation yet)";
  /** @type {{top:any, middle:any, bottom:any}|null} */
  let lastHeatmap = null;
  /** @type {{place_top:number[], place_middle:number[], place_bottom:number[], discard_card:number|null, score:number}|null} */
  let lastAutoPlace = null;
  /** @type {{foul:boolean, score:number, top_royalty:number, middle_royalty:number, bottom_royalty:number, top_desc:string, middle_desc:string, bottom_desc:string}|null} */
  let lastFinalScore = null;
  /** @type {string[]} */
  let decisionLog = [];

  /** @type {{top: Map<number, HTMLElement>, middle: Map<number, HTMLElement>, bottom: Map<number, HTMLElement>}} */
  const cardEls = { top: new Map(), middle: new Map(), bottom: new Map(), discard: new Map() };

  function cardIdToLabel(cardId) {
    const suit = Math.floor(cardId / 13);
    const rankIdx = cardId % 13;
    return `${RANK_LABELS[rankIdx]}${SUIT_CHARS[suit]}`;
  }

  function buildGrid(target, hand) {
    target.innerHTML = "";
    cardEls[hand].clear();
    for (let suit = 0; suit < 4; suit++) {
      for (let rankIdx = 0; rankIdx < 13; rankIdx++) {
        const cardId = suit * 13 + rankIdx;
        const el = document.createElement("div");
        el.className = "card";
        el.dataset.cardId = String(cardId);

        const rank = document.createElement("div");
        rank.className = "rank";
        rank.textContent = RANK_LABELS[rankIdx];

        const suitEl = document.createElement("div");
        suitEl.className = `suit s${suit}`;
        suitEl.textContent = SUIT_CHARS[suit];

        const evEl = document.createElement("div");
        evEl.className = "ev";
        evEl.textContent = "0.000";

        el.appendChild(rank);
        el.appendChild(suitEl);
        el.appendChild(evEl);

        el.addEventListener("click", () => onToggle(hand, cardId));
        el.addEventListener("mouseenter", (ev) => onEnter(hand, cardId, ev));
        el.addEventListener("mousemove", (ev) => onMove(ev));
        el.addEventListener("mouseleave", () => onLeave());

        target.appendChild(el);
        cardEls[hand].set(cardId, el);
      }
    }
  }

  function setStatus(text) {
    statusEl.textContent = text || "";
  }
  function setError(text) {
    statusEl.textContent = text || "";
  }

  function clamp01(x) {
    return Math.max(0, Math.min(1, x));
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  // Red -> Yellow -> Green using HSL hue interpolation (0..120).
  function scoreToColor(t) {
    const hue = lerp(0, 120, t);
    return `hsl(${hue} 70% 40%)`;
  }

  function fmtEv(v) {
    if (typeof v !== "number" || !isFinite(v)) return "—";
    // Values are normalized to [0,1].
    return `${v.toFixed(3)}`;
  }

  function allSelectedSet() {
    const s = new Set();
    for (const row of ["top", "middle", "bottom"]) {
      for (const cid of board[row]) if (cid != null) s.add(cid);
    }
    for (const cid of discard) s.add(cid);
    return s;
  }

  function selectedList(hand) {
    return board[hand].filter((x) => x != null);
  }

  function isRowFull(hand) {
    const limits = { top: 3, middle: 5, bottom: 5 };
    return selectedList(hand).length >= (limits[hand] ?? 5);
  }

  function dealActive() {
    return dealt.length === 3;
  }

  function dealSet() {
    return new Set(dealt);
  }

  function maybeClearDeal() {
    if (!dealActive()) return;
    const used = allSelectedSet();
    const allUsed = dealt.every((cid) => used.has(cid));
    if (allUsed) {
      dealt = [];
      lastAutoPlace = null;
    }
    renderDealt();
  }

  function renderDecisionLog() {
    if (!recTextEl) return;
    const lines = [];
    if (decisionLog.length) lines.push(...decisionLog);
    lines.push("--- state ---");
    lines.push(lastStateDump || "(no state)");
    const text = lines.join("\n");
    recTextEl.value = text;
    recTextEl.dataset.plain = text;
    recTextEl.scrollTop = recTextEl.scrollHeight;
  }

  function appendDecisionLog(entry) {
    decisionLog.push(entry);
    if (decisionLog.length > 200) decisionLog = decisionLog.slice(-200);
    renderDecisionLog();
  }

  function renderRanking(hand, targetEl) {
    if (!targetEl) return;
    const heat = lastHeatmap?.[hand];
    const values = heat?.values;
    if (!values) {
      targetEl.textContent = "(loading…)";
      return;
    }

    const used = allSelectedSet();
    const localSel = new Set(selectedList(hand));

    /** @type {{id:number, label:string, v:number|null, mark:string}[]} */
    const rows = [];
    for (let cid = 0; cid < 52; cid++) {
      const v = values[String(cid)];
      let mark = " ";
      if (localSel.has(cid)) mark = "*";
      else if (used.has(cid)) mark = "x";
      rows.push({ id: cid, label: cardIdToLabel(cid), v: v == null ? null : Number(v), mark });
    }

    rows.sort((a, b) => {
      // Used/disabled (null) go last; otherwise sort descending score.
      const av = a.v;
      const bv = b.v;
      if (av == null && bv == null) return a.id - b.id;
      if (av == null) return 1;
      if (bv == null) return -1;
      if (bv !== av) return bv - av;
      return a.id - b.id;
    });

    const headerLines = [
      `${hand.toUpperCase()} selected: ${selectedList(hand).length ? selectedList(hand).map(cardIdToLabel).join(" ") : "(none)"}`,
      `used_elsewhere_mark: x`,
      `samples: ${Number(samplesInput?.value || "1000")}`,
      "",
      "rank\tcard\tEV(0..1)",
    ];

    const bodyLines = rows.map((r, idx) => {
      const rankStr = String(idx + 1).padStart(2, " ");
      const evStr = r.mark !== " " || r.v == null ? "—" : fmtEv(r.v);
      return `${rankStr}\t${r.mark}${r.label}\t${evStr}`;
    });

    const plain = `${headerLines.join("\n")}\n${bodyLines.join("\n")}`;
    targetEl.dataset.plain = plain;

    // Colorize selected cards (local=blue, other=grey) while keeping the output copyable.
    const esc = (s) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
    const htmlHeader = esc(headerLines.join("\n"));
    const htmlBody = rows
      .map((r, idx) => {
        const rankStr = String(idx + 1).padStart(2, " ");
        const evStr = r.mark !== " " || r.v == null ? "—" : fmtEv(r.v);
        const klass = r.mark === "*" ? "rkSelLocal" : r.mark === "x" ? "rkSelOther" : "";
        const cardPart = `<span class="${klass}">${esc(`${r.mark}${r.label}`)}</span>`;
        return `${esc(rankStr)}\t${cardPart}\t${esc(evStr)}`;
      })
      .join("\n");

    targetEl.innerHTML = `${htmlHeader}\n${htmlBody}`;
  }

  function applyHeatmapFor(hand) {
    const heat = lastHeatmap?.[hand];
    const values = heat?.values || {};
    const used = allSelectedSet();
    const localSel = new Set(selectedList(hand));
    const rowFull = isRowFull(hand);
    const dActive = dealActive();
    const dSet = dealSet();
    const foulLocked = !!lastHeatmap?.foul_locked;
    const recSet =
      dActive && lastAutoPlace
        ? new Set(
            hand === "top"
              ? lastAutoPlace.place_top || []
              : hand === "middle"
                ? lastAutoPlace.place_middle || []
                : lastAutoPlace.place_bottom || []
          )
        : null;

    for (let cid = 0; cid < 52; cid++) {
      const el = cardEls[hand].get(cid);
      const isLocal = localSel.has(cid);
      const isUsedElsewhere = used.has(cid) && !isLocal;
      const isDealAllowed = dActive ? dSet.has(cid) : true;
      const isDealLocked = dActive && !isLocal && !isDealAllowed;
      const isRec = !!(recSet && recSet.has(cid));

      el.classList.toggle("selected", isLocal);
      el.classList.toggle("recPick", !isLocal && isRec);
      // Only disable cards used elsewhere. Local selections should stay clickable (to deselect)
      // and should not be forced to the disabled grey background.
      el.classList.toggle("disabled", isUsedElsewhere);
      el.classList.toggle("rowLocked", rowFull);
      el.classList.toggle("usedElsewhere", isUsedElsewhere);

      const v = values[String(cid)];
      const evEl = el.querySelector(".ev");
      if (evEl) {
        const showV = v ?? 0;
        if (foulLocked) {
          evEl.textContent = "0.000";
        } else if (isLocal) {
          evEl.textContent = fmtEv(showV);
        } else if (rowFull || isDealLocked) {
          evEl.textContent = fmtEv(showV);
        } else if (isUsedElsewhere || v == null) {
          evEl.textContent = "—";
        } else {
          evEl.textContent = fmtEv(showV);
        }
      }

      if (isLocal) {
        // Selected-in-this-row: full light-blue fill.
        el.style.background = "hsl(210 85% 62%)";
      } else if (foulLocked) {
        el.style.background = scoreToColor(0);
      } else if (rowFull || isDealLocked) {
        el.style.background = "hsl(220 10% 18%)";
      } else if (isUsedElsewhere || v == null) {
        el.style.background = "hsl(220 15% 20%)";
      } else {
        el.style.background = scoreToColor(clamp01(v));
      }
    }
  }

  function applyAll() {
    if (!lastHeatmap) {
      for (const hand of ["top", "middle", "bottom"]) {
        for (let cid = 0; cid < 52; cid++) {
          const el = cardEls[hand].get(cid);
          el.classList.remove("selected", "disabled");
          el.style.background = "hsl(220 15% 20%)";
          const evEl = el.querySelector(".ev");
          if (evEl) evEl.textContent = "0.000";
        }
      }
      renderRanking("top", rankingTopEl);
      renderRanking("middle", rankingMiddleEl);
      renderRanking("bottom", rankingBottomEl);
      applyDiscardHeatmap();
      return;
    }

    applyHeatmapFor("top");
    applyHeatmapFor("middle");
    applyHeatmapFor("bottom");
    renderRanking("top", rankingTopEl);
    renderRanking("middle", rankingMiddleEl);
    renderRanking("bottom", rankingBottomEl);
    applyDiscardHeatmap();
  }

  function boardComplete() {
    return board.top.every((x) => x != null) && board.middle.every((x) => x != null) && board.bottom.every((x) => x != null);
  }

  function renderFinalScore() {
    if (!finalScoreEl) return;
    if (!boardComplete() || !lastFinalScore) {
      finalScoreEl.classList.add("hidden");
      finalScoreEl.textContent = "";
      return;
    }
    const s = lastFinalScore;
    finalScoreEl.classList.remove("hidden");
    finalScoreEl.textContent = `Final royalties: ${s.score} | Top ${s.top_royalty} (${s.top_desc}) | Middle ${s.middle_royalty} (${s.middle_desc}) | Bottom ${s.bottom_royalty} (${s.bottom_desc})${s.foul ? " | FOUL" : ""}`;
  }

  async function fetchFinalScore() {
    if (!boardComplete()) {
      lastFinalScore = null;
      renderFinalScore();
      return;
    }
    try {
      const res = await fetch("/score", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ top: selectedList("top"), middle: selectedList("middle"), bottom: selectedList("bottom") }),
      });
      if (!res.ok) return;
      lastFinalScore = await res.json();
    } catch {
      // ignore
    } finally {
      renderFinalScore();
    }
  }

  function onToggle(hand, cardId) {
    const localIdx = board[hand].indexOf(cardId);
    if (localIdx >= 0) {
      removeCard(hand, localIdx);
      renderBoard();
      fetchAndRender();
      return;
    }
    // Row full blocks adding, but should NOT block removing (handled above).
    if (isRowFull(hand)) return;

    // Don't allow picking a card already used in other rows.
    const used = allSelectedSet();
    if (used.has(cardId)) return;

    // If a deal is active, only allow using dealt cards.
    if (dealActive() && !dealSet().has(cardId)) return;

    // Place into first empty slot in that row.
    const emptyIdx = board[hand].indexOf(null);
    if (emptyIdx < 0) return;
    placeCard(hand, emptyIdx, cardId);
    renderBoard();
    maybeClearDeal();
    fetchAndRender();
  }

  function fmtPct(x) {
    if (typeof x !== "number") return "—";
    return `${(x * 100).toFixed(1)}%`;
  }

  function onEnter(hand, cardId, ev) {
    if (!lastHeatmap) return;
    const b = lastHeatmap?.[hand]?.breakdown?.[String(cardId)];
    if (!b) return;

    tooltipEl.classList.remove("hidden");
    const label = cardIdToLabel(cardId);
    if (b.disabled) {
      tooltipEl.innerHTML = `<div><b>${label}</b> <span class="muted">(selected)</span></div>`;
    } else {
      const probs = b.probs || {};
      tooltipEl.innerHTML = `
        <div><b>${label}</b></div>
        <div class="muted">score (0..1): ${typeof b.score === "number" ? b.score.toFixed(3) : "—"}</div>
        <div class="muted">kicker strength: ${typeof probs.tb_norm === "number" ? probs.tb_norm.toFixed(3) : "—"}</div>
        <div>pair: ${fmtPct(probs.pair)}</div>
        <div>trips: ${fmtPct(probs.trips)}</div>
        <div>straight: ${fmtPct(probs.straight)}</div>
        <div>flush: ${fmtPct(probs.flush)}</div>
        <div>full house: ${fmtPct(probs.fullhouse)}</div>
        <div>quads: ${fmtPct(probs.quads)}</div>
        <div class="muted">gap penalty: ${typeof b.gap_penalty === "number" ? b.gap_penalty.toFixed(4) : "—"}</div>
      `;
    }
    onMove(ev);
  }

  function onMove(ev) {
    if (tooltipEl.classList.contains("hidden")) return;
    const pad = 12;
    tooltipEl.style.left = `${ev.clientX + pad}px`;
    tooltipEl.style.top = `${ev.clientY + pad}px`;
  }

  function onLeave() {
    tooltipEl.classList.add("hidden");
  }

  async function fetchHeatmap() {
    const n = Math.max(100, Math.min(20000, Number(samplesInput.value || "1000")));
    const strictLateDead = !!strictLateDeadInput?.checked;
    const deadLambda = Math.max(0, Math.min(500, Number(deadLambdaInput?.value || "60")));
    const res = await fetch("/heatmap3", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        top: selectedList("top"),
        middle: selectedList("middle"),
        bottom: selectedList("bottom"),
        discard,
        deal: dealt, // critical: enables backend deal-mode combined-action scoring + greys out non-dealt cards
        n,
        strict_late_dead: strictLateDead,
        dead_lambda: deadLambda,
      }),
    });
    if (!res.ok) {
      const txt = await res.text();
      throw new Error(txt || `HTTP ${res.status}`);
    }
    return await res.json();
  }

  let inFlight = 0;
  async function fetchAndRender() {
    inFlight += 1;
    const myFlight = inFlight;

    setStatus(
      (dealActive() ? `dealt: ${dealt.map(cardIdToLabel).join(" ")} | ` : "") +
        `top: ${selectedList("top").length ? selectedList("top").map(cardIdToLabel).join(" ") : "(none)"} | ` +
        `mid: ${selectedList("middle").length ? selectedList("middle").map(cardIdToLabel).join(" ") : "(none)"} | ` +
        `bot: ${selectedList("bottom").length ? selectedList("bottom").map(cardIdToLabel).join(" ") : "(none)"} | ` +
        `discard: ${discard.length}`
    );
    applyAll();

    try {
      setStatus(
        "computing…"
      );
      const data = await fetchHeatmap();
      if (myFlight !== inFlight) return; // stale
      lastHeatmap = data;
      applyAll();
      // Always compute & show the recommended action when a deal is active (without auto-applying).
      if (dealActive()) {
        await autoPlaceFromDeal({ applyNow: false, logDecision: false });
      } else {
        lastAutoPlace = null;
      }
      await fetchFinalScore();
      setStatus("done.");
      renderDebugDump();
    } catch (err) {
      if (myFlight !== inFlight) return;
      lastHeatmap = null;
      applyAll();
      await fetchFinalScore();
      setStatus(`error: ${String(err?.message || err)}`);
      renderDebugDump();
    }
  }

  function hookCopy(btn, el) {
    btn?.addEventListener("click", async () => {
      const text = el?.dataset?.plain || el?.textContent || "";
      try {
        await navigator.clipboard.writeText(text);
        setStatus("copied to clipboard");
      } catch {}
    });
  }

  let lastStateDump = "";
  function renderDebugDump() {
    const dump = {
      board,
      discard,
      dealt,
      recommendation,
      samples: Number(samplesInput?.value || "1000"),
      lastHeatmap, // full server response (values+breakdown) for all rows
    };
    lastStateDump = JSON.stringify(dump, null, 2);
    renderDecisionLog();
  }

  function clearAll() {
    board = { top: [null, null, null], middle: [null, null, null, null, null], bottom: [null, null, null, null, null] };
    discard = [];
    dealt = [];
    onLeave();
    renderBoard();
    renderDealt();
    fetchAndRender();
  }
  clearAllBtn?.addEventListener("click", clearAll);
  clearAllBtn2?.addEventListener("click", clearAll);
  regenBtn?.addEventListener("click", () => {
    onLeave();
    fetchAndRender();
  });

  hookCopy(copyTopBtn, rankingTopEl);
  hookCopy(copyMiddleBtn, rankingMiddleEl);
  hookCopy(copyBottomBtn, rankingBottomEl);
  hookCopy(copyRecBtn, recTextEl);

  buildGrid(gridTopEl, "top");
  buildGrid(gridMiddleEl, "middle");
  buildGrid(gridBottomEl, "bottom");

  // --- Board ---
  function makeMiniCard(cardId, className) {
    const suit = Math.floor(cardId / 13);
    const rankIdx = cardId % 13;

    const el = document.createElement("div");
    el.className = className;
    el.draggable = false;
    el.dataset.cardId = String(cardId);

    const rank = document.createElement("div");
    rank.className = "rank";
    rank.textContent = RANK_LABELS[rankIdx];

    const suitEl = document.createElement("div");
    suitEl.className = `suit s${suit}`;
    suitEl.textContent = SUIT_CHARS[suit];

    el.appendChild(rank);
    el.appendChild(suitEl);
    return el;
  }

  function placeCard(hand, slotIdx, cardId) {
    const used = allSelectedSet();
    if (used.has(cardId)) return false;
    if (board[hand][slotIdx] != null) return false;
    board = { ...board, [hand]: board[hand].map((v, i) => (i === slotIdx ? cardId : v)) };
    return true;
  }

  function removeCard(hand, slotIdx) {
    if (board[hand][slotIdx] == null) return;
    board = { ...board, [hand]: board[hand].map((v, i) => (i === slotIdx ? null : v)) };
  }

  function renderSlots(container, hand, count) {
    container.innerHTML = "";
    container.classList.add("slots", `slots${hand[0].toUpperCase()}${hand.slice(1)}`);

    for (let i = 0; i < count; i++) {
      const slotEl = document.createElement("div");
      slotEl.className = "slot";
      slotEl.dataset.hand = hand;
      slotEl.dataset.slotIdx = String(i);

      const cid = board[hand][i];
      if (cid != null) {
        const cardEl = makeMiniCard(cid, "slotCard");
        cardEl.draggable = false;
        cardEl.title = "Click to remove";
        cardEl.addEventListener("click", () => {
          removeCard(hand, i);
          renderBoard();
          fetchAndRender();
        });
        slotEl.appendChild(cardEl);
      }

      container.appendChild(slotEl);
    }
  }

  function renderBoard() {
    renderSlots(slotsTopEl, "top", 3);
    renderSlots(slotsMiddleEl, "middle", 5);
    renderSlots(slotsBottomEl, "bottom", 5);
  }

  function renderDealt() {
    if (!dealtWrapEl || !dealtCardsEl) return;
    if (!dealActive()) {
      dealtWrapEl.classList.add("hidden");
      dealtCardsEl.innerHTML = "";
      renderDecisionLog();
      renderDebugDump();
    renderFinalScore();
      return;
    }
    dealtWrapEl.classList.remove("hidden");
    dealtCardsEl.innerHTML = "";
    for (const cid of dealt) {
      const el = makeMiniCard(cid, "slotCard dealtCard");
      el.draggable = false;
      dealtCardsEl.appendChild(el);
    }
    renderDecisionLog();
    renderDebugDump();
    renderFinalScore();
  }

  function buildDiscardGrid() {
    if (!gridDiscardEl) return;
    gridDiscardEl.innerHTML = "";
    cardEls.discard.clear();
    for (let suit = 0; suit < 4; suit++) {
      for (let rankIdx = 0; rankIdx < 13; rankIdx++) {
        const cardId = suit * 13 + rankIdx;
        const el = document.createElement("div");
        el.className = "card";
        el.dataset.cardId = String(cardId);

        const rank = document.createElement("div");
        rank.className = "rank";
        rank.textContent = RANK_LABELS[rankIdx];

        const suitEl = document.createElement("div");
        suitEl.className = `suit s${suit}`;
        suitEl.textContent = SUIT_CHARS[suit];

        const evEl = document.createElement("div");
        evEl.className = "ev";
        evEl.textContent = "";

        el.appendChild(rank);
        el.appendChild(suitEl);
        el.appendChild(evEl);

        el.addEventListener("click", () => toggleDiscard(cardId));
        gridDiscardEl.appendChild(el);
        cardEls.discard.set(cardId, el);
      }
    }
  }

  function applyDiscardHeatmap() {
    const heat = lastHeatmap?.discard;
    const values = heat?.values || {};
    const used = allSelectedSet();
    const discSet = new Set(discard);
    const dActive = dealActive();
    const dSet = dealSet();
    const foulLocked = !!lastHeatmap?.foul_locked;

    let min = Infinity;
    let max = -Infinity;
    for (let cid = 0; cid < 52; cid++) {
      const v = values[String(cid)];
      if (v == null) continue;
      min = Math.min(min, v);
      max = Math.max(max, v);
    }
    const range = max - min;

    for (let cid = 0; cid < 52; cid++) {
      const el = cardEls.discard.get(cid);
      if (!el) continue;
      const key = String(cid);
      const v = values[key];
      const isOnBoard = used.has(cid) && !discSet.has(cid);
      const isDiscarded = discSet.has(cid);
      const lockedByDeal = dActive && !dSet.has(cid) && !isDiscarded; // allow seeing existing discards

      el.classList.toggle("discarded", isDiscarded);
      el.classList.toggle("locked", lockedByDeal || isOnBoard);
      el.classList.toggle("dealAllowed", dActive && dSet.has(cid) && !isOnBoard && !isDiscarded);
      el.classList.toggle(
        "recPick",
        !!(dActive && lastAutoPlace && typeof lastAutoPlace.discard_card === "number" && lastAutoPlace.discard_card === cid)
      );

      const evEl = el.querySelector(".ev");
      if (evEl) evEl.textContent = lockedByDeal || isOnBoard ? "—" : v == null ? "—" : fmtEv(v);

      if (foulLocked) {
        el.style.background = scoreToColor(0);
      } else if (lockedByDeal || isOnBoard || v == null || !isFinite(min) || range === 0) {
        el.style.background = "hsl(220 15% 20%)";
      } else {
        el.style.background = scoreToColor(clamp01((v - min) / range));
      }
    }
  }

  function toggleDiscard(cardId) {
    // Can't discard a card already placed on board.
    const used = allSelectedSet();
    const isOnBoard = used.has(cardId) && !discard.includes(cardId);
    if (isOnBoard) return;

    // If a deal is active, only allow discarding dealt cards (or toggling an existing discard).
    if (dealActive() && !dealSet().has(cardId) && !discard.includes(cardId)) return;

    if (discard.includes(cardId)) {
      discard = discard.filter((x) => x !== cardId);
    } else {
      discard = [...discard, cardId];
    }
    maybeClearDeal();
    applyDiscardHeatmap();
    fetchAndRender();
  }

  function dealRoundInternal(autoAfter) {
    const used = allSelectedSet();
    const remaining = [];
    for (let cid = 0; cid < 52; cid++) if (!used.has(cid)) remaining.push(cid);
    if (remaining.length < 3) return;
    // sample 3 without replacement
    const picked = [];
    while (picked.length < 3) {
      const idx = Math.floor(Math.random() * remaining.length);
      picked.push(remaining[idx]);
      remaining.splice(idx, 1);
    }
    dealt = picked;
    applyAll();
    applyDiscardHeatmap();
    renderDealt();
    fetchAndRender();
    if (autoAfter) autoPlaceFromDeal(true);
  }

  function dealRound() {
    dealRoundInternal(false);
  }

  function dealRoundAuto() {
    dealRoundInternal(true);
  }

  function clearAllState() {
    board = { top: [null, null, null], middle: [null, null, null, null, null], bottom: [null, null, null, null, null] };
    discard = [];
    dealt = [];
    recommendation = "(no recommendation yet)";
    lastHeatmap = null;
    renderBoard();
    applyAll();
    applyDiscardHeatmap();
    renderDealt();
  }

  async function dealInitial5Rollout() {
    const nRaw = Number(deal0RolloutsInput?.value || "0");
    const n = Math.max(0, Math.min(2000, isFinite(nRaw) ? nRaw : 0));
    const topKRaw = Number(deal0TopKInput?.value || "16");
    const topK = Math.max(1, Math.min(232, isFinite(topKRaw) ? topKRaw : 12));
    try {
      if (n <= 0) {
        setStatus(`Initial 5… (fast mode, no rollouts)`);
      } else {
        setStatus(`Rolling out initial 5… (n=${n} × topK=${topK} candidates)`);
      }
      const res = await fetch("/round0/deal", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ n_rollouts: n, rollout_top_k: topK, seed: Math.floor(Math.random() * 1e9) }),
      });
      if (!res.ok) {
        const txt = await res.text();
        throw new Error(txt || `HTTP ${res.status}`);
      }
      const data = await res.json();

      clearAllState();

      const placeTop = data.place_top || [];
      const placeMid = data.place_middle || [];
      const placeBot = data.place_bottom || [];

      for (let i = 0; i < placeTop.length && i < board.top.length; i++) board.top[i] = placeTop[i];
      for (let i = 0; i < placeMid.length && i < board.middle.length; i++) board.middle[i] = placeMid[i];
      for (let i = 0; i < placeBot.length && i < board.bottom.length; i++) board.bottom[i] = placeBot[i];

      // Update the board slots immediately (applyAll only affects the heatmap cards).
      renderBoard();

      const parts = [];
      if (data.dealt5?.length) parts.push(`Initial: ${data.dealt5.map(cardIdToLabel).join(" ")}`);
      if (placeTop.length) parts.push(`Top: ${placeTop.map(cardIdToLabel).join(" ")}`);
      if (placeMid.length) parts.push(`Middle: ${placeMid.map(cardIdToLabel).join(" ")}`);
      if (placeBot.length) parts.push(`Bottom: ${placeBot.map(cardIdToLabel).join(" ")}`);
      if (typeof data.n_rollouts === "number" && data.n_rollouts > 0) {
        if (typeof data.exp_score === "number") parts.push(`EV: ${data.exp_score.toFixed(3)}`);
        if (typeof data.foul_rate === "number") parts.push(`Foul%: ${(data.foul_rate * 100).toFixed(1)}%`);
        recommendation = parts.length ? `Round0 (rollout): ${parts.join(" | ")}` : "(no recommendation)";
      } else {
        recommendation = parts.length ? `Round0 (fast): ${parts.join(" | ")}` : "(no recommendation)";
      }

      applyAll();
      applyDiscardHeatmap();
      renderDealt();
      fetchAndRender();
      setStatus("Done.");
    } catch (err) {
      const msg = `initial5 rollout error: ${String(err?.message || err)}`;
      setError(msg);
      recommendation = msg;
      renderDealt();
    }
  }

  function _applyAutoPlaceToBoard(data) {
    const toPlace = {
      top: Array.isArray(data.place_top) ? data.place_top : [],
      middle: Array.isArray(data.place_middle) ? data.place_middle : [],
      bottom: Array.isArray(data.place_bottom) ? data.place_bottom : [],
    };

    for (const hand of ["top", "middle", "bottom"]) {
      for (const cid of toPlace[hand]) {
        // Skip if already used somewhere (can happen if user already resolved part of the deal).
        if (allSelectedSet().has(cid)) continue;
        const emptyIdx = board[hand].indexOf(null);
        if (emptyIdx < 0) continue;
        board[hand][emptyIdx] = cid;
      }
    }

    if (typeof data.discard_card === "number") {
      const cid = data.discard_card;
      // Don't double-add, and don't discard a card already on board.
      const usedNow = allSelectedSet();
      if (!discard.includes(cid) && !usedNow.has(cid)) {
        discard = [...discard, cid];
      }
    }
  }

  async function autoPlaceFromDeal(applyNow = false) {
    // Back-compat: allow boolean or options object.
    let apply = false;
    let logDecision = false;
    if (typeof applyNow === "object" && applyNow) {
      apply = !!applyNow.applyNow;
      logDecision = !!applyNow.logDecision;
    } else {
      apply = !!applyNow;
      // Default behavior: only log when we auto-apply.
      logDecision = !!applyNow;
    }
    if (!dealActive()) return;
    try {
      const strictLateDead = !!strictLateDeadInput?.checked;
      const deadLambda = Math.max(0, Math.min(500, Number(deadLambdaInput?.value || "60")));
      const dealSnap = dealt.slice();
      const beforeTop = selectedList("top");
      const beforeMid = selectedList("middle");
      const beforeBot = selectedList("bottom");
      const body = {
        top: beforeTop,
        middle: beforeMid,
        bottom: beforeBot,
        discard,
        deal: dealSnap,
        strict_late_dead: strictLateDead,
        dead_lambda: deadLambda,
      };
      const res = await fetch("/autoplace", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok) {
        const txt = await res.text();
      const msg = `auto-place error: ${txt || res.status}`;
      setError(msg);
      recommendation = msg;
        renderDealt();
        return;
      }
      const data = await res.json();
      lastAutoPlace = data;

      if (apply) {
        _applyAutoPlaceToBoard(data);
        renderBoard();
        // If the 2 placed + 1 discarded from this deal are now all resolved, clear the deal.
        maybeClearDeal();
      }

      // Build recommendation text
      const parts = [];
      if (data.place_top?.length) parts.push(`Top: ${data.place_top.map(cardIdToLabel).join(" ")}`);
      if (data.place_middle?.length) parts.push(`Middle: ${data.place_middle.map(cardIdToLabel).join(" ")}`);
      if (data.place_bottom?.length) parts.push(`Bottom: ${data.place_bottom.map(cardIdToLabel).join(" ")}`);
      if (typeof data.discard_card === "number") parts.push(`Discard: ${cardIdToLabel(data.discard_card)}`);
      if (typeof data.score === "number") parts.push(`Score: ${data.score.toFixed(3)}`);
      recommendation = parts.length ? `${apply ? "Auto-applied" : "Recommended"}: ${parts.join(" | ")}` : "(no recommendation)";
      if (logDecision) {
        // Log the decision (per round) for easy copy/paste from the UI.
        const logEntry = [
          `Round decision ${apply ? "(auto-applied)" : "(recommended)"}`,
          `Deal: ${dealSnap.map(cardIdToLabel).join(" ") || "(none)"}`,
          `LateStrict: ${strictLateDead ? "on" : "off"} deadλ=${deadLambda}`,
          `Before Top: ${beforeTop.map(cardIdToLabel).join(" ") || "(empty)"}`,
          `Before Middle: ${beforeMid.map(cardIdToLabel).join(" ") || "(empty)"}`,
          `Before Bottom: ${beforeBot.map(cardIdToLabel).join(" ") || "(empty)"}`,
          parts.length ? `Chosen: ${parts.join(" | ")}` : "Chosen: (none)",
          recommendation,
        ].join(" | ");
        appendDecisionLog(logEntry);
      }
      renderDealt();

      if (apply) {
        applyDiscardHeatmap();
        fetchAndRender();
      }
    } catch (err) {
      const msg = `auto-place error: ${String(err?.message || err)}`;
      setError(msg);
      recommendation = msg;
      renderDealt();
    }
  }

  renderBoard();
  buildDiscardGrid();
  applyDiscardHeatmap();
  renderDealt();

  deal0Btn?.addEventListener("click", dealInitial5Rollout);
  dealBtn?.addEventListener("click", dealRound);
  dealAutoBtn?.addEventListener("click", dealRoundAuto);

  fetchAndRender();
})();

