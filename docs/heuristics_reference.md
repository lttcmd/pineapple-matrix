## Strong heuristics for setting cards in OFC (Pineapple)

This doc summarizes the **strong, “decent” heuristics** for card placement from:
- The archived example bots (`archive/example/bot/`)
- Our current teacher policy (`search_policy.py`) and its shaping terms

It includes:
- A **simple English** guide (for a human)
- A **more formal spec** (for another AI bot / policy author)

---

## Simple English (human-friendly)

### Core goals (always true)
- **Don’t foul**: bottom must stay stronger than middle, and middle stronger than top.
- **Chase royalties, not just “any made hand”**: you win by making straights/flushes/full houses/quads, plus top royalties (pairs 66+ / trips).
- **Play with a plan**: early you’re not “scoring now”, you’re buying options for the best finishing board.

### Round 0 (you place 5 cards)
- **Don’t blow your top**:
  - If you put high cards on top too early, you force middle to be even stronger later (foul risk).
  - One high top card is fine if it’s part of a fantasy plan (QQ+ or trips), otherwise be conservative.
- **Start building “real” hands in bottom/middle**:
  - If you have suited/connected cards, try to keep them together in the same 5-card row.
  - If you have a pair/trips in your 5 cards, try not to split it unless you have a *very* clear reason.
- **Avoid stuffing random broadways into bottom early**:
  - It eats bottom slots and can block better straight/flush development later.

### Rounds 1–4 (you see 3 cards; keep 2; discard 1)
- **First think: “which two cards are keepers?”**
  - If two cards together create a real direction (same suit, connected, pair potential), keep them.
  - If one card is obviously dead (no fit, low upside), discard it.
- **Then think: “where do the kept cards create the most future value?”**
  - **Bottom**: best place to build straights/flushes/full houses; protect the strongest plan here.
  - **Middle**: also can build real hands, but must stay below bottom; don’t make it too weak or too strong relative to your bottom plan.
  - **Top**: either (a) go for fantasy (QQ+ pair / trips), or (b) keep top small and safe so you don’t foul later.
- **Preserve your draws**:
  - If you’re building a flush/straight in a row, don’t “leak” key suited/connected cards into other rows unless you’re pivoting.
- **Always keep ordering slack**:
  - If your top is already strong (pair/trips), your middle needs to be at least trips / full house-ish depending on state. Don’t paint yourself into a corner.

### Why the teacher is “stronger than rules”
- It doesn’t rely on one heuristic. It:
  - Tries many legal placements
  - Runs rollouts to estimate royalties/foul risk
  - Adds shaping bonuses for “option value” (keeping future outs alive)
  - Picks the best risk-adjusted action

---

## Bot-facing spec (more formal)

### Action search structure (example bot)
- Enumerate *all* candidate actions for a move by:
  - trying each possible discard (rounds 1–4), and
  - trying each legal assignment of the kept cards into available row slots.

This is exactly what the archived bot does: it loops over discards and valid assignments.

```44:53:archive/example/bot/states.py
            for i in range(3):
                cur_hand = self.env.hand[:i] + self.env.hand[i + 1:]
                for pos in valid_pos:
                    cur_move = [[], [], []]
                    for it in zip(cur_hand, pos):
                        cur_move[it[1]].append(it[0])
                    action = Action(self.env.first_player, cur_move[0], cur_move[1], cur_move[2])
                    possible_actions.append(action)
```

### Value estimation (example bot)
- Score each candidate action by Monte Carlo rollouts:
  - apply action to a copy of the board
  - sample the rest of the game / remaining deals
  - evaluate terminal board and compute royalties
  - pick the action with best expected value

```56:112:archive/example/bot/agents.py
class MonteCarloOneBoardAgent(Agent):
    def __init__(self, n_mc=None):
        super().__init__()
        self.n_mc = n_mc if n_mc is not None else [1, 2, 15, 50]
...
    def monte_carlo_ev(self, board: Board, hand: list, deck: list, n_move: int, base_n_move: int):
        def count_q(turn):
            t_board = board.copy()
            for cards, street in zip(turn, t_board.streets()):
                street.extend(cards)

            if n_move == 4:
                return t_board.count_royalties()
...
        best_score = -1
        best_move = [[], [], []]
...
                    score = count_q(cur_move)
                    if score > best_score:
                        best_score = score
                        best_move = cur_move
```

### Teacher policy (our current “strong” baseline)

#### Key idea
For each action \(a\), estimate:
- \(q\): expected terminal royalties
- \(p_{foul}\): probability of fouling
- additional shaping for “option value” and plan consistency

and choose the action with best risk-adjusted utility.

#### No peeking
The teacher evaluates actions by stepping without dealing the next draw.

#### Combined utility: rollouts + option-value + RPM + synergy + plan terms
Our teacher computes rollouts stats then adds:
- **state-based option value** (`option_value_shaping`)
- **RPM bonus** (conditioned row EV in royalty units)
- **Synergy bonus** (conditioned 5-card intuition for middle/bottom)
- **plan-driven components** (fantasy/bottom-heavy/safety) + stickiness

```1477:1567:search_policy.py
    def evaluate_action(self, state: State, action: Action) -> Dict[str, float]:
        # Step once with candidate action WITHOUT dealing the next draw (no peeking).
        ...
        score_sum, shaped_sum, foul_count, pos_sum, pos_count, fantasy_count = self._rollouts_stats(next_state, self.config.rollouts_per_action)

        k = max(1, self.config.rollouts_per_action)
        p_foul = foul_count / k
        q = score_sum / k
        q_shaped_base = shaped_sum / k
        ...
        opt = option_value_shaping(next_state, self.config)
        # RPM: row-only option value based on conditioned expected row royalties.
        rpm_raw, rpm_breakdown = _rpm_potential_bonus(state, next_state, self.config)
        rpm_bonus = float(self.config.rpm_alpha) * float(rpm_raw) if bool(self.config.rpm_enabled) else 0.0
        # Synergy: row-only 5-card intuition for middle/bottom (conditioned).
        syn_raw, syn_breakdown = _synergy_potential_bonus(state, next_state, self.config)
        syn_bonus = float(self.config.synergy_alpha) * float(syn_raw) if bool(self.config.synergy_enabled) else 0.0
        q_shaped = float(q_shaped_base) + float(rpm_bonus) + float(syn_bonus)
        # Plan-driven utility: best plan wins.
        if bool(self.config.plan_mode_enabled):
            utility, plan_utils = plan_utility_components(
                next_state=next_state,
                cfg=self.config,
                q_shaped=float(q_shaped),
                p_pos=float(p_pos),
                p_foul=float(p_foul),
                opt=float(opt),
                outs=outs,
            )
            best_plan = max(plan_utils, key=plan_utils.get)
```

### Concrete heuristics the teacher encodes (what to copy)
- **Option value shaping**:
  - reward having a high singleton on top early (pair option)
  - penalize early unpaired broadways in bottom (slot opportunity cost)

```267:329:search_policy.py
def option_value_shaping(state: State, cfg: RiskSearchConfig) -> float:
    ...
    # --- TOP pair/trips potential (option value) ---
    ...
    # --- BOTTOM early unpaired broadways penalty (slot opportunity cost) ---
    ...
    return float(s)
```

### “If you’re building your own bot” checklist
- **Generate many actions** (discard+place combinations) every step.
- **Evaluate actions by Monte Carlo to terminal** (or rollout-to-terminal approximations).
- **Add shaping** so early rounds prefer actions that preserve future options:
  - row EV deltas (RPM)
  - row synergy deltas (5-card intuition)
  - explicit outs-based probabilities (fantasy/top-pair/trips, straight/flush potential)
- **Use risk-aware selection**:
  - maximize \(U = EV + bonuses - \lambda p_{foul}\)
  - optionally enforce \(p_{foul} \le p_{max}\) as a hard feasibility constraint.

