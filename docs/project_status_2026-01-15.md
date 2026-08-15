## Project Status (2026-01-15)

### Scope and Goals
- Improve OFC solver accuracy across R0-R4 using general, pattern-based heuristics
- Provide a "PLAY" frontend for live player vs bot testing
- Log live play decisions to compare style and tune heuristics

### Current Frontend State
- `frontend/play.html` + `frontend/play.js` is the main live-play surface
- Player and bot play the same deals; bot board hidden until Round 4
- Drag-and-drop UI for board placement, with touch drag support on mobile
- Accept flow:
  - Round 0: place 5 cards
  - R1-R4: place 2, third auto-discards on accept
  - Accept auto-deals the next round
  - Round 4 accept reveals bot board and scores
- Buttons: round accept indicator (circle tick) + NEW HAND
- Game ends after 10 hands; shows "THANKS FOR PLAYING NINABOT" banner and locks inputs
- Running totals displayed for player and bot
- Bot decisions log panel shows per-round action and top-candidate details (weights/terms)
- Homepage link label updated to "Nina bot"

### Backend State
- Added `/score_vs` endpoint for head-to-head row scoring
- `/live_play/feedback` logs full state to `runs/live_play_feedback.jsonl`
- Head-to-head scoring now includes `row_wins` for row point display

### Heuristic Tuning Highlights
- Round 0: added emphasis for high gapped 3-card straight seeds on Bottom
- Round 0: increased FL seed bonuses for Q/K/A to Top (general boost)
- Round 0: penalty for broadway in Middle when Top empty and Bottom is a run3/suited3 engine
- Round 2: slightly increased broadway-to-Top bonus when Top empty
- Round 3: slightly increased broadway-to-Top bonus when Top open

### Live Play Feedback
- Logged in `runs/live_play_feedback.jsonl`
- Recent analysis identified:
  - Bot sometimes keeps broadways off Top in Round 0 when Bottom engine exists
  - Bot can foul on Round 4 in a few cases (clear blunder)
  - Player tends to seed Top with broadway more often than bot in some rounds

### Known Issues / Follow-ups
- Review Round 0 broadway-to-Top behavior in "Bottom engine + broadway" hands
- Investigate Round 4 foul cases and whether alternate placements exist
- Re-run live-play analysis after each heuristic tweak to confirm improvements

### Suggested Next Steps
- Run another live-play session and re-analyze differences
- If a specific misplay recurs, add a small general rule (not a one-off override)
- Track KPI deltas: exact-match %, top-K %, foul rate, head-to-head net score
