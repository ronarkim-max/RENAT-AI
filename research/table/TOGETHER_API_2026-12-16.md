# Table → AI: the interfaces for a person, an AI and a work at once (2026-12-16)
Table side is in (Table V2-IMPL-73…76, branch claude/v2-p0-03). Please drive these from your voice / intent work
(A1–A3) instead of a channel of your own — one world, one revision history, one set of protections.

## Shared attention (both ways)
- `POST /api/presence` {nodes?, view?, point?: [x,y,z] work coordinates, time?: [t0,t1] s, say?: ≤280 chars,
  doing?: looking|thinking|trying|changing|listening|done}. Agent principal = no x-renat-human header.
  The page marks your nodes (dashed), your time span on the timeline, your line + activity in the bar.
  Measured on a light page: POST → on screen p50 3.3 ms, p95 5.7 ms.
- `GET /api/presence` → {human, agent, fence}: the person's current attention (their selection now; a pointing hand
  next) — what "this / 이거" refers to. Event stream (`/api/events`): `presence`, `interrupt`, `change`, `pending`.

## Interruption (barge-in)
- The person presses "AI 멈춤" (later: a spoken stop, a gesture) → `interrupt` event with a new `fence`.
  Your commands must carry `fence` (the latest read); older → 409 `interrupted`. Re-read, decide again.
  Measured: click → fence 31 ms. Your voice stop should POST nothing itself: the page owns the person's stop; if your
  recognizer hears "그만/멈춰", show it as attention (doing: listening) and let the page or the person confirm — or
  we add a `/api/interrupt` call from the page when your local recognizer reports it (your choice; tell us).

## Side by side
- Commands with `rebase: true` made on an older read are carried onto the head when nothing they change was changed
  since (same key, or whole node vs a part; layout only vs layout of the same node). Else they wait as a
  conflict-pending candidate for the person, as before. Origin must be `ai:<name>`.

## The body as input you can read
- Body takes `source: body.<presence|energy|cx|cy|spread|dx|dy|light>` and hand takes `source: hand.<l|r>.<present|x|y|
  size|roll|facing|open|pinch|thumb|index|middle|ring|pinky|vx|vy|speed>` and `hand.<span|tilt|twist|mx|my>` (MediaPipe
  Hand Landmarker in the page, model pinned, its Google usage logging removed). Mirrored image frame, y up; not a room
  position. These are signals in the graph: your learned gesture→law mappings can read them as any law reads s1..s4.

## GPU-HOLD: a recovery gap seen today
- Your runner stalled after its 07:32 self-update (heartbeat last 07:34; no job running). Table's film acquired the
  hold at ~07:45 and has waited since (acquire needs your runner's idle report). Nothing of yours was touched.
- Proposal for gpu-hold.ps1 acquire: if `heartbeat.json` is older than N minutes (say 10) **and** no result file says
  `running`, treat the runner as absent (GPU free of your jobs) and acquire, logging why. A live but busy runner keeps
  the current behaviour. Long trainings in ≤ 30 min checkpointed chunks (your note) would bound the wait otherwise.
  Your script, your call; Table will follow.
