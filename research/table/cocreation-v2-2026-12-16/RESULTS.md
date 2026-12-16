# Co-creation v2: fast and deep paths on one state (2026-12-16, PC i5-12400F / GTX 1660 SUPER)

Bridge: `genesis/table_cocreate.py` (AI branch 8f025cd and after). Table driver: `scripts/verify-cocreation.ts`
(Table 4cd6f66). Same wish as V2-IMPL-85 ("숨 쉬듯 천천히 부풀었다 가라앉게 … 맥박을 따라가되 너무 똑같지는 않게"),
pointing at the drone. All 7 driver checks passed in both runs (cpu-driver.json, gpu-driver.json).

| | before (V2-IMPL-85, CPU) | v2 CPU | v2 GPU (hold acquired, exit 0) |
|---|---|---|---|
| line → first law applied (driver clock) | 148 s | 0.46 s | 0.46 s |
| fast path inside the bridge (no model) | — | 217 ms (context 166, words+memory 2, apply 40) | 245 ms |
| second wish → first law | — | 0.056 s | 0.056 s |
| deep path total (plan + 4 inventions + search + replace) | 148 s | 42.3 s | 9.8 s |
| plan: prompt computed / cached tokens, time | Act text included (≤1500 chars), 13 s to first token | 69 / 154, 1.3 s | 69 / 154, 0.36 s |
| plan generation (100 tokens) | — | 8.7 s | 1.5 s |
| 4 inventions in parallel (prompt computed once, others reuse) | 6 sequential | 27.7 s | 6.3 s |
| T3v3 proposals admitted by the oracle | 0/6 | 0/4 (passthrough 1, dead 3) | 2/4 (passthrough 1, dead 1) |
| search | 400 evals, 24.6 s | 44 evals (40 skipped by micro-scorer), 4.1 s | 14 evals (9 skipped), 1.2 s |
| chosen law's category match | 5/6 | 6/6 | 6/6 |
| cut-in during deep work | cancelled, nothing landed | cancelled in 1.0 s, nothing landed | cancelled in 0.55 s, nothing landed |

Prewarm (fixed instruction prefixes into the server's 4 slots before anyone speaks): 24.6 s CPU / 6.6 s GPU, once.

## What carried the gains (measured per phase, not assumed)
1. **The first answer needs no model.** Words → behaviour categories (lexicon, 0.02 ms), the pointed node's controls
   → target, RENAT's verified-law memory (1,061 two-state laws from the T3v3 archive, oracle-admitted, categories
   measured) → nearest law (1 ms). Applied under the fence like any edit. 148 s → 0.46 s (~320×) for something that
   moves; the deeper work then replaces it if it finds better.
2. **Prompt state reused.** Compact plan prompt (no Act text: 223 tokens, 154 of them cached) with a fixed prefix the
   server keeps; the invention prompt computed once and reused by the other three slots.
3. **Executability before generation.** Grammar narrowed to two-state laws (what one Table law node runs) and to an
   output that reads the state: the "out = input" passthroughs of V2-IMPL-85 can no longer be written.
4. **Search from memory, prefiltered.** Seeds = adapter proposals + 8 nearest remembered laws; the int8 micro-scorer
   skips ~50–90% of simulations; stops at full match.
5. **GPU** then scales the model phases ~5× (plan 8.7 → 1.5 s, inventions 27.7 → 6.3 s).

## Contribution and failure analysis (the honest part)
- External base model: reads the wish into categories + the sentence said. In both runs it read gain "loose", step
  "down" where the lexicon read "up" — the deep path replaced the memory law on that reading. Which reading is right
  is the person's call; both are logged.
- T3v3 adapter: 2/4 admitted on GPU, 0/4 on CPU (sampling differs). Failures are all *dynamic* now (dead = output
  constant; passthrough = output ≈ affine in input under fast scale 30) — the structural class is gone by grammar.
  Proposals often use scale 30 with gains ≈2 → the state saturates (dead) or follows the input instantly
  (passthrough). Training signal for the AI team: these (wish, proposal, stage) triples are in cpu/gpu-bridge.jsonl
  as negatives; the memory law chosen for the same wish is the positive.
- Search vs memory: in local tests over three wishes the best law came from memory unmutated each time (`from`,
  `mutations` now recorded). With named categories weighted ×3 (`said_of`), "빠르게" now gets a fast law
  (before: a slow one with 5/6 other categories). Long memory + rising drift is not found by memory or 200 mutations
  (best 0.67): a real gap in the archive, not a speed problem.

## Fixes found on the way
- Every earlier co-creation run on the PC left its model server running (PowerShell child scope hid the process
  handles from the stop loop); three were found and stopped (13:15, 14:06, 14:11 — all this session's own), and the
  CPU numbers of those runs were discarded (they talked to the 13:15 server). Fixed: script scope + port check.
- The GPU hold was released by a separate call after the GPU run (the release line had the same scope fault); fixed.
