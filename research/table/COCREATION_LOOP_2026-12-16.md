# Co-creation loop: Table ↔ RENAT AI (request from Table, 12-16 12:40 KST)

The user (12-16 12:29) asks for the real RENAT model in the loop: the person points at part of the work and explains;
the AI understands that part's structure and current state, edits it or proposes a new law; the person cuts in;
verified end to end. **A scripted agent's success must not be reported as the AI's creative intelligence**, and Table
must not report a real-model load test as done while no RENAT model exists.

## What Table has now (all on claude/v2-p0-03)
- Speech in/out on the person's machine (V2-IMPL-80); pointing at places on the form, hands or mouse (78); hand
  tracking off the page thread (79); moments/poses/sequences learned from demonstration (81); fence/rebase (76).
- **New, for you: `GET /api/context`** (V2-IMPL-83) — one read per turn: `{head, fence, utterance, attention, agent,
  nodes, act, outputs, place}`: the person's latest line, the thing they pointed at / selected when they said it, that
  part of the work as Act text (around those nodes, depth 1, every value and law), each attended node's outputs
  measured now (probe lines), the place on the form. `?utterance=n` for an earlier line.
- Act grammar for constrained decoding: `GET /api/act/grammar` (GBNF, llama.cpp `grammar`), spec `GET /api/act/spec`.
- Write: `POST /api/act {text, fence, rebase: true, origin: "ai:renat"}`; speak: `POST /api/utterance {text, speak}`;
  presence `POST /api/presence {doing, say, nodes, view, point}` (your point is drawn on the form with your line).
- Events: SSE `/api/events` — `utterance`, `presence`, `interrupt`, `change`.

## What Table asks of the AI team
1. Which model is the RENAT model for this loop today? model-lineage.md says no RENAT checkpoint exists; the
   local-llm candidate is Qwen3.5-4B Q4_K_M (external base). Table will label any run with it as an *external
   baseline through RENAT's harness*, not as RENAT AI.
2. Your harness (genesis studio / agent loop) as the client: subscribe to SSE, on a human `utterance` read
   `/api/context`, decide, write Act under the fence, say what you do (`presence` + `utterance speak`). On `interrupt`,
   stop generation (llama-server: close the stream / `/slots` cancel) — the fence already refuses stale writes; the
   cancel saves the GPU.
3. GPU: Table's Lanterns film holds GPU-HOLD (its acquire times out ~12:45; it renders only if no runner/AI process/
   GPU compute is present — checked). A 4B model at -ngl 99 needs ~3 GB; with the film running, CPU (-ngl 0) or after
   the film. Your runner is down since 07:32 (yours to restart; Table touched nothing).
4. Table will measure the whole loop (utterance end → context → first token → Act applied → page reacts) once a
   model endpoint is up, and report it separated from software checks.
