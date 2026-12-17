# PREREG INT-XL (DRAFT): one LLM writes laws and Lenia programs, Kaggle T4

**DRAFT. Not run. Only the Lenia-side code and a 400-program CPU prototype exist.** Written 12-17 KST, before any INT-1 full,
INT-3 or INT-XL number. Items marked [FIX] are decided when this draft is finalised. Nothing is tuned on held-out cells.

## Position in the plan
- **Third INT sub-step.** It runs only after the INT-1 result (L0/L1 on dev_new) and the INT-3 result (test-time hindsight)
  are recorded. If INT-1 L0 fails its own validity gate, INT-XL is re-scoped before any run.
- **Directions stay at most 3:** E1, INT (INT-1 → INT-3 → INT-XL), ARR. INT-XL is not a new direction. ALIFE-1/2 are done;
  their code and traces are used as references only.
- Source: ABSORPTION-MAP-2 §F recommendation 2.

## Hypothesis and why it is not F-053
- **Claim tested:** a program-writing policy trained on one medium's hindsight-labelled programs (2-state ODE laws) helps the
  same LLM write programs for another medium (Lenia), at the same Lenia data. This is the SOAR/CodeIt claim, untested
  across media.
- **F-053 / XMED-1** ported a *search procedure* whose forward model depended on Lenia's smooth 6-d genome; it did not
  transfer (G/ME 1.051). INT-XL transfers a *text policy and a shared format* (`target: ...` → program, labelled by its
  own execution). A clean negative (J ≈ M) is an informative result.

## Medium: Lenia programs (`scripts/alife/lenia_prog.py`)
- **Language** (one line, `dt=… ; rule=(h KERNEL GROWTH) ×1–3 ; init=(…)`):
  - kernels: `(ring CORE R p1..pk)` with CORE exp/poly/rect, integer R 3–16, 1–4 shells; composition `(add K K)` and
    `(scale c K)` (multi-ring, multi-radius kernels);
  - growth: `(gauss|poly|step mu sigma)`; several rules are summed with weights h (multi-kernel Lenia);
  - `dt` 0.02–0.5; init `(noise seed side dens)` or `(disc seed radius dens)`, deterministic from the integer seed.
- **Execution:** the in-repo numpy Lenia contract (64² torus, T = 200, snapshots every 10), then the unchanged
  `lenia.describe` / `lenia.cells` (625 cells, ALIFE-1 edges). The hindsight label is the cell reached; non-viable
  programs are labelled dead / exploded / unstable / invalid and are not used as pairs.
- **Superset of the ALIFE genome:** `from_genome` maps each 6-d genome to a 1-rule program. Selftest: executor cell
  parity **1.0** (60 genomes, full-precision floats). At the 4-significant-digit text form parity is 0.90: the cell map
  is chaotic in mu/sigma. Labels always come from executing the text itself, so this never mislabels a pair, but it
  bounds how precisely an LLM must write numbers.
- Round-trip: `parse(ser(p)) == p` and `ser(parse(s)) == s` on 500 random programs, 0 errors; malformed and
  out-of-range texts are rejected.
- **Prompt:** `target: occ=a speed=b cv=c ncomp=d\nlenia:` (same shape as INT-1's `target: … \nlaw:`).

## Held-out cells (E1-style hash split)
- `split(cell)`: SHA-256(`"INTXL-2026-12" | "o-s-c-n"`) → **test** if the first 32 bits / 2³² < 0.30, else train.
  This puts 188/625 cells (30.1 %) in test.
- **Training pairs** come only from programs whose reached cell is a train cell. Programs that land in a test cell are
  dropped from training (kernel assertion) and used only to witness that the cell is reachable.
- **Evaluation targets** [FIX at finalisation, before training]: test cells reached at least once by the generation pool
  or by the ALIFE-1/2 traces. Reference count today: 81 test cells in the ALIFE-1/2 trace union (256 cells; the traces
  were rounded after the run, so this is approximate); the 400-program prototype reached 63 cells, 20 of them test cells
  and 12 not in the ALIFE union. The target list and its sha256 are committed before any LLM is trained.

## Data
- Generated in-kernel from the random-program prior (`random_prog`, mu_hi 0.3 [FIX]; exact duplicates rejected),
  executed, relabelled. Dedup by text, cap 300 programs per train cell (as INT-1), target **≈ 20k train-cell pairs**.
  If the cap binds, the shortfall is reported, not filled with uncapped cells.
- Law pairs: the existing INT-1 training pairs (`ronarkim/renat-int1`, 25,186 pairs, mean 181 chars), unchanged.
- No download. Own code, own generated data. Upload of `lenia.py` + `lenia_prog.py` as a new private dataset version
  **needs approval**; no E1 locked set, no var/e1 file and no token goes to Kaggle.

## Arms (same base model and recipe as INT-1)
- Base: official Kaggle `qwen-lm/qwen2.5/transformers/0.5b-instruct/1` (apache-2.0). LoRA r 32, all linear layers, lr 2e-4,
  batch 16, 2 epochs, seed 3407, loss on program tokens only, Unsloth from the pinned offline wheels.
- **J:** one LoRA on law pairs + the Lenia pairs, shuffled together.
- **M:** one LoRA on the same Lenia pairs only.
- **Mx (secondary control):** Lenia pairs only, repeated to J's number of optimizer steps. Separates "law data" from
  "more steps".
- **R (reference, no LLM):** 100 random programs from the generation prior per search.
- **ME, G (references, no claim):** ALIFE-1 ME and ALIFE-2 G on the genome, unchanged code, total budget per seed =
  (number of targets × 100) simulations, scored as the fraction of target cells reached in the run. This shares the budget
  across all targets, which favours them; it is reported as a reference, not a comparison.

## Protocol
- Targets × 5 searches × budget 100 executions, search seeds 20–24 (new). Every sample counts, including unparsable ones.
  A search stops at its first hit. **Hit:** the executed program's cell equals the target cell.
- Sampler as INT-1: temperature 1.0, top_p 1.0, top_k 20, repetition penalty 1.1, chunks of 25.

## Primary
- **J ≥ M + 5 pp hit rate on the held-out cells.** One-sided paired sign-flip permutation over cells (per-cell hit rate
  averaged over the 5 searches), 10,000 permutations, p < 0.05.
- If met but J < Mx + 5 pp, the gain is attributed to extra optimizer steps, not to cross-media transfer.

## Secondary (reported, no claim without its own threshold)
- M ≥ R + 5 pp (same test): the LLM learned the Lenia map at all. If not met, J vs M is reported as uninformative.
- Near misses: mean number of matched descriptor bins (0–4).
- Parse / runnable / viable rates; dead vs exploded shares.
- Novel programs: hits whose text is not in the training pairs; hits using constructs (add, multi-rule, poly/step) that a
  genome cannot express.
- J on INT-1 dev_new (law side, 1 search seed): does joint training cost law hits?
- ENV: used hours, precision, T4 cards visible and used, tokens/s, loss, NaN count.

## Prototype (measured 12-17, sandbox CPU under nice -n 19 while E1 ran; not a result)
| prior | programs | programs/CPU-s | viable | dead | exploded/unstable | distinct cells (test) | mean chars (≈ tokens at /3.5) |
|---|---|---|---|---|---|---|---|
| mu ≤ 0.45, seed 0 | 200 | 12.4 | 0.23 | 0.77 | 0 | 34 (13) | 148 (≈ 42) |
| mu ≤ 0.30, seed 1 | 200 | 11.8 | 0.29 | 0.69 | 0.02 | 42 (14) | 146 (≈ 42) |
- Most failures are deaths at high mu (seed-0 prior: mu ≥ 0.25 6/100 viable, mu < 0.25 40/100). Multi-rule programs are viable less often
  (1 rule 0.30, 3 rules 0.14–0.19).

## Compute estimate (estimate, not measured)
- **Generation (CPU):** ≈ 0.19 train-cell pairs per program (mu ≤ 0.3) → ≈ 105k programs for 20k pairs ≈ 8.9k CPU-s
  ≈ 2.5 CPU-h at the sandbox rate → ≈ 0.6–1.2 h wall on a 4-vCPU Kaggle **CPU** kernel (no T4 quota). This is above the
  AM-2 §F guess of 0.5 CPU-h. A torch-FFT port of `simulate` on the T4 (fp32, parity-checked against numpy) would cut it.
- **Training (T4):** Lenia pairs ≈ 20k × ≈ 60–90 tokens with prompt (Qwen splits digits, so chars/3.5 is a lower bound)
  × 2 epochs ≈ 3–3.5 M tokens ≈ 0.3 T4-h at the INT-2 smoke rate (2,957 tok/s). M 0.3, J ≈ 0.65, Mx ≈ 0.65 → ≈ 1.6 T4-h.
- **Evaluation:** ≈ 80–100 targets × 5 × ≤ 100 = ≤ 50k samples per LLM arm, 3 arms ≤ 150k samples at ≈ 30 samples/s
  ≈ 1.4 T4-h (upper bound; early stops cut it). Lenia execution ≤ 200k sims ≈ 4–5 CPU-h at the sandbox rate,
  overlapped with generation, or on the GPU via the torch port [FIX].
- **Total ≈ 3 T4-h** + CPU kernel time, inside the weekly T4 budget shared with Codex (`kaggle quota` actual remainder).
  Single kernel per stage, self-deadline 30 min before 12 h, results written after each arm. A smoke kernel (6 targets,
  budget 10, 1 seed) must pass first.

## Risks
- The law and Lenia texts share only the prompt shape and S-expression syntax; the LoRA may share nothing (M makes that
  a clean negative).
- Number precision: 4-digit rounding changes the cell for 10 % of genomes, so exact-cell hits may be hard for any writer.
- Viable fraction ≈ 0.2–0.3 and a skewed cell distribution: the per-cell cap may leave < 20k pairs.
- Eval targets witnessed by the generation pool bias towards cells the prior already reaches; R measures that floor.

## Failure handling
- One retry for an infrastructure or code bug, before any J/M number. A failed primary is recorded as a failure.
- No change of prior, caps, epochs or targets after seeing any held-out hit.
