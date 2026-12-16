# SYN-4 (draft, 12-16 14:50 KST): from the observed residual, decide **where** and **what** to change in the program

## Why this, and why not more search
- **SYN-2/3 limits:** CMA refinement gains only on the metric it optimises (JTFS 43:37), and 4.3× more evaluations buy
  about 3%.
- **SYN-1b already tested "imagine mutations with the program predictor":** tr8 vs retr8, p = 0.56. The predictor
  separates fine differences poorly (ρ 0.46). Ranking blind mutations again is therefore excluded.
- **Missing ability:** read the residual between the current program's real render and the target, then localise the
  structural cause.

## Method (absorbed from Ganeshan, Jones, Ritchie, "Learning to Edit Visual Programs with Self-Supervision", 2406.02383)
- **Self-supervised corruption pairs:**
  - Take a program P from the 43 k memory as the target.
  - Apply one recorded structural edit (node path, edit kind: replace subtree / insert / delete / swap operator) to get
    the current program Q.
  - Render both (compile-once rendering, about 5 ms each) and extract features.
  - No labels and no test targets are involved.
- **Edit network:** reuses m2's frozen ProgEnc node states, plus AudEnc(render Q) and AudEnc(target).
  - A cross-attention head scores each node of Q (where) and each edit kind and operator family (what).
  - It is trained only on pairs whose P comes from the training shards.
- **Inference arm ED:** from the retrieved best program, take the network's top (node, kind) pairs. Instantiate each
  with a few random subtrees of the predicted family, render them, keep the best, and repeat until the render budget is
  spent.

## Comparison (render-count budget, not wall clock, so that CPU contention cannot bias it)
- **Arms at 64 renders after retrieval:**
  - RCS-64: random structural mutation of the incumbent, each mutant rendered.
  - ED-64: the method above.
  - ED-shuf: the same network, but given the render of a different program. This controls for "the residual is used".
- **Test:** test7 targets 0–99, the same targets as SYN-3 main.
- **Criteria:**
  - ED < RCS on **both** MSS and JTFS, each by a paired sign test with p < 0.01.
  - ED < ED-shuf with p < 0.01.
  - A gain on one metric only counts as failure.
- **Also reported:** edit-localisation accuracy on held-out corruption pairs (top-1 and top-5 node), against a uniform
  random choice of node.

## Stage A, fixed before the pair data were finished (12-16 ~14:55)
- **Data:** ep1–ep3 (5 k pairs each, seeds 901–903) to train; ep4 (seed 904) held out. Targets come from m2's
  training memory, never from test sets.
- **Heads on the frozen m2 encoders, 6 epochs:**
  - ED: real residual (AudEnc of target minus AudEnc of current, plus AudEnc of current).
  - ED-shuf: residual taken from another pair in the batch.
- **Criterion A:** on ep4, ED top-1 node accuracy beats ED-shuf by ≥ 10 points and beats uniform. That would show
  localisation comes from the observed residual, not from a structural prior.
  - Only if A passes is stage B (the search comparison above) run.
- **Smoke test** (200 pairs, trained and tested on the same pairs; a code check, not evidence): top-1 0.56 vs uniform 0.28.
- **Amendment before any pair data existed (~15:00):** pair generation costs about 0.5 s per pair, because each new
  structure needs a Faust compile. The data are therefore ep1–ep2 (3 k pairs each) for training and ep3 (3 k, seed
  903) held out, instead of 3×5 k + 5 k. Criteria unchanged.
