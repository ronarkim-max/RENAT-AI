# SYN-1b results: hard negatives did not fix render-free search; the learned memory got stronger (12-16 11:40)
- m2: 43,562 programs (25 k random + 18.5 k neighbourhood: base plus 3 mutants per group), group batching, 12 epochs, 1.15 M parameters. Validation retrieval@1 in 256 **0.816** (m1: 0.59).
- nb2004 was truncated to 3,110 rows after a file was moved mid-write (`nb2004.NOTE`). nb2005 (625 bases) was added to keep the count.
- Test: test2, seed 778, 100 new targets. Arms with 8 renders, plus evo64.

| Arm | median MSS | mean | matches < 1.5 | < 3 |
|---|---|---|---|---|
| **retr8** (nearest remembered) | **5.31** | **5.58** | **8** | 16 |
| tr8 (trust-region improvement of retr8 by the predictor) | 5.30 | 5.73 | 2 | 12 |
| hyb8 (4 retrieved + 4 global latent) | 5.50 | 5.78 | 7 | 16 |
| lat8 (global latent search) | 7.41 | 43.40 | 1 | 5 |
| evo64 | 5.82 | 6.39 | 1 | 3 |

## Verdicts
- **tr8 < retr8:** rejected. Better on 47/94 targets, p=0.56; it loses exact matches (2 vs 8).
- **Hard negatives fix global search:** rejected. lat8 is worse than retr8 on 89/100, p=4e-15. Its mean of 43 again includes silent or broken programs that the predictor scored high.
- **Efficiency (best 8-render arm ≤ evo64):** confirmed. retr8 beats evo64 on 68/100, p=1.4e-4, and tr8 on 72/100, p=4e-5. **8 renders beat 64** (≥ 8× render efficiency), replicated on a new seed.
- Exact recovery (MSS < 1.5) rose from 1/100 (m1) to **8/100** with retr8.

## What it means
- The learned joint space works as **perception-indexed memory**: hear a sound, recall programs that make similar sounds. It does not yet work as a **model for imagining** what an unseen program will sound like; programs off the data distribution fool it.
- More data and hard negatives raised retrieval sharply but did not change this.
- Whether the predictor ranks near-misses at all is being measured now (`diag_fine.py`: rank correlation with true MSS on 24 mutants per target, for the program predictor and for the audio encoder on rendered audio).
- **Implication for invention:** new programs must be *rendered and heard* (perception-in-the-loop), with the model as memory and proposal prior, not as a substitute for listening. INV-3 tests the other route to novelty: invented abstractions in the grammar.

## Fine-discrimination diagnosis (`diag_fine.json`, 30 test2 targets × the nearest program + 24 one-step mutants, all rendered)
- Median Spearman ρ between the score and true −MSS:
  - **program predictor** (no rendering): **0.46**;
  - **audio encoder** on the rendered candidates: **0.56**.
- So the model does rank near-misses, but only moderately, and even its *perception* of rendered audio agrees with MSS at 0.56. Beyond the first few improvements, search driven by this score drifts.
- Next lever: a sharper perceptual metric. Train the audio encoder directly on mutant pairs to predict MSS ordering (metric learning), or render-in-the-loop with MSS itself. Do not expect better predictor-only search from more of the same data.
