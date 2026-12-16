# CREATE-3 (draft, 12-16 15:05 KST): form is searched and illuminated, not fixed per seed and not maximised on one objective

## Problem as measured
- In CREATE-2, a single objective (neighbour contrast + 0.5·coherence) chose "contrast" for all 6 pieces.
- The stopgap (`form = forms[seed % 3]`) hands the decision back to the agent, which the user rejected as a stopgap.

## Method (absorbed: MAP-Elites / AURORA-style learned behaviour spaces; sound Innovation Engines, arXiv 2606.09780 and
2512.02783)
- **Behaviour of a form, measured on the rendered piece rather than chosen from names:**
  - the trajectory of the 4 (later 6–8) section embeddings in RENAT's own sensory space (m2 AudEnc);
  - summarised by unsupervised descriptors learned over many candidate trajectories (PCA of the trajectory shape:
    where the peak is, how many returns, total path length).
- **Archive:** a grid over the first two learned descriptors. Each cell keeps the best candidate by RENAT's own technical
  critique (no defects) plus coherence.
  - Audiobox and JTFS are attached as observations only. They never decide a cell.
- **Choice per piece:** the piece's concept or intent text (written by the user or by RENAT) picks a region of the
  archive, through phrases mapped to descriptor directions (for example "돌아온다" → returns). This mapping is logged as
  an agent rule until RENAT learns it from listener answers.

## Tests
- **Description:** number of distinct occupied cells and form-trajectory diversity over 6 pieces vs CREATE-2 (1 form)
  and the seed%3 stopgap (3 forms). This is reported, not used as aesthetic evidence.
- **Aesthetic verdict:** only from the user's blind listening (CREATE-3 vs CREATE-2, loudness-matched pairs).
- **Precondition:** the CREATE-1/2 listening databases are still empty. CREATE-3 pieces are made, but no aesthetic claim
  is made until answers exist.

## Fixed before running (12-16 16:08)
- **Code:** `scripts/create/form_qd.py` and `scripts/create/piece3.py`, seeds 22–27 (new), output `var/create/r22`–`r27`.
- **Material, roles and the technical frame are as in CREATE-2.** The frame now accepts 3–6 sections
  (`piece.py`: `range(4)` became `range(len(bounds) - 1)`; with 4 sections the behaviour is identical).
- **Form:**
  - 3,000 random candidate forms per piece.
  - Trajectory features: energy, distance from centre and neighbour novelty, each resampled to 16 time points, plus
    end-to-start return and section count.
  - A shared 2-D PCA plane over all six pieces' candidates; a 6×6 grid; best coherence + 0.5·contrast per cell.
  - Piece 1 takes its best cell. Each later piece takes the cell of its own archive farthest from the cells already
    taken (an agent rule, logged).
- **Reported (description, not aesthetic evidence):**
  - section counts and boundaries;
  - the number of distinct cells;
  - pairwise distance of the six chosen forms in the plane, against CREATE-2 (one form) and the seed%3 stopgap
    (three forms);
  - technical critique findings.
- **Aesthetic verdict:** only from blind listening, CREATE-3 vs CREATE-2. A listening page is published when the
  pieces exist.
