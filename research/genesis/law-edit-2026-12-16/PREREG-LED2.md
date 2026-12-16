# LED-2: learn which structural edit fixes which observed failure, from the system's own experience (pre-registered 12-16 16:32 KST)

## Motivation (LED-1)
- Choosing *where* to edit helped little (14.7% vs 12.6%, n.s.). The content of every edit was random.
- The real failures have structural causes: no path from u to the output, a settling state, an output that copies u.
- LED-2 gives the repair a vocabulary of **structural edit operators**, and learns from hindsight which operator, in
  which slot, improves which observation. Nothing is hand-mapped from failure to fix.

## Edit operators (generic tree edits on the bounded law grammar)
- **ins_u:** replace a random leaf in a slot with `u`, or with (op2 leaf u).
- **couple:** replace a random leaf of f_i's inner expression with `var_j` (j ≠ i), or combine it with var_j.
- **neg:** wrap a random sub-expression in `neg`.
- **state_out:** set the output to `var_k`, or (op2 var_k var_j).
- **resub:** a random sub-expression (the repair.py edit).
- **gains:** A or c of f_i.
- **scale.**
- Slots: f_0..f_2 inner and out, as applicable.

## Experience (training data, synthetic only)
- Random laws from `invent.random_law`, kept **whether or not the oracle accepts them**. Most fail, as real model
  proposals do.
- Each law gets a target category family drawn from the accepted-law distribution.
- For each, about 24 random (operator, slot) edits are executed. Label: did the edit strictly improve
  (oracle stage, category match)?
- Policy: an MLP over [observation features of LED-1, one-hot operator, one-hot slot] → P(improve). Trained with
  binary cross-entropy. At repair time, the candidate (operator, slot) is sampled in proportion to P(improve).
- Skeleton-hash split as in LED-1.

## Test (same as LED-1: the 313 real T3 first attempts, 2 seeds, tries = 20, at most 3 steps)
- **Arms:**
  - RAND: repair.py prior.
  - OPS-uniform: the new operators chosen uniformly. This separates "a better vocabulary" from "learned choice".
  - LED2: learned choice.
  - LED2-shuf: learned choice from another episode's observation.
- **Primary:** full success (accepted + 6/6 categories).
  - LED2 > RAND, p < 0.01 (paired sign test).
  - LED2 > OPS-uniform, p < 0.01.
  - LED2 > LED2-shuf, p < 0.01.
  - Diversity guard as in LED-1.
- **Reported:** acceptance per initial failure stage, and the operators the policy prefers per stage. Whether these
  match the causes (u-path, settling, copying) is checked as a description, not a criterion.
