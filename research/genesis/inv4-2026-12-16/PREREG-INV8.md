# INV-8: RENAT's own forward model (a learned dynamics surrogate) in place of Table's verifier (pre-registered 12-16 21:55 KST)

INV-6R showed that Table's linearisation forward model helps on the strict 30 but not on unseen combinations. It was
fitted on only 6,000 warm-up random compositions. INV-8 internalises the simulator: an MLP trained on RENAT's own
experience predicts the measured categories of a composition before it is simulated.

## Model
- **Input:** the same composition features as `compose.features`.
- **Training data:** the INV-4 training rows (119,799 hindsight rows, exclusions already applied, 6 category heads)
  plus 20,000 fresh random simulations (seed 808) for a validity head.
  - The test combinations of the INV-7 unseen set and the strict 30 are already excluded from the INV-4 rows. Rows of
    the 20 k validity set that land on them are dropped.
- **Size:** 2 × 256 hidden units. Trained once (seed 0) at about 2 epochs' cost.

## Test (the same protocol as INV-6R)
- **Arms:** INV4, INV6 (Table's forward model, same warm-up) and **INV8** (own forward model), with pool 500 and
  budget 100.
- **Sets:**
  - strict 30: model seeds 0/1/2 × 3 search seeds;
  - unseen 8: × 5 search seeds.
- **Primary criteria:**
  1. **Unseen 8:** INV8 > INV4, pooled sign test p < 0.05.
  2. **Strict 30:** INV8 not worse than INV6, i.e. a sign test does not show INV6 > INV8 at p < 0.05.
- **Reported:** the forward model's held-out per-key accuracy on unseen-8 compositions sampled from the simulator
  (diagnostic only; not used for selection).
