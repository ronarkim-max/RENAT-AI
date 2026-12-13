# S-CAUSAL results (12-13 18:10, approved 17:24, PC 4130–4139)

12 items (effectively about 4 independent questions; small sample). Measure: percentile of the chosen edit within the actual effect distribution (random ≈ 0.5); top10 = chose an edit in the top 10%.

| Model | graph (infer from structure) | map (measured effects supplied) | map − graph |
|---|---|---|---|
| 4B | 0.562 (top10 0.33) | **0.831 (0.75)** | +0.27 |
| 9B | **0.841 (0.75)** | 0.851 (0.75) | +0.01 |

- Interpretation, using the categories fixed in advance:
  - **4B: the bottleneck is causal inference itself.** With a measured causal map, the 4B reaches 9B level (0.83).
  - **9B: infers cause from structure at 0.84**, so neural capability (9B − 4B = +0.28) fills the gap.
- Connection:
  - The same knowledge that WM-1 put into the map, and WM-2 is building into a cross-work world model, is exactly what the 4B lacks.
  - WM-3 tests putting it into the network itself, and DIST-T shows 9B outputs transfer into the 4B. Both are the internalization route.
