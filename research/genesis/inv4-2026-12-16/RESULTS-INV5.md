# INV-5 results (12-16 19:25 KST): refinement from an observed near-miss does not help; **rejected**

- **Refiner:** 667 k parameters, trained on 400 k pairs (559 s), the same audited data and exclusions.
- **Strict 30, budget 100:**

| Arm | exact | mean match | s per wish |
|---|---|---|---|
| INV4 | 14 | 0.906 | 0.41 |
| INV5 (INV4's first 30, then refinement rounds of 10) | 14 | 0.906 | 0.56 |
| INV5-shuf | 16 | 0.917 | 0.62 |

- INV5 vs INV4: 4 vs 4. INV5 vs INV5-shuf: 0 vs 2. **Rejected.**
- Only 6 of 137 refinement rounds improved the best match.
- **Why (measured, not guessed):** the refiner's training pairs are siblings that share a parent and have different
  behaviour, so its "moves" are as good as random. Conditioning on the wrong observation did no worse.
  - Learning *directional* change needs pairs chosen for moving toward a target. Training is not given that signal
    here.
  - CrossBeam gets it by training on-policy from its own successful searches, which is what this test lacked.
- **Not pursued further:** another refinement network with the same off-policy data.
- **Next:** test the fusion that is available now: INV-4 as proposer, the Table session's execution-aware forward
  model as verifier (INV-6). On-policy refinement data stays a later option.
