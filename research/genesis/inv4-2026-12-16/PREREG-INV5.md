# INV-5: conditioning on what was executed. Learned refinement from an observed near-miss (pre-registered 12-16 19:14 KST)

## Motivation
- INV-4 proposes from the wish alone. Inside a wish it never looks at what its own earlier proposals actually did.
- CrossBeam/LambdaBeam showed the value of conditioning on executed partial results. Here: given a tried composition
  c₁ and its **measured** categories m₁, propose c₂ that moves m₁ toward the wish t.

## Training (no new simulation; the same replay-audited experience as INV-4, the same exclusions)
- **Pairs (c₁, m₁) → (c₂, m₂)** among experience rows whose compositions differ in exactly one or two of the six
  choices (first part/side, second part/side, output rule, time scale), with m₁ ≠ m₂.
- The network learns p(c₂ | wish = m₂, c₁, m₁).
- Pair targets m₂ come only from training combinations, as for INV-4.
- **Network:** INV-4's architecture plus an encoder of (c₁ embedding, m₁ one-hot, m₂ − m₁ difference). It is
  initialised from INV-4's weights.

## Search (same budget of 100 simulations)
- **INV4:** as before.
- **INV5:** the first 30 simulations are INV-4's top proposals. Then rounds of 10: refine from the best-matching tried
  composition (c₁, m₁), take the refinement network's top unseen proposals, simulate, update the best.
- **INV5-shuf:** as INV5, but the refinement network receives the measured categories of a *different* tried
  composition. Controls for "the observation is used".
- **Targets:** the same strict 30.

## Criteria
- **Primary:** INV5 > INV4 on exact, paired over the 30 wishes. Sign test p < 0.05, **or** at least +4 exact with no
  wish lost. Also INV5 > INV5-shuf, p < 0.05.
- **Reported:** time per wish; exact hits against mutation-4000; refinement-step success rate (the share of
  refinement rounds that improve the best match).
