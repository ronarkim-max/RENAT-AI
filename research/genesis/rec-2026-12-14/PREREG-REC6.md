# REC-6 prereg: long-path (modulator → map_range → to_audio → target) voice goals; does depth/recursion pay? (12-15 08:20)
- Test only: frozen REC-5c models (T1, T3, T8, F8, LOCAL). New works 16700–17199; hidden edits **only on modulator sources (m\*)**. The goal is a change in the voice's (solo) movement or brightness. The path from modulator to voice parameter is 3–5 hops.
- The training data (rec5-all) includes modulator edits, so there is no distribution shift (sharing the same training is intentional).
- Verdict:
  - **Depth needed:** T8 or T3 > T1, McNemar p < 0.05.
  - **Topology:** T8 > LOCAL, p < 0.05.
  - **Recursion efficiency:** T8 ≥ F8.
