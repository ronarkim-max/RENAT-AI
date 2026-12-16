# INV-10: library learning — solved compositions become new parts (pre-registered 12-17 00:00 KST)

INV-5, 7, 8 and 9 do not reach unseen combinations. The DreamCoder/LILO answer is to grow the *vocabulary*: abstractions
from solved problems become primitives, so an unseen combination becomes a two-step composition of known pieces.
Composed laws here are themselves two-state laws, so they can serve as parts.

## Library
- **lib-curated:** from the INV-4 training rows (strict, locked and eval combinations already excluded), up to 3
  compositions per distinct measured combination, chosen at random (seed 10). Each is re-simulated and its descriptor
  measured; invalid ones are dropped.
- **lib-random (control):** the same number of random valid compositions (seed 11), not chosen by combination
  coverage. It separates "more parts" from "curated abstractions".
- **Parts:** the 1,061 base parts plus the library.

## Proposer (zero-shot over new parts; no retraining)
- The INV-4 networks (seeds 0/1/2). New parts get a zero ID embedding, so they are represented only through their
  measured descriptor (the network's descriptor path).

## Test (budget 100)
- unseen 8 × 5 search seeds × 3 models; strict 30 × 3 × 3.
- **Primary:** INV4-libcurated > INV4-base on unseen 8, pooled sign test p < 0.05.
- **Secondary:** lib-curated vs lib-random; and the strict set.
