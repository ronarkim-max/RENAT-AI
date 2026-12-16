# VIS-INV-2 results (12-16 23:31 KST): not met. Direction favours real law knowledge; not significant

Prereg: `PREREG-VINV2.md` (22:08). Code: `scripts/vis/vinv2.py`, `var/vis/run2.sh`. Data: `bench2.json`,
`bench2-summary.json`, `tests2.json`.

- **Deviation (stated):** the first run used 2 threads per process and was about 10× slower from oversubscription. It
  was restarted at 1 thread with progress logs. Design, data and steps are unchanged.
- **Test wishes:** 27 realisable visual combinations with regularity = irregular. 2 search seeds, budget 100,
  training seeds 0/1/2.

| arm | exact (seeds 0/1/2, of 54 each) | total of 162 | share of proposals that are measured irregular |
|---|---|---|---|
| JOINT-real (law knows "irregular") | 17 / 23 / 19 | **59** | 1.0% / 1.4% / 1.7% |
| JOINT-shuf (law labels permuted) | 15 / 16 / 17 | 48 | 0.8% / 1.0% / 0.9% |
| VIS-only (token never trained) | 11 / 21 / 15 | 47 | 0.7% / 1.1% / 1.1% |

- **Pooled sign tests:** real > shuf 33:22 (p = 0.18); real > vis-only 35:23 (p = 0.15); shuf vs vis-only 22:21.
- **Primary: not met.** The direction is consistent: real ≥ shuf and real ≥ vis-only in every seed except vis-only
  seed 1, and real has the highest hit rate in every seed. It is not significant.
- **Reading:**
  - Even the best arm aims at "irregular" in only about 1.4% of its proposals. Most successes come from the other five
    keys plus chance irregularity.
  - A linear shared token encoder passes, at most, a weak trace of what "irregular" means across media.
  - This matches the relational-bottleneck literature: a shared *symbol* is not a shared *relation*.
- **Next (absorption map):** make the relation itself the shared object.
  - (a) An Abstractor/relational-bottleneck trunk in which each medium's measurements are turned into relation values
    (comparisons between the parts' own measured descriptors), not tokens.
  - (b) LABC-style training that contrasts relational structure across media.
  - Then repeat this exact protocol.
