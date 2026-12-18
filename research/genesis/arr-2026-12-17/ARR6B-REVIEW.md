# ARR-6b pre-review: rights, quality, distribution, cost (12-18 12:10 KST; metadata only, PDMX.csv)

The question is whether to add licence-clean PDMX songs with **1 track** (≥ 16 bars) to ARR-6's ≥ 2-track set.

| | ARR-6 set (≥ 2 tracks) | 1-track candidates |
|---|---|---|
| songs listed (license_conflict == False, ≥ 16 bars, has MIDI) | 36,300 | **170,270** |
| licence | public domain 18,701 / CC0 17,599 | public domain 157,092 / CC0 13,178 |
| PDMX deduplicated subset | 31,860 (88%) | **37,450 (22%)**; 132,820 are duplicates |
| rated subset | 5,345 | 5,239 |
| genre (first tag) | classical 16,954, untagged 13,984, folk 1,239 | **untagged 140,025**, classical 20,234, folk 6,934 |
| has ≥ 2 pitched MIDI tracks (200-song smoke, 12-17) | 89% | **about 7.5%**, mostly 2-staff piano |

**Rights:** clean. Only public-domain or CC0 rows are used, as before, with the PDMX CC BY 4.0 attribution.

**Quality and distribution risks:**
1. 78% of the candidates are duplicates, so the dedup-group guard (`trainleak`) would drop most of them.
2. ARR's features need ≥ 2 pitched tracks, so only about 7.5% of the candidates are usable. That is about 12.8k songs before dedup, and only about 2.8k unique if the dedup rate holds (estimate).
3. Nearly all usable additions would be 2-staff piano, a distribution shift away from ensemble arrangement. It could hurt the multi-instrument role structure that ARR models.

**Expected effect (estimate):**
- The effective unique gain is roughly +3–13k songs, against the +20k that gave −6% in ARR-6S/6C.
- On the data-limited curve that suggests a small gain, likely below 2%, possibly offset by the shift toward piano.
- Extraction cost is small: about 0.1–0.2 CPU-h.

**Recommendation (for the design team; not run):**
- Do **not** run ARR-6b as specified. The rights are clean, but the usable unique data is small and skewed.
- Higher-value data options:
  - (a) PDMX `subset:rated_deduplicated` as a quality filter on the existing ARR-6 set: does less but cleaner data match ARR-6S? This is cheap, uses the PC, and needs no new data.
  - (b) Another licence-clean symbolic corpus. This needs a separate rights review and download approval.
- Run ART-1 (blind listening, ARR-6S vs ARR-4) before more ARR data work, because the bits gains have not yet been shown to be audible.
