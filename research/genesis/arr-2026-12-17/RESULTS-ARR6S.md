# RESULTS: ARR-6S, more licence-clean data at ARR-4 size (local PC GTX 1660, 12-18 07:19–07:57 KST)

**Verdict: MET (primary 1 and 2, on the mean and on 3 of 3 seeds).** Prereg: PREREG-ARR6.md (final, committed
before any ARR-6 number). PC runner job 9-4002, FP32. Same model size as ARR-4 (486,569 params). Same rhythm
centres as ARR-4 (run4) and the same primary eval songs as ARR-1 (val/test/OOD 405/359/286 by name).

**Data:**
- arr6.npz holds 33,764 licence-clean PDMX songs (license_conflict == False), all meters, 1.97 M bars.
- train 27,451 (3.9× ARR-1's 7,088, which are all included); 2,006 songs dropped to `trainleak` by the dedup-group guard.
- 4/4 parity check: 50 of 50 songs byte-identical to arr1.npz.
- Meter mix: 4/4 only 12,020, one other meter 9,390, mixed 12,354 songs.

| seed | test bits | OOD bits | gap lag 4 | gap lag 8 | copy | val-selected epoch |
|---|---|---|---|---|---|---|
| 101 | 2.8601 | 2.4478 | −0.0254 | −0.0096 | 0.0024 | 17 |
| 102 | 2.8655 | 2.4384 | −0.0305 | 0.0011 | 0.0012 | 24 |
| 103 | 2.8604 | 2.4467 | −0.0296 | −0.0067 | 0.0018 | 19 |
| **mean** | **2.8620** | **2.4443** | −0.0285 | −0.0051 | 0.0018 | |
| ARR-4 (reference) | 3.087 | 2.657 | | | | |
| ARR-5, 15× capacity on ARR-1 data (F-054) | 3.123 | 2.667 | | | | |

**Criteria:**
- Primary 1: test ≤ 3.025 and OOD ≤ 2.604. Mean 2.862 / 2.444, which is **−7.3% / −8.0% vs ARR-4**; 3 of 3 seeds pass.
- Primary 2: |gap| ≤ 0.0417 / 0.0229 and copy ≤ 5%; 3 of 3 seeds pass.

**Secondary (all-meter test/OOD from the ARR-6 split, no criterion):** about 2.708 / 2.080.

**Mixed effects (strategy D, 12-18 08:24):** ARR-6S changed three things at once: data 3.9×, epoch cap 6 → 30, and validation-selected epoch. The −7.3% / −8.0% cannot be attributed to data alone. The ARR-6C control (PREREG-ARR6C.md, ARR-6S recipe on ARR-1 data, running on the PC) separates the data effect from the recipe effect.

**ARR-6C result (12-18 08:45):** data effect −6.0% / −6.6% (3/3 seeds), recipe effect −1.3% / −1.5%; see RESULTS-ARR6C.md.

**Reading:** this is consistent with F-054's diagnosis. On the same eval songs, the same model size gets better with 3.9× more licence-clean data, while 15× more capacity on the old data got worse.

**Not done (needs the user's approval):** ARR-6L (ARR-5 size) needs a T4. Uploading arr6.npz to the private Kaggle dataset ronarkim/renat-pdmx-arr6 is waiting for approval.

**Disclosure:**
- The subagent that ran the extraction and the PC job was stopped after the job had started (subagent limit of 2). The PC job ran to completion unaffected; scoring was done by the main session from `D:\renat-models\arr\run6s\seed*/arr6s.json`.
- The extraction ran in the sandbox during the end of E1's final evaluation. Only E1's deterministic arms were still running then, so its results are unaffected.
