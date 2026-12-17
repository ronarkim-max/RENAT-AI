# RESULTS: ARR-5, scaling ARR-4 on Kaggle T4 (measured 12-17 18:03–18:45 KST, scored 20:30)

**Verdict: NOT MET (primary 1 failed; primary 2 met).** At this data size capacity is not the bottleneck.

**Run:** Kaggle kernel `ronarkim/renat-arr5` v2. Tesla T4, torch 2.11.0+cu130, float32.
- 7,180,452 parameters (E 96, H 768, 2 layers), 15× ARR-4.
- 3 training seeds × 5 sampling seeds. The kernel took 2,404 s in total, about 800 s per seed.

| seed | test bits | OOD bits | gap lag 4 | gap lag 8 | copy | val-selected epoch | τ |
|---|---|---|---|---|---|---|---|
| 101 | 3.1238 | 2.6773 | −0.0237 | 0.0174 | 0.0019 | 4 | 0.8 |
| 102 | 3.1211 | 2.6638 | −0.0173 | −0.0047 | 0.0017 | 4 | 0.9 |
| 103 | 3.1232 | 2.6594 | −0.0008 | 0.0092 | 0.0002 | 5 | 1.0 |
| **mean** | **3.1227** | **2.6668** | −0.0139 | 0.0073 | 0.0013 | | |

Criteria (PREREG-ARR5):
- **Primary 1:** needs ≤ 3.025 / 2.604. Measured mean 3.1227 / 2.6668, 0 of 3 seeds pass. This is **worse** than ARR-4
  (3.087 / 2.657). NOT MET.
- **Primary 2:** |gap| ≤ 0.0417 / 0.0229 and copy ≤ 5%. Met on the mean and on 3 of 3 seeds.

**Reading (interpretation, not a new test):**
- Validation bits bottom out at about 2.91 near epoch 4–5, then rise to about 3.1 by epoch 11. That is overfitting
  on 7,088 training songs.
- Test is worse than ARR-4 despite the val-selected epoch. Val-to-test transfer is weaker at this size.
- Next lever: more data, not more capacity. That means full PDMX across all time signatures (about 250k songs,
  licence-clean rows only), with feature extraction run on Kaggle. It needs a rights-clean upload plan.

**Infrastructure findings:**
- Kaggle pipeline: smoke v1 and full v1 failed on my builder bugs (PC entry point ran first; JSON `null` in the
  config). Both were fixed before any result.
- PC run: exit code 0xC0000409 at Windows teardown after all outputs were written (local smoke only).
- Self-deadline and resume checked on the PC with the small ARR-4 arch, all songs, 6 epochs. Job 9-2001 (deadline_s=22) printed "self-deadline reached before epoch 1", the json had `deadline_stop_before_epoch` 1, and ckpt.pt was written. Job 9-2002 failed on resume because the CPU RNG state was loaded onto CUDA; this is fixed with `.cpu()`. Job 9-2003 printed "resumed at epoch 1" and trained epochs 1–5; val_curve has 6 entries (3.464 to 2.901). On Kaggle a stopped seed cannot resume, because /kaggle/working is fresh each session and the wrapper deletes ckpt.pt.
