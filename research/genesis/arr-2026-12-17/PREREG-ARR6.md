# PREREG: ARR-6, more licence-clean data instead of more capacity (draft 12-17 ~21:10 KST, fixed 12-17 ~21:40 KST)

Status: **final, before any ARR-6 number.** No ARR-6 feature file has been built at full size and no ARR-6 model has been
trained. Every open choice of the draft is resolved below, in favour of comparability with ARR-4/5 (same rhythm centres,
same eval songs, same criteria as ARR-5).

**Question.** F-054 / RESULTS-ARR5: a 15× larger GRU (7.18 M) on the 8,138-song ARR-1 set overfit (val minimum at
epoch 4–5) and was worse than ARR-4 (test 3.1227 vs 3.087 bits). Does about 4× more licence-clean training data
(all time signatures, no 24k cap) beat ARR-4 and ARR-5 on the **same** test and OOD songs?

## Data (measured 12-17 from the sandbox copy of PDMX.csv, metadata only, plus a 200-song MIDI smoke)
- PDMX (Zenodo 15571083 v9, CC BY 4.0; scores PD/CC-0 per MuseScore metadata). **Only rows with
  `license_conflict == False`** (222,856 of 254,077). This rule is not relaxed.
- CSV metadata has no time signature, so meter counts come from the 200-song MIDI smoke (estimates, ±7 pts).

| filter (licence-clean only) | songs listed | expected after MIDI checks |
|---|---|---|
| ARR-1 as run: ≥ 2 tracks, ≥ 16 bars, 24k cap, **4/4 only** | 25,248 | 8,138 (measured, ARR-1) |
| **ARR-6 primary: ≥ 2 tracks, ≥ 16 bars, all meters, no cap** | 36,300 | ≈ 32,300 (89% kept in smoke: 178/200) |
| of which train / val / test / OOD (folk) | 31,618 / 1,781 / 1,653 / 1,248 | |
| minus train songs sharing a PDMX dedup group with val/test/OOD | −2,278 listed | train ≈ 26,100 (≈ 3.7× ARR-1's 7,088) |

- Smoke meter mix (178 kept songs): 4/4-only 67, single other meter 49 (3/4 18, 6/8 13, 2/2 9, 2/4 5, …), mixed
  meters 53 (mostly pickup/irregular measures exported as 1/4, 1/8, … events).
- **Decided:** the ≥ 1-track relaxation (+170,270 listed, mostly 2-staff piano) is **not** part of ARR-6. It would be a
  separate ARR-6b with its own prereg.
- ≥ 32 bars is not used (≥ 16 as ARR-1).

## Features — `scripts/arr/feats6.py`
- Same roles, track filter, density/polyphony/register buckets, 16-step mask and 128-bar cap as ARR-1. Bars follow MIDI
  time-signature events. Per bar it also stores meter id, bar length, partial flag and an absolute 16th mask `Mq`
  (stored, **not used** by the primary runs).
- **4/4 parity (measured in the draft):** 50/50 random ARR-1 songs give byte-identical F and M to arr1.npz; 67/67 in
  the 200-song smoke.
- Split: ARR-1's path hash (90/5/5) and the whole folk genre as OOD, so every ARR-1 val/test/OOD song is also an
  ARR-6 val/test/OOD song.
- Leakage guard: a train song in the same PDMX dedup group (`best_unique_arrangement`) as any val/test/OOD song goes to
  split `trainleak`, which arr_train.py ignores (only train/val/test/ood are read).

## Model sizes (everything else as ARR-5: objective variant 4, no BCE, validation-fitted τ, sampler, T3 procedure)
- **ARR-6S:** ARR-4 size (E 48, H 192, 1 layer, ≈ 0.48 M).
- **ARR-6L:** ARR-5 size (E 96, H 768, 2 layers, dropout 0.1, ≈ 7.2 M; cap 20 M asserted).
- Both: up to 30 epochs, keep the epoch with the lowest validation bits on **ARR-1's val songs** (no test/OOD number
  used). Training seeds 101, 102, 103; test sampling seeds 1001–1005. Float32, TF32 off.
- **Decided:** no meter input in the primary runs, so the effect is data only. Meter conditioning (ARR-6M) is not part
  of this prereg.

## Comparability (implemented in `scripts/pc/arr_train.py`, defaults unchanged)
- `centers=<rhythm_centers.npy>`: ARR-1's rhythm centres, i.e. the `rhythm_centers.npy` saved by the ARR-4 PC run
  (`D:\renat-models\arr\run4`), which is the k-means of arr1.npz's train split. k-means iterations are skipped; V is
  fixed to ARR-1's 3,360. If an ARR-6 song produces token 3,360 (the single highest bucket combination, absent from
  ARR-1), V becomes 3,361 and this is recorded in the json `vocab`; it is not a reason to stop.
- `eval_names=arr1.npz`: **primary val/test/OOD = ARR-1's 405 / 359 / 286 songs, matched by name.** The run asserts
  that all are found and that none is in the ARR-6 train split.
- Secondary (reported, no criterion): the full ARR-6 test and OOD splits (all meters), json `secondary_all`.
- Option check on the PC before any ARR-6 run: with arr1.npz itself, `centers=` + `eval_names=` must give the same vocab
  and the same test/OOD bits as the default run (see RESULTS-ARR6).
- T3 real self-similarity must reproduce 0.1153 (lag 4) / 0.0707 (lag 8) on the ARR-1 test songs.

## Primary (same criteria as ARR-5; mean over 3 seeds AND ≥ 2 of 3 seeds individually; vs ARR-4 3.087 / 2.657)
1. **ARR-6S or ARR-6L:** test bits ≤ **3.025** AND OOD bits ≤ **2.604** (≥ 2% below ARR-4).
2. ARR-4's T3 criteria for that model: |sampled − real selfsim| ≤ 0.0417 (lag 4) and ≤ 0.0229 (lag 8), mean over the 5
   sampling seeds; verbatim 8-bar copy rate ≤ 5% against the ARR-6 train split.
- Read-out: 6S passes and 6L does not → data was the bottleneck at the small size. 6L passes and beats 6S by ≥ 1% on
  test → data unlocks capacity. Neither → more PDMX data is not the lever; recorded as a failure.
- Also reported: validation curves, selected epoch, τ, secondary all-meter bits, wall-clock, T4 hours used, sha256 of
  the dataset files. (Per-meter bits are not pre-registered; if computed later they are post hoc.)

## Checks before the real run (in order; any failure stops ARR-6 until fixed)
1. PC regression after the code change: default `variant=4` reproduces ARR-4 (test 3.0872, OOD 2.6566 ± 0.005).
2. PC option check with arr1.npz (above).
3. After extraction: `feats6.py parity arr1.npz <pdmx_root> n=50` prints 50/50; merge prints the split counts.
4. Kaggle smoke kernel `ronarkim/renat-arr6-smoke` (48 songs, 2 epochs, both sizes) finishes on T4.

Done 12-17 21:15–21:19 KST (PC, GTX 1660 SUPER, arr_train.py sha256 b8c628f3…):
- Check 1, job 9-3001: test 3.0872, OOD 2.6566, τ 0.9, val curve 3.4638 … 2.9008. Identical to ARR-4.
- Check 2, job 9-3002 (`centers=D:\renat-models\arr\run4\rhythm_centers.npy eval_names=arr1.npz`): eval 405/359/286
  found; vocab 3,360. Every json field equals job 9-3001 except the new fields (centers, eval_names, secondary_all)
  and seconds, including val curve, τ, test/OOD bits and T3 (real selfsim 0.1153 / 0.0707).

## Extraction: where it runs is a user decision (nothing extracted or uploaded yet)
Extraction is cheap: smoke 200 songs ≈ 28 ms/song CPU, so 36,300 songs ≈ 0.3–0.5 CPU-h (estimate). Output: derived
features only, `arr6.npz` ≈ 18–22 MB (estimate). One of:
- **(a) PC:** needs `scripts/arr/feats6.py` added to the PC runner allowlist. That changes runner.ps1, which only the user
  approves; the PC also needs the licence-clean PDMX MIDI files and `list.tsv`.
- **(b) Sandbox after E1 ends:** no approval change; the PDMX copy is already here. Waits for E1.
- **(c) Kaggle CPU:** upload a tar of only the 36,300 licence-clean MIDI files (724.5 MB raw, ≈ 60–100 MB gzip,
  estimate) + `list.tsv` + feats.py/feats6.py to a private dataset. Needs `mido` importable offline in the Kaggle image
  (not checked; else a pinned wheel in the dataset).
Recommended: (b), or (a) if the user wants it sooner.

## Kaggle run (`scripts/kaggle/build_arr6.py`, built but not pushed)
- Kernels `ronarkim/renat-arr6s`, `ronarkim/renat-arr6l` (and `-smoke`): private, internet off, `NvidiaTeslaT4`, 1 card.
- Data: private dataset `ronarkim/renat-pdmx-arr6` = `arr6.npz` + `rhythm_centers.npy` + README with the PDMX CC BY 4.0
  attribution; plus the existing `ronarkim/renat-pdmx-arr1` for `eval_names`. No licence-conflict rows, no tokens, no
  non-PDMX data. sha256 of each file recorded in RESULTS-ARR6.
- ENV log: python/torch/cuda/GPU, precision FP32 (TF32 off), T4 cards visible/used, used hours at the end.
- Self-deadline 30 min before the 12 h session; a seed that does not fit is skipped and reported. No cross-session
  resume: /kaggle/working is fresh each session, so a stopped seed is rerun from scratch only by a new decision.
- Budget (estimate from ARR-5's ≈ 800 s/seed at 7.2 M on 7k songs, × ≈ 3.7 data): 6L ≈ 3 × 50 min ≈ 2.5 h, 6S ≈ 1 h;
  ≈ 4 h of the T4 weekly quota (29.11 h left at 12-17 21:00, shared with Codex). Check `kaggle quota` before pushing.

## Commands
```
python scripts/arr/feats6.py list PDMX.csv list.tsv              # 36,300 rows, deterministic
python scripts/arr/feats6.py extract list.tsv <pdmx_root> chunks/ workers=4 chunk=2000 deadline_s=<s>   # resumable
python scripts/arr/feats6.py merge chunks/ arr6.npz               # leak rows -> split "trainleak"
python scripts/arr/feats6.py parity arr1.npz <pdmx_root> n=50     # must print 50/50 before the run
python scripts/kaggle/build_arr6.py <out_dir> smoke|s|l            # kernel files only; push is a separate step
```

## ARR-6L launch (12-18 08:30, user approval 08:13)
- Private dataset ronarkim/renat-pdmx-arr6 uploaded:
  - arr6.npz, sha256 fda79055…2fba, 33,764 licence-clean songs; token/PII scan 0;
  - rhythm_centers.npy, sha256 e0f86fa8…bc9b, ARR-4 run4;
  - README with the PDMX CC BY 4.0 attribution.
- Kaggle smoke (renat-arr6-smoke) passed: FP32, 1 of 2 T4s, eval_names 405/359/286 matched, centres loaded.
- ARR-6L full pushed as renat-arr6l, in its own Kaggle session, separate from INT-S. Estimated 3 h.
- Quota before launch: 21.66 h remaining. INT-S needs ≤ 11.5 h and ARR-6L about 3 h.
