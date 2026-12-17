# PREREG DRAFT: ARR-6, more licence-clean data instead of more capacity (draft 12-17 ~21:10 KST, not final)

Status: **draft.** No ARR-6 feature file has been built at full size and no ARR-6 model has been trained. The main
session fixes the open choices (marked ☐) and renames this file to `PREREG-ARR6.md` before any ARR-6 number exists.

**Question.** F-054 / RESULTS-ARR5: a 15× larger GRU (7.18 M) on the 8,138-song ARR-1 set overfit (val minimum at
epoch 4–5) and was worse than ARR-4 (test 3.1227 vs 3.087 bits). Does about 4× more licence-clean training data
(all time signatures, no 24k cap) beat ARR-4 and ARR-5 on the **same** test and OOD songs?

## Data (measured 12-17 from the sandbox copy of PDMX.csv, metadata only, plus a 200-song MIDI smoke)
- PDMX (Zenodo 15571083 v9, CC BY 4.0; scores PD/CC-0 per MuseScore metadata). **Only rows with
  `license_conflict == False`** (222,856 of 254,077). This rule is not relaxed by any option.
- CSV metadata has no time signature, so meter counts come from the 200-song MIDI smoke (estimates, ±7 pts).

| filter (licence-clean only) | songs listed | expected after MIDI checks |
|---|---|---|
| ARR-1 as run: ≥ 2 tracks, ≥ 16 bars, 24k cap, **4/4 only** | 25,248 | 8,138 (measured, ARR-1) |
| ARR-6: ≥ 2 tracks, ≥ 16 bars, **all meters, no cap** | 36,300 | ≈ 32,300 (89% kept in smoke: 178/200) |
| of which train / val / test / OOD (folk) | 31,618 / 1,781 / 1,653 / 1,248 | |
| minus train songs sharing a PDMX dedup group with val/test/OOD | −2,278 listed | train ≈ 26,100 (≈ 3.7× ARR-1's 7,088) |
| relaxing to ≥ 1 track (piano/solo scores) | +170,270 listed | ≈ +12,800 (7.5% have ≥ 2 pitched MIDI tracks) |

- Smoke meter mix (178 kept songs): 4/4-only 67, single other meter 49 (3/4 18, 6/8 13, 2/2 9, 2/4 5, …), mixed
  meters 53 (mostly pickup/irregular measures exported as 1/4, 1/8, … events). ARR-1's 4/4 rule is what cut 68%.
- ≥ 32 bars instead of ≥ 16 would leave 25,812 listed; not proposed (shorter songs still give ≥ 16 bars of context).
- ☐ The ≥ 1-track relaxation is **not** in the primary set: it is mostly 2-staff piano, a different texture
  distribution. Candidate for ARR-6b only.

## Features — `scripts/arr/feats6.py`
- Same roles, track filter, density/polyphony/register buckets, 16-step mask and 128-bar cap as ARR-1. Bars follow MIDI
  time-signature events. Per bar it also stores the meter id (16-entry fixed vocabulary), the bar length, a partial-bar
  flag and an absolute 16th-note mask `Mq`.
- **4/4 parity (measured):** 50/50 random ARR-1 songs give byte-identical F and M to arr1.npz. In the 200-song smoke,
  67/67 songs ARR-1 accepts are identical, and no pure-4/4 song is accepted by feats6 but rejected by ARR-1.
- Split: ARR-1's path hash (90/5/5) and the whole folk genre as OOD. **So every ARR-1 test/OOD song is also an ARR-6
  test/OOD song, with identical features.**
- Leakage guard (new): a train song in the same PDMX dedup group (`best_unique_arrangement`) as any val/test/OOD song
  goes to split `trainleak`, which arr_train.py ignores. (`best_path` groups are too coarse: one group has 934 songs.)
  ARR-1…5 had no guard, so this makes ARR-6 slightly harder, not easier.

## Model sizes (everything else as ARR-4 / ARR-5: objective variant 4, validation-fitted τ, sampler, T3 procedure)
- **ARR-6S:** ARR-4 size (E 48, H 192, 1 layer, ≈ 0.48 M).
- **ARR-6L:** ARR-5 size (E 96, H 768, 2 layers, dropout 0.1, ≈ 7.2 M).
- Up to 30 epochs; keep the epoch with the lowest validation bits (ARR-1 val songs, see below). Seeds 101–103
  training, 1001–1005 sampling. Float32, TF32 off. Self-deadline + checkpoint resume as ARR-5.
- ☐ No meter input in the primary runs, so the effect is data only. Meter conditioning (meter id embedding added to
  the position features) is a secondary variant, ARR-6M.

## Comparability (needs a small arr_train.py change before the run — not done in this draft)
- Bits are only comparable with the same tokenisation. ARR-6 must use **ARR-1's rhythm centres**: the same k-means
  code and seed on arr1.npz's train split (saved as `rhythm_centers.npy` by ARR-4/5 runs), with V fixed at 3,361
  (5·3·7·32 + 1). New option needed: `centers=<file>`.
- **Primary eval set = ARR-1's test (359) and OOD (286) songs by name**, plus ARR-1 val (405) for epoch and τ selection.
  New option needed: `eval_names=<arr1.npz>`. The full ARR-6 test/OOD (all meters) is reported as secondary.
- T3 real self-similarity must still reproduce 0.1153 / 0.0707 on the ARR-1 test songs.

## Primary (mean over 3 seeds AND ≥ 2 of 3 seeds individually; vs ARR-4 3.087 / 2.657)
1. **ARR-6S or ARR-6L:** test bits ≤ **3.025** AND OOD bits ≤ **2.604** (≥ 2% below ARR-4; the same bar as ARR-5).
2. ARR-4's T3 criteria still hold for that model: |sampled − real selfsim| ≤ 0.0417 (lag 4) and ≤ 0.0229 (lag 8);
   verbatim 8-bar copy rate ≤ 5% against the **ARR-6** train set.
- Read-out: 6S passes and 6L does not → data was the bottleneck at the small size. 6L passes and beats 6S by ≥ 1% →
  data unlocks capacity. Neither → more PDMX data is not the lever; record as a failure.
- Also reported: validation curves, selected epoch, τ, secondary all-meter test/OOD bits, per-meter bits, wall-clock,
  `kaggle quota` hours used.

## Compute and upload (upload is for the main session; nothing was uploaded by this draft)
- Feature extraction is cheap. Smoke: 200 songs took 5.5 s user CPU in the sandbox (≈ 28 ms/song, nice 19, with E1
  running; wall ≈ 42–78 ms/song).
  - Projection for 36,300 songs: ≈ 0.3–0.5 CPU-h, i.e. ≈ 5–10 min on Kaggle's 4 CPU cores (×2 margin: < 20 min).
  - The ≥ 1-track list (206,570) is ≈ 1–1.5 CPU-h.
- ☐ **Option A (recommended): extract outside Kaggle, upload derived features only.**
  - Where: sandbox after E1 ends, or nice 19 with 1 worker.
  - What: `arr6.npz`, F/M/Mq/meter/barq/partial/lens/split/names/genre/leak; estimated 18–22 MB from the smoke's
    0.59 KB per song.
  - How: a private Kaggle dataset `renat-pdmx-arr6`, as for `renat-pdmx-arr1`.
- **Option B: extract on Kaggle CPU.** Upload a tar of only the 36,300 licence-clean MIDI files.
  - Size: 724.5 MB raw; ≈ 60–100 MB gzip (estimated from the full mid.tar.gz, 214 MB for 254k files).
  - Also upload `list.tsv` (from `feats6.py list`), feats.py and feats6.py.
  - It needs `mido` in the kernel image (☐ check offline availability).
- Both options: a private dataset, a CC BY 4.0 attribution line for PDMX in the dataset description, no
  licence-conflict rows, no tokens or non-PDMX data. Record sha256 of the uploaded file(s) in RESULTS-ARR6.

## Commands
```
python scripts/arr/feats6.py list PDMX.csv list.tsv              # 36,300 rows, deterministic
python scripts/arr/feats6.py extract list.tsv <pdmx_root> chunks/ workers=4 chunk=2000 deadline_s=<s>   # resumable
python scripts/arr/feats6.py merge chunks/ arr6.npz               # leak rows -> split "trainleak"
python scripts/arr/feats6.py parity arr1.npz <pdmx_root> n=50     # must print 50/50 before the run
```
