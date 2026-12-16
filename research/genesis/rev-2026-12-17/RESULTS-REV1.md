# RESULTS — REV-1 (PREREG-REV1.md)

Pipeline: Demucs htdemucs (4.1, HF weights 955717e8.safetensors, sha256 d9fa1413…) + Basic Pitch 0.4.0 (bundled
ICASSP-2022 ONNX model), offline, PC GTX 1660 SUPER, rev-venv. Jobs 9-0013 (C5), 9-0014 (ACE).
Separation 3.5–5.4 s per 60–64 s piece on GPU; Basic Pitch about 0.7 s per stem.

Two engineering fixes were needed and are recorded (no extra download or install):
- The installed demucs `LocalRepo` scans only `.th`, so `rev_eval.load_local` builds `HTDemucs` from the HF sidecar
  json (class + kwargs, fraction-typed `segment`) and loads the safetensors with `strict=True`.
- resampy 0.4.2 imports `pkg_resources`, which rev-venv's setuptools no longer ships, so a local shim provides only
  `resource_filename` (jobs 9-0011/9-0012 failed on it; rerun as 9-0013/9-0014).

## A: calibration on CREATE-5 (ground truth known)

Ground truth: CREATE-5 seeds 41–46 regenerated deterministically into `var/create/c5gt`. Every `final.wav` is
**bit-identical** to `var/create/c5`, so `events.json` is the exact truth for the audio that was transcribed.

| piece | union note F1 (±50 ms, ±0.5 st) | pitch-class F1 | best stem per role (F1): ground / body / motion / air |
|---|---|---|---|
| s41 | 0.201 | 0.278 | bass .49 / other .03 / – .00 / – .00 |
| s42 | 0.215 | 0.330 | bass .06 / other .04 / other .26 / other .01 |
| s43 | 0.127 | 0.244 | bass .10 / other .09 / other .01 / other .13 |
| s44 | 0.095 | 0.237 | bass .06 / other .06 / other .07 / vocals .01 |
| s45 | 0.082 | 0.180 | bass .16 / vocals .03 / vocals .01 / drums .06 |
| s46 | 0.146 | 0.222 | bass .10 / vocals .04 / other .01 / other .16 |
| **mean** | **0.144** | 0.249 | |

Diagnostic, not preregistered: a global onset shift of +30 ms lifts the mean to 0.173 (renderer gate latency);
de-duplicating repeated body voices changes nothing.

**Reading.** No threshold was set (calibration). The pipeline recovers about **one note in seven** of RENAT's own,
fully known note structure. The ground role (bass) is the only role it finds reliably (best stem = bass in 6/6),
and the stem-to-role mapping is otherwise near chance. For comparison, published Basic Pitch note F1 on real
instrument data is several times higher. RENAT's raw synthesised timbres sit outside both tools' training
distributions. Consequence for B: notes transcribed from ACE are a noisy, mostly harmonic-plus-bass skeleton, not
a faithful score. Any B result must be read as "coarse structure carries over", not as transcription.

## B: ACE a1–a6 reconstruction
`scripts/create/rev1.py recon`; per-window (15 × 4 s) cosine distance in RENAT's learned sound space (var/syn/m2).
Instruments: nearest of a fixed 16-candidate pool per role to the stem's 3 loudest windows. Levels: the stem's own
RMS arc. Audio output stays local (`var/create/rev1b`).

| piece | d(own) | min d(other ACE) | mean d(other) | identified | d(random C5 piece, own) | random-instrument d(own) / identified |
|---|---|---|---|---|---|---|
| a1 | 0.343 | 0.113 | 0.187 | no | 0.379 | 0.303 / no |
| a2 | 0.213 | 0.195 | 0.232 | no | 0.138 | 0.149 / yes |
| a3 | 0.189 | 0.158 | 0.249 | no | 0.247 | 0.187 / yes |
| a4 | 0.102 | 0.142 | 0.267 | yes | 0.221 | 0.184 / no |
| a5 | 0.205 | 0.223 | 0.261 | yes | 0.206 | 0.213 / no |
| a6 | 0.212 | 0.202 | 0.244 | no | 0.207 | 0.174 / yes |

**Primary: 2/6 identified (needed ≥5/6) → NOT MET.**

Diagnostics (not preregistered, not claims):
- own < mean(other) in 5/6, so there is a weak piece-specific pull, but it does not survive the min criterion;
- the random-instrument control identifies 3/6, so choosing instruments in RENAT's space added nothing;
- an unrelated CREATE-5 piece is as close to each ACE original as the reconstruction (0.21 vs 0.21 on the mean),
  so the reconstruction mostly lands "somewhere in RENAT's own sound region", not near the source.

**Reading.** This is consistent with A: a note skeleton at F1 ≈ 0.15 plus a per-stem energy arc does not carry enough of
a piece's identity into RENAT's renderer. The bottleneck is in two places. Transcription on synthetic timbres is
weak (A), and RENAT's instrument pool cannot reach ACE's timbres: every role collapsed to pad or bell or perc in 5/6
pieces. Next: (1) timbre inversion (match RENAT synth parameters to each stem by search in the learned space, cf.
DDSP / CMA-ES inversion in REVERSE-DESIGN-MAP) before re-testing; (2) judge the structure channel separately from
timbre, e.g. by identification on chroma/onset descriptors rather than the timbre-dominated sound space.

Stem facts already measured (ACE report): every ACE piece has a near-silent vocal stem (−54 to −67 dB), so the
preregistered mapping vocals→air feeds the air role with bleed notes; this mapping was fixed in code before any ACE
stem was seen and is kept.
