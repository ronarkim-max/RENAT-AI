# CREATE-5 results (in progress; 12-17 02:39 KST)

Prereg: `PREREG-CREATE5.md` (02:27). Pieces: `var/create/c5/s41`–`s46`. All T1-clean (peaks 0.45–0.72).
- **Proxies** (never gates; `proxy-occupancy-dynamics.json`):
  - occupancy **0.14–0.25** (CREATE-4 0.14–0.19, ACE 0.06–0.17);
  - dynamics **9–19 dB** (CREATE-4 8–17, ACE 15–52).
  - **The intended change did not show up in the proxies.** Band allocation did not reduce occupancy: the drum kit
    adds broadband energy. The one-beat drop-outs are too short to move a p95–p10 frame statistic.
  - The smoke piece s41 (26 dB) was not typical.
  - Recorded as is; the listener decides whether the pieces *sound* better.
- **Listening page 6 waits:** under the prereg, the answers to pages 4 and 5 are read first.

## Structure vs rendering diagnostic, attempt 1 (job 8-0043, 03:16–03:21): failed technically
- **cov41–44:** ACE's cover task produced **NaN latents in fp16** on the GTX 1660 SUPER (Turing, pre-Ampere). The
  code's own hint is "float16 overflow on pre-Ampere GPU".
- **cov45:** CUDA out of memory.
- **cov46:** source audio reported as invalid or silent (to check).
- Text-to-music had worked in fp16, so the source-audio path is the problem.
- **Attempt 2 (job 8-0044):** one piece on the **CPU in float32**, no VRAM. `ace_eval.py` gained a device argument;
  CUDA calls are guarded.

## Structure vs rendering diagnostic, attempt 2 (jobs 8-0044/45, 03:23–03:50): done
- All 6 covers were made on the **CPU in float32**, 204–266 s each, with no GPU use (Table unaffected).
- cov46's earlier "invalid source" did not recur.
- **Spectrogram check (cov41 vs s41):** the cover keeps the source's section structure (the energy change at about
  42 s) with a different, denser rendering, including drums.
- **Pages built, not published:**
  - **page 6:** CREATE-5 vs CREATE-4, order seed 8, key `listen6-key.json`;
  - **page 7:** CREATE-5 original vs ACE cover, order seed 12, key `listen7-key.json`.
  - Under the CREATE-5 prereg they wait for the answers to pages 4 and 5 (none as of 03:55).
