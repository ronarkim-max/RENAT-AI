# CREATE-5: space and contrast (pre-registered 12-17 02:27 KST, before the six pieces exist; smoke s41 discarded)

Based on the post-hoc ACE vs CREATE contrast (`RESULTS-CREATE4.md`): ACE leaves spectral space and has large
dynamics; CREATE-3/4 fill the band at constant density. Three common-practice changes, labelled as agent rules in each
`decisions.json`:
1. **Band allocation per role**, so roles stop masking each other:
   - ground < 220 Hz; body 180 Hz–3.2 kHz; motion > 600 Hz; air > 2.5 kHz.
2. **A drum kit** (kick from a pitch-dropping sine, a noise-band snare, a high-passed hat) on the step grid.
   - It is gated by the form's motion level; there is a fill in the last bar of a section.
   - Staged like a role: −22 dB RMS where it plays, peak cap.
3. **A one-beat drop-out** (all voices silent) before every section boundary where energy rises.

Everything else is CREATE-4: instruments, QD choice and form plane. Seeds 41–46 → `var/create/c5`.

## Evaluation
- **Listening page 6:** CREATE-5 vs CREATE-4 (s31–36), blind, loudness-matched, balanced order.
- **Targets:**
  - (a) CREATE-5 preferred in at least 4 of 6 pairs;
  - (b) mean quality and interest ≥ 3.
- **Proxies, reported and never gates:** spectral occupancy and frame dynamics (`proxy-occupancy-dynamics.json`
  method).
- The listener's earlier pages (4, 5) are read first. If they reject the CREATE-4 direction outright, page 6 is not
  published, and that decision is recorded.

## Addendum 03:15: structure vs rendering diagnostic (ACE "cover", evaluation only)
- **Question:** is CREATE's shortfall in its *structure* (form, notes, arrangement) or in its *rendering* (sound and
  production)?
- **Method:** ACE-Step re-renders each CREATE-5 piece's audio with its cover task (structure from the source, strength
  0.6, the caption "instrumental electronic, polished modern production", 64 s, seeds 51–56). This is evaluation use
  of the approved model.
- **Labels:** the outputs are **ACE renderings of RENAT structure**. They are never presented as RENAT's work and
  never used to train RENAT.
- **Reading, fixed now, from a later blind page** (CREATE-5 original vs its ACE cover):
  - If the covers are rated ≥ 3 while the originals are < 3, the structure is acceptable and rendering is the gap.
  - If the covers are also < 3, the structure itself is the gap.
