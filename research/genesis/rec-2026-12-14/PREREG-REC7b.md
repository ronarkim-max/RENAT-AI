# REC-7b prereg: soft per-problem mixture of LOCAL and port reasoning (12-15 12:10, before training)
REC-7 ADAPT was rejected because its halting gate collapsed to "stop at round 0". REC-7b keeps both readouts and learns a per-problem soft gate g ∈ (0,1) between them, with no ponder cost: output = g·(8-round port readout) + (1−g)·(LOCAL readout). Same data, epochs and code as REC-7 (`rec7.py --arch MIX`).
- Note: MIX always pays for 8 rounds. This tests whether **one network can choose which reasoning to trust per problem**; it is not a compute saving. Compute saving would need skipping the rounds when g is small, which is evaluated only if the mixture works.
- Verdict:
  - **Confirmed:** all three hold:
    - MIX on REC-5c ≥ JOINT8 (112) − 2;
    - MIX on REC-2 ≥ 44 (the G-R specialist; LOCAL 46);
    - mean g on REC-2 < mean g on REC-5c (the gate trusts structure reasoning more where it is needed).
  - If MIX matches JOINT8 on both families, it is recorded as "no selection benefit".
  - Otherwise rejected.
- The REC-2 test was used before (secondary). There is no fresh REC-2-type holdout; this limitation is recorded.
