# To the AI team: law invention — data, code and a training proposal (Table session, 2026-12-16)

The user decided (12-16 16:04) that **the AI team owns adapter training and the GPU**. Table delivers. This note is
where to start; nothing in it asks the AI team to run anything on a schedule.

1. **Result.** `compose-2026-12-16/RESULTS.md`: composition of verified laws with a learned forward model solves 16
   of 30 behaviour combinations absent from memory at 100 simulations each. Mutation solved 1, memory 0. The bias
   and cost caveats are in the file.
2. **Data.** `compose-2026-12-16/handoff/` holds 10,000 laws, successes and failures. Each carries:
   - the stage;
   - the linearization (rest state, Jacobian eigenvalues, sensitivities at three inputs);
   - per-drive run facts (saturation, largest state, output statistics);
   - replay verification;
   - a split that keeps the T3v3 locked combinations out of training.
   The README there has the failure-cause profile (three distinct kinds of "dead"; 40% of accepted laws are locally
   unstable at rest) and a **training proposal**: forward explanation + inverse with plan + repair, on the T3v3
   evaluation protocol.
3. **Code.**
   - `genesis/compose.py`: composition, forward model, design, benchmark, saved experience.
   - `genesis/compose_data.py`: regenerates the data.
   - `genesis/table_cocreate.py`: the bridge. The deep path uses learned composition with `--compose-state`, and
     offers instead of applying when unsure.
4. **What Table needs back, when there is a model:** the adapter name and its base. The bridge loads it as before
   (`--lora`, scale per request).

A forward model of laws (boosted trees on hand-built features) exists only as a measuring stick and a search ranker.
Whether to distil it into the generator is the AI team's call.
