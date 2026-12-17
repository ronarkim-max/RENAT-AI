# ALife survey (12-17): what exists, rights, what to absorb

Checked on 12-17 with web search and page fetches. No code, weights or data were downloaded. GitHub API access to
these repos is not enabled for this session, so licences come from each repo's web page as fetched.

| work | what it is | code / rights | absorb? |
|---|---|---|---|
| **ASAL** (Kumar et al., Sakana/MIT, 2024) [arXiv 2412.17799](https://arxiv.org/abs/2412.17799v2), [project page](https://sakana.ai/asal/) | Uses a vision-language foundation model (CLIP in the quickstart) to score simulations in 3 modes: supervised target (match a prompt sequence), open-endedness (keep producing novelty), illumination (a diverse set, each far from its nearest neighbour). Substrates: Lenia, Boids, Particle Life, Particle Life++, Particle Lenia, discrete and continuous NCA, Life-like CA. | [github.com/SakanaAI/asal](https://github.com/SakanaAI/asal): **Apache-2.0**. JAX, end-to-end jittable; GPU recommended. | **Yes, highest value.** The substrate zoo and the FM-scoring loop are exactly AM-2 §C items 1 and 5. Needs approval for the code plus a CLIP checkpoint. Too heavy for the sandbox CPU under the E1 load; fits the PC runner (6 GB) at small grids. |
| **ASAL++** (Baid et al., 2025) [arXiv 2509.22447](https://arxiv.org/abs/2509.22447) | A second FM (Gemma-3) proposes the *next* target from the simulation's visual history, giving a curriculum of targets. EST (one new prompt per step) gives more novelty; ETT (the whole sequence) gives more coherent evolution. Lenia only. | The abstract states no code URL or licence (the "ASAL++ code public" claim in AM-2 §B is unverified here). | Method only: target-proposing loop = RENAT's intent→critique loop. Gemma-3 is too heavy to add for this. |
| **Leniabreeder** (Faldor & Cully, 2024) [arXiv 2406.04235](https://arxiv.org/html/2406.04235v1), [site](https://leniabreeder.github.io) | Quality-diversity on Lenia: MAP-Elites with hand-made descriptors, and AURORA, which learns a 6-d descriptor space. The fitness is a heuristic (it "only mimics homeostasis"). Entropy and new elites keep rising. | [github.com/maxencefaldor/Leniabreeder](https://github.com/maxencefaldor/Leniabreeder): **licence not stated** (so no reuse without asking). Apptainer and an NVIDIA GPU are implied. QDax ([docs](https://qdax.readthedocs.io/)) is the QD library behind it. | Method (MAP-Elites/AURORA on Lenia) is absorbed into ALIFE-1 as a design. No code was taken. |
| **IMGEP on Lenia** (Reinke, Etcheverry, Oudeyer 2019) [arXiv 1908.06663](https://arxiv.org/pdf/1908.06663); Flow-Lenia AI scientist (2025) [arXiv 2505.15998](https://arxiv.org/html/2505.15998v3), CC BY 4.0 | Curiosity-driven goal exploration with learned (VAE) goal spaces finds more diverse patterns than random parameter sampling. | Paper; code from Flowers lab (not checked). | Known result: **structured exploration beats random on Lenia**. So ALIFE-1's ME-vs-random comparison mostly *replicates* known work, and that is stated up front. |
| Lenia (Chan 2019), Particle Life, Growing NCA (Mordvintsev et al. 2020, Distill) | Substrates | Original pages not fetched this session | Substrate definitions are textbook. RENAT's own numpy Lenia (below) follows the standard update. |

## What RENAT absorbs now, and why the own code is small
- Absorbed **as method, without download:** standard Lenia dynamics, MAP-Elites illumination (from Leniabreeder,
  ASAL illumination and IMGEP), and the "learned proposal" idea (a surrogate that steers search).
- Own code is **unavoidable only because downloads need approval.** `scripts/alife/lenia.py` is about 150 lines of
  numpy, written to make the medium exist in RENAT today. It is not meant as a replacement for ASAL.
- **Next step (needs approval):** ASAL code (Apache-2.0) plus a pinned CLIP checkpoint on the PC runner. Then
  RENAT's descriptors can be compared to and calibrated against FM embeddings, and the ALife traces from ALIFE-1 fed
  into the shared abstraction library (AM-2 §C.3).
