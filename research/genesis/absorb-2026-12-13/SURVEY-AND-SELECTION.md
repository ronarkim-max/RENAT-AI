# Large-scale absorption: survey and selection (12-13, user directive "expand absorption scale, depth and speed overwhelmingly")

This round covered about 50 searches and page reads (arXiv, OpenReview/ICLR, HF model cards, GitHub, NVIDIA/Google/Qwen release docs, community guides). That is far from hundreds of papers. Survey breadth will keep growing in later rounds, but **items that can be run here are tried first, before surveying more widely**.

Criterion: **expected intelligence/quality gain vs cost** on this PC (GTX 1660S 6 GB, 16 GB RAM).
- Rights: separate permissive (Apache/MIT/OpenMDW) from non-commercial (CC-BY-NC, NVIDIA Noncommercial).
- Note when a technique is already a combined implementation.

## 1. Neural base: stronger small models (beyond fixating on 4B/9B)
| Candidate | Evidence | Fit here | Rights | Verdict |
|---|---|---|---|---|
| **Nemotron 3.5 Bolt E4B 4GB** (NVIDIA, RLVR+RLHF on Gemma-4-E4B-it) | Paper: highest 21-benchmark average vs Qwen3.5-4B and Gemma-4-E4B, fewest output tokens. Instruction hierarchy IHEval 84.8 vs 60.6, IFBench 63.8 vs 58.9. **BFCL/τ² lower than Qwen.** Official Q4_K_M GGUF plus DFlash drafter | ~4 GB, fits entirely in 6 GB. Our llama.cpp b12977 supports DFlash and Gemma-4 audio (gemma4a) | OpenMDW-1.1 (base Gemma 4 Apache-2.0) | **Measure first** (needs download approval) |
| **Gemma-4-E4B-it** + audio mmproj | Native audio input (300M conformer, 25 tok/s, 30 s clips); llama.cpp mtmd supports Gemma-4 audio | ~5 GB at Q4, fits | Apache-2.0 | **Measure first** (direct-hearing condition for S-PERCEPT) |
| Qwen3.5-9B UD-IQ3_XXS (Unsloth) | Community guide's top pick for 6 GB (3.74 GiB, full offload) | Can replace the current 9B partial offload (14.6 tok/s) | Apache-2.0 | Candidate (faster teacher) |
| Nemotron 3 Nano 4B | Several comparisons have it below Qwen3.5-4B | — | NVIDIA Open Model | Lower priority |
| Gemma 4 12B (QAT 7.2 GB) | MMLU-Pro 77.2; native audio, no separate encoder | Doesn't fit in 6 GB (offload) | Apache-2.0 | Teacher/offline only |
| Inkling 2 Mini (26.4B MoE, 3.4B active, looped) | Leads open-weight models under 100B on coding; ~20 GB | Doesn't fit in 16 GB RAM | Apache-2.0 | Watch the looped (adaptive-compute) structure as research |
| Qwen3.6-35B-A3B / Nemotron 3.5 Lightning 30B-A3B | Strong MoEs | Doesn't fit in 16 GB RAM | Apache / OpenMDW | Out of reach on this hardware (offline teacher if a larger machine is available) |
| Pruned/distilled derivatives (Qwen3.5-4B MLP-pruned, Qwen3.8-20B-Minitron, etc.) | Community experiments | Unverified | Inherited | Reference only |

## 2. Perception (hearing): how sensory understanding can be absorbed
| Candidate | Evidence | Rights | Verdict |
|---|---|---|---|
| **Gemma-4-E4B / Bolt audio path** | Direct audio input. Speech-centred training, so music time-structure perception is unverified | Apache / OpenMDW | **Measure directly with S-PERCEPT audio items** |
| TinyMU (229M, SmolLM2-135M + MATPAC++) | MuChoMusic 58.6, about 82% of SOTA LALMs at 1/35 the size. Already used as a dataset annotator | **License not stated** (HF README empty) | Check rights before use |
| Music Flamingo / AF-Next (7–8B) | SOTA on 10+ music understanding benchmarks; MF-Skills/MF-Think data | **NVIDIA OneWay Noncommercial** (weights) | Research-only evaluation/teacher → needs user's policy decision |
| MuQ / MuQ-MuLan (300M/700M) | SOTA music SSL encoder, music↔text embeddings | **CC-BY-NC-4.0** | Same as above |
| SongEval toolkit / HEAR | 5-dimension song aesthetics (professional annotation), ICASSP 2026 challenge baseline | **CC-BY-NC-SA-4.0** | Same as above. Song-centred, so partial fit for TC-01 instrumental/sound pieces |
| Qwen3.5-Omni | Top music understanding (RUL-MuchoMusic 72.4) | **No weights released (API only)** | Not usable |
| Audiobox Aesthetics (in use) | A1: warning channel only | CC-BY-4.0 | Keep |

## 3. Training, distillation and compression recipes (one integrated pipeline)
- **Merge → quantize (standard practice):** merge the adapter into the f16 base, then quantize with imatrix. A direct workaround for the current failure where adapters lose their effect at low bits (§ quantization results).
  - b12977 doesn't include `llama-export-lora`, so a PEFT `merge_and_unload` script is needed (**approval**).
- **Adapter merging (TIES/DARE, PEFT built in):** merge T1c (planning) and T3v3b (law invention) into one adapter, i.e. one weight set with both skills. Within the same script.
- **On-policy distillation (GKD/MiniLLM/OPD; Qwen3 and Thinking Machines recipes, Rethinking-OPD 2026, TrOPD):** dense teacher token supervision on student trajectories.
  - Here the teacher (9B) and the student training can't share 6 GB. The practical path is **offline top-k logit collection (llama-server n_probs) followed by sparse KD**.
  - DIST-T (oracle-filtered sequence distillation) comes first; logit KD follows.
- **Quantization-aware adapters (QA-LoRA, LoftQ, LoTA-QAF):** train adapters to survive low-bit merging. Consider if merge→quantize falls short.
- **Speculative decoding DFlash:** block-diffusion drafter, up to 6×; for Bolt, 2.74× decode at batch size 1. Already supported by our llama.cpp build.
- **Unsloth Dynamic 2.0/3.0:** per-layer mixed precision plus their own calibration. Our attention-Q8 rebuild (MIX8) did not restore the adapter effect, so the cause is not precision alone.
- **C2C (cache-to-cache):** latent fusion between models' KV caches, +3–5% over text relay. Candidate representation layer for multi-model (4B+9B) collaboration; needs transformers-based work.
- **Minitron (pruning + distillation):** standard compression path. Applying it needs NeMo/ModelOpt and large compute. Watch item while the target hardware is lacking.

## 4. Creative law invention and diversity (fix the T3v3b mode collapse with external results)
- **ShinkaEvolve (novelty rejection sampling, parent-sampling balance, bandit-based LLM ensemble), OpenEvolve, CodeEvolve (surpasses AlphaEvolve with open-weight Qwen3-Coder-30B), LLM-SR/SR-Scientist/FunctionEvolve (AST-structured mutation and parent diversity).**
  - These are already-combined "LLM proposal + evolutionary search + diversity preservation" implementations.
  - Our law-invent (Stitch + seeded search) already has the search half. **Bring in the multi-LLM ensemble seeds plus novelty rejection first** (ENS, in progress).

## 5. Causal editing (pairing sound with edits)
- LLM2FX (LLM in-context DSP features → effect parameters), LLM4FM (DX7 patch generation and sound matching), DiffMoog/synthesizer inversion (differentiable synthesis, parameter symmetry).
  - Our S-CAUSAL causal map (measuring single-parameter perturbations with the Table) is the non-differentiable version of the same idea.
  - Next step: put the map in as a tool and representation, then compress it into a learned surrogate.

## Execution order (this round)
1. **Can run now (existing approvals):**
   - Root-cause the quantization adapter failure with an OFF-equivalent recipe (4050–4052).
   - Complete the DIST-T teacher samples (4060–4069).
   - Law-invention ensemble seeds (ENS; T3v3b + 9B proposals → law-invent in the cloud).
2. **After approval:**
   - Bolt / Gemma-4-E4B download and evaluation, including S-PERCEPT audio items for direct hearing.
   - Merge→quantize and adapter merging (adapter_tools).
   - Faster 9B teacher (UD-IQ3_XXS).
3. **After the policy decision:** whether non-commercial perception assets (Music Flamingo, MuQ, SongEval) may be used for research evaluation and teacher roles only.

## 6. Leap candidates (12-13 11:37 directive: design premises themselves, not current bottlenecks)
Selection rule: favour what changes the **computation path** itself over 2× tuning. Verify by our own measurements only.

| Candidate | Premise it breaks | External evidence | Our cost | Decision |
|---|---|---|---|---|
| **Per-work world model (neural proxy) + search** | "An LLM must reason about cause and effect" → learn it directly from Table renders | Neural Proxies for Sound Synthesizers (JAES 2025, synth-proxy), InverSynth II, DiffVox; TRM/VARC (tiny specialist nets > LLMs) | 480 cloud renders, CPU training | **Running: WM-1 (world-2026-12-13/PREREGISTRATION.md)** |
| Verbalized Sampling (ICML 2026) | "Diversity comes from temperature" → ask for a distribution in the prompt (paper reports 1.6–2.1× diversity in creative writing) | Paper, prompt-only | Zero (prompt) | Next: compare against T3v3b mode collapse on rft-sample; no locked material needed |
| CreativityNeuro (2026-07, data-free weight steering) / STARS (ICLR 2026, inference-time activation steering) | "Diversity needs training" → contrastive steering of weights or activations | Reports reduced mode collapse and better transfer than CAA | Needs weight access + script: pyscript approval | Candidate (after adapter_tools approval) |
| Text-to-LoRA / Drag-and-Drop / SHINE (hypernetworks) | "One task = one training run" → generate a LoRA in one forward pass | T2L (ICML 2025), DnD, SHINE (2026-02) | Meta-training cost is large, 6 GB GPU | Defer (opportunity cost); revisit if adapters are mass-produced |
| Evolutionary merge / M2N2 (Sakana) | "Capability = training" → evolve merge recipes | EvoLLM-JP, M2N2 (2025) | adapter_tools approval + evaluation budget | Pairs with T3v3b+T1c+DIST merges once approved |
| QDAIF / Picbreeder-VLM / OMNI-EPIC (open-endedness) | "Maximize one score" → quality-diversity archive | QDAIF, GECCO 2026 Picbreeder-VLM | WM-1 surrogate can serve as the behaviour descriptor | Connect after WM-1 (MAP-Elites over the surrogate) |
| DFlash / diffusion drafting, BitNet, C2C | Decoding speed / bit width | Already in b12977 | Bolt download approval | Approval pending (unchanged) |

## 7. After the 12-13 17:24 directive: world-model generalization, internalization, aesthetics

| Result | What we absorb | Applied where |
|---|---|---|
| DX7-GNN / FM-SynAPSE (Braun & Finkelstein, DAFx 2026; weights at HF davidbraun/fm-synapse-dx7-gnn) | Message passing that imitates signal flow generalizes to unseen topologies; operator-swap augmentation essential; the authors name modular synthesis (heterogeneous nodes) as the open extension | WM-2 graph world model (Table 14 primitives, ports as edge types) |
| FALCON (2025, analog circuits) | GNN forward model on topology + parameters, then gradient-based parameter inference | WM-2 planner (gradient over the GNN, next step) |
| Amortized synthesis through a differentiable surrogate (Sun et al., NeurIPS 2021) | Supervised imitation averages multiple solutions; training the synthesis network **through** the surrogate gives better solutions | WM-3 internalization: train a RENAT policy (intent, work → edit) through the GNN; one forward pass replaces search |
| Expert iteration / AlphaZero-style search distillation; MCTS + ORPO for creative generation (2025) | Search acts as the policy-improvement operator, and the results are distilled into the network | WM-3: distill planner-verified edits into the 4B policy |
| Structure-aware graph hypernetworks (ICLR 2026) | Structure symmetry matters when generating parameters | Reference for the WM-3 policy design |
| Cosmos 3 (NVIDIA, 2026-06, OpenMDW-1.1; Nano open weights) | Omnimodal world model (language/image/video/audio/action) | Candidate for cross-media world model; size and VRAM to be checked |
| PE-AV (Apache-2.0), LAION-CLAP (Apache-2.0), vibe-embed (Apache-2.0, 35 MB CPU audio side) | Licence-clean audio(-visual) embeddings | Perceptual target space for the world model in place of hand-made features (cross-media) |
| Audiobox Aesthetics (A1 result) | Defect warning only; prefers smoothness and does not measure artistic interest | Constraint channel, never an objective |
| WPT: World-to-Policy Transfer (CVPR 2026) | World model → teacher policy → lightweight student distillation; the student also runs faster | Validates the WM-3 structure: world model → render verification → 4B policy SFT |
| Imagine-then-Plan (2026), IMPLEMENT (ACL 2026) | Policy interacts with a learned world model in imagined rollouts | Next WM-3 step: the policy refines inside the GNN (zero renders) |
| AI Co-Artist (2025, interactive LLM shader evolution); APPO (CHI 2026, binary preference → prompt optimization) | The human only picks; generation, mutation and preference modelling are automated | WM-4: user-selection-based aesthetic preference model (human creative sovereignty) + world-model QD candidate generation |
| Measured | Gemma-4-E4B base Bench D 0.263/0.241 (two runs), Bolt E4B D 0.178 / T 0.237 | Gemma is the base-switch candidate; Bolt is not adopted (below T1c) |

## 8. 12-14: representation, latent fusion, programs (after the user's 09:21 / 09:45 directives)

| Result | What we absorb | Application |
|---|---|---|
| **Table Act notation + `actGbnf` (Table origin/main 673c9a2)** | Table's own short text view of the World Graph, with a GBNF for constrained decoding. The Table team has a corpus generator (`act-corpus.ts`) | Already in WM-3b: Act input is 4× shorter than the digest. Next: Act **output** constrained by GBNF (no JSON ops) |
| **Faust nodes in Table (faustwasm, bit-identical batch/live/Rust)** | Arbitrary DSP programs as a node: program synthesis = **inventing new expression rules**. GRAME's own LLM guidance: compile → inspect → measure → listen loop, small edits | WM/creative track: LLM writes Faust; world model and Table measure it; search distils. The Faust standard library as external capability |
| Graph tokens: LLaGA, GraphGPT, VNPool multi-token pooling (2026), SOGk (ICLR 2026), NAG encoder-free topology-aware attention (2026) | A GNN encoder's latent goes into the LM as soft tokens, or attention itself is made aware of graph topology | **Latent fusion of the WM-2 GNN encoder into Gemma** (projector + LoRA). Tool calling is not the end state |
| Unsloth Gemma-4 guide | E4B QLoRA documented at 10 GB; KV-sharing / use_cache bug (fixed in transformers 5.5.2); fp16 audio-attention overflow | Ours runs at **4.37 GB** with CPU-computed per-layer embeddings (measured) |
| Base candidates (Dec 2026, Apache-2.0): K2-Horizon-7B / 3.7B (IFM, weights + data + code fully open), Granite 4.2 8B/3B, Ministral 3 8B/3B, Gemma 4 E2B, Qwen4 (35B-A3B only, exceeds 6 GB) | Bases stronger than Gemma or more open (training data included) | Needs download approval → measure locked V2 T and S-CAUSAL |
