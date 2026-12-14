# CAND-1 prereg: comparing 7 base-model candidates (12-14 18:30, approved 17:29)

## Sources (all Apache-2.0, official repos, commit pinned in the URL + sha256 verified at download)
| Candidate | Repo @ commit | File | sha256 (first 12) |
|---|---|---|---|
| K2-Horizon-7B | IFM/K2-Horizon-7B-GGUF @ d263b69 | Q4_K_M 5.59 GB | eb89c15a0ae9 |
| K2-Horizon-3.7B | IFM/K2-Horizon-3.7B-GGUF @ a81d5fe | K2-Horizon-4B-Q4_K_M 3.16 GB | 07773aed9389 |
| Granite 4.2 8B | ibm-granite/granite-4.2-8b-GGUF @ 93f3f6a | Q4_K_M 5.35 GB | 16a9369d0805 |
| Granite 4.2 3B | ibm-granite/granite-4.2-3b-GGUF @ c40945d | Q4_K_M 2.24 GB | e04066639658 |
| Ministral 3 8B Instruct 2512 | mistralai/…-GGUF @ 0102285 | Q4_K_M 5.20 GB | 33e7a72cf5e6 |
| Ministral 3 3B Instruct 2512 | mistralai/…-GGUF @ eb599d4 | Q4_K_M 2.15 GB | 9ed150d4367e |
| Gemma 4 E2B it | ggml-org/gemma-4-E2B-it-GGUF @ 2a8538c | Q4_0 2.84 GB | 8e30dff3ac4c |

- Compatibility: llama.cpp b12977's llama.dll contains the k2-horizon, granite, mistral3 and gemma4 architecture strings (actual loading is checked by the server job).
- Disk: D: had 105 GB free → about 79 GB after the 26.5 GB download.

## Conditions (identical for every candidate; Gemma-4-E4B base measured under the same conditions as reference)
- llama-server `-c 16384 --jinja`, GPU layers auto (6 GB), `--no-think`, the same prompts.
- Metrics: general_v2 (probe2), causal graph (12 items), **locked V2 T and D** (scoring unchanged), WM-3 editing (the original 180 items, Act).
- Reasoning models (K2-Horizon, Granite 4.2) are disadvantaged by turning thinking off. A separate thinking-on measurement is made only for models that rank high.

## Adoption rule
- **Replace the base model:** T ≥ 0.471 + 0.08 (a significant gain over Gemma base; paired comparison p < 0.05) **and** general_v2 ≥ 0.90.
- **Keep as a specialist candidate:** better than Gemma on one axis among D, causal or editing at p < 0.05.
- Otherwise: not adopted (recorded).
