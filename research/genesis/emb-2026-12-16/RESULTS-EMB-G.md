# EMB-G results (12-16 14:35 KST): mean-pooled Gemma phrase vectors do **not** fix paraphrase generalisation; rejected

- **Embeddings:** text_embed 7-0003 (Gemma-4 rev 4ecc2ba…, 87 phrases, dim 2560, 273.6 s, VRAM peak 3,292 MiB),
  `var/pc/emb/gemma_phrases.npz` sha256 `a7ee5ffd…`.

| Arm | testB full (unseen paraphrases) | testB attr | testB target | testA full |
|---|---|---|---|---|
| H | 0.122 | 0.192 | 0.717 | 0.978 |
| HG (middle layer) | 0.127 | 0.180 | 0.727 | 0.995 |
| HGl (last layer) | 0.128 | 0.185 | 0.752 | 0.997 |

- **Primary criterion (testB):** HG vs H is 52:49 (p = 0.84). HGl vs H is 43:39. **Rejected.**
- **Side effect on testA (held-out works, seen phrases):** HG beats H 10:0 (p = 0.002) and HGl beats H 11:0. That is a
  small gain on what was already learnable, not the hypothesis.
- **Why it fails, measured directly:** for the 20 test-only phrases, the nearest train phrase in Gemma space has the
  same attribute only 35% of the time (middle layer; last layer 25%; chance 20%). Attribute and direction match 25% of
  the time (chance 10%).
  - The network can only interpolate in a space where paraphrases are near each other, and mean-pooled hidden states
    of a generative LM do not put "먹먹하게" near "어둡게".
- **Next (running as 7-0005):** read the meaning through the model's own interface instead of pooling.
  - (a) A PromptEOL-style state at the end of "소리 편집 지시 "X"의 뜻을 한 단어로 말하면:".
  - (b) Zero-shot log P(label | prompt) over the 10 canonical edit labels.
  - Same nearest-neighbour diagnostic first, then the same coreference arms.

## Process note: unintended Hub contact (fixed)
- `text_embed.py` was copied from `fusion_train.py` without its two lines `USE_HUB_KERNELS=NO` and `HF_HUB_OFFLINE=1`.
- At model load, transformers therefore contacted the Hub to check the `kernels-community` publisher:
  - In 7-0003 the check passed, and the kernels cached since 12-10 were used.
  - In 7-0004 the Hub answered 429 (rate limit), so the job failed at load.
- The HF cache shows no kernel directory created on 12-16. All three (`activation`, `einops`, `fla`) date from 12-10 12:49–12:50, so no new code was downloaded today.
- The two lines are now in the script, matching `fusion_train.py` and `qlora_train.py`.

## Reading through the model's interface (7-0005, 504 s, VRAM peak 4,025 MiB; npz sha256 `24520e98…`)
Results on the 20 test-only paraphrases, using nearest train phrase or zero-shot label (chance: attribute 0.20,
attribute + direction 0.10):

| Read-out | attribute | attribute + direction |
|---|---|---|
| mean, middle layer | 0.35 | 0.25 |
| PromptEOL state, middle layer | 0.35 | 0.30 |
| zero-shot log P(label), raw | 0.35 | 0.20 |
| zero-shot, mean-calibrated | 0.35 | 0.25 |

- **Train phrases, for comparison:** calibrated zero-shot gets 0.83 / 0.70. The model knows the plain words
  (밝게, 길게, 크게).
- **Paraphrases it does not map:** domain idioms such as 먹먹하게 (muffled → darker), 여운 길게 (longer tail),
  키 내려 (lower key) and 볼륨 내려 (volume down).
  - Raw zero-shot answers are dominated by a "더 크게 / 더 빠르게" prior.
- **Conclusion so far:** this local Gemma-4 snapshot does not carry the needed Korean sound-editing semantics in any of
  the read-outs tried. Language generalisation is not free from it.
- **Last cheap test, running as 7-0006:** in-context use of the training lexicon (22 train phrase → label pairs as
  few-shot examples; no test phrase or label is ever shown).
  - If that also fails, the honest options are a larger or different local LM (Table's Qwen3.5-4B is already on the PC),
    or collecting real paraphrases from users. Picking an encoder is not the answer.
