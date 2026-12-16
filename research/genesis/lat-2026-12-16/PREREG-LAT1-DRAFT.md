# LAT-1 (draft, 12-16 18:58 KST): latent vs structured communication between heterogeneous networks with real information asymmetry

Follows the external causal audits (arXiv 2608.04893: content transfers only under information asymmetry) and user
directive 18:25 §4.

## Setting
- **Sender:** the local Gemma-4 (frozen). It reads the person's wish in Korean or English (for example "아주 느리게
  숨 쉬다가, 누르면 조금 올라가고 …").
  - It knows language. It does not know the law space.
- **Receiver:** INV-4, RENAT's own composition network. It knows the law space. It cannot read language.
- **The asymmetry is real:** neither can do the task alone. The receiver needs what the wish means; the sender has no
  access to the composition space.

## Channels (same receiver, same budget of 100 simulations)
- **S (structured):** the sender writes the 6 behaviour categories as JSON, which are parsed and given as INV-4's
  one-hot input. This is today's interface.
- **L (latent):** the sender's hidden state at the end of the wish goes through a small learned adapter into INV-4's
  wish embedding. The adapter is trained on train-split wishes only.
- **L+S:** both.
- **Controls:** L-deranged (another wish's state), L-zero, and receiver-alone (no wish: prior only).

## Where the latent channel could carry more than the structure
- Wishes are written with graded wording from the *continuous* 9-dimensional behaviour descriptor ("아주", "조금",
  "점점"). The 6-category JSON discards that information.
- **Scoring:**
  - exact category match (both channels can carry it);
  - descriptor distance to the intended descriptor among category-matching results (only the latent channel can carry
    it).

## Data independence
- Wishes come from templates and paraphrases written for this test. The locked T3v3 evaluation target texts are never
  read.
- Held-out wishes use held-out behaviour combinations and held-out paraphrase templates.

## Measured
- Success and descriptor distance per channel.
- Information use: deranged vs true, paired.
- Cost: sender tokens and time for S (generation) vs L (one forward pass, no generation); adapter size.
- Whether the receiver uses the latent: an ablation that zeroes it at test time.

This is a draft. It is pre-registered in full only after INV-4's result shows the receiver is worth talking to.

## Fixed before the sender outputs exist (12-16 19:37): LAT-1a, category-level channel
INV-4 passed, so the receiver exists. This first test is at category level; graded wishes need a descriptor-conditioned
receiver and come later.
- **Wishes:** `scripts/laws/wishes.py`.
  - 1,200 train wishes over INV-4's 334 training combinations: 2 templates per language, the first two phrasings of
    each value.
  - 60 test wishes: the 30 strict benchmark combinations (never INV-4 targets) × Korean and English, with **held-out
    templates and held-out phrasings**.
- **Sender:** frozen Gemma-4 (rev 4ecc2ba…), local, offline.
  - L: the state at the end of a fixed read-out prompt (middle and last layer).
  - S: a greedy JSON answer to a fixed prompt listing the allowed values, test wishes only (zero-shot).
- **Channels to the receiver:**
  - **S:** parsed JSON → one-hot (an unparseable key → uniform for that key).
  - **L:** a 2-layer adapter (2560 → 256 → 6×3), trained on the train wishes only, gives a soft 18-dim vector that
    goes into INV-4 unchanged.
  - **L-deranged:** the latent of another test wish.
  - **L-zero:** uniform 1/3 per key.
  - **Oracle:** the true categories, which is the receiver's ceiling.
- **Measures:**
  - channel fidelity: per-key and all-six accuracy of what arrives (argmax for L);
  - exact success with INV-4 at budget 100 (paired over the 60 test wishes);
  - sender cost: seconds per wish for L (two forward passes) vs S (generation).
- **Criteria:**
  - **C1:** L > L-deranged on exact success (sign test, p < 0.05). The receiver uses the latent's content.
  - **C2:** L vs S. Report fidelity, success and cost. **L is preferred only if its success is ≥ S − 2 at a lower
    sender cost.** Otherwise the structured channel stays.

## Amendment 20:30, before any S-v2 output exists: the S channel failed for a harness reason
- **What happened:** job 8-0016 produced **0 of 60** answers containing JSON. The instruction-tuned model was prompted
  as a raw completion, without its chat template, and echoed the wish.
- **Fix:** this is a harness error, not a measurement of the structured channel, so C2 is not scored against S-v1.
  - **S-v2** uses the model's own chat template (`json_chat`), a "JSON only" instruction, and the same keys and
    values; greedy decoding as before. Job 8-0017, prompt `var/inv4/prompts-structured2.json`.
  - C2 is scored against S-v2.
- **C1 (L vs L-deranged) is unaffected** and is scored now.
- **S-v1 numbers are reported as they are.**

## LAT-1b (pre-registered 21:57, before any paraphrase exists): phrasing-diverse fitting
- **Sender-written paraphrases:** the same frozen Gemma, chat template, writes 3 rewrites each of 300 train wishes
  (random.Random(11)). Job 8-0018.
- **Labels** come from the wish generator's categories. The paraphrase never sees them, so there is no answer
  leakage. Test wishes are never paraphrased.
- **Second job:** EOL latents of the paraphrases. The adapter is then refitted on train wishes plus paraphrases.
- **Criteria (same test set as LAT-1a):**
  - C1b: L-b > L-deranged, p < 0.05;
  - C2b: L-b ≥ S-v2 − 2 exact, at lower sender cost.
- **Also reported:** test per-key fidelity of L-b vs L.
