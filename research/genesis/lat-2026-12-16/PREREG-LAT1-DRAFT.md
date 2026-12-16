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
