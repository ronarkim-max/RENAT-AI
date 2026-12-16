# ACE-Step 1.5 code review before the offline evaluation (12-16 23:16 KST)

Pinned code: commit ca1e85fe. Weights: HF revision 19671f40. Evaluation driver: `scripts/pc/ace_eval.py`.

## Network and side effects
- **Downloads:** the downloader entry points (`ensure_main_model`, `ensure_dit_model`, `ensure_vae_model`) are
  replaced by a function that raises, in both modules that import them.
  - The main-model check is replaced by one that does not require the 1.7 B LM, so the missing LM can never trigger
    an auto-download.
  - The offline environment (HF, Transformers, ModelScope) is set before any import, and proxies are removed.
- **Model `.py` files** (`acestep/models/turbo/*`): no `requests`, `urllib`, `socket`, `subprocess`, `os.system` or
  `exec`.
- **File writes:**
  - Expected: outputs, plus `_sync_model_code_if_needed`.
  - Observed: the checkpoint's `modeling_acestep_v15_turbo.py` (sha `c1ab0dd5…`) differs from the repository's
    `acestep/models/turbo/modeling_acestep_v15_turbo.py` (sha `71b22e01…`). That function will copy the
    repository's version **into the checkpoint folder**.
  - This is a local file change to the downloaded checkpoint's code, not to the weights. The downloaded originals'
    hashes are recorded in `APPROVED-ITEMS.md` §7, so the change is traceable.

## Licences seen in the code
- Repository: MIT ("Copyright (c) 2026 ACEStep").
- The model files carry an **Apache-2.0** header ("Copyright 2025 The ACESTEO Team"). Both are permissive; the
  Apache-2.0 NOTICE and attribution obligations apply to anything derived from those files.
