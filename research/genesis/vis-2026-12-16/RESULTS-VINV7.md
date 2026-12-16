# VIS-INV-7 results (12-17 01:54 KST): self-discovery of correspondences. Primary met narrowly; the picture is mixed

Prereg: `PREREG-VINV7.md` (01:42). Script: `scripts/vis/vinv7.py`. Data: `vinv7.json` (the full 72-row gate table).

- **Sanity check:** the known real pair (law regularity ↔ visual regularity) ranks **1st of 72** by the gate (+0.187),
  found without any agent hint.
- **Six candidates have gate > 0.05.** The next three, all onto *visual scale*:

| candidate | gate | transfer (mean of 12) | cells for ops a/b (4) | cells for the other ops (8) |
|---|---|---|---|---|
| law step ↔ scale | +0.156 | −0.013 | +0.27 to +0.30 | −0.08 to −0.36 |
| law gain ↔ scale | +0.129 | −0.062 | +0.20 to +0.24 | −0.12 to −0.38 |
| law regularity ↔ scale (reversed) | +0.121 | **+0.063** | +0.08 to +0.20 | −0.16 to +0.24 |

- **Primary** (at least one of the top 3 with gate > 0.05 and transfer > +0.05): **met, by law regularity ↔ visual
  scale reversed (+0.063).** Narrowly, and not robustly across operators.
- **What the cells show:**
  - For the pass-through operators (a/b) the law knowledge helps strongly in every discovered pair. "The output
    carries a part's level" is medium-independent.
  - For combining operators (add/sub/mul/max) it often hurts. *How* two levels combine differs between dynamics and
    images unless the relation itself is shared.
  - So the gate detects shared *ordinal structure*, but the transfer of *combination rules* is per relation and per
    operator.
- **Honest summary of the cross-media line (VIS-INV-1 to 7):**
  - (i) The *method* transfers (A).
  - (ii) Weights and tokens do not (B, INV-2).
  - (iii) Within-medium relational extrapolation is strong (INV-3/3b), but that is not transfer.
  - (iv) Operator knowledge transfers for genuinely shared relations (INV-4 REG) and harms for nominal ones.
  - (v) A zero-shot agreement gate finds the shared relation unaided and rejects nominal ones (INV-6 sign 6/6; INV-7
    rank 1).
  - (vi) It does not yet decide per operator.
- **Next, designed from this:** gate per (relation, operator) on law-only agreement measured *on that operator's*
  seen effects in a third medium, or by contrast. In two media, the withheld operator cannot be checked by
  construction. That points to adding a **third medium** (for example audio or motion) so that agreement on one pair
  of media can license transfer into the third.
