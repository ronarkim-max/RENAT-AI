"""LAT-1b (PREREG-LAT1-DRAFT.md, LAT-1b section): refit the latent adapter on train wishes + sender paraphrases.
  python scripts/laws/lat1b.py <wishes.jsonl> <latent.npz> <para-latent.npz> <para-texts.json> <structured2.npz> <inv4_dir> <out.json>"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import lat1


def main(wishes, latent, platent, ptexts, structured, inv4_dir, out):
    W = [json.loads(l) for l in open(wishes, encoding="utf-8")]; by = {w["text"]: w for w in W}
    P = json.load(open(ptexts, encoding="utf-8")); zp = np.load(platent, allow_pickle=True)
    extra = []; seen = set()
    for p in P:
        if p["text"] in seen or p["src"] not in by or by[p["src"]]["split"] != "train":
            continue
        seen.add(p["text"]); extra.append({**by[p["src"]], "text": p["text"], "paraphrase": True})
    # write an augmented wishes file and a merged latent file, then run LAT-1a's scorer unchanged
    aug = Path(out).with_suffix(".wishes.jsonl"); aug.write_text("\n".join(json.dumps(w, ensure_ascii=False) for w in W + extra), encoding="utf-8")
    zl = np.load(latent, allow_pickle=True); mp = Path(out).with_suffix(".latent.npz")
    np.savez(mp, phrases=np.concatenate([zl["phrases"], zp["phrases"]]), eol_mid=np.concatenate([zl["eol_mid"], zp["eol_mid"]]), eol_last=np.concatenate([zl["eol_last"], zp["eol_last"]]))
    print(json.dumps({"train_wishes": sum(w["split"] == "train" for w in W), "paraphrases_added": len(extra)}), flush=True)
    lat1.main(str(aug), str(mp), structured, inv4_dir, out)


if __name__ == "__main__":
    main(*sys.argv[1:8])
