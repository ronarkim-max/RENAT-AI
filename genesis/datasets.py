"""Real data acquisition + the verified creative data engine (Creative Corpus, same registry).

1. import_tate(): Tate collection metadata (CC0-1.0, github.com/tategallery/collection). Keeps time-based,
   light, sound, kinetic and digital works; records title/artist/year/medium only (no images — not CC0).
   Rights: metadata CC0 → reference/analysis/train/redistribute; images explicitly excluded.
2. media_cooccurrence(): media-kind co-occurrence statistics of real artworks (wiki record).
3. data_engine(): brief seeds = real artwork medium sets × principle library → plan (any planner) →
   execute → self-analysis → self-revision → creation + revision records with measured quality.
   Every engine output is origin=model_output: it enters training ONLY via signed human curation.
4. export_training_jsonl(): curated evidence → chat-format JSONL for QLoRA, with locked-bench leak check.
"""
from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path

from . import analyze as A
from . import corpus
from .compile import compile_plan
from .ir import doc_hash
from .util import ContractError, sha256_file, sha256_obj

MEDIA_RX = {
    "sound": r"\bsound|audio|speaker|loudspeaker|music",
    "image": r"\bvideo|film|projection|projector|monitor|television|digital|slide",
    "light": r"\blight|neon|fluorescent|\bled\b|lamp|bulb",
    "space": r"kinetic|motor|mechan|installation|\bfan\b|wind",
}
EXCLUDE_RX = re.compile(r"watercolou?r", re.I)


def classify_medium(medium: str) -> list[str]:
    m = EXCLUDE_RX.sub("", medium or "")
    return [k for k, rx in MEDIA_RX.items() if re.search(rx, m, re.I)]


def import_tate(csv_path: str | Path, reg, *, source_commit: str, limit: int | None = None) -> dict:
    csv_path = Path(csv_path)
    with open(csv_path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    kept = 0
    for r in rows:
        kinds = classify_medium(r.get("medium", ""))
        if not kinds:
            continue
        kept += 1
        if limit and kept > limit:
            break
        reg.append({"id": f"tate-{r['accession_number']}", "kind": "source", "origin": "public_licensed",
                    "task": r["title"], "principle": "", "summary": r["medium"], "media_kinds": kinds,
                    "artist": r["artist"], "year": r["year"], "url": r["url"],
                    "family": f"tate-{(r['year'] or '0000')[:3]}0s", "split": "train",
                    "rights": {"license": "CC0-1.0", "consent": True, "uses": ["reference", "analysis", "train", "redistribute"],
                               "note": "Tate collection METADATA is CC0; images are NOT included and not licensed",
                               "source": f"github.com/tategallery/collection@{source_commit}", "file_sha256": sha256_file(csv_path)},
                    "verification": {"status": "passed", "by": "source-metadata (publisher states not curatorially complete)"}})
    return {"rows": len(rows), "kept_time_based": kept}


def media_cooccurrence(reg) -> dict:
    co, single = {}, {}
    for r in reg.records():
        ks = r.get("media_kinds")
        if r["kind"] != "source" or not ks:
            continue
        for k in ks:
            single[k] = single.get(k, 0) + 1
        for i, a in enumerate(sorted(ks)):
            for b in sorted(ks)[i + 1:]:
                co[f"{a}+{b}"] = co.get(f"{a}+{b}", 0) + 1
    return {"single": single, "pairs": dict(sorted(co.items(), key=lambda x: -x[1]))}


# principle library: mechanism descriptions (agent-written ⇒ model_output until a human curates them)
PRINCIPLES = {
    "resource_competition": ["a fixed pool is divided by need, so one channel grows only when the other yields",
                             "고정된 총량을 필요에 따라 나누어 한쪽이 커지면 다른 쪽이 양보한다"],
    "lotka_volterra": ["hunters multiply when food is plenty and starve when it runs out, in endless rounds",
                       "먹잇감이 늘면 사냥꾼이 불어나고 먹이가 줄면 굶주리는 순환"],
    "wind_rotor": ["moving air is caught by blades and converted into rotation and electricity",
                   "움직이는 공기를 날개로 붙잡아 회전과 전기로 바꾼다"],
    "damped_oscillator": ["a body pulled back toward rest overshoots, swings, and loses energy each swing",
                          "제자리로 당겨지는 물체가 넘치고 흔들리며 매번 에너지를 잃는다"],
    "sir": ["an outbreak moves through a population until enough are immune that it burns out",
            "면역을 얻은 이가 충분해질 때까지 집단을 휩쓸고 지나가는 유행"],
    "kuramoto": ["many clocks with slightly different tempos nudge one another until they tick together",
                 "빠르기가 조금씩 다른 시계들이 서로를 밀고 당겨 함께 째깍이게 된다"],
    "gray_scott": ["an activator and an inhibitor spreading at unequal rates self-organise into a living texture",
                   "활성 물질과 억제 물질이 서로 다른 빠르기로 번지며 스스로 결을 만든다"],
}
KIND_MEDIA = {"sound": ["sound", "소리"], "image": ["moving image", "영상"], "light": ["light", "빛"], "space": ["a 3D sculpture", "3차원 조형"]}


def brief_seeds(reg, n: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    srcs = [r for r in reg.records() if r["kind"] == "source" and r.get("media_kinds")]
    out = []
    for i in range(n):
        s = rng.choice(srcs)
        kinds = [k for k in s["media_kinds"] if k != "space"][:2] or ["sound", "image"]
        if len(kinds) == 1:
            kinds.append(rng.choice([k for k in ("sound", "image", "light") if k != kinds[0]]))
        p = rng.choice(sorted(PRINCIPLES))
        lang = rng.randrange(2)
        media = (" and " if lang == 0 else "와 ").join(KIND_MEDIA[k][lang] for k in kinds)
        desc = PRINCIPLES[p][lang]
        brief = (f"After the media of '{s['task'][:60]}' ({s['artist']}, {s['year']}): {desc}, as {media}." if lang == 0 else
                 f"'{s['task'][:60]}'({s['artist']}, {s['year']})의 매체 구성에서 출발: {desc}. 표현은 {media}.")
        out.append({"brief": brief, "principle": p, "media": kinds, "source_id": s["id"], "source_hash": s["hash"]})
    return out


def data_engine(reg, planner, seeds: list[dict], *, author: str, revise_steps: int = 4) -> dict:
    stats = {"n": 0, "valid": 0, "revised_better": 0, "quality_before": [], "quality_after": []}
    for i, s in enumerate(seeds):
        stats["n"] += 1
        try:
            plan = planner(s["brief"])
            compile_plan(plan)
        except Exception as e:  # noqa: BLE001
            corpus.add_revision(reg, f"engine-fail-{i}-{sha256_obj(s)[:8]}", parent=s["source_id"], failure=f"planner: {e}"[:200],
                                fix="none (no valid plan)", before={"score": 0.0}, after={"score": 0.0}, family="engine")
            continue
        stats["valid"] += 1
        r = A.revise(plan, steps=revise_steps, max_evals=24)
        q0 = r["trace"][0].get("quality", 0.0)
        stats["quality_before"].append(q0)
        stats["quality_after"].append(r["quality"])
        cid = f"engine-{i}-{sha256_obj(s)[:8]}"
        doc = compile_plan(r["plan"], work_id=cid, intent=s["brief"], duration_s=6.0)
        g = {"valid": True, "score": r["quality"], "kind": "self-quality (not a bench score)", "analysis": {
             "dead_laws": r["analysis"]["dead_laws"], "causal": r["analysis"]["causal"]}}
        rec = corpus.add_creation(reg, cid, plan=r["plan"], ir_hash=doc_hash(doc), artifacts={}, grade=g, author=author,
                                  brief=s["brief"], family=f"engine-{s['principle']}")
        reg_plan = {"brief": s["brief"], "plan": r["plan"], "inspired_by": s["source_id"]}
        (Path(reg.path).parent / "engine-plans").mkdir(exist_ok=True)
        (Path(reg.path).parent / "engine-plans" / f"{cid}.json").write_text(json.dumps(reg_plan, ensure_ascii=False))
        if r["quality"] > q0 + 1e-3:
            stats["revised_better"] += 1
            corpus.add_revision(reg, f"rev-{cid}", parent=rec["id"], failure=f"self-quality {q0:.3f}",
                                fix="; ".join(t["edit"] for t in r["trace"][1:] if "stop" not in t["edit"]),
                                before={"score": q0}, after={"score": r["quality"]}, family=f"engine-{s['principle']}")
    for k in ("quality_before", "quality_after"):
        v = stats[k]
        stats[k] = round(sum(v) / len(v), 4) if v else None
    return stats


def export_training_jsonl(reg, out_path: str | Path, locked_briefs: list[str]) -> dict:
    """Only signed-curated evidence derived from creations, as chat examples (system/user/assistant)."""
    from .backends import SYSTEM
    from .plandsl import leak_check
    by_hash = {r["hash"]: r for r in reg.records()}
    rows = []
    for r in reg.records():
        if r["kind"] != "evidence" or r["split"] != "train" or not r.get("curation") or "derived_from" not in r:
            continue
        src = by_hash.get(r["derived_from"])
        plan_file = Path(reg.path).parent / "engine-plans" / f"{src['id']}.json" if src else None
        if not plan_file or not plan_file.exists():
            continue
        item = json.loads(plan_file.read_text())
        rows.append({"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": item["brief"]},
                                  {"role": "assistant", "content": json.dumps(item["plan"], ensure_ascii=False)}],
                     "provenance": {"evidence": r["hash"], "creation": src["hash"], "curator": r["curation"]["by"]}})
    if not rows:
        raise ContractError("no curated examples to export (curation requires a signed human approval)")
    leak_check([x["messages"][1]["content"] for x in rows], locked_briefs)
    Path(out_path).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    return {"examples": len(rows), "sha256": sha256_file(out_path)}
