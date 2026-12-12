"""RENAT Creative Corpus — built ON the Experience registry (no second store).

Record kinds used: source (artwork / paper metadata + rights), creation (own executed work with
IR hash, artifacts, bench grade), human_eval (blind ratings), revision (failure → fix, with diff).
Rights are per-use: reference / analysis / train / redistribute. Unknown rights ⇒ reference only.
Model-made creations are origin=model_output and never enter training automatically; a curated,
human-verified derivative record is required (curate_for_training).
"""
from __future__ import annotations

import csv
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np

from .util import ContractError, sha256_file, sha256_obj

# Seed metadata (facts only, no content acquired). Rights = agent assessment, pending human legal review.
SEED_SOURCES = [
    {"id": "src-lotka-1925", "title": "Elements of Physical Biology", "creator": "Alfred J. Lotka", "year": 1925,
     "type": "book", "principle": "lotka_volterra", "rights_note": "published 1925; public domain in the US (pre-1929)",
     "license": "public-domain-us", "uses": ["reference", "analysis"]},
    {"id": "src-volterra-1926", "title": "Fluctuations in the abundance of a species considered mathematically", "creator": "Vito Volterra",
     "year": 1926, "type": "paper", "venue": "Nature 118", "principle": "lotka_volterra",
     "rights_note": "1926 publication; US public domain", "license": "public-domain-us", "uses": ["reference", "analysis"]},
    {"id": "src-kermack-1927", "title": "A contribution to the mathematical theory of epidemics", "creator": "W. O. Kermack, A. G. McKendrick",
     "year": 1927, "type": "paper", "venue": "Proc. R. Soc. A 115", "principle": "sir",
     "rights_note": "1927 publication; US public domain", "license": "public-domain-us", "uses": ["reference", "analysis"]},
    {"id": "src-betz-1920", "title": "Das Maximum der theoretisch möglichen Ausnützung des Windes durch Windmotoren", "creator": "Albert Betz",
     "year": 1920, "type": "paper", "principle": "wind_rotor", "rights_note": "1920 publication; US public domain",
     "license": "public-domain-us", "uses": ["reference", "analysis"]},
    {"id": "src-turing-1952", "title": "The chemical basis of morphogenesis", "creator": "Alan M. Turing", "year": 1952, "type": "paper",
     "venue": "Phil. Trans. R. Soc. B 237", "principle": "gray_scott", "rights_note": "in copyright; cite only",
     "license": "unknown", "uses": ["reference"]},
    {"id": "src-pearson-1993", "title": "Complex patterns in a simple system", "creator": "John E. Pearson", "year": 1993, "type": "paper",
     "venue": "Science 261", "principle": "gray_scott", "rights_note": "in copyright; cite only", "license": "unknown", "uses": ["reference"]},
    {"id": "src-kuramoto-1975", "title": "Self-entrainment of a population of coupled non-linear oscillators", "creator": "Yoshiki Kuramoto",
     "year": 1975, "type": "paper", "principle": "kuramoto", "rights_note": "in copyright; cite only", "license": "unknown",
     "uses": ["reference"]},
    {"id": "art-xenakis-pithoprakta", "title": "Pithoprakta", "creator": "Iannis Xenakis", "year": 1956, "type": "music",
     "principle": "statistical mechanics (gas kinetics) → orchestral glissandi", "rights_note": "in copyright; describe/analyse only",
     "license": "unknown", "uses": ["reference"]},
    {"id": "art-lucier-room", "title": "I Am Sitting in a Room", "creator": "Alvin Lucier", "year": 1969, "type": "sound work",
     "principle": "damped_oscillator (room resonance by re-recording)", "rights_note": "in copyright", "license": "unknown",
     "uses": ["reference"]},
    {"id": "art-reich-pendulum", "title": "Pendulum Music", "creator": "Steve Reich", "year": 1968, "type": "process music",
     "principle": "pendulum dynamics + acoustic feedback", "rights_note": "in copyright", "license": "unknown", "uses": ["reference"]},
    {"id": "art-jansen-strandbeest", "title": "Strandbeest", "creator": "Theo Jansen", "year": 1990, "type": "kinetic sculpture",
     "principle": "wind_rotor (wind-powered linkage locomotion)", "rights_note": "in copyright", "license": "unknown",
     "uses": ["reference"]},
    {"id": "art-eliasson-weather", "title": "The weather project", "creator": "Olafur Eliasson", "year": 2003, "type": "light installation",
     "principle": "monochromatic light + haze (atmospheric optics)", "rights_note": "in copyright", "license": "unknown",
     "uses": ["reference"]},
    {"id": "art-sims-creatures", "title": "Evolved Virtual Creatures", "creator": "Karl Sims", "year": 1994, "type": "simulation art",
     "principle": "evolutionary search + rigid-body physics", "rights_note": "in copyright", "license": "unknown", "uses": ["reference"]},
]


def add_source(reg, meta: dict) -> dict:
    lic = meta.get("license", "unknown")
    uses = meta.get("uses", ["reference"])
    if lic == "unknown" and set(uses) - {"reference"}:
        raise ContractError(f"{meta['id']}: unknown rights allow reference only")
    return reg.append({"id": meta["id"], "kind": "source", "origin": "public_licensed" if lic != "unknown" else "human",
                       "task": meta["title"], "principle": meta.get("principle", ""), "summary": json.dumps(meta, ensure_ascii=False),
                       "family": f"source-{meta.get('principle', 'misc')}", "split": "dev",
                       "rights": {"license": lic, "consent": lic != "unknown", "uses": uses, "note": meta.get("rights_note", ""),
                                  "review": "pending-human-legal-review"},
                       "verification": {"status": "unverified", "by": "agent-metadata"}})


def add_creation(reg, cid: str, *, plan: dict, ir_hash: str, artifacts: dict, grade: dict | None, author: str,
                 brief: str, family: str) -> dict:
    # anything not made by a human (model or agent) is model_output: never auto-trained
    origin = "human" if author.startswith("human") else "model_output"
    return reg.append({"id": cid, "kind": "creation", "origin": origin, "task": brief, "family": family, "split": "dev",
                       "plan_hash": sha256_obj(plan), "ir_hash": ir_hash, "artifacts": artifacts, "grade": grade,
                       "author": author, "rights": {"license": "self-generated", "consent": True, "uses": ["reference", "analysis"]},
                       "verification": {"status": "passed" if grade and grade.get("valid") else "failed", "by": "creative-bench-v2"}})


def add_revision(reg, rid: str, *, parent: str, failure: str, fix: str, before: dict, after: dict, family: str) -> dict:
    return reg.append({"id": rid, "kind": "revision", "origin": "simulation", "task": f"revise {parent}", "family": family,
                       "split": "dev", "parent": parent, "failure": failure, "fix": fix, "before": before, "after": after,
                       "rights": {"license": "self-generated", "consent": True, "uses": ["reference", "analysis"]},
                       "verification": {"status": "passed" if after.get("score", 0) > before.get("score", 0) else "failed",
                                        "by": "creative-bench-v2"}})


def curate_for_training(reg, creation_id: str, *, approval: dict, trust: dict[str, str] | None = None, note: str = "") -> dict:
    """The ONLY path from a model/agent creation into training data: a SIGNED human curation decision
    (genesis.approval.curation_payload) bound to the exact record hash. Nonces are single-use."""
    from . import approval as _approval
    trust = trust if trust is not None else _approval.load_trust_root()
    recs = reg.verified_records()
    src = next((r for r in recs if r["id"] == creation_id), None)
    if (src is None or src["kind"] != "creation" or src["verification"]["status"] != "passed"
            or src["split"] != "dev" or src["rights"]["consent"] is not True):
        raise ContractError("only verified creations can be curated")
    used = {r.get("curation", {}).get("nonce") for r in recs if r.get("curation")}
    recorded_at = int(time.time())
    curator = _approval.verify_action(approval, trust, action="curate",
                                      binding={"record_hash": src["hash"], "decision": "approve_train",
                                               "note_sha256": sha256_obj(note)}, used_nonces=used)
    return reg.append({"id": f"curated-{creation_id}", "kind": "evidence", "origin": "human", "task": src["task"],
                       "family": src["family"], "split": "train", "derived_from": src["hash"], "note": note,
                       "curation": {"by": curator, "nonce": approval["payload"]["nonce"],
                                    "recorded_at": recorded_at, "payload": approval["payload"], "signature": approval["signature"]},
                       "rights": {"license": "self-generated", "consent": True, "uses": ["reference", "analysis", "train"]},
                       "verification": {"status": "passed", "by": curator}})


# ------------------------------------------------------------------ blind human evaluation kit
def comparison_rounds(names, rng):
    """Round robin with one appearance per round (+ one bye for odd n).
    Orient the edges on a random circle. Opposite pairs break ties randomly, so
    every item has at most one extra appearance on either side.
    """
    order = list(names)
    rng.shuffle(order)
    n = len(order)
    if n < 2 or len(set(order)) != n:
        raise ContractError("distinct media identifiers required")
    positions = list(range(n))
    if n % 2:
        positions.append(None)
    pairs = []
    for _ in range(len(positions)-1):
        block = []
        for k in range(len(positions)//2):
            i, j = positions[k], positions[-1-k]
            if i is None or j is None:
                continue
            delta = 2*((j-i) % n)
            if delta > n or (delta == n and rng.random() < .5):
                i, j = j, i
            block.append((order[i], order[j]))
        rng.shuffle(block)
        pairs.extend(block)
        positions = [positions[0], positions[-1], *positions[1:-1]]
    return pairs


def blind_kit(items: dict[str, Path], out_dir: Path, *, seed: int = 0, criteria=("coherence", "surprise", "preference"),
              allow_abstain=False, balanced_order=False) -> dict:
    """items: {condition_id: media file}. Writes anonymized copies + all pairs sheet; the key goes in a
    separate file that must NOT be given to raters. Returns the key hash for the registry."""
    out_dir = Path(out_dir)
    rater = out_dir / "for_raters"
    if len(items) < 2 or any(not isinstance(k, str) or not k.strip() for k in items):
        raise ContractError("at least two distinct named conditions required")
    if (out_dir / "KEY_DO_NOT_SHARE.json").exists():
        raise ContractError("a comparison kit may not overwrite an existing key")
    rater.mkdir(parents=True, exist_ok=False)
    options = "left/right/tie/skip" if allow_abstain else "left/right/tie"
    rng = random.Random(seed)
    ids = list(items)
    codes = rng.sample(range(100, 999), len(ids))
    key = {}
    for cid, code in zip(ids, codes):
        src = Path(items[cid])
        name = f"{code}{src.suffix}"
        shutil.copyfile(src, rater / name)
        key[name] = {"condition": cid, "sha256": sha256_file(src)}
    names = sorted(key)
    if balanced_order:
        pairs = comparison_rounds(names, rng)
    else:
        pairs = [(a, b) if rng.random() < 0.5 else (b, a) for i, a in enumerate(names) for b in names[i + 1:]]
        rng.shuffle(pairs)
    with open(rater / "pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "left", "right", *[f"{c}_winner({options})" for c in criteria], "rater_id", "consent(yes/no)"])
        for i, (a, b) in enumerate(pairs):
            w.writerow([i, a, b] + [""] * (len(criteria) + 2))
    with (out_dir / "KEY_DO_NOT_SHARE.json").open("x", encoding="utf8") as f:
        json.dump(key, f, indent=1, ensure_ascii=False)
    (rater / "INSTRUCTIONS.txt").write_text(
        f"Open each pair and judge each criterion ({options}). Do not look up file origins.\n"
        + ("Use skip when unable to judge. A tie means judged equally.\n" if allow_abstain else "") +
        "Write your anonymous rater id and consent (yes) to allow storing your ratings for RENAT research.\n")
    return {"n_items": len(ids), "n_pairs": len(pairs), "key_sha256": sha256_obj(key), "criteria": list(criteria)}


def import_ratings(reg, kit_dir: Path, ratings_csv: Path, *, criteria=("coherence", "surprise", "preference"),
                   allow_abstain=False, expected_key_sha256=None) -> dict:
    """Pass the separately recorded key hash to bind media to condition labels.
    Missing votes remain errors. Only an explicit skip in the optional protocol abstains.
    """
    kit_dir = Path(kit_dir)
    key = json.loads((kit_dir / "KEY_DO_NOT_SHARE.json").read_text(encoding="utf8"))
    digest = sha256_obj(key)
    if expected_key_sha256 is not None and digest != expected_key_sha256:
        raise ContractError("unexpected rating key")
    conditions = [v.get("condition") for v in key.values()]
    if (len(key) < 2 or any(not isinstance(k, str) or not k.strip() for k in conditions)
            or len(set(conditions)) != len(key)):
        raise ContractError("invalid or duplicate rating condition")
    options = "left/right/tie/skip" if allow_abstain else "left/right/tie"
    for name, entry in key.items():
        if (Path(name).name != name or sha256_file(kit_dir / "for_raters" / name) != entry["sha256"]):
            raise ContractError("rating kit no longer matches its key")
    wins = {c: {} for c in criteria}
    counted = {c: {} for c in criteria}
    appearances, batch, seen = {}, [], set()
    with open(ratings_csv, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        required = ["left", "right", "rater_id", "consent(yes/no)", *[f"{c}_winner({options})" for c in criteria]]
        if len(set(fields)) != len(fields) or not set(required) <= set(fields):
            raise ContractError("missing or duplicate rating columns")
        for row in reader:
            if (row.get("consent(yes/no)") or "").strip().lower() != "yes":
                continue
            left, right = row.get("left"), row.get("right")
            rater = (row.get("rater_id") or "").strip()
            if not rater or left not in key or right not in key or left == right:
                raise ContractError("invalid rating pair or anonymous rater id")
            vote = {c: (row.get(f"{c}_winner({options})") or "").strip().lower() for c in criteria}
            if any(v not in options.split("/") for v in vote.values()):
                raise ContractError("invalid rating or missing judgment")
            if allow_abstain and not any(v != "skip" for v in vote.values()):
                continue
            pair = sorted([left, right])
            rid = "heval-" + sha256_obj([digest, rater, pair])
            if rid in seen:
                raise ContractError("duplicate rating for one rater and pair")
            seen.add(rid)
            L, R = key[left]["condition"], key[right]["condition"]
            for side, cond in (("left", L), ("right", R)):
                appearances[cond] = appearances.get(cond, 0) + 1
                for c, v in vote.items():
                    if v == "skip":
                        continue
                    counted[c][cond] = counted[c].get(cond, 0) + 1
                    points = .5 if v == "tie" else float(v == side)
                    wins[c][cond] = wins[c].get(cond, 0.) + points
            batch.append({"id": rid, "kind": "human_eval", "origin": "human", "task": f"{L} vs {R}",
                          "family": f"heval-{kit_dir.name}", "split": "dev", "rater": rater,
                          "kit_hash": digest, "pair": [left, right], "judgement": vote,
                          "rights": {"license": "user-owned", "consent": True, "uses": ["analysis"] if allow_abstain else ["reference", "analysis"]},
                          "verification": {"status": "passed", "by": "rater-consent"}})
    reg.append_many(batch)
    rates = {c: {k: round(v / counted[c][k], 4) for k, v in w.items()} for c, w in wins.items()}
    result = {"ratings": len(batch), "appearances": appearances, "win_rate": rates}
    if allow_abstain:
        result["counted"] = counted
    return result


def corpus_stats(reg) -> dict:
    recs = reg.records()
    kinds = {}
    for r in recs:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    train_ok = reg.training_manifest()
    return {"records": len(recs), "by_kind": kinds, "train_eligible": len(train_ok["records"]),
            "excluded": train_ok["excluded"], "sources_reference_only": sum(1 for r in recs if r["kind"] == "source"
                                                                             and r["rights"].get("uses") == ["reference"]),
            "mean_creation_score": float(np.mean([r["grade"]["score"] for r in recs if r["kind"] == "creation" and r.get("grade")]))
            if any(r["kind"] == "creation" and r.get("grade") for r in recs) else None}
