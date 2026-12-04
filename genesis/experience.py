"""Experience registry — ONE store for Second Brain (evidence), LLM Wiki (verified summary),
Third Brain (cross-domain hypothesis), AI Dreaming (conflicts/failures/learning candidates), runs,
and the RENAT Creative Corpus (source works/papers, own creations, human evaluations, revisions).

Append-only JSONL with a hash chain. Retrieval and training manifests are *derived* views of the
same records, so there is no duplicated memory store.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .util import ContractError, sha256_obj

KINDS = ("evidence", "wiki", "hypothesis", "dream", "run", "source", "creation", "human_eval", "revision")
USES = {"reference", "analysis", "train", "redistribute"}
ORIGINS = ("human", "oracle", "simulation", "public_licensed", "model_output", "external_service", "dream")
NEVER_TRAIN_ORIGINS = {"model_output", "external_service", "dream"}  # LEARNING.md: no auto-inclusion
SPLITS = ("train", "dev", "holdout", "locked")
ALLOWED_LICENSES = {"self-generated", "user-owned", "CC0-1.0", "CC-BY-4.0", "Apache-2.0", "MIT"}
REQUIRED = ("id", "kind", "origin", "task", "family", "split", "rights", "verification")


class ExperienceRegistry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)

    # ------------------------------------------------------------ write
    def records(self) -> list[dict]:
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line]

    def append(self, rec: dict) -> dict:
        rec = dict(rec)
        for k in REQUIRED:
            if k not in rec:
                raise ContractError(f"experience missing {k}")
        if rec["kind"] not in KINDS or rec["origin"] not in ORIGINS or rec["split"] not in SPLITS:
            raise ContractError("invalid kind/origin/split")
        r = rec["rights"]
        if "license" not in r or "consent" not in r:
            raise ContractError("rights needs license and consent")
        if "uses" in r and not set(r["uses"]) <= USES:
            raise ContractError(f"rights.uses must be subset of {sorted(USES)}")
        if rec["kind"] == "source" and "uses" not in r:
            raise ContractError("source records must declare rights.uses")
        if rec["verification"].get("status") not in ("passed", "failed", "unverified"):
            raise ContractError("verification.status invalid")
        existing = self.records()
        if any(x["id"] == rec["id"] for x in existing):
            raise ContractError(f"duplicate experience id {rec['id']}")
        rec.setdefault("created", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        rec["prev"] = existing[-1]["hash"] if existing else None
        rec.pop("hash", None)
        rec["hash"] = sha256_obj(rec)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        return rec

    def verify(self) -> int:
        prev = None
        recs = self.records()
        for r in recs:
            body = {k: v for k, v in r.items() if k != "hash"}
            if r["prev"] != prev or sha256_obj(body) != r["hash"]:
                raise ContractError(f"experience chain broken at {r['id']}")
            prev = r["hash"]
        return len(recs)

    # ------------------------------------------------------------ derived views
    def search(self, query: str, k: int = 5, kinds=("evidence", "wiki", "hypothesis")) -> list[dict]:
        """Lexical retrieval over verified knowledge (search-before-train baseline)."""
        q = _tokens(query)
        scored = []
        for r in self.records():
            if r["kind"] not in kinds:
                continue
            text = " ".join(str(r.get(f, "")) for f in ("task", "principle", "observation", "summary"))
            s = len(q & _tokens(text))
            if s:
                scored.append((s, r["verification"]["status"] == "passed", r["id"], r))
        scored.sort(key=lambda x: (-x[0], not x[1], x[2]))
        return [r for *_, r in scored[:k]]

    def leak_audit(self) -> dict:
        fams: dict[str, set] = {}
        for r in self.records():
            fams.setdefault(r["family"], set()).add(r["split"])
        leaks = sorted(f for f, s in fams.items() if "train" in s and s & {"holdout", "locked"})
        return {"families": len(fams), "leaks": leaks}

    def training_manifest(self) -> dict:
        """Eligible train records + exclusion reasons. Raises if a family leaks into held-out splits."""
        audit = self.leak_audit()
        if audit["leaks"]:
            raise ContractError(f"family leak train↔holdout: {audit['leaks']}")
        included, content, excluded = [], [], {}
        for r in self.records():
            reason = _ineligible(r)
            if reason:
                excluded[reason] = excluded.get(reason, 0) + 1
            else:
                included.append(r["hash"])
                content.append({k: v for k, v in r.items() if k not in ("created", "prev", "hash")})
        # manifest_hash pins exact registry entries; content_hash is time-independent (reproducible)
        return {"records": included, "excluded": excluded, "manifest_hash": sha256_obj(included),
                "content_hash": sha256_obj(content)}


def _ineligible(r: dict) -> str | None:
    if r["split"] != "train":
        return "not_train_split"
    if r["kind"] in ("dream", "run"):
        return f"kind_{r['kind']}"
    if r["origin"] in NEVER_TRAIN_ORIGINS:
        return f"origin_{r['origin']}"
    if not r["rights"].get("consent") or r["rights"].get("license") not in ALLOWED_LICENSES:
        return "rights"
    if "uses" in r["rights"] and "train" not in r["rights"]["uses"]:
        return "rights_use_not_train"
    if r["verification"].get("status") != "passed":
        return "unverified"
    return None


def _tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[\w가-힣]+", s.lower()) if len(t) > 1}
