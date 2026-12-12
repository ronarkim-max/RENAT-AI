"""Experience registry — ONE store for Second Brain (evidence), LLM Wiki (verified summary),
Third Brain (cross-domain hypothesis), AI Dreaming (conflicts/failures/learning candidates), runs,
and the RENAT Creative Corpus (source works/papers, own creations, human evaluations, revisions).

Append-only JSONL with a hash chain. Retrieval and training manifests are *derived* views of the
same records, so there is no duplicated memory store.
"""
from __future__ import annotations

import errno
import json
import os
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


def _lock(stream, timeout=10.0):
    """Serialize cooperating local writers and readers on the registry itself.

    The descriptor is never shared. Closing it (also on a process exit) releases
    the OS lock. Use this same handle for I/O: Windows byte locks are mandatory.
    """
    stream.seek(0)
    if os.name == "nt":
        import msvcrt
        def attempt():
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        def attempt():
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    deadline = time.monotonic() + timeout
    while True:
        try:
            attempt()
            return
        except OSError as e:
            if e.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            if time.monotonic() >= deadline:
                raise ContractError("experience registry is busy") from e
            time.sleep(.01)


def _read_rows(stream):
    stream.seek(0)
    return [json.loads(line.decode("utf-8")) for line in stream if line.strip()]


class ExperienceRegistry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.touch(exist_ok=True)

    # ------------------------------------------------------------ write
    def records(self) -> list[dict]:
        with self.path.open("rb") as stream:
            _lock(stream)
            return _read_rows(stream)

    def append(self, rec: dict) -> dict:
        return self.append_many([rec])[0]

    def append_many(self, batch: list[dict]) -> list[dict]:
        """Validate the whole batch and append it under the same local file lock."""
        if not batch:
            return []
        with self.path.open("a+b") as stream:
            _lock(stream)
            existing = self._verified(_read_rows(stream))
            ids = {r["id"] for r in existing}
            prev = existing[-1]["hash"] if existing else None
            used = {r["curation"]["nonce"] for r in existing if r.get("curation")}
            rows = []
            for item in batch:
                rec = self._prepare(item, prev)
                if rec["id"] in ids:
                    raise ContractError(f"duplicate experience id {rec['id']}")
                if rec.get("curation"):
                    nonce = rec["curation"].get("nonce")
                    if not isinstance(nonce, str) or not nonce or nonce in used:
                        raise ContractError("missing or repeated curation nonce")
                    used.add(nonce)
                ids.add(rec["id"])
                rows.append(rec)
                prev = rec["hash"]
            data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
            stream.seek(0, os.SEEK_END)
            if stream.tell():
                stream.seek(-1, 2)
                if stream.read(1) != b"\n":
                    data = "\n" + data
            stream.write(data.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        return rows

    @staticmethod
    def _prepare(rec: dict, prev: str | None) -> dict:
        rec = dict(rec)
        for k in REQUIRED:
            if k not in rec:
                raise ContractError(f"experience missing {k}")
        if rec["kind"] not in KINDS or rec["origin"] not in ORIGINS or rec["split"] not in SPLITS:
            raise ContractError("invalid kind/origin/split")
        r = rec["rights"]
        if "license" not in r or "consent" not in r:
            raise ContractError("rights needs license and consent")
        if not isinstance(r["consent"], bool):
            raise ContractError("rights.consent must be a boolean")
        if "uses" in r and (not isinstance(r["uses"], list) or not set(r["uses"]) <= USES):
            raise ContractError(f"rights.uses must be subset of {sorted(USES)}")
        if rec["kind"] == "source" and "uses" not in r:
            raise ContractError("source records must declare rights.uses")
        if rec["verification"].get("status") not in ("passed", "failed", "unverified"):
            raise ContractError("verification.status invalid")
        rec.setdefault("created", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        rec["prev"] = prev
        rec.pop("hash", None)
        rec["hash"] = sha256_obj(rec)
        return rec

    def verify(self) -> int:
        return len(self.verified_records())

    def verified_records(self) -> list[dict]:
        """The caller consumes exactly the snapshot whose chain was checked."""
        return self._verified(self.records())

    @staticmethod
    def _verified(recs):
        ids = set()
        prev = None
        for r in recs:
            body = {k: v for k, v in r.items() if k != "hash"}
            if ("prev" not in r or r["prev"] != prev or sha256_obj(body) != r.get("hash")
                    or r["id"] in ids):
                raise ContractError(f"experience chain broken at {r['id']}")
            ids.add(r["id"])
            prev = r["hash"]
        return recs

    def usable_records(self, use: str) -> list[dict]:
        """Non-training views never include evaluation-only entries."""
        if use not in ("reference", "analysis"):
            raise ContractError("expected reference or analysis")
        return [r for r in self.verified_records()
                if r["split"] in ("train", "dev") and r["verification"]["status"] == "passed"
                and r["rights"]["consent"] is True and use in r["rights"].get("uses", [])]

    # ------------------------------------------------------------ derived views
    def search(self, query: str, k: int = 5, kinds=("evidence", "wiki", "hypothesis")) -> list[dict]:
        """Lexical retrieval over verified knowledge (search-before-train baseline)."""
        q = _tokens(query)
        scored = []
        for r in self.usable_records("reference"):
            if r["kind"] not in kinds:
                continue
            text = " ".join(str(r.get(f, "")) for f in ("task", "principle", "observation", "summary"))
            s = len(q & _tokens(text))
            if s:
                scored.append((s, r["id"], r))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [r for *_, r in scored[:k]]

    def leak_audit(self) -> dict:
        return self._audit(self.verified_records())

    @staticmethod
    def _audit(records):
        fams: dict[str, set] = {}
        for r in records:
            fams.setdefault(r["family"], set()).add(r["split"])
        leaks = sorted(f for f, s in fams.items() if "train" in s and s & {"holdout", "locked"})
        return {"families": len(fams), "leaks": leaks}

    def training_manifest(self) -> dict:
        """Eligible train records + exclusion reasons. Raises if a family leaks into held-out splits."""
        return self._manifest(self.verified_records())

    def _manifest(self, records: list[dict]) -> dict:
        audit = self._audit(records)
        if audit["leaks"]:
            raise ContractError(f"family leak train↔holdout: {audit['leaks']}")
        included, content, excluded = [], [], {}
        for r in records:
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
    if r["rights"].get("consent") is not True or r["rights"].get("license") not in ALLOWED_LICENSES:
        return "rights"
    if "uses" in r["rights"] and "train" not in r["rights"]["uses"]:
        return "rights_use_not_train"
    if r["verification"].get("status") != "passed":
        return "unverified"
    return None


def _tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[\w가-힣]+", s.lower()) if len(t) > 1}
