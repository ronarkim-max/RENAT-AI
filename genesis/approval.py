"""Cryptographic human approval for releases (replaces G0's `approved_by="human:…"` string check).

- A human runs `python -m genesis keygen --out ~/.renat/approver.key` on their own machine. The
  private key never enters the repo or the agent sandbox; only the public key is added to a trust root.
- An approval is an Ed25519 signature over a canonical payload binding release id, checkpoint
  hash, the exact comparison report hash, a nonce and an expiry. Promotion verifies all of it and
  records the nonce so an approval cannot be replayed or reused for a different checkpoint.

Limit (stated, not hidden): this proves possession of a trusted private key. It is only as strong
as the trust root's write protection — keep the trust root outside any agent-writable location
(RENAT_TRUST_ROOT on a path the agent cannot write, or protected branch + CODEOWNERS). The
repository's `trust/approvers.json` is a template and ships empty.
"""
from __future__ import annotations

import base64
import json
import os
import secrets
import time
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .util import ContractError, canonical, sha256_obj

MAX_TTL_S = 24 * 3600


def keygen(private_path: str | Path, approver_id: str) -> dict:
    private_path = Path(private_path).expanduser()
    if private_path.exists():
        raise ContractError(f"{private_path} exists; refusing to overwrite a key")
    key = Ed25519PrivateKey.generate()
    private_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(private_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption()))
    return {"approver_id": approver_id, "public_key": _pub_b64(key.public_key())}


def _pub_b64(pub: Ed25519PublicKey) -> str:
    return base64.b64encode(pub.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode()


REPO = Path(__file__).resolve().parent.parent
AGENT_WRITABLE = [REPO, Path("/tmp"), Path("/var/tmp")]


def trust_root_problems(path: Path) -> list[str]:
    """Why a trust root file must NOT be trusted (empty list = acceptable)."""
    probs = []
    rp = path.resolve()
    for root in AGENT_WRITABLE:
        try:
            rp.relative_to(root.resolve())
            probs.append(f"inside agent-writable area {root}")
        except ValueError:
            pass
    st = rp.stat()
    if st.st_mode & 0o022:
        probs.append("group/world-writable file")
    if rp.parent.stat().st_mode & 0o022:
        probs.append("group/world-writable directory")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        probs.append("not owned by the current user")
    pin = os.environ.get("RENAT_TRUST_ROOT_SHA256")
    if pin:
        import hashlib
        if hashlib.sha256(rp.read_bytes()).hexdigest() != pin:
            probs.append("sha256 does not match RENAT_TRUST_ROOT_SHA256 pin")
    else:
        probs.append("no RENAT_TRUST_ROOT_SHA256 pin set")
    return probs


def load_trust_root(path: str | Path | None = None, *, allow_unsafe: bool = False) -> dict[str, str]:
    """Load approver public keys. Refuses roots an agent could have written (repo, /tmp), loose permissions,
    or a file whose hash differs from the human-set pin. `allow_unsafe` exists only for tests."""
    raw = path or os.environ.get("RENAT_TRUST_ROOT", "")
    if not raw:
        raise ContractError("no trust root configured (set RENAT_TRUST_ROOT to an approvers.json outside agent reach)")
    path = Path(raw).expanduser()
    if not path.is_file():
        raise ContractError(f"trust root {path} not found")
    probs = trust_root_problems(path)
    if probs and not allow_unsafe:
        raise ContractError(f"trust root rejected: {probs}")
    data = json.loads(path.read_text("utf-8"))
    return {a["approver_id"]: a["public_key"] for a in data.get("approvers", [])}


def payload(release_id: str, checkpoint_sha256: str, comparison: dict, ttl_s: int = 3600) -> dict:
    now = int(time.time())
    return {"action": "promote", "release_id": release_id, "checkpoint_sha256": checkpoint_sha256,
            "comparison_sha256": sha256_obj(comparison), "nonce": secrets.token_hex(16), "issued_at": now,
            "expires_at": now + min(ttl_s, MAX_TTL_S)}


def curation_payload(record_hash: str, decision: str, note: str, ttl_s: int = 3600) -> dict:
    """Signed decision that one Experience record may (or may not) enter training data."""
    if decision not in ("approve_train", "reject"):
        raise ContractError("decision must be approve_train or reject")
    now = int(time.time())
    return {"action": "curate", "record_hash": record_hash, "decision": decision, "note_sha256": sha256_obj(note),
            "nonce": secrets.token_hex(16), "issued_at": now, "expires_at": now + min(ttl_s, MAX_TTL_S)}


def verify_action(approval: dict, trust: dict[str, str], *, action: str, binding: dict, used_nonces: set[str]) -> str:
    """Generic verifier: signature, trust, freshness, nonce, and every binding field must match the payload."""
    return _check_action(approval, trust, action, binding, used_nonces, int(time.time()))


def verify_receipt(receipt: dict, trust: dict[str, str], record_hash: str, note: str, used: set[str]) -> None:
    """Recheck an already recorded curation, including current trust and original validity window.

    This does not authorize a new action. Local recording time is not a trusted timestamp.
    """
    body = receipt.get("payload") or {}
    when = receipt.get("recorded_at")
    if (type(when) is not int or when > int(time.time()) or not receipt.get("nonce")
            or body.get("nonce") != receipt["nonce"]):
        raise ContractError("incomplete curation receipt: renewed approval required")
    signed = {"approver_id": receipt["by"], "payload": body, "signature": receipt["signature"]}
    binding = {"record_hash": record_hash, "decision": "approve_train", "note_sha256": sha256_obj(note)}
    _check_action(signed, trust, "curate", binding, used, when)


def _check_action(approval, trust, action, binding, used_nonces, now):
    aid = approval.get("approver_id")
    if aid not in trust:
        raise ContractError(f"approver {aid!r} not in trust root")
    body = approval.get("payload") or {}
    pub = Ed25519PublicKey.from_public_bytes(base64.b64decode(trust[aid]))
    try:
        pub.verify(base64.b64decode(approval.get("signature", "")), canonical(body).encode())
    except (InvalidSignature, ValueError) as e:
        raise ContractError("approval signature invalid") from e
    bad = [k for k, v in binding.items() if body.get(k) != v]
    if body.get("action") != action:
        bad.append("action")
    if not body.get("issued_at", 0) <= now <= body.get("expires_at", 0):
        bad.append("fresh")
    if body.get("expires_at", 0) - body.get("issued_at", 0) > MAX_TTL_S:
        bad.append("ttl")
    if body.get("nonce") in used_nonces:
        bad.append("nonce_unused")
    if bad:
        raise ContractError(f"approval rejected: {bad}")
    return aid


def sign(private_path: str | Path, approver_id: str, body: dict) -> dict:
    key = serialization.load_pem_private_key(Path(private_path).expanduser().read_bytes(), password=None)
    sig = key.sign(canonical(body).encode())
    return {"approver_id": approver_id, "payload": body, "signature": base64.b64encode(sig).decode()}


def verify(approval: dict, trust: dict[str, str], *, release_id: str, checkpoint_sha256: str, comparison: dict,
           used_nonces: set[str]) -> str:
    aid = approval.get("approver_id")
    if aid not in trust:
        raise ContractError(f"approver {aid!r} not in trust root")
    body = approval.get("payload") or {}
    pub = Ed25519PublicKey.from_public_bytes(base64.b64decode(trust[aid]))
    try:
        pub.verify(base64.b64decode(approval.get("signature", "")), canonical(body).encode())
    except (InvalidSignature, ValueError) as e:
        raise ContractError("approval signature invalid") from e
    now = int(time.time())
    checks = {"action": body.get("action") == "promote", "release": body.get("release_id") == release_id,
              "checkpoint": body.get("checkpoint_sha256") == checkpoint_sha256,
              "comparison": body.get("comparison_sha256") == sha256_obj(comparison),
              "fresh": body.get("issued_at", 0) <= now <= body.get("expires_at", 0),
              "ttl": body.get("expires_at", 0) - body.get("issued_at", 0) <= MAX_TTL_S,
              "nonce_unused": body.get("nonce") not in used_nonces}
    bad = [k for k, v in checks.items() if not v]
    if bad:
        raise ContractError(f"approval rejected: {bad}")
    return aid
