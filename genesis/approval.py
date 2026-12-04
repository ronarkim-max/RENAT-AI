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


def load_trust_root(path: str | Path | None = None) -> dict[str, str]:
    path = Path(path or os.environ.get("RENAT_TRUST_ROOT", "")).expanduser()
    if not path or not path.is_file():
        raise ContractError("no trust root configured (set RENAT_TRUST_ROOT to an approvers.json outside agent reach)")
    data = json.loads(path.read_text("utf-8"))
    return {a["approver_id"]: a["public_key"] for a in data.get("approvers", [])}


def payload(release_id: str, checkpoint_sha256: str, comparison: dict, ttl_s: int = 3600) -> dict:
    now = int(time.time())
    return {"action": "promote", "release_id": release_id, "checkpoint_sha256": checkpoint_sha256,
            "comparison_sha256": sha256_obj(comparison), "nonce": secrets.token_hex(16), "issued_at": now,
            "expires_at": now + min(ttl_s, MAX_TTL_S)}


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
