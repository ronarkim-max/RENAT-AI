"""Genesis ↔ Renat Table V2 link (LCE-01 01-draft.2) — the RENAT AI side of live capability extension.

RENAT AI reads a running Table (work, render observations) and submits capability proposals: a sealed
module (source + manifest + fixture tests) plus what it suggests doing with it. Table validates the
module in its own isolated runtime, shows it to the human and applies it only on an explicit decision.
The agent token in <work>/.table-session.json cannot apply proposals or act as a human (Table enforces it).
This module never writes a work directly and holds no editor, scheduler or UI logic (Table owns those).

Act (Table V2 V2-IMPL-22, 2026-12-12): the same work graph as short text — read a part (`act_view`), write
lines that Table lowers to its typed commands and commits as one revision (`act`, strict: any error applies
nothing), measure a change before making it (`act(..., dry=True, probe=[...])`). `act_grammar()` is a GBNF
for constrained decoding (module names → their value names and kinds); `probe()` reads one output as one line.
A `faust` node runs a Faust program (V2-IMPL-24), its libraries included (physical models, filters, reverbs:
Table links the math they call); wire its controls by name (`x -> body.freq`). `faust_check()` compiles one
without changing anything.

    python -m genesis table inspect --work DIR
    python -m genesis table propose MODULE_DIR --work DIR --intent TEXT [--origin ai:renat-genesis] [--suggest FILE.json]

`origin` must say who authored the module: `ai:renat-genesis` for RENAT AI's own synthesis, or
`ai:dev-external(<model>)` when a replaceable development model wrote it — never the same label.
"""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

from .modules import load as load_module
from .util import ContractError

SESSION_FILE = ".table-session.json"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ContractError("unexpected redirect from Table")


class Table:
    def __init__(self, url: str, token: str):
        origin = re.fullmatch(r"http://(?:127\.0\.0\.1|localhost):([0-9]{1,5})/?", url)
        if not origin or not 0 < int(origin[1]) <= 65535:
            raise ContractError("Table link is local-only")
        self.url, self.token = url.rstrip("/"), token
        self._local = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        self._observed: dict | None = None

    @classmethod
    def from_work(cls, work_dir: str | Path) -> "Table":
        info = json.loads((Path(work_dir) / SESSION_FILE).read_text(encoding="utf-8"))
        return cls(info["url"], info["token"])

    def _request(self, path, body, timeout, *, text=False, observe=False):
        data = None if body is None else json.dumps(body).encode()
        headers = {"content-type": "application/json", "x-renat-token": self.token}
        req = urllib.request.Request(self.url + path, data=data, headers=headers, method="GET" if data is None else "POST")
        try:
            with self._local.open(req, timeout=timeout) as r:
                raw = r.read()
                rev = r.headers.get("X-Renat-Revision")
                digest = r.headers.get("X-Renat-Hash")
        except urllib.error.HTTPError as e:
            with e:
                raw = e.read()
                return raw.decode("utf-8") if text else json.loads(raw or b"{}") | {"http_status": e.code}
        value = raw.decode("utf-8") if text else json.loads(raw)
        if observe:
            if rev is None and digest is None:
                # Older Table: never attach a head fetched AFTER a view to that view.
                # Pin a head then re-read, so an intervening edit can only be refused.
                self.work()
                return self._request(path, None, timeout, text=text)
            if (not re.fullmatch(r"[0-9]{1,16}", rev or "")
                    or not re.fullmatch(r"[0-9a-f]{64}", digest or "")):
                raise ContractError("invalid Table observation revision")
            self._observed = {"revision": int(rev), "hash": digest}
        return value

    def _req(self, path: str, body: dict | None = None, timeout: float = 120) -> dict:
        return self._request(path, body, timeout)

    def _text(self, path: str, timeout: float = 120) -> str:
        return self._request(path, None, timeout, text=True)

    def work(self) -> dict:
        view = self._req("/api/work")
        self._observed = dict(view["head"])
        return view

    def _basis(self, expected: dict | None) -> dict:
        # Never silently refresh a decision onto edits the caller has not seen.
        # For concurrent plans on one client, explicitly pass each view's head.
        if expected is not None:
            return expected
        if self._observed is None:
            return self.work()["head"]
        return self._observed

    def _submit(self, path, body, *, dry=False, timeout=120):
        result = self._req(path, body, timeout=timeout)
        if not dry and result.get("ok") and result.get("head") and not result.get("reused"):
            self._observed = dict(result["head"])
        return result

    # ---------------------------------------------------------------- Act (short text over the same graph)
    def act_view(self, around: list[str] | None = None, depth: int = 1) -> str:
        """The work (or `around` some nodes within `depth` connections) as Act text."""
        from urllib.parse import quote
        q = f"?around={quote(','.join(around))}&depth={int(depth)}" if around else ""
        return self._request("/api/act" + q, None, 120, text=True, observe=True)

    def act_spec(self, module: str | None = None) -> str:
        """Lazy help: the statements and module names, or one module's ports and values."""
        from urllib.parse import quote
        return self._text("/api/act/spec" + (f"?module={quote(module)}" if module else ""))

    def act_grammar(self) -> str:
        """GBNF (llama.cpp grammar) of Act for this Table's modules: decode under it to write valid lines."""
        return self._text("/api/act/grammar")

    def act(self, text: str, origin: str = "ai:renat-genesis", dry: bool = False, probe: list[str] | None = None,
            replace: bool = False, around: list[str] | None = None, depth: int = 1, command_id: str | None = None,
            *, expected: dict | None = None) -> dict:
        """Apply Act lines as one revision (the same rules as `command`: protection → a waiting candidate).
        dry=True measures without changing the work; probe=["node.port"] returns those outputs' one-line digests."""
        import uuid
        if not origin.startswith(("ai:", "tool:")):
            raise ContractError("RENAT AI commands carry an ai:/tool: origin")
        head = self._basis(expected)
        body = {"text": text, "origin": origin, "expected": {"revision": head["revision"], "hash": head["hash"]},
                "commandId": command_id or f"genesis-act-{uuid.uuid4().hex[:12]}"}
        if dry:
            body["dry"] = True
        if probe:
            body["probe"] = list(probe)
        if replace:
            body["replace"] = True
            if around:
                body["around"], body["depth"] = list(around), int(depth)
        return self._submit("/api/act", body, dry=dry, timeout=600)

    def probe(self, node: str, port: str | None = None, segs: int = 8) -> str:
        """One output as one line: level, peak, pitch, brightness per stretch, onsets (only its upstream renders)."""
        from urllib.parse import quote
        path = f"/api/probe?node={quote(node)}" + (f"&port={quote(port)}" if port else "") + f"&segs={int(segs)}"
        # A measurement may be part of an older plan. Do not advance an existing edit basis.
        return self._request(path, None, 120, text=True, observe=self._observed is None).strip()

    def faust_check(self, code: str) -> dict:
        """Compile a Faust program in Table (nothing changes): inputs, outputs, controls (k1..k4 order) or the message."""
        return self._req("/api/faust/check", {"code": code})

    def observe(self, since: dict | None = None) -> tuple[str, dict]:
        """The adopted observation for a model (OBS G2/G3: typed digest with edge ids, ~1/23 of /api/work's tokens,
        16/16 edits like the full content): returns (text, view). With `since` (an earlier view) the text is only
        the delta. The view stays available for exact queries and for expectedRevision/expectedHash."""
        from . import table_digest
        v = self.work()
        return (table_digest.delta(since, v) if since else table_digest.digest(v, kinds=True, edge_ids=True)), v

    def render(self) -> dict:
        return self._request("/api/render", None, 120, observe=self._observed is None)

    def proposals(self) -> list:
        return self._req("/api/proposals")

    def command(self, ops: list, label: str, origin: str = "ai:renat-genesis", command_id: str | None = None,
            *, expected: dict | None = None) -> dict:
        """An ordinary typed command (e.g. a parameter suggestion). Table checks revision, protection, ranges.
        Defaults to the last observed or successfully committed revision. Use expected=view["head"]
        when interleaving multiple plans. A conflict stays pending until the work is observed again.
        The agent token can only act as `ai:`/`tool:` — Table refuses an agent that claims to be human."""
        import uuid
        if not origin.startswith(("ai:", "tool:")):
            raise ContractError("RENAT AI commands carry an ai:/tool: origin")
        head = self._basis(expected)
        return self._submit("/api/commit", {"commandId": command_id or f"genesis-{uuid.uuid4().hex[:12]}", "expectedRevision": head["revision"],
                                         "expectedHash": head["hash"], "origin": origin, "label": label, "ops": ops})

    def propose(self, module_dir: str | Path, intent: str, origin: str = "ai:renat-genesis",
                suggest: dict | None = None, rationale: str | None = None) -> dict:
        d = Path(module_dir)
        man = load_module(d)  # sealed and self-consistent before it leaves RENAT AI
        if not (d / "fixture.json").exists():
            raise ContractError("a proposal must carry its own fixture tests")
        names = ["module.json", "fixture.json"] + [f["path"] for f in man["source"]["files"]]
        files = {n: (d / n).read_text(encoding="utf-8") for n in names}
        body = {"intent": intent, "origin": origin, "files": files}
        if suggest:
            body["suggest"] = suggest
        if rationale:
            body["rationale"] = rationale
        return self._req("/api/proposals", body, timeout=600)


def cli(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="genesis table")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect")
    i.add_argument("--work", required=True)
    p = sub.add_parser("propose")
    p.add_argument("module_dir")
    p.add_argument("--work", required=True)
    p.add_argument("--intent", required=True)
    p.add_argument("--origin", default="ai:renat-genesis")
    p.add_argument("--suggest")
    p.add_argument("--rationale")
    a = ap.parse_args(argv)
    t = Table.from_work(a.work)
    if a.cmd == "inspect":
        w = t.work()
        print(json.dumps({"head": w["head"], "nodes": {k: v["module"][:12] for k, v in w["content"]["nodes"].items()},
                          "palette": [m["id"] for m in w["palette"]]}, indent=1))
    else:
        sug = json.loads(Path(a.suggest).read_text(encoding="utf-8")) if a.suggest else None
        r = t.propose(a.module_dir, a.intent, a.origin, sug, a.rationale)
        print(json.dumps({k: r.get(k) for k in ("id", "status", "error", "module", "evidence")}, indent=1))
    return 0
