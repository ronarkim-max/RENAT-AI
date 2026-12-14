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
import urllib.request
from pathlib import Path

from .modules import load as load_module
from .util import ContractError

SESSION_FILE = ".table-session.json"


class Table:
    def __init__(self, url: str, token: str):
        if not url.startswith(("http://127.0.0.1:", "http://localhost:")):
            raise ContractError("Table link is local-only")
        self.url, self.token = url.rstrip("/"), token

    @classmethod
    def from_work(cls, work_dir: str | Path) -> "Table":
        info = json.loads((Path(work_dir) / SESSION_FILE).read_text(encoding="utf-8"))
        return cls(info["url"], info["token"])

    def _req(self, path: str, body: dict | None = None, timeout: float = 120) -> dict:
        data = None if body is None else json.dumps(body).encode()
        headers = {"content-type": "application/json", "x-renat-token": self.token}
        req = urllib.request.Request(self.url + path, data=data, headers=headers, method="GET" if body is None else "POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:  # 409 etc. carry a JSON reason
            return json.loads(e.read() or b"{}") | {"http_status": e.code}

    def _text(self, path: str, timeout: float = 120) -> str:
        req = urllib.request.Request(self.url + path, headers={"x-renat-token": self.token})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            return (e.read() or b"").decode("utf-8")

    def work(self) -> dict:
        return self._req("/api/work")

    # ---------------------------------------------------------------- Act (short text over the same graph)
    def act_view(self, around: list[str] | None = None, depth: int = 1) -> str:
        """The work (or `around` some nodes within `depth` connections) as Act text."""
        from urllib.parse import quote
        q = f"?around={quote(','.join(around))}&depth={int(depth)}" if around else ""
        return self._text("/api/act" + q)

    def act_spec(self, module: str | None = None) -> str:
        """Lazy help: the statements and module names, or one module's ports and values."""
        from urllib.parse import quote
        return self._text("/api/act/spec" + (f"?module={quote(module)}" if module else ""))

    def act_grammar(self) -> str:
        """GBNF (llama.cpp grammar) of Act for this Table's modules: decode under it to write valid lines."""
        return self._text("/api/act/grammar")

    def act(self, text: str, origin: str = "ai:renat-genesis", dry: bool = False, probe: list[str] | None = None,
            replace: bool = False, around: list[str] | None = None, depth: int = 1, command_id: str | None = None) -> dict:
        """Apply Act lines as one revision (the same rules as `command`: protection → a waiting candidate).
        dry=True measures without changing the work; probe=["node.port"] returns those outputs' one-line digests."""
        import uuid
        if not origin.startswith(("ai:", "tool:")):
            raise ContractError("RENAT AI commands carry an ai:/tool: origin")
        head = self.work()["head"]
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
        return self._req("/api/act", body, timeout=600)

    def world_events(self, node: str, *, frm: float | None = None, to: float | None = None, min_speed: float | None = None,
                     kind: str | None = None, thing: int | None = None, limit: int | None = None) -> dict:
        """A world's contacts one by one (Table V2-IMPL-46/48, GET /api/world-events): time (s, motion clock), the two
        things (world parts; -1 floor or still solid), strike or slide, speed (m/s), place, each thing's material.
        Read from the render's own simulation; bound to the returned render hash and revision. Ask only for what is
        needed (time range, least speed, kind, thing, limit — the hardest kept)."""
        from urllib.parse import urlencode
        q = {"node": node, "from": frm, "to": to, "min_speed": min_speed, "kind": kind, "thing": thing, "limit": limit}
        return self._req("/api/world-events?" + urlencode({k: v for k, v in q.items() if v is not None}))

    def probe(self, node: str, port: str | None = None, segs: int = 8) -> str:
        """One output as one line: level, peak, pitch, brightness per stretch, onsets (only its upstream renders)."""
        from urllib.parse import quote
        return self._text(f"/api/probe?node={quote(node)}" + (f"&port={quote(port)}" if port else "") + f"&segs={int(segs)}").strip()

    def _bytes(self, path: str, timeout: float = 300) -> tuple[bytes, dict]:
        req = urllib.request.Request(self.url + path, headers={"x-renat-token": self.token})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                from urllib.parse import unquote
                axes = r.headers.get("x-renat-axes")
                return r.read(), (json.loads(unquote(axes)) if axes else {})
        except urllib.error.HTTPError as e:
            raise ContractError((e.read() or b"").decode("utf-8", "replace"))

    def look(self, node: str, port: str | None = None, start: float | None = None, end: float | None = None) -> tuple[bytes, dict]:
        """The sense itself, not a summary: a PNG of one output's waveform and log-frequency spectrogram over
        [start, end) s, and its axes. A critic that has not looked or listened says so (ARTISTIC_INTELLIGENCE)."""
        return self._bytes("/api/look" + self._range(node, port, start, end))

    def listen(self, node: str, port: str | None = None, start: float | None = None, end: float | None = None) -> tuple[bytes, dict]:
        """The same range as a WAV (32-bit float, mono) and its axes."""
        return self._bytes("/api/listen" + self._range(node, port, start, end))

    @staticmethod
    def _range(node: str, port: str | None, start: float | None, end: float | None) -> str:
        from urllib.parse import quote
        q = f"?node={quote(node)}" + (f"&port={quote(port)}" if port else "")
        return q + (f"&from={start}" if start is not None else "") + (f"&to={end}" if end is not None else "")

    def films(self) -> list[dict]:
        """The work's films, newest first: revision, hash, `current` (of the work as it is now), size, frames.
        Films are made by the person at the workspace; one revision gives the same film every time."""
        return self._req("/api/films")

    def film_file(self, film_id: str, name: str = "film.mp4") -> bytes:
        """One file of a film: film.mp4, sound.wav, film.json or a frame (frame-00042.png), to look at or listen to."""
        from urllib.parse import quote
        return self._bytes(f"/api/films/{quote(film_id)}/{quote(name)}")[0]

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
        return self._req("/api/render")

    def proposals(self) -> list:
        return self._req("/api/proposals")

    def command(self, ops: list, label: str, origin: str = "ai:renat-genesis", command_id: str | None = None) -> dict:
        """An ordinary typed command (e.g. a parameter suggestion). Table checks revision, protection, ranges.
        The agent token can only act as `ai:`/`tool:` — Table refuses an agent that claims to be human."""
        import uuid
        if not origin.startswith(("ai:", "tool:")):
            raise ContractError("RENAT AI commands carry an ai:/tool: origin")
        head = self.work()["head"]
        return self._req("/api/commit", {"commandId": command_id or f"genesis-{uuid.uuid4().hex[:12]}", "expectedRevision": head["revision"],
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
