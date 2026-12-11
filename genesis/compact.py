"""Compact plan surface (CPS): a line-oriented, declarative spelling of plan_v2 that lowers deterministically to the
same plan_v2 dict, which the unchanged (locked) compiler then checks. Absorbed ideas, not code:
  - Sculta (wrong-nebula/sculta): short pipe-like DSL + GBNF grammar + semantic references instead of guessed IDs.
  - Type-constrained decoding (Muendler et al., PLDI 2025): references are resolved through port types, ambiguity
    is an error, never a guess.
  - Beyond Plain MCP (2026): short declarative surfaces with typed return shapes cut tokens without losing success.

Syntax (one statement per line, '#' comments):
    src  <id> <shape> [k=v ...]
    law  <id> <kind> [physical|artistic] [k=v ...]
    media <id> <type> [k=v ...]
    <ref> > <ref>                      # route; a ref is id.port, or bare id when the node has exactly one port
                                       # on that side (one output for a source of the route, one input for a target)
Relation to genesis.plandsl (G1-prep): plandsl is the closed, quantized token language of the in-house sequence model
(lossy numbers, no references); CPS is the lossless LLM-facing spelling with typed references and a grammar.
Nothing here changes what is valid: lowering only spells the same plan; compile_plan stays the judge."""
from __future__ import annotations

import json
import re

from .laws import LAW_SPECS, MEDIA_SPECS, SOURCE_SHAPES
from .util import ContractError

_NUM = re.compile(r"^-?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


def _val(s: str):
    if _NUM.match(s):
        f = float(s)
        return int(f) if re.fullmatch(r"-?\d+", s) else f
    if s in ("true", "false"):
        return s == "true"
    try:
        return json.loads(s)
    except ValueError:
        return s


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v) if isinstance(v, float) else str(v)
    if isinstance(v, str) and re.fullmatch(r"[A-Za-z_][\w./-]*", v) and v not in ("true", "false"):
        return v
    return json.dumps(v, separators=(",", ":"), ensure_ascii=False)


def _ports(plan: dict):
    outs, ins = {}, {}
    for s in plan.get("sources", []):
        outs[s["id"]] = ["out"]
        ins[s["id"]] = []
    for lw in plan.get("laws", []):
        spec = LAW_SPECS.get(lw.get("kind"), {"in": [], "out": []})
        outs[lw["id"]], ins[lw["id"]] = list(spec["out"]), list(spec["in"])
    for m in plan.get("media", []):
        spec = MEDIA_SPECS.get(m.get("type"), {"in": [], "out": []})
        outs[m["id"]], ins[m["id"]] = list(spec.get("out", [])), list(spec["in"])
    return outs, ins


def to_compact(plan: dict, *, elide: bool = True) -> str:
    lines = []
    for s in plan.get("sources", []):
        kv = " ".join(f"{k}={_fmt(v)}" for k, v in s.items() if k not in ("id", "shape"))
        lines.append(f"src {s['id']} {s['shape']}" + (f" {kv}" if kv else ""))
    for lw in plan.get("laws", []):
        parts = [f"law {lw['id']} {lw['kind']}"]
        if "mode" in lw:
            parts.append(lw["mode"])
        parts += [f"{k}={_fmt(v)}" for k, v in (lw.get("params") or {}).items()]
        lines.append(" ".join(parts))
    for m in plan.get("media", []):
        parts = [f"media {m['id']} {m['type']}"] + [f"{k}={_fmt(v)}" for k, v in (m.get("params") or {}).items()]
        lines.append(" ".join(parts))
    outs, ins = _ports(plan)
    for a, b in plan.get("routes", []):
        if elide:
            ai, _, ap = a.partition(".")
            bi, _, bp = b.partition(".")
            if outs.get(ai) == [ap]:
                a = ai
            if ins.get(bi) == [bp]:
                b = bi
        lines.append(f"{a} > {b}")
    return "\n".join(lines)


def from_compact(text: str) -> dict:
    """Lower CPS text to a plan_v2 dict. Raises ContractError on syntax errors or unresolvable references."""
    plan = {"sources": [], "laws": [], "media": [], "routes": []}
    raw_routes = []
    for n, line in enumerate(text.splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if ">" in line and not line.startswith(("src ", "law ", "media ")):
            a, _, b = line.partition(">")
            a, b = a.strip(), b.strip()
            if not a or not b or " " in a or " " in b:
                raise ContractError(f"cps line {n}: bad route '{line}'")
            raw_routes.append((n, a, b))
            continue
        tok = line.split()
        head = tok[0]
        if head not in ("src", "law", "media") or len(tok) < 3:
            raise ContractError(f"cps line {n}: expected src/law/media <id> <kind> ...")
        nid, kind, rest = tok[1], tok[2], tok[3:]
        kv = {}
        mode = None
        for t in rest:
            if "=" in t:
                k, _, v = t.partition("=")
                kv[k] = _val(v)
            elif head == "law" and t in ("physical", "artistic") and mode is None:
                mode = t
            else:
                raise ContractError(f"cps line {n}: unexpected token '{t}'")
        if head == "src":
            plan["sources"].append(dict({"id": nid, "shape": kind}, **kv))
        elif head == "law":
            d = {"id": nid, "kind": kind}
            if mode:
                d["mode"] = mode
            if kv:
                d["params"] = kv
            plan["laws"].append(d)
        else:
            d = {"id": nid, "type": kind}
            if kv:
                d["params"] = kv
            plan["media"].append(d)
    outs, ins = _ports(plan)
    for n, a, b in raw_routes:
        plan["routes"].append([_resolve(a, outs, "output", n), _resolve(b, ins, "input", n)])
    if not plan["sources"]:
        del plan["sources"]
    return plan


def _resolve(ref: str, ports: dict, side: str, n: int) -> str:
    if "." in ref:
        return ref  # explicit; the compiler judges it
    if ref not in ports:
        raise ContractError(f"cps line {n}: unknown id '{ref}'")
    p = ports[ref]
    if len(p) != 1:
        raise ContractError(f"cps line {n}: '{ref}' has {len(p)} {side} ports {p}; write {ref}.<port>")
    return f"{ref}.{p[0]}"


def spec_text() -> str:
    """The CPS vocabulary for a system prompt: same information as backends.SYSTEM's JSON spec, line form."""
    laws = "\n".join(f"  {k}({','.join(v['in'])}) -> {','.join(v['out'])} | {' '.join(v['params'])}"
                     for k, v in LAW_SPECS.items())
    media = "\n".join(f"  {k}({','.join(v['in'])})" for k, v in MEDIA_SPECS.items())
    return (f"law kinds (inputs) -> outputs | params:\n{laws}\nmedia types (inputs):\n{media}\n"
            f"source shapes: {' '.join(SOURCE_SHAPES)} (one output: out)")


SYSTEM_CPS = (
    "You are the planner of RENAT AI's Creative World. Return ONLY a plan in this line format:\n"
    "src <id> <shape> [k=v ...]\nlaw <id> <kind> [physical|artistic] [k=v ...]\nmedia <id> <type> [k=v ...]\n"
    "a.out_port > b.in_port   (a route line: source node id and output port, '>', target node id and input port; the port may be\n"
    "  left out when that node has a single output (source side) or a single input (target side))\n"
    "Write all src lines, then law lines, then media lines, then route lines; nothing else.\n"
    "Use real mechanisms: each law kind implements a scientific principle; route law outputs to media inputs. "
    "Signals into media should be 0..1 (use linear_map laws for scaling). Every law input must be routed exactly once.\n"
)


def system_cps() -> str:
    return SYSTEM_CPS + spec_text()


def gbnf() -> str:
    """GBNF for CPS (llama.cpp): kinds/types/shapes are closed enums; ids and ports are identifiers (scope is checked
    at lowering, as in staged type-constrained decoding). Sections are ordered and bounded by the same limits the
    plan_v2 JSON schema has (sources <= 6, laws <= 8, media 1..6, routes <= 24), so generation always terminates.
    Rule names use hyphens only."""
    alt = lambda xs: " | ".join(json.dumps(x) for x in sorted(xs))
    return "\n".join([
        'root ::= (src "\\n"){0,6} (law "\\n"){0,8} (media "\\n"){1,6} (route "\\n"){0,23} route "\\n"?',
        'src ::= "src " id " " shape kvs',
        'law ::= "law " id " " kind mode? kvs',
        'media ::= "media " id " " mtype kvs',
        'route ::= ref " > " ref',
        'mode ::= " physical" | " artistic"',
        'kvs ::= (" " id "=" val)*',
        'ref ::= id ("." id)?',
        "id ::= [A-Za-z_] [A-Za-z0-9_]*",
        'val ::= num | word | "\\"" [^"\\n]* "\\""',
        'num ::= "-"? [0-9]+ ("." [0-9]+)? ([eE] [-+]? [0-9]+)?',
        "word ::= [A-Za-z_] [A-Za-z0-9_./-]*",
        f"shape ::= {alt(SOURCE_SHAPES)}",
        f"kind ::= {alt(LAW_SPECS)}",
        f"mtype ::= {alt(MEDIA_SPECS)}",
    ])
