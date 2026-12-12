"""Compact observation of a Renat Table work for the model (absorbed from Sculta's delta-first observe and Cochlea's
short digests; no Table code changes). Input is the Table's own /api/work view; output is a short text that keeps
what a planner edits (module kinds, non-default parameters, wiring, problems, revision) and drops what it can query
later by handle (full surfaces, palette, layout, history). Deltas between two views list only what changed.

The Table stays the source of truth: the digest carries the revision hash, so any commit built from it is still
checked against expectedRevision/expectedHash by the Table."""
from __future__ import annotations

import json


def _short(mod_id: str) -> str:
    for p in ("renat.prim.", "renat.invented."):
        if mod_id.startswith(p):
            return mod_id[len(p):]
    return mod_id


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (int, bool)) or v is None:
        return json.dumps(v)
    if isinstance(v, str) and v and " " not in v:
        return v
    return json.dumps(v, separators=(",", ":"))


def _defaults(view: dict) -> dict:
    out = {}
    for nid, s in (view.get("surfaces") or {}).items():
        out[nid] = {c["id"]: c.get("default") for c in s.get("controls", []) if "id" in c}
    return out


def _nodes(view: dict) -> dict:
    c = view["content"]
    mods = c.get("modules", {})
    dflt = _defaults(view)
    nodes = c["nodes"].values() if isinstance(c["nodes"], dict) else c["nodes"]
    out = {}
    for n in nodes:
        kind = _short(mods.get(n["module"], {}).get("id", n["module"][:8]))
        d = dflt.get(n["id"], {})
        params = {k: v for k, v in (n.get("params") or {}).items() if k not in d or d[k] != v}
        flags = []
        if n.get("protected"):
            flags.append("protected=" + ",".join(n["protected"]))
        if n.get("domain"):
            flags.append(f"domain={n['domain']}")
        out[n["id"]] = (kind, params, flags)
    return out


def _edges(view: dict, ids: bool = False) -> list[str]:
    e = view["content"]["edges"]
    es = e.values() if isinstance(e, dict) else e
    return sorted((f"{x['id']}:" if ids else "") + f"{x['from']['node']}.{x['from']['port']}>{x['to']['node']}.{x['to']['port']}" for x in es)


def _kinds(view: dict) -> list[str]:
    """One signature line per module kind in the work: parameters (unit, range or choices, default) and ports, so a
    planner can name parameters that are still at their defaults (typed return shape, compact)."""
    seen, out = set(), []
    for nid, sfc in (view.get("surfaces") or {}).items():
        kind = _short(sfc.get("module", {}).get("id", "?"))
        if kind in seen:
            continue
        seen.add(kind)
        ps = []
        for c in sfc.get("controls", []):
            t = c["id"]
            ty = c.get("type")
            if c.get("choices"):
                t += "{" + "|".join(map(str, c["choices"])) + "}"
            elif ty in ("number", "integer"):
                # typed return shape: every numeric parameter says it is a number (G2; G wrote "1.0" strings 3/16)
                rng = f"{_fmt(c['min'])}..{_fmt(c['max'])}" if "min" in c and "max" in c else ""
                t += ":" + ("int" if ty == "integer" else "num")
                t += f"[{' '.join(x for x in (c.get('unit', ''), rng) if x)}]" if (c.get("unit") or rng) else ""
            elif ty == "boolean":
                t += ":bool"
            elif ty == "string":
                t += ":text"
            if not c.get("editable", True):
                t += "!"
            ps.append(t)
        ins = ",".join(i["id"] for i in sfc.get("inputs", []))
        outs = ",".join(o["id"] for o in sfc.get("outputs", []))
        out.append(f"{kind}({ins})->{outs}: {' '.join(ps)}")
    return out


def digest(view: dict, kinds: bool = False, edge_ids: bool = False, by_input: bool = False) -> str:
    h = view["head"]
    lines = [f"work {h['workId']} rev {h['revision']} hash {h['hash'][:12]}"]
    if kinds:
        lines += ["kinds (parameter:type[unit range]; values below are JSON-typed accordingly):"] + ["  " + k for k in _kinds(view)] + ["nodes:"]
    for nid, (kind, params, flags) in _nodes(view).items():
        kv = " ".join(f"{k}={_fmt(v)}" for k, v in params.items())
        lines.append(" ".join(x for x in (f"{nid}={kind}", kv, " ".join(flags)) if x))
    if by_input:  # semantic, input-centric: each driven input with its driver (an input takes one wire)
        e = view["content"]["edges"]
        es = e.values() if isinstance(e, dict) else e
        lines.append("inputs (input<-driver) " + " ".join(sorted(f"{x['to']['node']}.{x['to']['port']}<-{x['from']['node']}.{x['from']['port']}" for x in es)))
    else:
        lines.append(("wires (edge id:from>to) " if edge_ids else "wires ") + " ".join(_edges(view, edge_ids)))
    iss = view.get("issues") or {}
    errs, warns = iss.get("errors", []), iss.get("warnings", [])
    by = {}
    for w in warns:
        by.setdefault(w.get("code", "?"), []).append(w.get("at", ""))
    lines.append(f"issues errors={len(errs)}" + "".join(f" {e.get('code', '?')}@{e.get('at', '')}" for e in errs)
                 + "".join(f" {k}x{len(v)}@{','.join(v[:4])}" for k, v in sorted(by.items())))
    if view.get("pending"):
        lines.append(f"pending {len(view['pending'])}")
    return "\n".join(lines)


def delta(before: dict, after: dict) -> str:
    """Only what changed between two views (nodes added/removed/params changed, wires, issues count, revision)."""
    a, b = _nodes(before), _nodes(after)
    ha, hb = before["head"], after["head"]
    lines = [f"rev {ha['revision']}->{hb['revision']} hash {hb['hash'][:12]}"]
    for nid in sorted(set(a) | set(b)):
        if nid not in b:
            lines.append(f"-{nid}")
        elif nid not in a:
            kind, params, _ = b[nid]
            lines.append(f"+{nid}={kind} " + " ".join(f"{k}={_fmt(v)}" for k, v in params.items()))
        else:
            pa, pb = a[nid][1], b[nid][1]
            ch = [f"{k}={_fmt(pb.get(k))}" for k in sorted(set(pa) | set(pb)) if pa.get(k) != pb.get(k)]
            if ch or a[nid][0] != b[nid][0]:
                lines.append(f"~{nid} " + " ".join(ch))
    ea, eb = set(_edges(before)), set(_edges(after))
    lines += [f"+wire {x}" for x in sorted(eb - ea)] + [f"-wire {x}" for x in sorted(ea - eb)]
    ia, ib = before.get("issues") or {}, after.get("issues") or {}
    if len(ia.get("errors", [])) != len(ib.get("errors", [])) or len(ia.get("warnings", [])) != len(ib.get("warnings", [])):
        lines.append(f"issues errors={len(ib.get('errors', []))} warnings={len(ib.get('warnings', []))}")
    return "\n".join(lines)
