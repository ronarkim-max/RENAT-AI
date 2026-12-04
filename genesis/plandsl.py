"""Token DSL for plan_v2 (what sequence models emit) + training-brief generator.

Program tokens: S <id> <shape> k=v… | L <id> <kind> <mode> k=v… | M <id> <type> k=v… | R <from> <to> | <eos>
Numbers are quantized to a fixed grid so the vocabulary is closed.

Training data covers ONLY training principles (bench.TRAIN_PRINCIPLES) with phrasings written
independently of the locked Bench V2 briefs; `leak_check` refuses any overlap with locked text.
"""
from __future__ import annotations

import itertools
import random
import re

from .util import ContractError

NUM_GRID = [-0.5, 0.0, 0.02, 0.035, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            8.0, 10.0, 12.0, 20.0, 30.0, 40.0, 120.0, 300.0]


def q(x: float) -> str:
    return repr(min(NUM_GRID, key=lambda g: abs(g - float(x))))


def to_tokens(plan: dict) -> list[str]:
    t = []
    for s in plan.get("sources", []):
        t += ["S", s["id"], s["shape"]] + [f"{k}={q(v)}" for k, v in sorted(s.items()) if k not in ("id", "shape")]
    for lw in plan.get("laws", []):
        t += ["L", lw["id"], lw["kind"], lw.get("mode", "artistic")] + [f"{k}={q(v)}" for k, v in sorted((lw.get("params") or {}).items())]
    for m in plan.get("media", []):
        t += ["M", m["id"], m["type"]] + [f"{k}={q(v)}" for k, v in sorted((m.get("params") or {}).items())]
    for a, b in plan.get("routes", []):
        t += ["R", a, b]
    return t + ["<eos>"]


def from_tokens(tokens: list[str]) -> dict:
    plan = {"sources": [], "laws": [], "media": [], "routes": []}
    i = 0
    toks = tokens[: tokens.index("<eos>")] if "<eos>" in tokens else tokens

    def kv(j):
        d = {}
        while j < len(toks) and "=" in toks[j]:
            k, _, v = toks[j].partition("=")
            d[k] = float(v)
            j += 1
        return d, j

    try:
        while i < len(toks):
            h = toks[i]
            if h == "S":
                d, j = kv(i + 3)
                plan["sources"].append({"id": toks[i + 1], "shape": toks[i + 2], **d})
            elif h == "L":
                d, j = kv(i + 4)
                plan["laws"].append({"id": toks[i + 1], "kind": toks[i + 2], "mode": toks[i + 3], "params": d})
            elif h == "M":
                d, j = kv(i + 3)
                plan["media"].append({"id": toks[i + 1], "type": toks[i + 2], "params": d})
            elif h == "R":
                plan["routes"].append([toks[i + 1], toks[i + 2]])
                j = i + 3
            else:
                raise ContractError(f"unexpected token {h!r} at {i}")
            i = j
    except IndexError as e:
        raise ContractError("truncated program") from e
    return {k: v for k, v in plan.items() if v}


# ------------------------------------------------------------------ training briefs (train principles only)
P_TEXT = {
    "resource_competition": ["나눠 쓰는 한정된 예산", "모자란 몫을 두고 겨루는", "a shared limited budget", "scarce shares that compete"],
    "lotka_volterra": ["먹고 먹히는 개체군의 순환", "포식자와 먹잇감의 오르내림", "hunters and hunted rising and falling", "predator and prey numbers cycling"],
    "wind_rotor": ["바람에 도는 날개", "돌풍이 미는 터빈", "a turbine pushed by gusts", "blades turned by the wind"],
    "damped_oscillator": ["튕긴 뒤 잦아드는 떨림", "감쇠하는 흔들림", "a plucked spring dying away", "a damped vibration"],
}
M_TEXT = {"granular_audio": ["알갱이 소리", "grainy sound"], "modal_audio": ["맑은 타격음", "struck bell tones"],
          "particle_video": ["떠오르는 입자", "rising particles"], "light": ["램프 밝기", "lamp brightness"],
          "stereo_pan": ["좌우로 움직이는 소리", "sound moving left and right"]}
PORT_IN = {"granular_audio": "density", "modal_audio": "excite", "particle_video": "density", "light": "intensity"}
TEMPL = ["{p}을(를) {m1}와(과) {m2}(으)로 표현한다", "{p}: {m1} + {m2}", "make {m1} and {m2} from {p}",
         "{m1} and {m2} driven by {p}", "{p}이 움직이는 {m1}, 그리고 {m2}"]
OUTS = {"resource_competition": ("share_a", "share_b"), "lotka_volterra": ("prey", "predator"),
        "wind_rotor": ("omega", "power"), "damped_oscillator": ("energy", "position")}
MAP_HI = {"omega": 120.0, "power": 40.0, "energy": 20.0, "position": 0.5}


def program_for(kind: str, media: tuple[str, str], rng: random.Random) -> dict:
    plan = {"sources": [], "laws": [{"id": "p0", "kind": kind, "mode": "physical" if kind in ("wind_rotor", "damped_oscillator") else "artistic", "params": {}}],
            "media": [], "routes": []}
    if kind == "resource_competition":
        plan["sources"] = [{"id": "da", "shape": "const", "base": rng.choice([0.4, 0.5, 0.6])},
                           {"id": "db", "shape": "ramp", "base": 0.0, "peak": rng.choice([1.5, 3.0])}]
        plan["routes"] = [["da.out", "p0.demand_a"], ["db.out", "p0.demand_b"]]
    elif kind == "wind_rotor":
        plan["sources"] = [{"id": "w", "shape": "gusts", "base": 6.0, "peak": 12.0}]
        plan["routes"] = [["w.out", "p0.wind"]]
    elif kind == "damped_oscillator":
        plan["sources"] = [{"id": "f", "shape": "step", "base": 0.0, "peak": 40.0, "t0": 0.2}]
        plan["routes"] = [["f.out", "p0.force"]]
        plan["laws"][0]["params"] = {"freq_hz": 2.0, "zeta": rng.choice([0.02, 0.05])}
    else:
        plan["laws"][0]["params"] = {"time_scale": rng.choice([4.0, 8.0])}
    for i, m in enumerate(media):
        mid = f"m{i}"
        if m == "stereo_pan":
            plan["media"] += [{"id": "g", "type": "granular_audio", "params": {"grain_rate_max": 300.0}},
                              {"id": mid, "type": "stereo_pan", "params": {}}]
            src = OUTS[kind][0]
            plan["routes"] += [[f"p0.{OUTS[kind][1]}", "g.density"] if kind not in MAP_HI_K else ["mx.out", "g.density"],
                               ["g.audio", f"{mid}.audio"]]
            tgt = f"{mid}.pan"
        else:
            params = {"grain_rate_max": 300.0} if m == "granular_audio" else {"rate_max": 30.0} if m == "modal_audio" else \
                {"spawn_max": 30.0} if m == "particle_video" else {}
            plan["media"].append({"id": mid, "type": m, "params": params})
            src = OUTS[kind][i]
            tgt = f"{mid}.{PORT_IN[m]}"
        if kind in MAP_HI_K:
            plan["laws"].append({"id": f"map{i}", "kind": "linear_map", "mode": "artistic", "params": {"in_hi": MAP_HI[src]}})
            plan["routes"] += [[f"p0.{src}", f"map{i}.in"], [f"map{i}.out", tgt]]
        else:
            plan["routes"].append([f"p0.{src}", tgt])
    if any(m == "stereo_pan" for m in media) and kind in MAP_HI_K:  # mapping for the granular feeding the pan
        plan["laws"].append({"id": "mx", "kind": "linear_map", "mode": "artistic", "params": {"in_hi": MAP_HI[OUTS[kind][1]]}})
        plan["routes"].append([f"p0.{OUTS[kind][1]}", "mx.in"])
    return plan


MAP_HI_K = {"wind_rotor", "damped_oscillator"}
TRAIN_MEDIA = ["granular_audio", "modal_audio", "particle_video", "light", "stereo_pan"]


def training_pairs(n: int, seed: int = 0) -> list[tuple[str, dict]]:
    rng = random.Random(seed)
    combos = [c for c in itertools.permutations(TRAIN_MEDIA, 2) if c[0] != "stereo_pan"]
    out = []
    for _ in range(n):
        kind = rng.choice(sorted(P_TEXT))
        m1, m2 = rng.choice(combos)
        brief = rng.choice(TEMPL).format(p=rng.choice(P_TEXT[kind]), m1=rng.choice(M_TEXT[m1]), m2=rng.choice(M_TEXT[m2]))
        out.append((brief, program_for(kind, (m1, m2), rng)))
    return out


def leak_check(train_briefs: list[str], locked_briefs: list[str], n: int = 4) -> dict:
    """Refuse if any locked brief appears verbatim or shares a word n-gram with training text."""
    def grams(s):
        w = re.findall(r"\w+", s.lower())
        return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    locked = set().union(*(grams(b) for b in locked_briefs))
    hits = [b for b in train_briefs if grams(b) & locked or b in locked_briefs]
    if hits:
        raise ContractError(f"training text overlaps locked bench: {hits[:3]}")
    return {"checked": len(train_briefs), "ngram": n, "overlap": 0}
