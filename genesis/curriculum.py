"""FC-02 T1b — procedural curriculum: oracle-verified (brief, plan) pairs built from the IR specification alone.

Source of truth: LAW_SPECS / MEDIA_SPECS / SOURCE_SHAPES and the executor. No locked case, reference plan or grader
output is read (locked briefs are only used for the 4-gram leak check and the principle x media exclusion).

Generation, per sample:
  1. pick 1-2 principles and 1-3 media kinds; reject principle x media combinations that exist in the locked bench
     or in the held-out dev families (so both evaluations stay out-of-distribution);
  2. wire a plan: driving sources for every law input, law outputs -> (linear_map scaled from a simulated range) ->
     a media input of the wanted kind; phase/field outputs go straight to phase/field media;
  3. execute it and MINE properties that actually hold (periodic, anti, pos, increasing, rise_fall, lagged) with the
     same property functions the bench uses, then grade the generated case with the execution oracle;
  4. keep it only if valid and score >= threshold; write a brief from templates (ko/en) that states the principles,
     the medium mapping and the mined property.
The plan generator is RENAT system code (rule-based teacher). Its data is recorded as such, separate from the
student's self-generated data.
"""
from __future__ import annotations

import copy
import json
import random

import numpy as np

from . import bench
from .compile import compile_plan, media_kinds
from .laws import LAW_SPECS
from .util import ContractError, sha256_obj
from .world import CONTROL_HZ, execute

CURRICULUM_VERSION = "curr-v1"
MULTI_P = None  # None = curr-v1 draw (rng.choice([1, 1, 2]), reproduces curr-800); a float = share of 2-principle works
PRINCIPLES = ["resource_competition", "lotka_volterra", "wind_rotor", "damped_oscillator", "sir", "kuramoto", "gray_scott"]

# driving sources per law input: (shape choices, base range, peak range)
_INPUT_SRC = {
    "demand_a": (["const", "ramp", "sine", "step"], (0.1, 0.8), (0.6, 1.6)),
    "demand_b": (["const", "ramp", "sine", "step"], (0.1, 0.8), (0.6, 1.6)),
    "wind": (["gusts", "ramp", "sine"], (3.0, 8.0), (9.0, 16.0)),
    "contact": (["const", "ramp", "step"], (0.6, 1.2), (1.0, 2.0)),
    "coupling": (["ramp", "step"], (0.0, 0.2), (0.8, 2.0)),
    "feed": (["const", "ramp"], (0.03, 0.045), (0.045, 0.06)),
    "force": (["step", "sine"], (0.0, 0.0), (0.5, 1.5)),
}
# media type by kind and by the kind of signal it accepts
_SCALAR_MEDIA = {"sound": [("granular_audio", "density"), ("tone_audio", "freq"), ("modal_audio", "excite")],
                 "image": [("particle_video", "density")], "light": [("light", "intensity")]}
_PHASE_MEDIA = {"sound": [("pulse_audio", "phases")], "space": [("pointcloud", "phases")]}
_FIELD_MEDIA = {"image": [("field_video", "field")]}
_ARRAY_OUT = {("kuramoto", "phases"): "phase", ("gray_scott", "field"): "field"}

_P_TXT = {
    "resource_competition": (["한정된 예산을 수요에 따라 나누는 자원 경쟁", "희소한 몫을 다투는 경쟁"],
                             ["a scarce budget split by demand", "competition for a limited share"]),
    "lotka_volterra": (["포식자-피식자 개체군 순환", "먹이와 사냥꾼의 생태 진동"],
                       ["a predator-prey population cycle", "an ecological boom-and-bust oscillation"]),
    "wind_rotor": (["바람이 돌리는 회전체의 동력", "풍차가 만드는 에너지"],
                   ["a wind-driven rotor's power", "energy harvested by a turbine from wind"]),
    "damped_oscillator": (["감쇠 진동의 공명", "튕긴 현처럼 흔들리다 잦아드는 진동"],
                          ["a damped resonant oscillation", "a struck resonator ringing down"]),
    "sir": (["감염이 퍼졌다 잦아드는 전염 모델", "유행의 확산과 회복"],
            ["an epidemic spreading and receding", "contagion with infection and recovery"]),
    "kuramoto": (["서로 박자를 맞춰 가는 진동자들의 동기화", "개체들이 점점 동기화되는 현상"],
                 ["coupled oscillators falling into sync", "a swarm gradually synchronizing"]),
    "gray_scott": (["반응-확산으로 자라는 화학 무늬", "스스로 조직되는 튜링 패턴"],
                   ["a reaction-diffusion pattern growing", "self-organizing Turing patterns"]),
}
_M_TXT = {"sound": (["소리", "음향"], ["sound", "audio"]), "image": (["영상", "화면의 입자나 무늬"], ["image", "on-screen visuals"]),
          "light": (["조명", "빛"], ["light", "the lamp"]), "space": (["공간의 점들", "3차원 점 구름"], ["points in space", "a 3D point cloud"])}
_OUT_TXT = {
    ("sir", "infected"): ("감염자 수", "the number of infected"), ("sir", "recovered"): ("회복자 수", "the recovered population"),
    ("sir", "susceptible"): ("감염 가능 인구", "the susceptible population"),
    ("lotka_volterra", "prey"): ("피식자 개체 수", "the prey population"), ("lotka_volterra", "predator"): ("포식자 개체 수", "the predator population"),
    ("wind_rotor", "omega"): ("회전 속도", "the rotor speed"), ("wind_rotor", "power"): ("발전 출력", "the power output"),
    ("damped_oscillator", "position"): ("진동 변위", "the oscillator's displacement"), ("damped_oscillator", "energy"): ("진동 에너지", "the oscillation energy"),
    ("kuramoto", "order"): ("동기화 정도", "the degree of synchrony"), ("kuramoto", "phases"): ("각 진동자의 위상", "each oscillator's phase"),
    ("gray_scott", "field"): ("화학 무늬", "the chemical pattern"), ("gray_scott", "coverage"): ("무늬가 덮은 면적", "the pattern's coverage"),
    ("resource_competition", "share_a"): ("첫째 몫", "the first share"), ("resource_competition", "share_b"): ("둘째 몫", "the second share"),
}


def _josa(word: str, pair: str) -> str:
    """Korean particle by final consonant: pair like '이/가', '을/를', '은/는', '으로/로'."""
    a, b = pair.split("/")
    ch = word[-1]
    if "가" <= ch <= "힣":
        jong = (ord(ch) - 0xAC00) % 28
        if pair == "으로/로":
            return word + (b if jong in (0, 8) else a)
        return word + (a if jong else b)
    return word + b


_PROP_TXT = {
    "periodic": (["{a_은} 일정한 주기로 오르내린다", "{a_이} 반복적으로 출렁인다"], ["{a} rises and falls periodically", "{a} pulses in a repeating cycle"]),
    "anti": (["{a_이} 커질수록 {b_은} 줄어든다", "{a_과} {b_은} 서로 반대로 움직인다"], ["as {a} grows, {b} shrinks", "{a} and {b} move in opposition"]),
    "pos": (["{a_과} {b_이} 함께 오르내린다", "{a_이} 커지면 {b}도 커진다"], ["{a} and {b} rise and fall together", "when {a} grows, so does {b}"]),
    "increasing": (["{a_은} 시간이 갈수록 점점 커진다", "{a_이} 서서히 증가한다"], ["{a} keeps increasing over time", "{a} builds up gradually"]),
    "rise_fall": (["{a_은} 솟았다가 가라앉는다", "{a_이} 한 번 크게 올랐다 내려온다"], ["{a} swells and then fades", "{a} rises to a peak and falls back"]),
    "lagged": (["{a_이} 먼저 움직이고 {b_이} 뒤따른다", "{b_은} {a_을} 조금 늦게 따라간다"], ["{a} leads and {b} follows", "{b} trails {a} with a delay"]),
}


def _combo_hash(principles, media) -> str:
    import hashlib
    return hashlib.sha256(json.dumps([sorted(principles), sorted(set(media))]).encode()).hexdigest()


_SEALED = None


def sealed_combo(principles, media) -> bool:
    """True for principle x media combinations of the sealed promotion eval (only their hashes are in the repo)."""
    global _SEALED
    if _SEALED is None:
        from pathlib import Path
        f = Path(__file__).resolve().parent.parent / "evals" / "sealed" / "P1-combos.sha256.json"
        _SEALED = set(json.loads(f.read_text())) if f.exists() else set()
    return _combo_hash(principles, media) in _SEALED


def _excluded_keys() -> set:
    locked, _, _ = bench.load_v2()
    from .rft import HELDOUT_FAMILIES, dev_cases
    keys = {(tuple(sorted(g[0] for g in c["principles"])), tuple(sorted(c["media"]))) for c in locked}
    keys |= {(tuple(sorted(g[0] for g in c["principles"])), tuple(sorted(c["media"])))
             for c in dev_cases() if c["family"] in HELDOUT_FAMILIES}
    return keys


def make_one(rng: random.Random, excluded: set, duration: float = 6.0) -> dict | None:
    k = rng.choice([1, 1, 2]) if MULTI_P is None else (2 if rng.random() < MULTI_P else 1)
    prin = sorted(rng.sample(PRINCIPLES, k))
    n_media = rng.choice([1, 2, 2, 3])
    plan = {"sources": [], "laws": [], "media": [], "routes": []}
    law_ids = {}
    for i, pr in enumerate(prin):
        lid = f"{pr.split('_')[0]}{i}"
        law_ids[pr] = lid
        law = {"id": lid, "kind": pr}
        if pr == "lotka_volterra":
            law["params"] = {"time_scale": rng.choice([2.0, 3.0, 4.0])}
        plan["laws"].append(law)
        for inp in LAW_SPECS[pr]["in"]:
            shapes, br, pk = _INPUT_SRC[inp]
            sid = f"{inp}_{i}"
            src = {"id": sid, "shape": rng.choice(shapes), "base": round(rng.uniform(*br), 3), "peak": round(rng.uniform(*pk), 3)}
            if src["shape"] == "sine":
                src["hz"] = rng.choice([0.25, 0.5, 1.0])
            if src["shape"] in ("step", "ramp"):
                src["t0"] = round(rng.uniform(0.3, 2.0), 2)
            plan["sources"].append(src)
            plan["routes"].append([f"{sid}.out", f"{lid}.{inp}"])
    # candidate (law, output) pairs
    outs = [(pr, o) for pr in prin for o in LAW_SPECS[pr]["out"] if o not in ("p_wind",)]
    rng.shuffle(outs)
    used_kinds, media_kind = [], {}
    for pr, o in outs:
        if len(plan["media"]) >= n_media:
            break
        arr = _ARRAY_OUT.get((pr, o))
        table = _PHASE_MEDIA if arr == "phase" else _FIELD_MEDIA if arr == "field" else _SCALAR_MEDIA
        kinds = [kd for kd in table if kd not in used_kinds]
        if not kinds:
            continue
        kd = rng.choice(kinds)
        mtype, mport = rng.choice(table[kd])
        mid = f"{kd}_{len(plan['media'])}"
        plan["media"].append({"id": mid, "type": mtype})
        used_kinds.append(kd)
        media_kind[mid] = kd
        if arr:
            plan["routes"].append([f"{law_ids[pr]}.{o}", f"{mid}.{mport}"])
        else:
            mid_map = f"map_{len(plan['media'])}"
            plan["laws"].append({"id": mid_map, "kind": "linear_map", "params": {"in_lo": 0.0, "in_hi": 1.0, "out_lo": 0.0, "out_hi": 1.0}})
            plan["routes"] += [[f"{law_ids[pr]}.{o}", f"{mid_map}.in"], [f"{mid_map}.out", f"{mid}.{mport}"]]
    if not plan["media"]:
        return None
    # every principle must reach some medium, otherwise the plan is decorative
    reached = {r[0].split(".")[0] for r in plan["routes"]}
    if any(law_ids[pr] not in reached for pr in prin):
        return None
    key = (tuple(prin), tuple(sorted(set(media_kind.values()))))
    if key in excluded or sealed_combo(prin, media_kind.values()):
        return None
    seed = rng.randrange(10**6)
    try:
        doc = compile_plan(plan, seed=seed, duration_s=duration)
        res = execute(doc)
    except (ContractError, KeyError, ValueError, TypeError, IndexError, FloatingPointError):
        return None
    # scale every linear_map from the simulated range of its input
    sig = res.get("outputs") or {}
    for lw in plan["laws"]:
        if lw["kind"] != "linear_map":
            continue
        src = next(r[0] for r in plan["routes"] if r[1] == f"{lw['id']}.in")
        x = sig.get(src)
        if x is None:
            return None
        x = np.asarray(x, float)
        lo, hi = float(np.percentile(x, 2)), float(np.percentile(x, 98))
        if hi - lo < 1e-6:
            return None
        lw["params"] = {"in_lo": round(lo, 4), "in_hi": round(hi, 4), "out_lo": 0.0, "out_hi": 1.0}
    try:
        res = execute(compile_plan(plan, seed=seed, duration_s=duration))
    except (ContractError, KeyError, ValueError, TypeError, IndexError, FloatingPointError):
        return None
    kinds = media_kinds(plan)
    n = int(round(duration * CONTROL_HZ))
    try:
        env = bench.envelopes(res, kinds, n)
    except Exception:  # noqa: BLE001 — locked helper robustness gap (F-012); skip sample
        return None
    mk = sorted(set(media_kind.values()))
    cands = []
    for a in mk:
        cands += [{"type": "periodic", "a": a, "lo": 0.2, "hi": 4.0}, {"type": "increasing", "a": a}, {"type": "rise_fall", "a": a}]
        for b in mk:
            if b != a:
                cands += [{"type": "anti", "a": a, "b": b}, {"type": "pos", "a": a, "b": b},
                          {"type": "lagged", "a": a, "b": b, "lo": 0.1, "hi": 2.0}]
    good = [(bench.prop_score(c, env), c) for c in cands]
    good = [c for sc, c in sorted(good, key=lambda t: -t[0]) if sc >= 0.8 and _plausible(c, env)]
    if not good:
        return None
    prop = good[0]
    case = {"id": "curr", "family": "curr", "tier": "C", "brief": "", "duration_s": duration, "seed": seed,
            "media": mk, "principles": [[p] for p in prin], "props": [prop]}
    try:
        g = bench.grade(case, plan)
    except Exception:  # noqa: BLE001
        return None
    if not g["valid"] or g["score"] < 0.8:
        return None
    lang = rng.choice([0, 1])
    brief = _brief(rng, lang, prin, plan, media_kind, prop)
    case["brief"] = brief
    return {"curriculum": CURRICULUM_VERSION, "principles": prin, "media": mk, "prop": prop, "brief": brief, "plan": plan,
            "grade": {k2: g[k2] for k2 in ("valid", "score", "structure", "media", "causal", "property")},
            "seed": seed, "family": "+".join(prin) + "|" + ",".join(mk)}


def _plausible(prop: dict, env: dict) -> bool:
    """Extra guard so the stated property is the obvious description: 'periodic' needs >= 3 clear cycles,
    'increasing' a mostly monotone rise, 'rise_fall' one interior peak."""
    a = np.asarray(env[prop["a"]], float)
    if np.ptp(a) < 1e-6:
        return False
    z = (a - a.mean()) / (a.std() + 1e-12)
    if prop["type"] == "periodic":
        crossings = int(np.sum(np.diff(np.sign(z)) != 0))
        q = len(a) // 4
        return crossings >= 6 and abs(a[-q:].mean() - a[:q].mean()) < 0.5 * np.ptp(a)
    if prop["type"] == "increasing":
        return float(np.mean(np.diff(a) >= -1e-3 * np.ptp(a))) > 0.8
    if prop["type"] == "rise_fall":
        k = int(np.argmax(a))
        return 0.15 * len(a) < k < 0.8 * len(a)
    return True


def _brief(rng, lang, prin, plan, media_kind, prop) -> str:
    T = lambda d, key: rng.choice(d[key][lang])  # noqa: E731
    mname = {kd: T(_M_TXT, kd) for kd in set(media_kind.values())}
    kinds = {lw["id"]: lw["kind"] for lw in plan["laws"]}
    drive = []
    for r in plan["routes"]:
        tgt = r[1].split(".")[0]
        if tgt in media_kind:
            src = r[0]
            if src.split(".")[0].startswith("map_"):
                src = next(x[0] for x in plan["routes"] if x[1] == f"{src.split('.')[0]}.in")
            node, port = src.split(".")
            drive.append((_OUT_TXT[(kinds[node], port)][lang], mname[media_kind[tgt]]))
    def fmt(t):
        d = {"a": mname[prop["a"]], "b": mname.get(prop.get("b"), "")}
        for k in ("a", "b"):
            for pr in ("이/가", "은/는", "을/를", "과/와"):
                d[f"{k}_{pr[0]}"] = _josa(d[k], pr) if d[k] else ""
        return t.format(**d)
    pt = fmt(rng.choice(_PROP_TXT[prop["type"]][lang]))
    explicit = rng.random() < 0.5  # half the briefs leave the wiring implicit, like real artistic briefs
    if lang == 0:
        ps = " 그리고 ".join(T(_P_TXT, p) for p in prin)
        maps = ", ".join(f"{_josa(x, '이/가')} {_josa(m, '을/를')} 움직인다" for x, m in drive)
        media = ", ".join(sorted({m for _, m in drive}))
        return (f"{_josa(ps, '으로/로')} 작품을 만든다. {maps}. {pt}." if explicit
                else f"{ps}의 원리를 {media}에 담아라. {pt}.")
    ps = " together with ".join(T(_P_TXT, p) for p in prin)
    maps = "; ".join(f"{x} drives {m}" for x, m in drive)
    media = ", ".join(sorted({m for _, m in drive}))
    return (f"Make a piece from {ps}. {maps[0].upper() + maps[1:]}. {pt[0].upper() + pt[1:]}." if explicit
            else f"Express {ps} through {media}. {pt[0].upper() + pt[1:]}.")


def _locked_grams(n: int = 4) -> set:
    import re
    locked, _, _ = bench.load_v2()
    g = set()
    for c in locked:
        w = re.findall(r"\w+", c["brief"].lower())
        g |= {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    return g


def _leaks(text: str, grams: set, n: int = 4) -> bool:
    import re
    w = re.findall(r"\w+", text.lower())
    return any(tuple(w[i:i + n]) in grams for i in range(len(w) - n + 1))


def to_rows(samples: list[dict], system: str) -> list[dict]:
    return [{"messages": [{"role": "system", "content": system}, {"role": "user", "content": s["brief"]},
                          {"role": "assistant", "content": json.dumps(s["plan"], ensure_ascii=False, separators=(",", ":"))}],
             "provenance": {"source": "rule-generator", "curriculum": CURRICULUM_VERSION, "sample": s["hash"], "family": s["family"],
                            "oracle": "bench.grade(generated case)", "score": s["grade"]["score"], "curator": "execution-oracle"}}
            for s in samples]


def generate(n: int, seed: int = 0, max_tries: int | None = None, log=print) -> list[dict]:
    rng = random.Random(seed)
    excluded = _excluded_keys()
    grams = _locked_grams()
    out, seen, tries = [], set(), 0
    max_tries = max_tries or n * 40
    while len(out) < n and tries < max_tries:
        tries += 1
        s = make_one(rng, excluded)
        if s is None or _leaks(s["brief"], grams):
            continue
        h = sha256_obj(s["plan"])
        if h in seen:
            continue
        seen.add(h)
        s["hash"] = h
        out.append(s)
        if len(out) % 50 == 0:
            log(json.dumps({"kept": len(out), "tries": tries}))
    return out
