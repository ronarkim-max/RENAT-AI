"""RENAT Creative Bench v0 (procedural): Korean artist briefs -> plan JSON.

Every case is built from a family seed by a grammar of Korean phrases. The
gold plan is computed by the oracle (renat.principles), not written by a model,
and a prediction is judged by simulation, so any parameters that produce the
requested regime pass. Splits are made at family level; one principle
(hysteresis) and one set of phrasings appear only in the locked split.
"""
from __future__ import annotations

import hashlib
import json
import math
import random

from .principles import ALL_CARDS, CARDS, oracle_params, simulate

SCHEMA_VERSION = "renat-bench-v0.1"
HELD_OUT_PRINCIPLE = "hysteresis"


def josa(word: str, pair: str) -> str:
    """Attach a Korean particle that depends on the final consonant."""
    a, b = pair.split("/")
    ch = word[-1]
    if "가" <= ch <= "힣":
        has_final = (ord(ch) - 0xAC00) % 28 != 0
    else:
        has_final = False
    return word + (a if has_final else b)


# (train phrasings, locked-only phrasings)
FEEL = {
    ("allocation", "share"): (["둘이 한정된 힘을 나눠 쓰는 느낌", "같은 그릇을 사이좋게 나눠 먹듯"], ["한 판 위에서 서로 조금씩 양보하는 느낌"]),
    ("allocation", "winner_take_all"): (["한쪽이 힘을 얻어서 다른 쪽 자리를 다 뺏어 버리는 느낌", "결국 한쪽이 판을 독차지하게"], ["승자가 다 가져가는 시장처럼"]),
    ("kuramoto", "sync"): (["제각각이던 박자가 점점 하나로 맞아 들어가는 느낌", "따로 놀던 리듬이 결국 한 몸처럼 맞물리게"], ["반딧불이들이 어느새 같이 깜빡이듯"]),
    ("kuramoto", "incoherent"): (["끝까지 서로 박자가 안 맞고 어긋난 채로", "맞을 듯 말 듯 하다가 결국 따로 노는 리듬"], ["각자 자기 시계로만 흘러가는 느낌"]),
    ("lotka_volterra", "coexist"): (["쫓고 쫓기면서 번갈아 커졌다 작아지는 느낌", "한쪽이 불어나면 다른 쪽이 뒤따라 불어나고 다시 꺼지는 순환"], ["여우와 토끼처럼 밀고 당기며 계속 같이 사는"]),
    ("lotka_volterra", "predator_dies"): (["쫓던 쪽이 먹을 게 모자라 결국 사라져 버리는", "따라가던 쪽이 버티지 못하고 꺼져 버리는 느낌"], ["먹이가 부족해 사냥꾼이 굶어 사라지는"]),
    ("sir", "outbreak"): (["작은 점 하나가 옮아가며 걷잡을 수 없이 번지는 느낌", "한 군데서 시작해 순식간에 퍼져 나가게"], ["소문이 온 동네에 쫙 퍼지듯"]),
    ("sir", "fizzle"): (["번질 듯하다가 옮지 못하고 금방 꺼지는", "퍼지려다 힘을 잃고 사그라드는 느낌"], ["불씨가 옮겨 붙지 못하고 꺼지듯"]),
    ("damped", "ringing"): (["한 번 치고 나서 떨림이 오래 남아 출렁이는", "종을 친 것처럼 여운이 여러 번 흔들리게"], ["줄을 튕긴 뒤 한참 부르르 떠는"]),
    ("damped", "no_overshoot"): (["떨림 없이 딱 제자리에 가라앉게", "출렁임 없이 바로 멈춰 서는 느낌"], ["꿀 속에 숟가락을 놓은 듯 묵직하게 멈추는"]),
    ("decay", "matches"): (["{h}초마다 반으로 줄어들듯 사라지게", "{h}초 지날 때마다 절반씩 옅어지는"], ["{h}초에 한 번씩 반토막 나며 희미해지는"]),
    ("diffusion", "fills"): (["가운데서 스며 나와 끝날 때쯤 화면 전체로 퍼지게", "잉크가 물에 번지듯 결국 끝까지 다 퍼지는"], ["향이 방 안 구석구석까지 배어드는"]),
    ("diffusion", "stays_center"): (["스며들긴 하는데 가운데에서만 맴돌게", "퍼지지 않고 중심에 고여 있는 느낌"], ["한 방울이 거의 번지지 않고 그 자리에 머무는"]),
    # v0.2 training-only (two-variable cards)
    ("beats", "matches"): (["두 음이 맞부딪혀 1초에 {b}번씩 일렁이게", "1초에 {b}번 정도로 울렁이는 맥놀이처럼"], []),
    ("harvest", "sustain"): (["꾸준히 덜어 내도 다시 차오르는 느낌", "조금씩만 가져가서 오래 버티게"], []),
    ("harvest", "collapse"): (["너무 많이 퍼 가서 결국 바닥나는", "덜어 내는 쪽이 이겨서 끝내 말라 버리게"], []),
    ("resonance", "resonant"): (["밀어 주는 박자가 딱 맞아 점점 크게 울리는", "그네를 제때 밀듯 갈수록 크게 흔들리게"], []),
    ("resonance", "detuned"): (["엇박으로 밀어서 거의 흔들리지 않는", "아무리 밀어도 박자가 안 맞아 잔잔하게"], []),
    ("hysteresis", "memory"): ([], ["한번 켜지면 쉽게 안 꺼지고 지나온 길을 기억하는", "올라갈 때와 내려올 때가 다르게 반응하는"]),
    ("hysteresis", "no_memory"): ([], ["과거와 상관없이 지금 값만 바로 따라가는", "올라가든 내려가든 똑같이 즉시 반응하는"]),
}

SOUND = {"density": "소리 알갱이 밀도", "pitch": "음높이", "loudness": "소리 크기", "timbre": "음색 밝기"}
VIDEO = {"particles": "화면 입자 수", "brightness": "화면 밝기", "spread": "입자 퍼짐", "hue": "화면 색"}

AVOID = {
    "strobe": (["번쩍이는 건 절대 싫어.", "깜빡임은 빼 줘."], ["눈 아프게 점멸하는 건 금지."]),
    "pitch": (["음정은 건드리지 마.", "음높이는 고정해 줘."], ["멜로디 높낮이는 손대지 말 것."]),
    "hue": (["색은 바꾸지 마.", "색감은 그대로 둬."], ["색조 변화는 없어야 해."]),
}

COND_TEXT = {
    "kuramoto": "(조건: 박자 편차 w=±{w})",
    "lotka_volterra": "(조건: 사멸률 g={g}, 전환율 d={d})",
    "sir": "(조건: 회복률 gamma={gamma})",
    "damped": "(조건: 고유진동 f={f}Hz)",
    "resonance": "(조건: 고유진동 f0={f0}Hz)",
}


def range_phrase(kind: str, D: float, locked: bool, a=None, b=None):
    if kind == "all":
        return ("처음부터 끝까지." if not locked else "전 구간에 걸쳐."), [0.0, D]
    if kind == "back_half":
        return ("앞부분 말고 그 뒤만." if not locked else "전반부는 그대로 두고 후반부에서만."), [D / 2, D]
    if kind == "last3":
        return ("마지막 3초만." if not locked else "끝나기 직전 3초 동안만."), [D - 3, D]
    if kind == "first4":
        return ("처음 4초 동안만." if not locked else "도입 4초에만."), [0.0, 4.0]
    if kind == "middle":
        return (f"{a:g}초부터 {b:g}초까지만."), [float(a), float(b)]
    raise KeyError(kind)


def coupling_sentence(lead, sign, snd, vid, variant, locked):
    L, F = (SOUND[snd], VIDEO[vid]) if lead == "sound" else (VIDEO[vid], SOUND[snd])
    more = sign == "+"
    if locked:
        rel = "같은 방향으로 움직여." if more else "반대 방향으로 움직여."
        return f"먼저 움직이는 건 {L}, {josa(F, '은/는')} 그 뒤를 밟아. 둘은 {rel}"
    if variant == 0:
        tail = "같이 차오르게." if more else "비워지게."
        return f"{josa(L, '이/가')} 이끌고 {josa(F, '이/가')} 따라가게. {josa(L, '이/가')} 커질수록 {josa(F, '은/는')} {tail}"
    tail = "늘어나고" if more else "줄어들고"
    return f"{josa(F, '은/는')} {josa(L, '에/에')} 반응만 해. {josa(L, '이/가')} 짙어지면 {josa(F, '은/는')} {tail}."


def correction_sentence(new_lead, snd, vid):
    who = SOUND[snd] if new_lead == "sound" else VIDEO[vid]
    return f"아, 아니다. 이끄는 건 반대로 {who}{'이야' if josa(who, '이/가').endswith('이') else '야'}."


def sample_cond(pid, rng):
    if pid == "kuramoto":
        return {"w": rng.choice([0.5, 1.0, 1.5, 2.0, 3.0])}
    if pid == "lotka_volterra":
        return {"g": rng.choice([0.4, 0.6, 1.0]), "d": rng.choice([0.5, 0.8, 1.0])}
    if pid == "sir":
        return {"gamma": rng.choice([0.3, 0.5, 1.0])}
    if pid == "damped":
        return {"f": rng.choice([0.5, 1.0, 2.0])}
    if pid == "decay":
        return {"target_half_life": float(rng.choice([1.5, 2, 2.5, 3, 4]))}
    if pid == "beats":
        return {"target_beat": float(rng.choice([0.5, 1, 2, 3, 4]))}
    if pid == "resonance":
        return {"f0": rng.choice([0.5, 1.0, 2.0])}
    return {}


def build_family(fid: str, pid: str, seed: int, locked_phrasing: bool):
    rng = random.Random(seed)
    D = float(rng.choice([10, 12, 15]))
    regimes = ALL_CARDS[pid]["regimes"]
    regime = rng.choice(regimes)
    cond = sample_cond(pid, rng)
    avoid = rng.choice([[], ["strobe"], ["pitch"], ["hue"], ["strobe", "pitch"]])
    snd = rng.choice([s for s in SOUND if not ("pitch" in avoid and s == "pitch")])
    vid = rng.choice([v for v in VIDEO if not ("hue" in avoid and v == "hue")])
    lead = rng.choice(["sound", "video"])
    sign = rng.choice(["+", "-"])
    rk = rng.choice(["all", "back_half", "last3", "first4", "middle"])
    a = rng.choice([2, 3, 4]); b = a + rng.choice([3, 4, 5])
    base = dict(pid=pid, D=D, regime=regime, cond=cond, avoid=avoid, snd=snd, vid=vid, lead=lead, sign=sign, rk=rk, a=a, b=b)

    def other_regime():
        if len(regimes) > 1:
            return [r for r in regimes if r != regime][0], cond
        c2 = dict(cond)
        key = "target_half_life" if "target_half_life" in cond else "target_beat"
        c2[key] = cond[key] + 1.5
        return regime, c2

    r2, c2 = other_regime()
    specs = [
        ("base", dict(base, style=0)),
        ("paraphrase", dict(base, style=1)),
        ("counter", dict(base, style=0, regime=r2, cond=c2)),
        ("correction", dict(base, style=1, lead="video" if lead == "sound" else "sound", said_lead=lead)),
    ]
    cases = []
    for vname, s in specs:
        cases.append(render_case(f"{fid}-{vname}", fid, vname, s, rng, locked_phrasing))
    return cases


def render_case(cid, fid, variant, s, rng, locked):
    pid = s["pid"]
    tr, lk = FEEL[(pid, s["regime"])]
    pool = lk if (locked or not tr) else tr
    feel = pool[s["style"] % len(pool)]
    if "{h}" in feel:
        feel = feel.format(h=f"{s['cond']['target_half_life']:g}")
    if "{b}" in feel:
        feel = feel.format(b=f"{s['cond']['target_beat']:g}")
    said_lead = s.get("said_lead", s["lead"])
    parts = [f"{s['D']:g}초짜리 소리+영상 작품. {feel}."]
    if pid in COND_TEXT:
        parts.append(COND_TEXT[pid].format(**s["cond"]))
    parts.append(coupling_sentence(said_lead, s["sign"], s["snd"], s["vid"], s["style"], locked))
    rtext, rng_range = range_phrase(s["rk"], s["D"], locked, s["a"], s["b"])
    parts.append(rtext)
    for av in s["avoid"]:
        apool = AVOID[av][1] if locked else AVOID[av][0]
        parts.append(apool[s["style"] % len(apool)])
    if variant == "correction":
        parts.append(correction_sentence(s["lead"], s["snd"], s["vid"]))
    brief = " ".join(parts)
    gold = {
        "principle": pid,
        "regime": s["regime"],
        "params": oracle_params(pid, s["regime"], s["cond"], s["D"]),
        "lead": s["lead"],
        "sign": s["sign"],
        "sound": s["snd"],
        "video": s["vid"],
        "avoid": sorted(s["avoid"]),
        "range": rng_range,
    }
    # candidate cards: correct + 2 distractors, order shuffled per case
    others = [p for p in (CARDS if pid in CARDS else ALL_CARDS) if p != pid]
    cards = rng.sample(others, 2) + [pid]
    rng.shuffle(cards)
    return {
        "schema_version": SCHEMA_VERSION,
        "case_id": cid,
        "family_id": fid,
        "variant": variant,
        "language": "ko",
        "brief": brief,
        "cards": cards,
        "cond": s["cond"],
        "duration": s["D"],
        "gold": gold,
    }


def build_splits(n_train=96, n_dev=12, n_locked_other=18, n_locked_heldout=6, seed=2026):
    seen = [p for p in CARDS if p != HELD_OUT_PRINCIPLE]
    out = {"train": [], "dev": [], "locked": []}
    k = 0
    for split, n, locked in (("train", n_train, False), ("dev", n_dev, False), ("locked", n_locked_other, True)):
        for i in range(n):
            pid = seen[i % len(seen)]
            fid = f"{split[0]}{i:03d}-{pid}"
            out[split] += build_family(fid, pid, seed * 1000 + k, locked)
            k += 1
    for i in range(n_locked_heldout):
        fid = f"l{100 + i:03d}-{HELD_OUT_PRINCIPLE}"
        out["locked"] += build_family(fid, HELD_OUT_PRINCIPLE, seed * 1000 + k, True)
        k += 1
    return out


def build_train_v02(n_new_per_principle=14, n_replay=168, seed=2026):
    """0.2 training set: two-variable cards (train only) + replay of v0 train.
    v0 dev/locked are untouched and remain the comparison sets."""
    from .principles import EXTRA_CARDS
    out = []
    k = 0
    for pid in EXTRA_CARDS:
        for i in range(n_new_per_principle):
            out += build_family(f"u{k:03d}-{pid}", pid, seed * 7919 + k, False)
            k += 1
    v0 = build_splits()["train"]
    rng = random.Random(seed + 2)
    out += rng.sample(v0, n_replay)
    rng.shuffle(out)
    return out


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def audit(splits):
    """Family-level leakage checks: no family, brief or locked phrasing in train."""
    fam = {s: {c["family_id"] for c in v} for s, v in splits.items()}
    briefs = {s: {c["brief"] for c in v} for s, v in splits.items()}
    train_text = " ".join(briefs["train"])
    locked_only = [p for (k, (tr, lk)) in FEEL.items() for p in lk]
    leaked = [p for p in locked_only if "{h}" not in p and p in train_text]
    return {
        "families": {s: len(v) for s, v in fam.items()},
        "cases": {s: len(v) for s, v in splits.items()},
        "family_overlap": {f"{a}&{b}": len(fam[a] & fam[b]) for a, b in (("train", "dev"), ("train", "locked"), ("dev", "locked"))},
        "brief_overlap_train_locked": len(briefs["train"] & briefs["locked"]),
        "heldout_principle_in_train": sum(c["gold"]["principle"] == HELD_OUT_PRINCIPLE for c in splits["train"]),
        "locked_phrasing_in_train": leaked,
        "gold_regime_reproduced": all(
            simulate(c["gold"]["principle"], c["gold"]["params"], c["cond"], c["duration"])[0] == c["gold"]["regime"]
            for v in splits.values() for c in v
        ),
    }


# ------------------------------------------------------------------ scoring
INTENT_KEYS = ("lead", "sign", "media", "avoid", "range")


def parse_plan(text: str):
    """Take the first {...} JSON object in model output."""
    if text is None:
        return None
    start = text.find("{")
    while start != -1:
        depth = 0
        for j in range(start, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:j + 1])
                        return obj if isinstance(obj, dict) else None
                    except Exception:
                        break
        start = text.find("{", start + 1)
    return None


def score(case, pred):
    g = case["gold"]
    s = {k: 0 for k in ("valid", "principle", "regime", *INTENT_KEYS)}
    s["observed_regime"] = None
    if not isinstance(pred, dict):
        return s
    s["valid"] = int(all(k in pred for k in g))
    s["principle"] = int(pred.get("principle") == g["principle"])
    s["lead"] = int(pred.get("lead") == g["lead"])
    s["sign"] = int(pred.get("sign") == g["sign"])
    s["media"] = int(pred.get("sound") == g["sound"] and pred.get("video") == g["video"])
    pav = pred.get("avoid") if isinstance(pred.get("avoid"), list) else []
    uses_forbidden = ("pitch" in pav or "pitch" in g["avoid"]) and pred.get("sound") == "pitch" or \
                     ("hue" in g["avoid"] and pred.get("video") == "hue")
    s["avoid"] = int(sorted(map(str, pav)) == g["avoid"] and not uses_forbidden)
    try:
        r = [float(x) for x in pred.get("range")]
        s["range"] = int(len(r) == 2 and abs(r[0] - g["range"][0]) <= 0.5 and abs(r[1] - g["range"][1]) <= 0.5)
    except Exception:
        s["range"] = 0
    # principle transfer: simulate the predicted parameters under the case's conditions
    pid = pred.get("principle")
    if pid in ALL_CARDS and isinstance(pred.get("params"), dict):
        try:
            obs, _, _ = simulate(pid, pred["params"], case["cond"], case["duration"])
            s["observed_regime"] = obs
            s["regime"] = int(pid == g["principle"] and obs == g["regime"])
        except Exception:
            s["regime"] = 0
    s["intent"] = sum(s[k] for k in INTENT_KEYS) / len(INTENT_KEYS)
    s["full"] = int(s["valid"] and s["principle"] and s["regime"] and all(s[k] for k in INTENT_KEYS))
    return s


if __name__ == "__main__":
    sp = build_splits()
    print(json.dumps(audit(sp), ensure_ascii=False, indent=1))
    for c in sp["train"][:4] + sp["locked"][-4:]:
        print(c["case_id"], "|", c["brief"])
        print("  gold:", json.dumps(c["gold"], ensure_ascii=False))
    assert all(score(c, c["gold"])["full"] for v in sp.values() for c in v), "oracle must score full"
    print("oracle scores full on every case")
