"""FC-02 T1 — rejection-sampling fine-tuning data from the student's OWN verified plans.

The student (same weights we later fine-tune) samples k plans per brief of a development family set that is
disjoint from the locked Creative Bench V2 at the principle x media x property level and passes the 4-gram
brief leak check. Each sample is graded by the execution oracle (bench.grade on these *dev* cases: compile +
world.execute + counterfactual causality + property checks). Every attempt (success and failure) is kept as
experience; only the best verified sample per brief above a threshold becomes a training row.

Nothing here reads locked references or locked cases except their brief text for the leak check.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import bench
from .util import ContractError, sha256_obj

RFT_VERSION = "rft-v1"

# name, principle groups, media kinds, props, (ko brief, en brief). Combinations absent from the locked set.
_FAM = [
    ("D01-competition-light-image", [["resource_competition"]], ["light", "image"], [{"type": "anti", "a": "light", "b": "image"}],
     ("빛과 입자 영상이 하나의 제한된 에너지를 나눠 쓴다. 영상이 더 많이 요구할수록 조명은 어두워진다.",
      "Light and particle video draw on one limited energy pool; the more the video wants, the dimmer the lamp gets.")),
    ("D02-ecology-light-image", [["lotka_volterra"]], ["light", "image"], [{"type": "periodic", "a": "light", "lo": 0.8, "hi": 4.0}],
     ("토끼와 여우의 개체 수 순환이 조명의 밝기와 입자의 밀도로 드러난다. 밝기는 주기적으로 오르내린다.",
      "Rabbit and fox numbers cycle; one sets the lamp brightness, the other the particle count, so the light pulses in cycles.")),
    ("D03-ecology-image-leads-light", [["lotka_volterra"]], ["image", "light"], [{"type": "lagged", "a": "image", "b": "light", "lo": 0.1, "hi": 2.0}],
     ("먹이 생물은 화면의 입자, 사냥꾼은 조명이다. 입자가 늘어난 뒤에야 빛이 따라 밝아진다.",
      "Grazers are particles on screen and hunters are the lamp; the lamp brightens only after the particles have grown.")),
    ("D04-wind-sound-image", [["wind_rotor"]], ["sound", "image"], [{"type": "pos", "a": "sound", "b": "image"}],
     ("바람개비가 돌풍을 받아 돌면 그 회전이 소리의 높이와 입자의 양을 함께 끌어올린다.",
      "A pinwheel catches gusts; its spin raises the pitch of a tone and the amount of particles together.")),
    ("D05-resonance-light-image", [["damped_oscillator"]], ["light", "image"], [{"type": "periodic", "a": "light", "lo": 0.2, "hi": 1.5}],
     ("두드린 종이 울리듯 감쇠 진동이 조명을 깜빡이게 하고 그 에너지가 입자로 흩어진다.",
      "Like a struck bell, a decaying vibration makes the lamp flicker while its energy scatters as particles.")),
    ("D06-contagion-light-image", [["sir"]], ["light", "image"], [{"type": "rise_fall", "a": "light"}],
     ("소문이 퍼졌다가 잦아드는 과정을 조명으로 보여준다. 감염자 수만큼 밝아지고 회복된 사람은 입자로 남는다.",
      "Show a rumour spreading and fading: the lamp glows with the number of believers and the recovered remain as particles.")),
    ("D07-contagion-recovery-image", [["sir"]], ["image", "light"], [{"type": "increasing", "a": "image"}],
     ("전염이 지나간 뒤 면역을 얻은 사람들이 쌓여 화면의 입자가 점점 늘어나고 조명은 감염의 파도를 따른다.",
      "After an epidemic passes, immune people accumulate as ever more particles while the lamp follows the infection wave.")),
    ("D08-sync-light-space", [["kuramoto"]], ["light", "space"], [{"type": "increasing", "a": "light"}],
     ("반딧불이 무리가 점점 박자를 맞춘다. 동기화 정도가 조명 밝기가 되고 각 개체의 위상은 공간의 점들이 된다.",
      "A swarm of fireflies slowly falls into step; how synchronized they are becomes lamp brightness, their phases become points in space.")),
    ("D09-sync-sound-image", [["kuramoto"]], ["sound", "image"], [{"type": "increasing", "a": "image"}],
     ("메트로놈 여러 대가 같은 판 위에서 맞춰지는 과정: 각 박자는 펄스 소리로, 맞춰진 정도는 입자 밀도로.",
      "Many metronomes on one board drift into agreement: every tick sounds as a pulse, the degree of agreement is particle density.")),
    ("D10-morpho-sound-image", [["gray_scott"]], ["sound", "image"], [{"type": "increasing", "a": "sound"}],
     ("반응-확산 무늬가 화면을 덮어 갈수록 그 덮인 면적이 소리의 밀도가 되어 점점 짙어진다.",
      "Turing-style chemical spots spread over the screen; its covered area becomes sound density that keeps thickening.")),
    ("D11-morpho-light-sound", [["gray_scott"]], ["light", "sound"], [{"type": "increasing", "a": "light"}],
     ("산호처럼 자라는 화학 무늬의 넓이가 방의 조명을 천천히 밝히고 소리도 함께 자란다.",
      "The area of a coral-like chemical pattern slowly brightens the room light, and a sound grows along with it.")),
    ("D12-resonance-sound-only", [["damped_oscillator"]], ["sound"], [{"type": "periodic", "a": "sound", "lo": 0.2, "hi": 1.5}],
     ("한 번 튕긴 현처럼 흔들림이 소리를 주기적으로 들썩이게 하고 서서히 사그라든다.",
      "Like a plucked string, the swing makes a sound rise and fall periodically before dying away.")),
    ("D13-wind-light-ramp", [["wind_rotor"]], ["light"], [{"type": "increasing", "a": "light"}],
     ("바람이 점점 세지는 오후, 풍차가 만든 전기로 등불이 차츰 밝아진다.",
      "On an afternoon of strengthening wind, a windmill's electricity gradually brightens a lantern.")),
    ("D14-wind-feeds-ecology", [["wind_rotor"], ["lotka_volterra"]], ["light", "image"], [{"type": "periodic", "a": "image", "lo": 0.8, "hi": 4.0}],
     ("풍차의 전력은 조명이 되고, 들판의 포식-피식 순환은 입자의 출렁임이 된다. 둘 다 작품을 움직인다.",
      "A windmill powers the lamp while a predator-prey cycle on the field makes the particles surge; both drive the piece.")),
    ("D15-sync-and-resonance", [["kuramoto"], ["damped_oscillator"]], ["space", "light"], [{"type": "periodic", "a": "light", "lo": 0.2, "hi": 1.5}],
     ("동기화하는 진자들의 위상은 공간의 점들로 흩어지고, 하나의 감쇠 진동이 조명을 깜빡이게 한다.",
      "Phases of synchronizing pendulums scatter as points in space, and one decaying oscillation makes the lamp flicker.")),
    ("D16-pattern-vs-competition", [["gray_scott"], ["resource_competition"]], ["image", "light"], [{"type": "anti", "a": "image", "b": "light"}],
     ("자라나는 화학 무늬가 공유 예산을 더 요구할수록 조명은 그만큼 몫을 잃는다.",
      "As a growing chemical pattern claims more of a shared budget, the lamp loses its share.")),
    ("D17-contagion-and-wind", [["sir"], ["wind_rotor"]], ["image", "light"], [{"type": "rise_fall", "a": "image"}],
     ("유행의 파도가 입자로 솟았다 가라앉고, 바람이 돌린 터빈의 힘은 조명을 켠다.",
      "A wave of fashion rises and sinks as particles while the power of a wind-turned turbine lights the lamp.")),
    ("D18-ecology-and-sync", [["lotka_volterra"], ["kuramoto"]], ["sound", "space"], [{"type": "periodic", "a": "sound", "lo": 0.8, "hi": 4.0}],
     ("늑대와 사슴의 순환이 소리 밀도를 출렁이게 하고, 동기화하는 개체들의 위상이 공간을 채운다.",
      "A wolf-and-deer cycle makes sound density swell while synchronizing individuals' phases fill the space.")),
    ("D19-resonance-and-contagion", [["damped_oscillator"], ["sir"]], ["sound", "image"], [{"type": "rise_fall", "a": "image"}],
     ("울리는 공명은 소리의 음고를 흔들고, 퍼졌다 사라지는 감염은 화면 입자로 솟았다 잦아든다.",
      "A ringing resonance wobbles the pitch while a spreading-then-vanishing infection swells and fades as particles.")),
    ("D20-competition-and-morpho", [["resource_competition"], ["gray_scott"]], ["sound", "light"], [{"type": "anti", "a": "sound", "b": "light"}],
     ("소리와 조명이 한정된 몫을 다투는 동안 반응-확산 무늬가 그 다툼의 한쪽 수요를 키운다.",
      "Sound and light fight over a limited share while spreading Turing spots feed the demand of one side.")),
]


# Family-level split, fixed before any training: these 6 families are never used for training rows and serve as the
# in-distribution held-out check for over-fitting (locked Bench V2 is the independent test).
HELDOUT_FAMILIES = ("D03-ecology-image-leads-light", "D07-contagion-recovery-image", "D09-sync-sound-image",
                    "D12-resonance-sound-only", "D17-contagion-and-wind", "D20-competition-and-morpho")


def dev_cases() -> list[dict]:
    out = []
    for i, (fam, pr, media, props, briefs) in enumerate(_FAM):
        for j, b in enumerate(briefs):
            out.append({"id": f"{fam}-v{j}", "family": fam, "tier": "D", "brief": b, "duration_s": 6.0, "seed": 1000 + 10 * i + j,
                        "media": media, "principles": pr, "props": props})
    return out


def check_disjoint(cases: list[dict]) -> dict:
    """Leak check (4-gram) and principle x media disjointness against the locked bench."""
    from .plandsl import leak_check
    locked, _, _ = bench.load_v2()  # hash-checked; only brief text and family keys are used
    lc = leak_check([c["brief"] for c in cases], [c["brief"] for c in locked])
    key = lambda c: (tuple(sorted(map(tuple, c["principles"]))), tuple(sorted(c["media"])))  # noqa: E731
    lk = {key(c) for c in locked}
    clash = sorted({c["family"] for c in cases if key(c) in lk})
    if clash:
        raise ContractError(f"dev families share principle x media with locked bench: {clash}")
    return dict(lc, locked_families=len({c['family'] for c in locked}), dev_families=len({c['family'] for c in cases}))


def sample(backend, cases: list[dict], k: int, *, rules: bool, out_path: Path, log=print, repair: int = 0) -> list[dict]:
    """k samples per case; every attempt is graded by the execution oracle and appended to out_path (JSONL).
    repair > 0: the student may fix its own plan from IR-gate / 0.5 s dry-run errors (no grader signal); the final
    plan is still the student's own output and is graded like any other sample."""
    rows = []
    plan_fn = backend.planner(rules=rules, repair=repair) if repair else None
    with open(out_path, "a", encoding="utf-8") as f:
        for c in cases:
            for s in range(k):
                t0 = time.perf_counter()
                u0 = dict(backend.usage)
                n_rep = len(getattr(backend, "repair_log", []) or [])
                try:
                    plan = plan_fn(c["brief"]) if plan_fn else backend.infer({"task": "plan_v2", "brief": c["brief"]}, rules=rules)["plan"]
                    g = bench.grade(c, plan)
                except Exception as e:  # noqa: BLE001 — a failed attempt is experience, not a crash
                    plan, g = None, {"valid": False, "score": 0.0, "error": f"{type(e).__name__}: {e}"[:300]}
                r = {"rft": RFT_VERSION, "case": c["id"], "family": c["family"], "sample": s, "brief": c["brief"],
                     "rules": rules, "temperature": backend.temperature, "plan": plan, "repair": repair,
                     "repair_attempts": (backend.repair_log[-1]["attempts"] if plan_fn and len(backend.repair_log) > n_rep else 1),
                     "grade": {k2: g.get(k2) for k2 in ("valid", "score", "structure", "media", "causal", "property", "error")},
                     "tokens": backend.usage["completion"] - u0["completion"], "wall_s": round(time.perf_counter() - t0, 2)}
                r["hash"] = sha256_obj({k2: r[k2] for k2 in ("case", "sample", "plan", "grade", "temperature")})
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                rows.append(r)
            best = max((x["grade"]["score"] or 0.0) for x in rows if x["case"] == c["id"])
            log(json.dumps({"case": c["id"], "valid": sum(x["grade"]["valid"] for x in rows if x["case"] == c["id"]), "best": best}))
    return rows


def select(rows: list[dict], *, threshold: float, system: str) -> list[dict]:
    """Best verified sample per case with score >= threshold -> chat SFT rows (system/user/assistant)."""
    best: dict[str, dict] = {}
    for r in rows:
        if r["family"] in HELDOUT_FAMILIES:
            continue
        if r["grade"]["valid"] and (r["grade"]["score"] or 0) >= threshold:
            if r["case"] not in best or r["grade"]["score"] > best[r["case"]]["grade"]["score"]:
                best[r["case"]] = r
    out = []
    for cid in sorted(best):
        r = best[cid]
        out.append({"messages": [{"role": "system", "content": system}, {"role": "user", "content": r["brief"]},
                                 {"role": "assistant", "content": json.dumps(r["plan"], ensure_ascii=False, separators=(",", ":"))}],
                    "provenance": {"source": "self-verified", "rft": RFT_VERSION, "experience": r["hash"], "case": cid,
                                   "family": r["family"], "oracle": "bench.grade(dev case)", "score": r["grade"]["score"],
                                   "curator": "execution-oracle"}})
    return out


def general_probe(seed: int = 2026, n: int = 40) -> list[dict]:
    """Forgetting probe outside the trained skill: multi-step arithmetic word problems with exact integer answers,
    generated by code (no external dataset, no rights issue). Same items before and after training."""
    import random
    r = random.Random(seed)
    items = []
    for i in range(n):
        a, b, c = r.randint(3, 40), r.randint(2, 12), r.randint(5, 90)
        k = i % 4
        if k == 0:
            q, ans = f"A box holds {a} apples. You buy {b} boxes and give away {c} apples. How many apples remain?", a * b - c
        elif k == 1:
            q, ans = f"사탕 {a * b}개를 {b}명이 똑같이 나누고, 각자 {min(c, a) // 2}개를 먹었다. 한 사람에게 남은 사탕은 몇 개인가?", a - min(c, a) // 2
        elif k == 2:
            q, ans = f"A train travels {a} km per hour for {b} hours, then {c} km more. Total distance in km?", a * b + c
        else:
            q, ans = f"{a}와 {b}의 곱에서 {c}를 빼고 2를 곱하면?", (a * b - c) * 2
        items.append({"id": f"gp{i:02d}", "q": q + " Answer with the number only.", "answer": ans})
    return items


def eval_general(backend, items: list[dict]) -> dict:
    import re
    rows = []
    for it in items:
        try:
            txt = backend.chat([{"role": "user", "content": it["q"]}], max_tokens=64, temperature=0.0)
            nums = re.findall(r"-?\d+", txt.replace(",", ""))
            got = int(nums[-1]) if nums else None
        except Exception as e:  # noqa: BLE001
            txt, got = f"error: {e}", None
        rows.append({"id": it["id"], "ok": got == it["answer"], "got": got, "answer": it["answer"], "text": txt[:200]})
    return {"n": len(rows), "accuracy": round(sum(r["ok"] for r in rows) / len(rows), 4), "rows": rows}


def eval_heldout(backend, *, rules: bool) -> dict:
    """Greedy (temperature 0) single plan per held-out dev case, graded by the execution oracle."""
    cases = [c for c in dev_cases() if c["family"] in HELDOUT_FAMILIES]
    rows = []
    for c in cases:
        try:
            g = bench.grade(c, backend.infer({"task": "plan_v2", "brief": c["brief"]}, rules=rules)["plan"])
        except Exception as e:  # noqa: BLE001
            g = {"id": c["id"], "valid": False, "score": 0.0, "error": f"{type(e).__name__}: {e}"[:200]}
        rows.append({k: g.get(k) for k in ("id", "valid", "score", "error")})
    return {"n": len(rows), "score": round(sum(r["score"] or 0 for r in rows) / len(rows), 4),
            "valid_rate": round(sum(bool(r["valid"]) for r in rows) / len(rows), 4), "rows": rows}
