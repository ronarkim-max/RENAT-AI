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


# Extra brief paraphrases for TRAIN families only (amendment A1, before any training): more prompts = more chances for
# the student to produce verified plans. Held-out families keep exactly their two original briefs.
_EXTRA = {
    "D01-competition-light-image": ["조명과 입자가 같은 전력 한도를 나눠 쓰고, 입자 쪽 요구가 커질수록 빛은 줄어든다.",
                                    "A fixed power budget is shared between a lamp and on-screen particles; particle demand grows, lamp share shrinks.",
                                    "한정된 자원을 두 매체가 비례 배분한다: 화면 입자 수요가 오르면 빛의 몫이 깎인다.",
                                    "Light and particles compete for one budget; when particles ask for more, the light must give way."],
    "D02-ecology-light-image": ["포식자와 먹이의 개체 수 진동이 조명과 입자 밀도를 주기적으로 오르내리게 한다.",
                                "Predator and prey populations oscillate; the lamp and the particle density rise and fall with them.",
                                "생태계 순환 모델로 빛과 입자를 움직여라. 조명 밝기가 일정한 주기로 반복된다.",
                                "Use a population cycle to drive a lamp and particles so the brightness repeats periodically."],
    "D04-wind-sound-image": ["바람의 세기가 터빈을 돌리고, 회전 속도에 따라 음 높이와 입자 수가 같이 오른다.",
                             "Wind spins a turbine; its rotation drives both a tone's pitch and the particle count upward together.",
                             "돌풍 → 회전체 → 소리와 영상: 두 매체가 같은 방향으로 함께 움직인다.",
                             "Gusty wind turns a rotor whose speed makes sound and particles move together."],
    "D05-resonance-light-image": ["감쇠 진동자가 흔들리며 조명이 주기적으로 깜빡이고 입자도 그 에너지를 따른다.",
                                  "A damped oscillator makes the lamp blink periodically; the particles follow its energy.",
                                  "공명하는 진동이 빛을 반복적으로 밝혔다 어둡게 하고, 그 진동 에너지가 화면 입자가 된다.",
                                  "Let a ringing resonance pulse the light at a steady period while its energy feeds particles."],
    "D06-contagion-light-image": ["전염병의 감염자 수가 조명 밝기가 되어 솟았다가 가라앉고, 회복자는 입자로 쌓인다.",
                                  "The infected count of an epidemic sets the lamp: it rises then falls; recovered people become particles.",
                                  "감염 확산 모델: 빛은 유행의 파도처럼 올라갔다 내려오고, 영상은 회복된 사람들을 보여준다.",
                                  "An outbreak model where light swells and fades with infections while particles show recoveries."],
    "D08-sync-light-space": ["진동자 무리가 서로 동기화될수록 조명이 밝아지고, 각 위상은 공간의 점 구름이 된다.",
                             "Coupled oscillators synchronize over time; synchrony brightens the lamp and phases form a point cloud.",
                             "동기화 모델의 질서도가 점점 오르며 빛을 키우고, 개별 위상은 공간 점으로 배치된다.",
                             "Let an order parameter of coupled phases grow into rising light, with phases as points in space."],
    "D10-morpho-sound-image": ["반응-확산 패턴이 퍼지며 덮은 면적이 그레인 소리의 밀도를 점점 높인다.",
                               "A Gray-Scott pattern grows over the frame; its coverage keeps raising the sound density.",
                               "화학 무늬의 영상과 그 무늬의 넓이에 따라 짙어지는 소리를 만들어라.",
                               "Show a growing chemical pattern and let its covered area thicken a granular sound over time."],
    "D11-morpho-light-sound": ["반응-확산 무늬의 넓이가 커질수록 조명이 점점 밝아지고 소리도 커진다.",
                               "As a reaction pattern covers more area, the room light steadily brightens and a sound grows.",
                               "패턴 형성의 덮인 비율을 빛과 소리로 옮겨라. 빛은 시간이 갈수록 증가한다.",
                               "Map the coverage of a self-organizing pattern to light and sound, with light increasing over time."],
    "D13-wind-light-ramp": ["점점 강해지는 바람이 풍력 터빈을 돌리고 그 전력이 조명을 서서히 밝힌다.",
                            "Steadily rising wind drives a wind rotor whose power slowly brightens the light.",
                            "바람 세기를 경사로처럼 올려라. 회전체의 출력으로 빛이 계속 밝아진다.",
                            "Ramp the wind upward; the rotor's power output makes the lamp brighter and brighter."],
    "D14-wind-feeds-ecology": ["터빈 출력은 조명으로, 포식-피식 개체군 진동은 입자로 표현해 두 원리가 함께 작동하게 하라.",
                               "Turbine power drives the light while predator-prey oscillation drives particles; both principles act.",
                               "바람 에너지와 생태계 순환을 한 작품에: 빛은 바람이, 입자는 개체 수 순환이 움직인다.",
                               "Combine wind energy and a population cycle: wind lights the lamp, the cycle pulses the particles."],
    "D15-sync-and-resonance": ["동기화하는 위상들은 공간의 점으로, 감쇠 진동은 조명 깜빡임으로 나타난다.",
                               "Synchronizing phases appear as points in space, and a damped oscillation flickers the lamp.",
                               "두 원리를 함께: 동기화 모델은 점 구름, 공명 진동은 주기적인 빛.",
                               "Two principles: coupled-phase sync becomes a point cloud, a resonator makes periodic light."],
    "D16-pattern-vs-competition": ["화학 패턴의 넓이가 한쪽 수요가 되어 공유 예산을 차지하면, 조명 몫은 줄어든다.",
                                   "A growing pattern's coverage becomes one side's demand in a shared budget, so the lamp's share drops.",
                                   "반응-확산 무늬와 자원 경쟁을 연결해 영상이 커질수록 빛이 줄게 하라.",
                                   "Link pattern growth to a resource competition so the image grows while the light declines."],
    "D18-ecology-and-sync": ["개체군 순환은 소리 밀도의 주기적 변화로, 동기화하는 진동자들의 위상은 공간 점으로.",
                             "A population cycle sets periodic sound density; phases of synchronizing oscillators become points in space.",
                             "생태계 진동과 동기화를 함께 써서 소리는 주기적으로 출렁이고 공간은 위상 점으로 채워진다.",
                             "Use both a predator-prey cycle and phase synchronization: periodic sound, phase points in space."],
    "D19-resonance-and-contagion": ["공명 진동은 톤의 음 높이를 흔들고, 감염 확산 곡선은 입자로 솟았다 줄어든다.",
                                    "A resonator wobbles a tone's pitch while an infection curve rises and falls as particles.",
                                    "감쇠 진동과 전염 모델을 함께: 소리는 진동하고 영상은 유행처럼 올라갔다 내려온다.",
                                    "Combine a damped oscillator and an SIR curve: the tone vibrates, the particles surge then fade."],
}

# T1b pre-registration: more briefs for the HELD-OUT families (evaluation only, never trained on).
_HELDOUT_EXTRA = {
    "D03-ecology-image-leads-light": ["먹이 개체군은 화면의 입자 밀도, 포식자는 조명이 된다. 빛은 언제나 입자보다 늦게 차오른다.",
                                      "Grazer counts set the particle density and hunters set the lamp, which always peaks after the particles.",
                                      "입자가 먼저 불어나고 조금 뒤 빛이 따라 밝아지는 포식-피식 순환.",
                                      "A predator-prey cycle where the image swells first and the light follows a moment later."],
    "D07-contagion-recovery-image": ["감염의 물결은 조명으로, 누적되는 회복자는 점점 늘어나는 입자로 보여준다.",
                                     "The infection wave lights the lamp while recovered people pile up as steadily growing particles.",
                                     "회복된 사람 수가 영상의 입자를 계속 늘린다. 빛은 유행을 따라간다.",
                                     "Recovered people keep adding particles to the image; the light tracks the outbreak."],
    "D09-sync-sound-image": ["동기화되는 진동자들의 박자는 펄스 소리로, 동기화 정도는 입자 밀도로 커진다.",
                             "Oscillators lock into a common beat: their phases pulse as sound, their coherence grows the particle density.",
                             "박자가 맞아 갈수록 화면 입자가 늘어나고, 각 박자는 소리로 울린다.",
                             "As the beats align, the particles multiply and every beat sounds as a pulse."],
    "D12-resonance-sound-only": ["감쇠 진동자 하나가 소리를 주기적으로 흔들다 사그라지게 하라.",
                                 "One damped oscillator should make the sound waver periodically and fade.",
                                 "공명하는 진동이 소리의 세기를 일정한 주기로 오르내리게 한다.",
                                 "A resonating vibration makes the sound swell and dip at a steady period."],
    "D17-contagion-and-wind": ["유행 곡선은 입자로 솟았다 잦아들고, 바람 터빈의 전력은 조명을 밝힌다.",
                               "An outbreak curve rises and fades as particles while a wind turbine's power lights the lamp.",
                               "감염 확산과 풍력을 한 작품에: 영상은 유행처럼 올라갔다 내려오고 빛은 바람을 따른다.",
                               "Combine contagion and wind power: the image surges and subsides, the light follows the wind."],
    "D20-competition-and-morpho": ["소리와 조명이 한정된 몫을 나누고, 자라는 화학 무늬가 한쪽 수요를 키운다.",
                                   "Sound and light split a fixed share while a growing chemical pattern raises one side's demand.",
                                   "튜링 무늬가 자랄수록 소리가 몫을 더 차지하고 빛은 줄어든다.",
                                   "As Turing spots spread, sound claims more of the budget and light gives way."],
}

# Family-level split, fixed before any training: these 6 families are never used for training rows and serve as the
# in-distribution held-out check for over-fitting (locked Bench V2 is the independent test).
HELDOUT_FAMILIES = ("D03-ecology-image-leads-light", "D07-contagion-recovery-image", "D09-sync-sound-image",
                    "D12-resonance-sound-only", "D17-contagion-and-wind", "D20-competition-and-morpho")


def dev_cases() -> list[dict]:
    out = []
    for i, (fam, pr, media, props, briefs) in enumerate(_FAM):
        for j, b in enumerate(list(briefs) + _EXTRA.get(fam, [])):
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


def sample(backend, cases: list[dict], k: int, *, rules: bool, out_path: Path, log=print, repair: int = 0, typed: bool = False) -> list[dict]:
    """k samples per case; every attempt is graded by the execution oracle and appended to out_path (JSONL).
    repair > 0: the student may fix its own plan from IR-gate / 0.5 s dry-run errors (no grader signal); the final
    plan is still the student's own output and is graded like any other sample."""
    rows = []
    # typed: the type-constrained wiring stage (condition T) produces the final plan, so the sample is the
    # system's output (model + harness); used to distil harness gains into weights. Still graded by the oracle.
    plan_fn = backend.planner(rules=rules, typed=True) if typed else (backend.planner(rules=rules, repair=repair) if repair else None)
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
                     "rules": rules, "temperature": backend.temperature, "plan": plan, "repair": repair, "typed": typed,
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


def select(rows: list[dict], *, threshold: float, system: str, per_case: int = 1) -> list[dict]:
    """Up to per_case distinct verified samples per case (highest score first, distinct plans) with score >= threshold
    -> chat SFT rows (system/user/assistant). Held-out families are never selected."""
    pool: dict[str, list[dict]] = {}
    for r in rows:
        if r["family"] in HELDOUT_FAMILIES:
            continue
        if r["grade"]["valid"] and (r["grade"]["score"] or 0) >= threshold:
            pool.setdefault(r["case"], []).append(r)
    chosen = []
    for cid in sorted(pool):
        seen = set()
        for r in sorted(pool[cid], key=lambda x: -x["grade"]["score"]):  # stable: ties keep file order
            key = json.dumps(r["plan"], sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            chosen.append((cid, r))
            if len(seen) == per_case:
                break
    out = []
    for cid, r in chosen:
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
        items.append({"id": f"gp{i:02d}", "q": q + " Work it out briefly, then end with a line 'Answer: <number>'.", "answer": ans})
    return items


def general_probe_v2(seed: int = 4049) -> list[dict]:
    """Forgetting probe v2 (120 items, pre-registered 12-11 before any round that uses it): 40 arithmetic word problems
    (v1 generator, other seed), 40 list operations, 40 unit conversions. Exact integer answers, code-generated."""
    import random
    r = random.Random(seed)
    items = [dict(it, id="a" + it["id"]) for it in general_probe(seed, 40)]
    for i in range(40):
        xs = [r.randint(1, 99) for _ in range(r.randint(5, 8))]
        k = i % 4
        if k == 0:
            q, a = f"Numbers: {xs}. What is the second largest?", sorted(xs)[-2]
        elif k == 1:
            q, a = f"숫자 목록 {xs}에서 짝수는 몇 개인가?", sum(x % 2 == 0 for x in xs)
        elif k == 2:
            q, a = f"Numbers: {xs}. What is the sum of the first and last number?", xs[0] + xs[-1]
        else:
            q, a = f"숫자 목록 {xs}에서 가장 큰 수와 가장 작은 수의 차는?", max(xs) - min(xs)
        items.append({"id": f"l{i:02d}", "q": q + " Work it out briefly, then end with a line 'Answer: <number>'.", "answer": a})
    for i in range(40):
        k = i % 4
        v = r.randint(2, 90)
        if k == 0:
            q, a = f"How many minutes are in {v} hours?", v * 60
        elif k == 1:
            q, a = f"{v * 1000} 미터는 몇 킬로미터인가?", v
        elif k == 2:
            q, a = f"A recipe uses {v} grams per portion. How many grams for {r.randint(2, 9)} portions?", None
            n = int(q.split("for ")[1].split(" ")[0])
            a = v * n
        else:
            q, a = f"{v}일은 몇 시간인가?", v * 24
        items.append({"id": f"u{i:02d}", "q": q + " Work it out briefly, then end with a line 'Answer: <number>'.", "answer": a})
    return items


def eval_general(backend, items: list[dict]) -> dict:
    import re
    rows = []
    for it in items:
        try:
            txt = backend.chat([{"role": "user", "content": it["q"]}], max_tokens=400, temperature=0.0)
            m = re.findall(r"Answer:\s*\**\s*(-?\d+)", txt.replace(",", ""))
            got = int(m[-1]) if m else None
        except Exception as e:  # noqa: BLE001
            txt, got = f"error: {e}", None
        rows.append({"id": it["id"], "ok": got == it["answer"], "got": got, "answer": it["answer"], "text": txt[:200]})
    return {"n": len(rows), "accuracy": round(sum(r["ok"] for r in rows) / len(rows), 4), "rows": rows}


def heldout_cases(extended: bool = True) -> list[dict]:
    cases = [c for c in dev_cases() if c["family"] in HELDOUT_FAMILIES]
    if extended:
        by = {c["family"]: c for c in cases}
        for fam, briefs in _HELDOUT_EXTRA.items():
            for j, b in enumerate(briefs):
                c = dict(by[fam], id=f"{fam}-h{j}", brief=b, seed=by[fam]["seed"] + 100 + j)
                cases.append(c)
    return cases


def eval_heldout(backend, *, rules: bool, extended: bool = True) -> dict:
    """Greedy (temperature 0) single plan per held-out dev case, graded by the execution oracle."""
    cases = heldout_cases(extended)
    rows = []
    for c in cases:
        try:
            g = bench.grade(c, backend.infer({"task": "plan_v2", "brief": c["brief"]}, rules=rules)["plan"])
        except Exception as e:  # noqa: BLE001
            g = {"id": c["id"], "valid": False, "score": 0.0, "error": f"{type(e).__name__}: {e}"[:200]}
        rows.append({k: g.get(k) for k in ("id", "valid", "score", "structure", "media", "causal", "property", "error")})
    v = [r for r in rows if r["valid"]]
    return {"n": len(rows), "score": round(sum(r["score"] or 0 for r in rows) / len(rows), 4),
            "valid_rate": round(len(v) / len(rows), 4),
            # reported separately from validity (user 12-10 23:03): quality of the plans that do execute
            "score_given_valid": round(sum(r["score"] for r in v) / len(v), 4) if v else None, "rows": rows}
