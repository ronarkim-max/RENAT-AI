"""Principle cards: real mechanisms from distant fields, each with a regime
condition that a creative plan must satisfy and a simulator that checks it.

A card is data the model reads in context. The simulator is the verifier: a
plan passes only if simulating its parameters actually produces the regime the
artist asked for. Nothing here calls a model.
"""
from __future__ import annotations

import math
import numpy as np

# ---------------------------------------------------------------- simulators
# Each sim returns (observed_regime: str, metrics: dict, trace: np.ndarray[T, 2])
# trace columns are normalized 0..1 shared-state signals for the two media
# (column 0 = driver/lead state, column 1 = follower state) sampled at 30 Hz.

FPS = 30


def sim_allocation(p, cond, T=10.0):
    """Scarcity: a fixed budget of 1 split between two media by demand**gamma."""
    gamma = float(p["gamma"])
    t = np.linspace(0, T, int(T * FPS))
    d_lead = 0.5 + 0.5 * np.clip(t / (0.6 * T), 0, 1)  # lead demand ramps 0.5 -> 1
    d_follow = np.full_like(t, 0.5)
    a = d_lead ** gamma
    b = d_follow ** gamma
    s_lead = a / (a + b)
    s_follow = b / (a + b)
    total = s_lead + s_follow
    peak = float(s_lead[-1])
    regime = "winner_take_all" if peak >= 0.9 else ("share" if peak <= 0.8 else "between")
    return regime, {"peak_share": peak, "max_total": float(total.max())}, np.stack([s_lead, s_follow], 1)


def sim_kuramoto(p, cond, T=10.0, n=24, seed=7):
    K = float(p["K"])
    w = float(cond["w"])
    rng = np.random.default_rng(seed)
    omega = np.linspace(-w, w, n)  # uniform spread, deterministic
    th = rng.uniform(0, 2 * np.pi, n)
    dt = 1.0 / FPS / 4
    rs = []
    for i in range(int(T * FPS * 4)):
        z = np.exp(1j * th).mean()
        r, psi = abs(z), np.angle(z)
        th = th + dt * (omega + K * r * np.sin(psi - th))
        if i % 4 == 0:
            rs.append(r)
    rs = np.array(rs)
    r_end = float(rs[-FPS:].mean())
    regime = "sync" if r_end >= 0.7 else ("incoherent" if r_end <= 0.4 else "between")
    return regime, {"r_end": r_end}, np.stack([rs, 1 - rs], 1)


def sim_lotka_volterra(p, cond, T=10.0):
    """Prey with carrying capacity Kc; predator death g, conversion d."""
    Kc = float(p["Kc"])
    g, d = float(cond["g"]), float(cond["d"])
    a, b = 1.5, 1.0
    x, y = 0.5 * Kc if Kc > 0 else 0.0, 0.3
    dt = 1.0 / FPS / 10
    xs, ys = [], []
    for i in range(int(T * FPS * 10) * 3):  # run 3x longer in model time
        dx = a * x * (1 - x / max(Kc, 1e-6)) - b * x * y
        dy = d * x * y - g * y
        x, y = max(x + dt * dx, 0.0), max(y + dt * dy, 0.0)
        if i % 30 == 0:
            xs.append(x)
            ys.append(y)
    xs, ys = np.array(xs), np.array(ys)
    y_end = float(ys[-FPS:].mean())
    regime = "predator_dies" if y_end < 0.02 else ("coexist" if y_end > 0.05 else "between")
    m = max(xs.max(), ys.max(), 1e-6)
    return regime, {"predator_end": y_end}, np.stack([xs / m, ys / m], 1)


def sim_sir(p, cond, T=10.0):
    beta, gam = float(p["beta"]), float(cond["gamma"])
    s, i, r = 0.99, 0.01, 0.0
    dt = 1.0 / FPS / 10
    I = []
    for k in range(int(T * FPS * 10) * 3):
        ds = -beta * s * i
        di = beta * s * i - gam * i
        s, i, r = s + dt * ds, i + dt * di, r + dt * gam * i
        if k % 30 == 0:
            I.append(i)
    I = np.array(I)
    peak = float(I.max())
    regime = "outbreak" if peak >= 0.05 else ("fizzle" if peak <= 0.012 else "between")
    m = max(peak, 1e-6)
    return regime, {"peak_infected": peak, "R0": beta / gam}, np.stack([I / m, 1 - I / m], 1)


def sim_damped(p, cond, T=10.0):
    zeta = float(p["zeta"])
    f = float(cond["f"])
    w0 = 2 * np.pi * f
    t = np.arange(0, T, 1.0 / FPS / 8)
    x, v = 1.0, 0.0
    xs = []
    dt = t[1] - t[0]
    for _ in t:
        acc = -2 * zeta * w0 * v - w0 * w0 * x
        v += dt * acc
        x += dt * v
        xs.append(x)
    xs = np.array(xs)
    crossings = int(np.sum(np.signbit(xs[1:]) != np.signbit(xs[:-1])))
    overshoot = float(max(0.0, -xs.min()))
    regime = "ringing" if crossings >= 4 else ("no_overshoot" if overshoot < 0.01 else "between")
    xs = xs[::8]
    env = np.abs(xs)
    return regime, {"zero_crossings": crossings, "overshoot": overshoot}, np.stack([env, (xs + 1) / 2], 1)


def sim_decay(p, cond, T=10.0):
    h = float(p["half_life"])
    target = float(cond["target_half_life"])
    t = np.linspace(0, T, int(T * FPS))
    n = 0.5 ** (t / max(h, 1e-6))
    err = abs(h - target) / target
    regime = "matches" if err <= 0.1 else "off"
    return regime, {"half_life": h, "rel_err": err}, np.stack([n, 1 - n], 1)


def sim_diffusion(p, cond, T=10.0):
    D = float(p["D"])
    t = np.linspace(1e-3, T, int(T * FPS))
    width = np.sqrt(2 * D * t)  # std of a point source, domain half-width = 1
    w_end = float(width[-1])
    regime = "fills" if w_end >= 0.5 else ("stays_center" if w_end <= 0.1 else "between")
    cov = np.clip(width / 0.5, 0, 1)
    return regime, {"width_end": w_end}, np.stack([cov, 1 - cov], 1)


def sim_hysteresis(p, cond, T=10.0):
    up, down = float(p["up"]), float(p["down"])
    t = np.linspace(0, T, int(T * FPS))
    u = 1 - np.abs(2 * ((t / (T / 2)) % 1) - 1) if False else 0.5 - 0.5 * np.cos(2 * np.pi * t / (T / 2))
    state, out = 0.0, []
    for x in u:
        if state < 0.5 and x >= up:
            state = 1.0
        elif state > 0.5 and x <= down:
            state = 0.0
        out.append(state)
    out = np.array(out)
    gap = up - down
    valid = 0.0 <= down <= up <= 1.0
    regime = "memory" if valid and gap >= 0.3 else ("no_memory" if valid and gap <= 0.05 else "between")
    return regime, {"gap": gap, "valid": valid}, np.stack([u, out], 1)


# --------------------------------------------------------------------- cards
# text_ko is what a model sees. "condition" is the mechanism's actual
# threshold; the regime is decided by simulation, not by the text.

CARDS = {
    "allocation": dict(
        domain="경제학 · 희소 자원 배분",
        text_ko="예산 합은 항상 1. 몫 = 수요^gamma / (모든 수요^gamma 합). gamma ≤ 1이면 서로 나눠 가짐(share), gamma ≥ 6이면 큰 쪽이 거의 독점(winner_take_all). 수요는 0~1.",
        params={"gamma": (0.2, 12.0)},
        regimes=("share", "winner_take_all"),
        sim=sim_allocation,
    ),
    "kuramoto": dict(
        domain="물리·생물학 · 결합 진동자 동기화(Kuramoto)",
        text_ko="진동자들의 고유 속도가 ±w로 퍼져 있을 때 임계 결합 Kc = 4w/π. K ≥ 1.5·Kc면 박자가 하나로 맞음(sync), K ≤ 0.3·Kc면 끝까지 어긋남(incoherent).",
        params={"K": (0.0, 20.0)},
        regimes=("sync", "incoherent"),
        sim=sim_kuramoto,
    ),
    "lotka_volterra": dict(
        domain="생태학 · 포식자-피식자(Lotka–Volterra, 환경수용력 Kc)",
        text_ko="포식자 생존 조건: 피식자 수용력 Kc > g/d (g=포식자 사멸률, d=전환율). Kc ≥ 2·g/d면 둘이 번갈아 오르내리며 공존(coexist), Kc ≤ 0.7·g/d면 포식자가 사라짐(predator_dies).",
        params={"Kc": (0.05, 10.0)},
        regimes=("coexist", "predator_dies"),
        sim=sim_lotka_volterra,
    ),
    "sir": dict(
        domain="역학 · 감염 확산(SIR)",
        text_ko="기초감염재생산수 R0 = beta/gamma. R0 ≥ 2면 크게 번짐(outbreak), R0 ≤ 0.7이면 번지지 못하고 꺼짐(fizzle). gamma=회복률(조건으로 주어짐).",
        params={"beta": (0.0, 10.0)},
        regimes=("outbreak", "fizzle"),
        sim=sim_sir,
    ),
    "damped": dict(
        domain="역학(기계) · 감쇠 진동자",
        text_ko="감쇠비 zeta. zeta ≤ 0.2면 여러 번 출렁이며 떨림이 남음(ringing), zeta ≥ 1이면 넘치지 않고 바로 가라앉음(no_overshoot). 고유진동수 f(Hz)는 조건으로 주어짐.",
        params={"zeta": (0.0, 3.0)},
        regimes=("ringing", "no_overshoot"),
        sim=sim_damped,
    ),
    "decay": dict(
        domain="핵물리 · 지수 붕괴와 반감기",
        text_ko="N(t) = N0 · 0.5^(t / half_life). 브리프가 말한 '몇 초마다 반'이 곧 half_life(초). 오차 10% 이내여야 함(matches).",
        params={"half_life": (0.1, 30.0)},
        regimes=("matches",),
        sim=sim_decay,
    ),
    "diffusion": dict(
        domain="열·물질 확산(확산 방정식)",
        text_ko="퍼진 폭 = sqrt(2·D·T) (화면 반폭=1, T=작품 길이 초). 폭 ≥ 0.5면 화면 전체로 퍼짐(fills), 폭 ≤ 0.1이면 가운데에 머묾(stays_center). 따라서 D = 폭²/(2T).",
        params={"D": (0.0, 1.0)},
        regimes=("fills", "stays_center"),
        sim=sim_diffusion,
    ),
    "hysteresis": dict(
        domain="자성체 · 히스테리시스(이력 현상)",
        text_ko="입력이 up 이상이 되면 켜지고, down 이하로 내려가야 꺼짐(0 ≤ down ≤ up ≤ 1). up − down ≥ 0.3이면 지나온 길을 기억함(memory), up − down ≤ 0.05면 기억 없이 바로 따라감(no_memory).",
        params={"up": (0.0, 1.0), "down": (0.0, 1.0)},
        regimes=("memory", "no_memory"),
        sim=sim_hysteresis,
    ),
}


# ------------------------------------------------- v0.2 training-only cards
# Added after RAI-E001 (Dreaming candidate: every v0 training card had one
# variable). Kept out of CARDS so that v0 splits and distractors stay frozen.

def sim_beats(p, cond, T=10.0):
    f1, f2 = float(p["f1"]), float(p["f2"])
    target = float(cond["target_beat"])
    beat = abs(f1 - f2)
    err = abs(beat - target) / target
    t = np.linspace(0, T, int(T * FPS))
    env = np.abs(np.cos(np.pi * beat * t))
    return ("matches" if err <= 0.1 else "off"), {"beat_hz": beat, "rel_err": err}, np.stack([env, 1 - env], 1)


def sim_harvest(p, cond, T=10.0):
    r, h = float(p["r"]), float(p["h"])
    x, dt, xs = 0.5, 1.0 / FPS / 10, []
    for k in range(int(T * FPS * 10) * 3):
        x = max(x + dt * (r * x * (1 - x) - h), 0.0)
        if k % 30 == 0:
            xs.append(x)
    xs = np.array(xs)
    ratio = h / (r / 4) if r > 0 else 9.0
    end = float(xs[-FPS:].mean())
    regime = "collapse" if end < 0.01 else ("sustain" if end > 0.2 else "between")
    return regime, {"h_over_msy": ratio, "stock_end": end}, np.stack([xs, 1 - xs], 1)


def sim_resonance(p, cond, T=10.0):
    fd, zeta, f0 = float(p["fd"]), float(p["zeta"]), float(cond["f0"])
    rho = fd / f0
    A = 1.0 / math.sqrt((1 - rho * rho) ** 2 + (2 * zeta * rho) ** 2 + 1e-12)
    t = np.linspace(0, T, int(T * FPS))
    grow = np.clip(A * (1 - np.exp(-zeta * 2 * np.pi * f0 * t)) / max(A, 1), 0, 1)
    regime = "resonant" if A >= 5 else ("detuned" if A <= 1.5 else "between")
    return regime, {"amplitude_ratio": A, "rho": rho}, np.stack([grow, 1 - grow], 1)


EXTRA_CARDS = {
    "beats": dict(
        domain="음향학 · 맥놀이",
        text_ko="두 음 f1, f2(Hz)가 겹치면 1초에 |f1 − f2|번 일렁인다. 브리프의 '1초에 N번'이 목표 맥놀이 수. 오차 10% 이내여야 함(matches). 두 변수를 모두 정한다.",
        params={"f1": (50.0, 2000.0), "f2": (50.0, 2000.0)},
        regimes=("matches",),
        sim=sim_beats,
    ),
    "harvest": dict(
        domain="수산경제학 · 수확이 있는 로지스틱 성장(최대 지속 생산량)",
        text_ko="자원 x' = r·x(1−x) − h. 최대 지속 생산량 MSY = r/4. h ≤ 0.6·r/4면 계속 거둬도 유지(sustain), h ≥ 1.4·r/4면 결국 바닥남(collapse). r과 h를 모두 정한다.",
        params={"r": (0.1, 5.0), "h": (0.0, 3.0)},
        regimes=("sustain", "collapse"),
        sim=sim_harvest,
    ),
    "resonance": dict(
        domain="역학 · 강제 진동과 공명",
        text_ko="고유진동수 f0(조건)에 구동 fd, 감쇠비 zeta. 진폭비 A = 1/sqrt((1−ρ²)² + (2·zeta·ρ)²), ρ = fd/f0. fd ≈ f0이고 zeta ≤ 0.1이면 A ≥ 5로 크게 울림(resonant), ρ ≥ 2면 A ≤ 1.5로 거의 안 흔들림(detuned). fd와 zeta를 모두 정한다.",
        params={"fd": (0.05, 20.0), "zeta": (0.0, 2.0)},
        regimes=("resonant", "detuned"),
        sim=sim_resonance,
    ),
}
ALL_CARDS = {**CARDS, **EXTRA_CARDS}


def oracle_params(pid: str, regime: str, cond: dict, T: float) -> dict:
    """Canonical parameter choice that satisfies the regime (the SFT target)."""
    if pid == "allocation":
        return {"gamma": 0.5 if regime == "share" else 8.0}
    if pid == "kuramoto":
        kc = 4 * cond["w"] / math.pi
        return {"K": round(2.5 * kc if regime == "sync" else 0.15 * kc, 2)}
    if pid == "lotka_volterra":
        r = cond["g"] / cond["d"]
        return {"Kc": round(3.0 * r if regime == "coexist" else 0.5 * r, 2)}
    if pid == "sir":
        return {"beta": round(cond["gamma"] * (3.0 if regime == "outbreak" else 0.5), 2)}
    if pid == "damped":
        return {"zeta": 0.08 if regime == "ringing" else 1.5}
    if pid == "decay":
        return {"half_life": float(cond["target_half_life"])}
    if pid == "diffusion":
        w = 0.8 if regime == "fills" else 0.05
        return {"D": round(w * w / (2 * T), 4)}
    if pid == "hysteresis":
        return {"up": 0.8, "down": 0.2} if regime == "memory" else {"up": 0.51, "down": 0.49}
    if pid == "beats":
        return {"f1": 220.0, "f2": 220.0 + float(cond["target_beat"])}
    if pid == "harvest":
        return {"r": 1.0, "h": 0.1} if regime == "sustain" else {"r": 1.0, "h": 0.4}
    if pid == "resonance":
        return {"fd": float(cond["f0"]), "zeta": 0.05} if regime == "resonant" else {"fd": round(2.5 * cond["f0"], 3), "zeta": 0.3}
    raise KeyError(pid)


def simulate(pid: str, params: dict, cond: dict, T: float):
    card = ALL_CARDS[pid]
    for k, (lo, hi) in card["params"].items():
        v = float(params[k])
        if not (lo <= v <= hi) or math.isnan(v):
            return "out_of_range", {"param": k, "value": v}, None
    return card["sim"](params, cond, T)


def self_test():
    """Every oracle choice must reproduce its regime; flipped choices must not."""
    import itertools
    conds = {
        "allocation": [{}],
        "kuramoto": [{"w": 1.0}, {"w": 2.0}],
        "lotka_volterra": [{"g": 0.6, "d": 0.8}, {"g": 1.0, "d": 1.0}],
        "sir": [{"gamma": 0.5}, {"gamma": 1.0}],
        "damped": [{"f": 0.5}, {"f": 1.0}],
        "decay": [{"target_half_life": 2.0}, {"target_half_life": 3.0}],
        "diffusion": [{}],
        "hysteresis": [{}],
    }
    out = []
    for pid, cs in conds.items():
        for cond, regime, T in itertools.product(cs, CARDS[pid]["regimes"], (10.0, 15.0)):
            got, m, tr = simulate(pid, oracle_params(pid, regime, cond, T), cond, T)
            out.append((pid, regime, cond, T, got, got == regime))
    return out


if __name__ == "__main__":
    res = self_test()
    bad = [r for r in res if not r[-1]]
    for r in bad:
        print("FAIL", r)
    print(f"{len(res) - len(bad)}/{len(res)} oracle regimes reproduced")
