"""ART-1 stage-A scoring (PREREG-ART1.md FINAL). Committed before the page is published.

usage: python art1_score.py <responses.json> <key.json> <manifest-clips-SB.json> [out.json]
responses.json: the listener's db document data: {"answers": {"<trial>": {"q": "A"|"B", "conf": 1-3,
                "struct": "A"|"B", "orig": "A"|"B", "expr": "A"|"B", "note": str}}, ...}
"""
import json
import sys
from math import comb


def binom_tail_ge(k, n, p=0.5):
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def cp_interval(k, n, a=0.05):
    from scipy.stats import beta  # Clopper-Pearson
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return [float(lo), float(hi)]


def main():
    resp = json.load(open(sys.argv[1]))
    key = json.load(open(sys.argv[2]))
    man = json.load(open(sys.argv[3]))
    clips = man["clips"] if isinstance(man["clips"], dict) else dict(man["clips"])
    ans = resp["answers"]
    pick = lambda t, a: t["A"] if a == "A" else t["B"]  # condition chosen  # noqa: E731
    out = {"n_answered": len(ans), "catch": [], "pairs": {}}
    # catch
    fails = 0
    for t in key["trials"]:
        if t["kind"] == "main":
            continue
        a = ans.get(str(t["trial"]))
        if a is None:
            ok = False
        elif t["A"] == t["B"]:          # identical pair: pass if confidence 1
            ok = int(a.get("conf", 0)) == 1
        else:                           # random-pitch control: pass if X not chosen
            ok = pick(t, a["q"]) != "X"
        fails += not ok
        out["catch"].append({"trial": t["trial"], "pair": t["A"] + t["B"], "pass": ok})
    out["session_excluded"] = fails >= 2
    # main pairs
    for pair in ("SB", "SO", "BO"):
        rows = [t for t in key["trials"] if t["kind"] == "main" and set(t["pair"]) == set(pair)]
        x = pair[0]
        res = {}
        for q in ("q", "struct", "orig", "expr"):
            got = [pick(t, ans[str(t["trial"])][q]) == x for t in rows if str(t["trial"]) in ans and q in ans[str(t["trial"])]]
            res[q] = {"x_wins": sum(got), "n": len(got)}
        out["pairs"][pair] = res
    # primary
    sb = [t for t in key["trials"] if t["kind"] == "main" and set(t["pair"]) == {"S", "B"}]
    k = out["pairs"]["SB"]["q"]["x_wins"]
    n = out["pairs"]["SB"]["q"]["n"]
    p1 = binom_tail_ge(k, n)
    p2 = min(1.0, 2 * min(p1, binom_tail_ge(n - k, n)))
    if out["session_excluded"]:
        verdict = "결과 없음 (캐치 2개 이상 실패)"
    elif n == 8 and k >= 7:
        verdict = "S 선호 (단계 A, 1인)"
    elif n == 8 and k <= 1:
        verdict = "B 선호"
    else:
        verdict = "방향 불명"
    out["primary"] = {"S_wins": k, "n": n, "p_one_sided": p1, "p_two_sided": p2, "cp95": cp_interval(k, n) if n else None,
                      "verdict": verdict}
    # zero-note sensitivity
    def notes(t, c):
        cid = t["clip_A"] if t["A"] == c else t["clip_B"]
        return clips.get(cid, {}).get("sym_free", {}).get("n_notes")
    keep = [t for t in sb if (notes(t, "S") or 0) > 0 and (notes(t, "B") or 0) > 0]
    kk = sum(pick(t, ans[str(t["trial"])]["q"]) == "S" for t in keep if str(t["trial"]) in ans)
    out["sensitivity_nonzero"] = {"S_wins": kk, "n": len(keep),
                                  "per_song_notes": {t["song"]: {"S": notes(t, "S"), "B": notes(t, "B")} for t in sb}}
    # confidence-stratified
    strat = {}
    for t in sb:
        a = ans.get(str(t["trial"]))
        if a:
            c = str(a.get("conf"))
            s = strat.setdefault(c, [0, 0])
            s[0] += pick(t, a["q"]) == "S"
            s[1] += 1
    out["sb_by_conf"] = strat
    txt = json.dumps(out, ensure_ascii=False, indent=1)
    if len(sys.argv) > 4:
        open(sys.argv[4], "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
