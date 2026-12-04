"""AI Dreaming pass over finished eval runs (read-only).

Finds where each condition still fails, groups failures by check, principle and
variant, and writes a *candidate* note: strongest failure, an opposing reading,
and the smallest next experiment. Candidates are not facts and grant nothing.

  python experiments/dream.py runs/*.jsonl --out research/dreams/2026-12-04-dream-001.md
"""
import argparse
import json
from collections import Counter, defaultdict

CHECKS = ["valid", "principle", "regime", "lead", "sign", "media", "avoid", "range"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lines = ["# AI Dreaming 후보 · 평가 실패 검토", "",
             "상태: **후보**. 아래는 실행 로그에서 자동 집계한 실패 패턴과 그에 대한 해석 후보다. 확정 지식이나 학습 승인이 아니다.", ""]
    for p in a.files:
        rs = [json.loads(l) for l in open(p, encoding="utf-8")]
        cond = rs[0]["cond"]
        fail = Counter()
        by_pr = defaultdict(Counter)
        by_var = defaultdict(Counter)
        wrong_regime = Counter()
        for r in rs:
            s = r["score"]
            for k in CHECKS:
                if not s.get(k):
                    fail[k] += 1
                    by_pr[r["principle"]][k] += 1
                    by_var[r["variant"]][k] += 1
            if s.get("principle") and not s.get("regime"):
                wrong_regime[(r["principle"], s.get("observed_regime"))] += 1
        n = len(rs)
        lines += [f"## {cond} (`{p.split('/')[-1]}`, {n}개 사례)", "",
                  "| 검사 | 실패 | 비율 |", "| --- | --- | --- |"]
        lines += [f"| {k} | {fail[k]} | {fail[k] / n:.0%} |" for k in CHECKS]
        worst = fail.most_common(1)[0] if fail else ("없음", 0)
        pr_worst = sorted(by_pr.items(), key=lambda kv: -sum(kv[1].values()))[:3]
        lines += ["", f"- 가장 많은 실패: `{worst[0]}` ({worst[1]}/{n}).",
                  "- 원리별 실패 합: " + ", ".join(f"{k} {sum(v.values())}" for k, v in pr_worst) + ".",
                  "- 변형별 실패 합: " + ", ".join(f"{k} {sum(v.values())}" for k, v in sorted(by_var.items())) + "."]
        if wrong_regime:
            lines.append("- 원리는 맞았지만 상태가 틀린 경우(원리, 관찰된 상태): " +
                         ", ".join(f"{k[0]}→{k[1]} {v}" for k, v in wrong_regime.most_common(5)) + ".")
        lines.append("")
    lines += ["## 해석 후보와 다음 최소 실험", "",
              "- 후보 A: 남은 실패가 카드 조건식의 수치 계산(예: Kc=4w/π의 배수)에 몰려 있다면, 계산 단계를 출력에 노출하는 형식(근거 필드)이 0.6B 규모에서 도움이 되는지 S0/S1(답만 vs 근거 포함) 대조로 확인한다.",
              "- 반대 해석: 같은 실패가 학습 분포의 템플릿 차이(잠금 표현)에서 온다면 계산이 아니라 표현 일반화 문제다. 같은 원리에서 학습 표현/잠금 표현만 바꾼 쌍으로 분리한다.",
              "- 후보 B: 보류 원리(hysteresis)에서만 실패가 크면, 가중치가 '카드를 읽는 기술'이 아니라 '본 원리의 답'을 외웠을 가능성이 있다. 학습 원리 수를 늘리고 원리 하나씩 빼는 교차 보류로 확인한다.",
              "- 지속학습 후보: 개발 세트에서 틀린 사례를 오라클로 교정해 다음 세대 학습에 넣고(잠금 세트는 금지), 이전 세대 대비 잠금 성능과 기존 능력 회귀를 함께 본다.", ""]
    open(a.out, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
