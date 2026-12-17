"""LAT-1 wishes: natural-language descriptions of a target behaviour (6 categories), Korean and English, written for this
test from templates (never from the locked T3v3 evaluation texts). Train and test use disjoint template families and disjoint
behaviour combinations (test = combinations excluded from INV-4's training targets).
  python scripts/laws/wishes.py <out.jsonl> <n_train> <n_test> <seed>
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import inv4 as I4  # noqa: E402

KO = {"pace": {"slow": ["느리게", "천천히", "느긋하게"], "moderate": ["보통 빠르기로", "적당한 속도로", "중간 템포로"], "fast": ["빠르게", "재빠르게", "급하게"]},
      "regularity": {"regular": ["규칙적으로", "일정하게", "고르게"], "somewhat": ["조금 들쭉날쭉하게", "약간 불규칙하게", "가끔 흔들리며"], "irregular": ["불규칙하게", "제멋대로", "예측할 수 없게"]},
      "memory": {"short": ["금방 잊어버리는", "기억이 짧은", "순간에만 반응하는"], "medium": ["적당히 여운이 남는", "중간 정도 기억하는", "잠시 기억하는"], "long": ["오래 기억하는", "긴 여운을 가진", "과거를 오래 끌고 가는"]},
      "gain": {"up": ["입력이 커지면 같이 올라가고", "밀수록 높아지고", "입력을 따라 커지고"], "down": ["입력이 커지면 오히려 내려가고", "밀수록 낮아지고", "입력과 반대로 움직이고"], "loose": ["입력과 느슨하게만 연결되고", "입력에 크게 끌려가지 않고", "입력과 거의 무관하게 움직이고"]},
      "step": {"up": ["갑자기 누르면 위로 솟고", "한 번 밀면 올라선 채로 있고", "계단 입력에 올라가고"], "down": ["갑자기 누르면 아래로 꺼지고", "한 번 밀면 내려앉고", "계단 입력에 내려가고"], "flat": ["갑자기 눌러도 높이는 그대로이고", "한 번 밀어도 수준이 변하지 않고", "계단 입력에 평평하게 남고"]},
      "drift": {"up": ["시간이 갈수록 점점 올라가는", "서서히 위로 흘러가는", "조금씩 상승하는"], "down": ["시간이 갈수록 점점 내려가는", "서서히 아래로 가라앉는", "조금씩 하강하는"], "none": ["전체적으로는 제자리를 지키는", "흘러가지 않고 머무는", "기준선이 변하지 않는"]}}
EN = {"pace": {"slow": ["slowly", "at a slow pace", "lazily"], "moderate": ["at a moderate pace", "at a medium tempo", "neither fast nor slow"], "fast": ["fast", "quickly", "at a rapid pace"]},
      "regularity": {"regular": ["regularly", "steadily", "evenly"], "somewhat": ["somewhat unevenly", "a little irregularly", "with occasional wobbles"], "irregular": ["irregularly", "erratically", "unpredictably"]},
      "memory": {"short": ["with a short memory", "forgetting quickly", "reacting only to the moment"], "medium": ["with a medium memory", "remembering for a while", "with some lingering"], "long": ["with a long memory", "with a long tail", "carrying the past for long"]},
      "gain": {"up": ["rising as the input grows", "going up when pushed", "following the input upward"], "down": ["falling as the input grows", "going down when pushed", "moving against the input"], "loose": ["only loosely tied to the input", "not much led by the input", "nearly independent of the input"]},
      "step": {"up": ["jumping up after a sudden push", "staying higher after one push", "stepping up with a step input"], "down": ["dropping after a sudden push", "settling lower after one push", "stepping down with a step input"], "flat": ["keeping its level after a sudden push", "unchanged in level after one push", "flat under a step input"]},
      "drift": {"up": ["drifting upward over time", "slowly rising overall", "creeping up"], "down": ["drifting downward over time", "slowly sinking overall", "creeping down"], "none": ["holding its baseline overall", "not drifting", "staying put overall"]}}
ORDER = ["pace", "regularity", "memory", "gain", "step", "drift"]
TPL_TRAIN = [("ko", "{pace} {regularity} 움직이며 {memory} 법칙을 만들어 줘. {gain}, {step}, {drift} 느낌으로."),
             ("ko", "출력이 {pace}, {regularity} 움직이는 {memory} 제어 법칙. {gain} {step} 전체적으로 {drift} 모양."),
             ("en", "Make a law that moves {pace} and {regularity}, {memory}; {gain}, {step}, {drift}."),
             ("en", "I want something {pace}, {regularity}, {memory}. It should be {gain}, {step}, and {drift}.")]
TPL_TEST = [("ko", "{memory} 무언가가 필요해. {pace} 그리고 {regularity}. {gain}, {step}. 그리고 {drift} 것."),
            ("en", "Picture a motion that is {memory}: {pace}, {regularity}, {gain}, {step}, {drift}.")]


def text(cats, lang, tpl, rng, test=False):
    """train wishes use the first two phrasings of each value, test wishes only the third (held-out wording)."""
    lex = KO if lang == "ko" else EN
    return tpl.format(**{k: (lex[k][cats[k]][2] if test else rng.choice(lex[k][cats[k]][:2])) for k in ORDER})


def main(out, n_train, n_test, seed):
    rng = random.Random(seed); rows = [json.loads(l) for l in open("var/inv4/data.jsonl")]
    train_combos = sorted({I4.key(r["cats"]) for r in rows})
    ex, _ = I4.excluded(); test_combos = sorted(ex)  # the combinations INV-4 never trained on (bench + locked); eval-hash combos too below
    with open(out, "w", encoding="utf-8") as f:
        for _ in range(n_train):
            c = dict(zip(I4.C.KEYS, rng.choice(train_combos))); lang, tpl = rng.choice(TPL_TRAIN)
            f.write(json.dumps({"split": "train", "cats": c, "lang": lang, "text": text(c, lang, tpl, rng)}, ensure_ascii=False) + "\n")
        bench = [r["want"] for r in json.load(open(I4.BENCH))["rows"]]
        for k in range(n_test):
            c = bench[k % len(bench)]; lang, tpl = TPL_TEST[(k // len(bench)) % len(TPL_TEST)]
            f.write(json.dumps({"split": "test", "cats": c, "lang": lang, "text": text(c, lang, tpl, rng, test=True)}, ensure_ascii=False) + "\n")
    print(json.dumps({"train_combos": len(train_combos), "test_combos": len({I4.key(b) for b in bench})}))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
