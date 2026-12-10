"""Self-distillation replay for continual learning (forgetting mitigation, FC-02 T1e).

The base model answers a code-generated set of general prompts; its own greedy answers become replay rows that are
mixed into a skill-training round. No external text enters the weights (the targets are the base model's outputs), so
this only pulls the adapter back toward the base distribution outside the trained skill (self-distillation / SDFT-style
replay). Prompts are disjoint from the forgetting probes by construction: no arithmetic word problems, list operations
or unit conversions, and none of the probe templates; the creative-plan tasks are excluded too.
"""
from __future__ import annotations

import json
import random

TOPICS_EN = ["tides", "photosynthesis", "a library", "bridges", "bees", "volcanoes", "maps", "bread", "rainbows",
             "ink", "trains", "glaciers", "lighthouses", "clocks", "mushrooms", "kites", "deserts", "pianos", "rivers",
             "salt"]
TOPICS_KO = ["바다", "가을", "시장", "도서관", "고양이", "비", "산책", "편지", "기차역", "부엌", "별", "나무", "겨울 아침",
             "자전거", "우산", "등대", "섬", "창문", "다리", "강"]
TASKS_EN = ["Explain {t} to a ten-year-old in three sentences.",
            "Write a four-line poem about {t}. No title.",
            "List three surprising facts people often get wrong about {t}, one line each.",
            "Give a one-paragraph summary of how {t} changed everyday life.",
            "Write a short dialogue (four lines) between two friends about {t}.",
            "Describe {t} using only the five senses, one sentence per sense."]
TASKS_KO = ["{t}에 대해 초등학생에게 세 문장으로 설명해 줘.",
            "{t}을(를) 주제로 네 줄짜리 짧은 시를 써 줘. 제목은 쓰지 마.",
            "{t}에 대한 짧은 일기 한 단락을 써 줘.",
            "{t}을(를) 처음 보는 사람에게 소개하는 글을 다섯 문장 이내로 써 줘.",
            "{t}와(과) 관련된 속담이나 표현이 있다면 하나 소개하고 뜻을 풀어 줘. 없으면 새로 하나 지어 줘.",
            "{t}을(를) 다섯 감각으로 묘사해 줘. 감각마다 한 문장."]
LOGIC = ["If all {a} are {b} and some {b} are {c}, must some {a} be {c}? Answer yes or no and explain in two sentences.",
         "Sort these words alphabetically and say which one comes last: {w}.",
         "Rewrite this sentence in the passive voice: '{s}'",
         "Translate into Korean: '{s}'",
         "다음 문장을 영어로 번역해 줘: '{k}'"]
WORDS = ["maple", "harbor", "violet", "copper", "lantern", "meadow", "quartz", "ember", "willow", "saddle", "fable",
         "orbit"]
SENTS = ["The children planted a tree beside the school.", "A storm closed the mountain road last night.",
         "My grandmother bakes bread every Sunday.", "The orchestra played the final piece twice."]
KSENTS = ["아이들이 운동장에서 연을 날렸다.", "어제 내린 눈이 아직 녹지 않았다.", "그 가게는 아침 일곱 시에 문을 연다.",
          "우리는 강을 따라 천천히 걸었다."]
GROUPS = [("cats", "animals", "pets"), ("roses", "flowers", "red things"), ("violins", "instruments", "wooden objects"),
          ("squares", "rectangles", "shapes drawn on paper")]

BANNED = ("Answer:", "apples", "km per hour", "boxes", "convert", "sum of", "sorted list", "곱에서")


def prompts(n: int = 160, seed: int = 7) -> list[str]:
    r = random.Random(seed)
    out: list[str] = []
    seen = set()
    while len(out) < n:
        k = r.random()
        if k < 0.38:
            p = r.choice(TASKS_EN).format(t=r.choice(TOPICS_EN))
        elif k < 0.76:
            p = r.choice(TASKS_KO).format(t=r.choice(TOPICS_KO))
        else:
            a, b, c = r.choice(GROUPS)
            p = r.choice(LOGIC).format(a=a, b=b, c=c, w=", ".join(r.sample(WORDS, 5)), s=r.choice(SENTS),
                                       k=r.choice(KSENTS))
        if p in seen or any(x in p for x in BANNED):
            continue
        seen.add(p)
        out.append(p)
    return out


def generate(backend, n: int, seed: int, out_path: str, max_tokens: int = 400) -> dict:
    """Greedy base answers -> SFT rows (no system prompt, so the replay covers the plain chat distribution)."""
    rows, empty = [], 0
    for p in prompts(n, seed):
        try:
            txt = backend.chat([{"role": "user", "content": p}], max_tokens=max_tokens, temperature=0.0).strip()
        except Exception:  # noqa: BLE001
            txt = ""
        if not txt:
            empty += 1
            continue
        rows.append({"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": txt}],
                     "provenance": {"source": "self-distillation replay (base model greedy)", "seed": seed, "curator": "base-model-self"}})
    with open(out_path, "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    return {"rows": len(rows), "empty": empty}
