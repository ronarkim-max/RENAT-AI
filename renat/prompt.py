"""Prompt contract shared by evaluation, training and the chat/API core."""
from __future__ import annotations

import json

from .principles import ALL_CARDS as CARDS

PROMPT_VERSION = "p0.1"

SYSTEM = (
    "너는 RENAT AI다. 작가의 한국어 브리프와 원리 카드를 읽고, 소리+영상 작품 계획을 JSON 한 줄로만 답한다. "
    "키: principle(카드 id), regime(카드의 상태 이름), params(카드 변수와 값), lead(sound|video: 먼저 움직이는 매체), "
    "sign(+ 같은 방향 | - 반대 방향), sound(density|pitch|loudness|timbre), video(particles|brightness|spread|hue), "
    "avoid(strobe|pitch|hue 중 금지된 것, 알파벳순 배열), range([시작초, 끝초]). "
    "카드의 조건식을 실제로 계산해 regime이 성립하는 params를 고른다. 나중에 정정된 말이 앞의 말보다 우선한다."
)


def cards_block(card_ids):
    lines = []
    for cid in card_ids:
        c = CARDS[cid]
        params = ", ".join(f"{k}∈[{lo:g},{hi:g}]" for k, (lo, hi) in c["params"].items())
        lines.append(f"[{cid}] {c['domain']} | 변수: {params} | {c['text_ko']}")
    return "원리 카드:\n" + "\n".join(lines)


def user_message(case, with_cards=True):
    head = cards_block(case["cards"]) + "\n\n" if with_cards else ""
    return f"{head}브리프: {case['brief']}"


def target_text(case):
    return json.dumps(case["gold"], ensure_ascii=False, separators=(",", ":"))


def messages(case, with_cards=True, shots=()):
    msgs = [{"role": "system", "content": SYSTEM}]
    for ex in shots:
        msgs.append({"role": "user", "content": user_message(ex, with_cards)})
        msgs.append({"role": "assistant", "content": target_text(ex)})
    msgs.append({"role": "user", "content": user_message(case, with_cards)})
    return msgs
