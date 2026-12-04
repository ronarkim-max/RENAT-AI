"""Self-generated oracle data for the plan_rai task (rights: self-generated, origin: oracle).

Families are phrasing templates. Train/dev/locked use disjoint families (no template leak).
A separate probe split uses unseen synonyms to measure *semantic* generalization honestly —
a hashed n-gram model is expected to fail there.
"""
from __future__ import annotations

import itertools

CONCEPTS = {
    "resource_competition": ["경쟁하며", "희소한 자원을 다투며", "한정된 예산을 나눠 가지며", "compete", "fight over scarcity", "share a zero-sum budget"],
    "fixed_budget": ["독립적으로", "각자 따로", "서로 영향 없이", "separately", "independently", "in isolation"],
    "constant_playback": ["배경처럼", "단순히 함께", "변화 없이", "ambiently", "steadily", "just together"],
}
PROBE_CONCEPTS = {
    "resource_competition": ["쟁탈하며", "in rivalry"],
    "fixed_budget": ["분리되어", "decoupled"],
    "constant_playback": ["잔잔하게", "as background"],
}
TEMPOS = {0.0: ["급격하게", "순간적으로", "suddenly", "abruptly"],
          0.3: ["부드럽게", "천천히", "gradually", "smoothly"],
          0.15: ["보통 속도로", "at a moderate pace"]}
MEDIA = ["소리와 영상이", "음향과 입자가", "sound and image", "audio and particles"]

TEMPLATES = {
    "T1": ("train", "{media} {concept} {tempo} 반응한다"),
    "T2": ("train", "{tempo} {concept} 움직이는 {media} 작품"),
    "T3": ("train", "make {media} {concept}, {tempo}"),
    "T4": ("dev", "{media} — {concept} / {tempo}"),
    "H1": ("locked", "작품 의도: {concept}; 움직임은 {tempo}; 대상은 {media}"),
    "H2": ("locked", "I want {media} that {concept} and change {tempo}"),
}


def cases(split: str) -> list[dict]:
    out = []
    if split == "probe":
        for (kind, words), (smooth, tws), media in itertools.product(PROBE_CONCEPTS.items(), TEMPOS.items(), MEDIA[:2]):
            for w in words:
                text = TEMPLATES["T1"][1].format(media=media, concept=w, tempo=tws[0])
                out.append(_case(text, kind, smooth, "probe-synonym", "holdout"))
        return out
    for fam, (sp, tpl) in TEMPLATES.items():
        if sp != split:
            continue
        for (kind, words), (smooth, tws) in itertools.product(CONCEPTS.items(), TEMPOS.items()):
            for w, tw, media in itertools.product(words, tws, MEDIA):
                out.append(_case(tpl.format(media=media, concept=w, tempo=tw), kind, smooth, f"tpl-{fam}", sp))
    return out


def _case(text, kind, smooth, family, split):
    return {"intent": text, "target": {"law_kind": kind, "smoothing_s": smooth}, "family": family, "split": split}
