import json
import re

import pytest

from genesis import compact
from genesis.compile import compile_plan
from genesis.util import ContractError

PLAN = {"sources": [{"id": "g", "shape": "gusts", "base": 0.2, "peak": 1.0}],
        "laws": [{"id": "rotor", "kind": "wind_rotor", "mode": "physical", "params": {"rho": 1.2}},
                 {"id": "lm", "kind": "linear_map", "params": {"in_lo": 0, "in_hi": 50.0}}],
        "media": [{"id": "tone", "type": "tone_audio"}],
        "routes": [["g.out", "rotor.wind"], ["rotor.omega", "lm.in"], ["lm.out", "tone.freq"]]}


def test_roundtrip_and_elision():
    text = compact.to_compact(PLAN)
    assert "g > rotor" in text and "rotor.omega > lm" in text and "lm > tone" in text
    assert compact.from_compact(text) == PLAN
    compile_plan(compact.from_compact(text))


def test_ambiguous_bare_ref_is_an_error_not_a_guess():
    with pytest.raises(ContractError, match="output ports"):
        compact.from_compact("law r wind_rotor\nmedia t tone_audio\nsrc g gusts\ng > r\nr > t")


def test_unknown_id_and_bad_line():
    with pytest.raises(ContractError, match="unknown id"):
        compact.from_compact("media t tone_audio\nx > t")
    with pytest.raises(ContractError):
        compact.from_compact("hello world")


def test_gbnf_rule_names_have_no_underscores():
    for line in compact.gbnf().splitlines():
        assert re.fullmatch(r"[a-z-]+", line.split(" ::= ")[0])
