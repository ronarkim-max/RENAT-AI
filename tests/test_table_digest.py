from genesis import table_digest as td

V = {"head": {"workId": "w", "revision": 3, "hash": "abcdef0123456789"},
     "content": {"modules": {"h1": {"id": "renat.prim.oscillator"}, "h2": {"id": "renat.invented.art_0"}},
                 "nodes": {"o": {"id": "o", "module": "h1", "params": {"freq": 2.0, "amp": 1.0}, "protected": ["freq"]},
                           "a": {"id": "a", "module": "h2", "params": {"speed": 1}}},
                 "edges": {"e0": {"id": "e0", "from": {"node": "o", "port": "out"}, "to": {"node": "a", "port": "u"}}}},
     "surfaces": {"o": {"controls": [{"id": "freq", "default": 0.5}, {"id": "amp", "default": 1.0}]},
                  "a": {"controls": [{"id": "speed", "default": 1}]}},
     "issues": {"errors": [], "warnings": [{"code": "unit-assumed", "at": "e0"}]}}


def test_digest_keeps_edit_relevant_facts_only():
    d = td.digest(V)
    assert "o=oscillator freq=2 protected=freq" in d and "amp" not in d  # default dropped
    assert "a=art_0" in d and "wires o.out>a.u" in d and "unit-assumedx1@e0" in d and "abcdef012345" in d


def test_delta_lists_only_changes():
    import copy
    v2 = copy.deepcopy(V)
    v2["head"] = {"workId": "w", "revision": 4, "hash": "ffff"}
    v2["content"]["nodes"]["o"]["params"]["freq"] = 3.0
    d = td.delta(V, v2)
    assert d.splitlines() == ["rev 3->4 hash ffff", "~o freq=3"]
