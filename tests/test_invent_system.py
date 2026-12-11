from genesis import invent, invent_system


def test_system_search_restores_generator_and_runs():
    before = list(invent.GEN_OPS1)
    r = invent_system.system_search(300, 1, version=3)
    assert invent.GEN_OPS1 == before and r["skipped"] == 0 and len(r["archive"]) > 0
