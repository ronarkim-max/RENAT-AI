"""I1 operator tests (PREREG-INVP §3, §9): exact expansion into existing ops, Python-Rust parity, gate-0 identity,
fingerprint determinism, nearest-known sanity, box target consistency, sealed-read guard."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/laws")); sys.path.insert(0, str(ROOT))
import i1_phi as F  # noqa: E402
from genesis import invent  # noqa: E402

X = ("var", 0)


def _ev(expr, x):
    return np.asarray(invent.ev(expr, [np.asarray(x, float), np.zeros_like(x)], 0.0), float)


@pytest.mark.parametrize("family,seed", [("PL8", 0), ("PL8", 1), ("PL8", 7), ("POLY3", 0), ("POLY3", 3)])
def test_expansion_exact(family, seed):
    spec = F.random_specs(family, 1, seed)[0]; x = np.linspace(-6, 6, 1001)
    assert np.max(np.abs(_ev(F.phi_expr(spec, X), x) - F.phi_eval(spec, x))) < 1e-12
    ops = set(json.dumps(F.phi_expr(spec, X)).replace('"', " ").replace(",", " ").replace("[", " ").replace("]", " ").split())
    assert ops & {"plog", "pdiv", "tanh", "sin"} == set()  # only add/sub/mul/max/sq/c/var


def test_normalised_rms_one():
    for fam in ("PL8", "POLY3"):
        for s in F.random_specs(fam, 5, 11):
            assert abs(np.sqrt(np.mean(F.phi_eval(s, F.GRID) ** 2)) - 1) < 1e-9


def test_fingerprint_deterministic():
    s = F.random_specs("PL8", 1, 5)[0]
    assert F.fingerprint(s) == F.fingerprint(json.loads(json.dumps(s)))
    assert F.fingerprint(s) != F.fingerprint(F.random_specs("PL8", 1, 6)[0])


def test_nearest_known_softsign_and_pl8_relu():
    assert F.nearest_known({"family": "H", "name": "softsign"}, coarse=True)["rel_rms"] < 1e-3
    relu_like = {"family": "PL8", "theta": [0, 0, 0, 0, 0, 0, 1.0, 0, 0, 0]}  # max(0, x - k_4) ~ shifted relu
    assert F.nearest_known(relu_like, coarse=True)["rel_rms"] < 0.02


def _law():
    import p2_stage1 as P
    lib = P.E.Lib(); return P.E.build_chain(lib, [(349, 1, 470, 0, 3, 0), (1, 55, 0, 3, 0)])[-1]


@pytest.mark.skipif(not (ROOT / "rust/renat-core/target/release/renat").exists(), reason="no rust binary")
def test_gate_zero_is_identity_and_rust_parity():
    import p2_stage1 as P
    L = _law(); spec = F.random_specs("PL8", 1, 2)[0]
    st0, d0 = P.E.execute(L); st1, d1 = P.E.execute(F.wrap(L, spec, [0.0] * L["n"]))
    assert st0 == st1 and ((d0 is None and d1 is None) or np.array_equal(d0, d1))
    W = F.wrap(L, spec, [0.3] * L["n"]); t = np.arange(invent.N) * invent.DT
    rs = invent._sim_all(W, t)
    for k, f in invent.DRIVES.items():
        py = invent.simulate(W, f(t))
        if py is None or rs[k] is None:
            assert py is None and rs[k] is None
        else:
            assert np.max(np.abs(py - rs[k])) < 1e-9


def test_box_hit_consistency_and_guard():
    import i1
    t = {"anchor": ("slow", "regular", "medium", "loose", "flat", "up"), "box": {"7": (0.5, None), "8": (0.3, 0.5)}}
    d = np.array([0.1, 0.2, 0.0, 0.3, 0.3, 0.0, 0.0, 0.7, 0.4])
    assert i1.box_D(d, t) == pytest.approx(0.0) and i1.box_hit(d, t)
    d2 = d.copy(); d2[7] = 0.4
    assert not i1.box_hit(d2, t) and i1.box_D(d2, t) == pytest.approx(0.1)
    with pytest.raises(PermissionError):
        open(ROOT / "var/p2/sealed/s-ext-v1.json")
    with pytest.raises(PermissionError):
        open(ROOT / "var/p2/sealed/p2-sets.json")
