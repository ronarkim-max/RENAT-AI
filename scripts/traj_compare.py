"""Trajectory arms vs T3 under the same harness: first-attempt pass (McNemar), recoveries, final pass, probes.
  python scripts/traj_compare.py base.json arm.json [probe.json]"""
import json
import sys

from scipy.stats import binomtest

A = json.load(open(sys.argv[1], encoding="utf-8-sig"))
B = json.load(open(sys.argv[2], encoding="utf-8-sig"))
assert [r["combo"] for r in A["rows"]] == [r["combo"] for r in B["rows"]], "target order differs"
ra, rb = dict(enumerate(A["rows"])), dict(enumerate(B["rows"]))  # same seeded target draw: align by position
ks = list(ra)
f = lambda r: bool(r.get("oracle"))  # noqa: E731
g = lambda r: bool(r["final"].get("oracle"))  # noqa: E731
b01 = sum(f(rb[k]) and not f(ra[k]) for k in ks)
b10 = sum(f(ra[k]) and not f(rb[k]) for k in ks)
c01 = sum(g(rb[k]) and not g(ra[k]) for k in ks)
c10 = sum(g(ra[k]) and not g(rb[k]) for k in ks)
out = {"n": len(ks), "first": [sum(f(ra[k]) for k in ks), sum(f(rb[k]) for k in ks)],
       "first_mcnemar_one_sided_p": binomtest(b01, b01 + b10, 0.5, alternative="greater").pvalue if b01 + b10 else 1.0,
       "final": [sum(g(ra[k]) for k in ks), sum(g(rb[k]) for k in ks)],
       "final_mcnemar_one_sided_p": binomtest(c01, c01 + c10, 0.5, alternative="greater").pvalue if c01 + c10 else 1.0,
       "recovered": [A.get("recovered"), B.get("recovered")],
       "category_given_pass_first": [A.get("category_match_given_pass"), B.get("category_match_given_pass")],
       "category_given_pass_final": [A.get("final_category_match_given_pass"), B.get("final_category_match_given_pass")]}
if len(sys.argv) > 3:
    p = json.load(open(sys.argv[3], encoding="utf-8-sig"))
    out["probe"] = {k: p.get(k) for k in ("general_acc", "general_v2_acc")}
print(json.dumps(out, indent=1))
