"""Ordering counterexamples after the five presentations were frozen."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from genesis import art_order, art_perception
from scripts.art_controls import SCORES, fine
from scripts.art_look import load, read, witnesses, write


def permutations():
    ids = np.arange(64)
    yield "reversal", ids[::-1]
    yield "shift_one_section", np.roll(ids,16)
    yield "reverse_within_sections", ids.reshape(4,16)[:,::-1].ravel()
    yield "shift_one_frame", np.roll(ids,1)
    odds = ids.copy()
    odds[1::2]=odds[1::2][::-1]
    yield "odd_only", odds
    for i in range(63):
        swapped=ids.copy()
        swapped[i:i+2]=swapped[i:i+2][::-1]
        yield "swap", swapped
    for i in range(64):
        repeat=ids.copy()
        repeat[i]=(i+1)%64
        yield "repeat", repeat


def run(parent,out,serial):
    summaries={}
    for slug in SCORES:
        src=parent/f"{slug}-A{serial}"
        record=read(src/"take.json")
        frames=load(src/"coarse.rgba", record["frames"]["hash"],np.uint8,(192,100,160,4))
        for tag in ("look","probes"):
            name=f"{slug}-{tag}{serial}"
            d=parent/name
            req=read(d/"request.json")
            high=parent/(name+"-fine") if tag=="look" else d/"fine"
            y=fine(record,high,req["times"])
            root=parent/f"{name}-odd{serial}"
            x=witnesses(record,frames,req,root)
            start=perf_counter()
            cost=art_order.costs(x,y)
            before=art_order.assess(cost)
            wall=perf_counter()-start
            tests={}
            for kind,ids in permutations():
                group=tests.setdefault(kind,dict(count=0,accepted=0))
                group["count"]+=1
                group["accepted"]+=int(art_order.assess(cost[:,ids])["consistent"])
            # Test the original coverage/motion gate on the unshifted material.
            prior={}
            if tag=="look":
                d0={k:np.asarray(v) for k,v in read(d/"critique.json")["observations"].items()
                    if k!="timing"}
                for kind,ids in permutations():
                    if kind in ("swap","repeat"):
                        continue
                    prior[kind]=all(q["consistent"] for q in art_perception.confirm(d0,frames,y[ids]))
            summaries[name]=dict(clean=before,order_tests=tests,old_gate_accepted=prior,
                witness=read(root/"odd.json"),extra_check_s=wall)
            print(name,before,"accepted errors",sum(t["accepted"] for t in tests.values()),
                  "legacy",sum(prior.values()),round(wall,4))
    write(out,summaries)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("parent",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--serial",type=int,default=1)
    run(**vars(parser.parse_args()))
