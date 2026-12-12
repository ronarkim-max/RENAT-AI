"""Assemble a dev-only experience trail from locally verified renders. No ratings."""
import argparse
from hashlib import sha256
from pathlib import Path
import json

from genesis.experience import ExperienceRegistry
from scripts.art_verify import check, digest, read
from scripts.art_controls import SCORES, TRIALS
from scripts.art_look import write


def canonical(data):
    return json.dumps(data,sort_keys=True,separators=(",",":"))


def collect(parent, dest, serial, order):
    dest.mkdir()
    registry = ExperienceRegistry(dest/"art-experience.jsonl")
    full = {}
    for key in SCORES:
        def rel(word):
            return parent/f"{key}-{word}{serial}"
        look=rel("look")
        original=read(rel("A")/"take.json")
        verified=read(parent/f"verify-{key}-full{serial}.json")
        controls=read(rel("probes")/"controls.json")
        critique=read(look/"critique.json")
        review=read(parent/f"{key}-review2"/"critique.json")
        check(critique["comparisons"]==review["comparisons"],"changed intervention")
        req=read(look/"request.json")
        blind=read(parent/f"blind-{key}-{serial}.json")
        commitment=sha256(canonical(blind).encode()).hexdigest()
        presentation={}
        case=dict(verified=verified, order_replay=review["temporal_binding"],
                  request=req,detail=read(parent/f"{key}-look{serial}-fine"/"detail.json"),
                  blind_key_commitment=commitment, observations=critique,
                  diagnostics=read(rel("probes")/"probes.json"), extra=controls, takes={})
        for label in ["A","B","C","D","E","cut",*TRIALS]:
            path=rel(label) if label not in TRIALS else rel("probes")/label
            row=read(path/"take.json")
            check(row["source"]==original["source"] and row["token"]==original["token"],"wrong source")
            check(row["digests"]["lead"]==original["digests"]["lead"] and row["reopen"],"recovery")
            check(row["pcm"]==digest(path/"audio.f32le") and
                  row["frames"]["hash"]==digest(path/"coarse.rgba"),"wrong digest")
            check(row["arm"]==("C" if label in TRIALS else label),"wrong record")
            row["operations"]=len(row.pop("ops",[]))
            if label!="A":
                check(row["stale"] and row["undo"] and row["redo"],"reversibility")
                row["patch"]=(path/"change.act").read_text(encoding="utf-8")
            if label in "ABCDE":
                e=rel("edit-"+label)
                film=rel("movie-"+label)
                entry=read(e/"editable.json")
                key_entry=blind["mapping"][label]
                check(key_entry["act_hash"]==entry["sha256"]==digest(e/"piece.act"),"act hash")
                check(key_entry["movie_hash"]==verified["movies"][label]["hash"]==
                      digest(film/"clip.mp4"),"mp4 hash")
                check(row["stamp"]["hash"]==verified["versions"][label],"wrong version")
                row.update(editable=entry,raw_film=read(film/"movie.json")["raw"])
                presentation[label]=key_entry["movie_hash"]
            case["takes"][label]=row
            registry.append(dict(id=f"aftertrace/{key}/{label}",
                kind="creation" if label=="A" else "revision",origin="model_output",
                task="development perception, editable comparison, recovery",family="aftertrace-"+key,
                split="dev",rights=dict(license="self-generated",consent=True,uses=["reference","analysis"]),
                verification=dict(status="passed",scope="technical file and replay checks only"),
                source=row["source"], initial=row["token"]["hash"], revision=row["stamp"]["hash"],
                lead=row["digests"]["lead"], pcm=row["pcm"], rgb=row["frames"]["hash"],
                parent=None if label=="A" else f"aftertrace/{key}/A",
                evidence=f"art-data.json#{key}/takes/{label}",
                selected=req["selected"], presentation=presentation.get(label), aesthetic="unverified"))
        full[key]=case
    index=read(order)
    check(registry.verify()==27 and not registry.training_manifest()["records"],"training eligibility")
    check(all(val["clean"]["consistent"] for val in index.values()),"unexpected order")
    write(dest/"art-data.json",full)
    write(dest/"art-checks.json",dict(order=index,count=registry.verify(),audit=registry.leak_audit(),
                                     manifest=registry.training_manifest()))
    print(registry.verify(),registry.training_manifest()["excluded"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("parent",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("order",type=Path)
    p.add_argument("--serial",type=int,default=1)
    collect(**vars(p.parse_args()))
