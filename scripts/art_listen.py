"""Local, single-use presentations. Never import comments or ratings."""
from pathlib import Path
import csv
import hashlib
import itertools
import json
import secrets
import shutil
import argparse


def create(base,dest,case,slug,serial,title):
    if not case.isascii() or not case.replace("-","").isalnum() or not case[0].isdigit():
        raise ValueError("expected a numbered directory name")
    if not title.strip() or len(title)>100 or not title.isprintable():
        raise ValueError("invalid heading")
    if (base/f"blind-{slug}-{serial}.json").exists():
        raise FileExistsError("do not reuse the key")
    rng=secrets.SystemRandom()
    def read(p): return json.loads(p.read_bytes())
    def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
    def write(p,s):
        with p.open("x",encoding="utf8",newline="\n") as f:f.write(s)
    full=read(base/f"verify-{slug}-full{serial}.json")
    names=sorted(rng.sample([f"{x}{i:02d}" for x in "GHJKMNPRSTUVWXY" for i in range(11,98)],5))
    rng.shuffle(names)
    key=dict(zip("ABCDE",names))
    pairs=list(itertools.combinations(names,2))
    rng.shuffle(pairs)
    # A cyclic orientation balances first/second positions for the ten distinct pairs.
    order=names.copy()
    rng.shuffle(order)
    def orient(pair):
        a,b=pair
        return (a,b) if (order.index(b)-order.index(a))%5 in (1,2) else (b,a)
    pairs=list(map(orient,pairs))
    out=dest/case
    listen=out/"Listen"
    source=out/"Editable"
    out.mkdir(parents=True,exist_ok=False)
    listen.mkdir()
    source.mkdir()
    mapping={}
    for arm in sorted(key,key=key.get):
        token=key[arm]
        mp4=base/f"{slug}-movie-{arm}{serial}"/"clip.mp4"
        score=base/f"{slug}-edit-{arm}{serial}"/"piece.act"
        e=read(score.parent/"editable.json")
        row=full["movies"][arm]
        if e["arm"]!=arm or row["hash"]!=digest(mp4) or e["sha256"]!=digest(score):
            raise ValueError("unverified source")
        dst=listen/(token+".mp4")
        shutil.copyfile(mp4,dst)
        if digest(dst)!=row["hash"]: raise ValueError("film copy")
        shutil.copyfile(score,source/(token+".act"))
        if digest(source/(token+".act"))!=e["sha256"]: raise ValueError("Act copy")
        mapping[arm]=dict(name=token,movie_hash=row["hash"],act_hash=e["sha256"])
    private=dict(mapping=mapping,pairs=pairs,slug=slug)
    canonical=json.dumps(private,sort_keys=True,separators=(",",":"))
    write(base/f"blind-{slug}-{serial}.json",canonical+"\n")
    keyhash=hashlib.sha256(canonical.encode()).hexdigest()
    with (listen/"notes.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["순서","먼저","다음","기술·마감","구성과 시간","음색과 공간","형상과 빛","개념","독창성","개인 선호","느낀 정서","근거 시각","이유·반대 의견","확신·판단 유보"])
        for i,(a,b) in enumerate(pairs,1):w.writerow([i,a,b]+[""]*11)
    lines=["# "+title,"","소리가 한 번 지나간 자리에 무엇이 남는가.","",
          "각 영상은 24초입니다. 같은 화면과 음량 설정으로 두 편씩 끝까지 재생합니다. 시간에 따라 형상과 빛이 움직입니다. 불편하면 바로 멈춥니다.",
          "","| 순서 | 먼저 | 다음 |","|---:|---|---|"]
    for i,(a,b) in enumerate(pairs,1):lines.append(f"| {i} | [{a}]({a}.mp4) | [{b}]({b}.mp4) |")
    lines.extend(["","[빈 기록지](notes.csv)에 항목별로 영상 기호나 동률, 판단 유보를 적을 수 있습니다. 감상과 기술 완성도, 개인 선호가 다를 수 있습니다. 눈이나 귀가 머문 시점과 이유도 남깁니다. 응답은 전송되지 않습니다.",
        "","분석 전에 감상하려면 작품 코드와 비교 조건은 나중에 여세요. 다섯 작품이 같은 횟수로 양쪽에 나오도록 모든 짝을 섞었습니다. 한 가지 순서로 만든 개발 자료입니다."])
    write(listen/"README.md","\n".join(lines)+"\n")
    write(source/"README.md","# "+title+" · 편집본\n\n각 Act 파일은 같은 기호의 영상에 해당합니다. Table의 별도 빈 작업에 불러오는 독립본입니다. 영상에만 감상용 음량 정합을 적용했습니다. 각 파일에서 주성부와 양쪽 음향 전체, 화면 두 시점을 검증했습니다. 기존 작업 위에 실행하지 마세요.\n")
    write(out/"key.md","# 감상 뒤에 보는 조건표\n\n| 기호 | 방식 |\n|---|---|\n"+"".join(f"| {key[a]} | {b} |\n" for a,b in zip("ABCDE",["원본","신호 검사에 따른 수정","장면의 시간 구조에 따른 수정","소리의 잔상이 형상과 두 번째 음을 움직이는 연결","시간 근거를 순환 이동한 대조"]))+"\n조건표와 순서의 SHA-256은 `"+keyhash+"`입니다.\n")
    print(json.dumps(dict(path=case,first=pairs[0],commitment=keyhash)))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("case")
    p.add_argument("slug",choices=["copper","breath","passage"])
    p.add_argument("serial",type=int)
    p.add_argument("title")
    create(**vars(p.parse_args()))
