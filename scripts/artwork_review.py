"""Build an offline reviewer archive. Never include the key, authorship or source filenames."""
import argparse
import csv
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from genesis.util import ContractError, sha256_file, sha256_obj
from scripts.artwork_media import CRITERIA


def label_data(root, label, mark, kit, hashes):
    path = root/label/"for_raters"
    mapping = json.loads((root/label/"KEY_DO_NOT_SHARE.json").read_bytes())
    if kit["key_sha256"] != sha256_obj(mapping) or sorted(x["condition"] for x in mapping.values()) != list("ABCD"):
        raise ContractError("condition key changed")
    for name, item in mapping.items():
        if not re.fullmatch(r"[0-9]{3}\.mp4", name) or not (
            sha256_file(path/name) == item["sha256"] == hashes[item["condition"]]):
            raise ContractError("incorrect or missing presentation")
    with (path/"pairs.csv").open(newline="", encoding="utf8") as f:
        header, *rows = list(csv.reader(f))
    if header != ["pair", "left", "right", *[f"{c}_winner(left/right/tie/skip)" for c in CRITERIA],
                  "rater_id", "consent(yes/no)"]:
        raise ContractError("this room requires the explicit abstention protocol")
    if (len(rows) != 6 or len({tuple(sorted(row[1:3])) for row in rows}) != 6 or
            any(row[0] != str(i) or any(row[3:]) or row[1] == row[2] or
                not set(row[1:3]) <= mapping.keys() for i, row in enumerate(rows))):
        raise ContractError("incomplete or unexpected pair list")
    for name in mapping:
        if sum(row[1] == name for row in rows) not in (1, 2):
            raise ContractError("side exposure is confounded with condition")
    for pos in (0, 2, 4):
        if set(rows[pos][1:3]) & set(rows[pos+1][1:3]):
            raise ContractError("unbalanced comparison round")
    return dict(label=label, mark=mark, header=header,
                pairs=[dict(id=row[0], files=row[1:3]) for row in rows]), sorted(mapping)


def archive(root, out):
    r = json.loads((root/"measurements.json").read_bytes())
    sets, entries = [], {}
    for i, (label, mark, idx) in enumerate([("I", "Ⅰ", 0), ("II", "Ⅱ", 3)]):
        hashes = {arm: r["presentations"][f"{idx}-{arm}"]["sha256"] for arm in "ABCD"}
        data, names = label_data(root, label, mark, r["kits"][i], hashes)
        sets.append(data)
        for name in names:
            entries[label+"/"+name] = root/label/"for_raters"/name
    template = Path(__file__).with_name("artwork-review.html").read_text(encoding="utf8")
    html = template.replace("__PAIR_DATA__", json.dumps(sets, ensure_ascii=True))
    # Sort by opaque code and fix timestamps. Preserve only the required media and local UI.
    with ZipFile(out, "x") as z:
        z.writestr(ZipInfo("index.html"), html.encode("utf8"), compress_type=ZIP_DEFLATED)
        for name, path in sorted(entries.items()):
            z.writestr(ZipInfo(name), path.read_bytes())
    return sha256_file(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(archive(args.root, args.archive))
