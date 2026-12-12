"""Build S-CAUSAL items: for each mapped work and each robust target, the typed work digest, the measured sound
of the current work, and the map path (truth). Copies the maps next to items.json so the PC needs only this dir.

  RENAT_TABLE_DIR=... PYTHONPATH=. python3 scripts/causal_items.py <out_dir> <name>=<work_dir>:<map.json> ...
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from genesis import art_loop, table_digest
from genesis.causal_eval import TARGETS, truth

# fixed before any model is evaluated (PREREGISTRATION): targets whose best mapped effect is clearly above
# measurement noise; event density (onset detector also fires on drone fluctuations) and stereo width (effects
# ~0.01 correlation) are excluded on this material.
ROBUST = ("louder", "level_moves", "brighter", "darker")
MIN_EFFECT = {"level_db": 1.0, "level_range_db": 1.0, "bright_hz": 30.0}


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for spec in sys.argv[2:]:
        name, rest = spec.split("=", 1)
        work, mp = rest.split(":", 1)
        cmap = json.loads(Path(mp).read_text())
        shutil.copy(mp, out / f"map-{name}.json")
        dig = table_digest.digest(art_loop.view(work), kinds=True)
        for t in ROBUST:
            metric = TARGETS[t][0]
            best = truth(cmap, t)[0][0]
            if best < MIN_EFFECT[metric]:
                continue
            items.append({"id": f"{name}-{t}", "work_digest": dig, "sound": cmap["base"], "target": t, "map_path": f"map-{name}.json"})
    (out / "items.json").write_text(json.dumps(items, indent=1))
    print(json.dumps({"n": len(items), "ids": [i["id"] for i in items]}))


if __name__ == "__main__":
    main()
