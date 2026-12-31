"""Human-readable view of a split file: node indices replaced by names.

  uv run python -m bpr.show <split_dir>/<file>.txt [rows=20] [text filter]
  e.g. uv run python -m bpr.show data/release/v0.1/zs_area/A0_primekg/cell_proliferation_42/test.txt 20 imatinib
"""
from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    path = Path(sys.argv[1])
    rows = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    needle = sys.argv[3].lower() if len(sys.argv) > 3 else ""
    names = dict(line.rstrip("\n").split("\t", 1) for line in open(path.parent / "entity_names.txt", encoding="utf-8"))
    shown = 0
    for line in open(path, encoding="utf-8"):
        h, r, t = line.rstrip("\n").split("\t")
        text = f"{names[h]}  --{r}-->  {names[t]}"
        if needle in text.lower():
            print(text)
            shown += 1
            if shown == rows:
                break


if __name__ == "__main__":
    main()
