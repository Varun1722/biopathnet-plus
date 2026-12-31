"""Release bookkeeping: MANIFEST.json (sha256 + size of every file) and docs/STATS.md (counts per arm and area).

    uv run python -m bpr.release            # all of data/release/<version>
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .arms import VERSION, RELEASE
from .areas import AREA_DOID
from .validate import validate

BATCH = 8
ARMS = ("A0_primekg", "A0q_primekg_published_split", "A1_plus", "A1c_plus_noleak",
        "A2_plus_noleak_labels", "A3_plus_noleak_labels_dir")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def split_dirs(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.rglob("split_stats.json"))


def main() -> None:
    root = RELEASE / VERSION
    manifest, rows = {}, []
    expected = {root / "zs_area" / arm / f"{area}_42" for arm in ARMS for area in AREA_DOID}
    if set(split_dirs(root)) != expected or not (root / "tables/area_holdout_nodes_orig.parquet").is_file():
        raise ValueError("expected six arms, five areas and provenance tables")
    for d in sorted(expected):
        st = json.loads((d / "split_stats.json").read_text())
        assert st["version"] == VERSION and st["arm"] == d.parent.name and d.name == f'{st["area"]}_42'
        v = validate(d)
        rel = d.relative_to(root)
        rows.append({
            "dir": str(rel), "arm": st["arm"], "area": st.get("area", "temporal"), "holdout": st.get("holdout", ""),
            "train1": st["train1_triples"], "train2": st["train2_triples"],
            "valid": st["valid_triples"], "test": st["test_triples"], "test_diseases": v["test_diseases"],
            "entities": st["entities"], "iters_per_epoch": (st["train2_triples"] + BATCH - 1) // BATCH,
            "mp_edges_default": 2 * (st["train1_triples"] + st["train2_triples"]),
            "mp_edges_no_train2": 2 * st["train1_triples"],
            "leak": v.get("published_split_leak"),
        })
    lines = [f"# {VERSION} area splits, full graphs, batch {BATCH}", "", "| arm | area | train1 | train2 | valid | test | test dis. | iters/epoch |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['arm']} | {r['area']} | {r['train1']:,} | {r['train2']:,} | "
                     f"{r['valid']:,} | {r['test']:,} | {r['test_diseases']} | {r['iters_per_epoch']:,} |")
    out = Path(__file__).resolve().parents[2] / "docs" / "STATS.md"
    out.write_text("\n".join(lines) + "\n")
    (root / "stats.json").write_text(json.dumps(rows, indent=1))
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.name != "MANIFEST.json" and not f.name.startswith("."):
            manifest[str(f.relative_to(root))] = {"bytes": f.stat().st_size, "sha256": sha256(f)}
    (root / "MANIFEST.json").write_text(json.dumps({"version": VERSION, "files": manifest}, indent=1))
    print(f"{len(rows)} split dirs, {len(manifest)} files -> {root/'MANIFEST.json'}, {out}")


if __name__ == "__main__":
    main()
