"""Reduce the background while keeping a label-independent definition of drug support."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import polars as pl

from .validate import _read

RECIPES = ("lite_noddi", "lite_supported")
COPY = ["train2.txt", "valid.txt", "test.txt", "test_indi.txt", "test_contra.txt", "test_off.txt",
        "test_eval.txt", "test_common.txt", "validation_diseases.txt"]


def reduce_background(t1: pl.DataFrame, recipe: str) -> pl.DataFrame:
    if recipe not in RECIPES:
        raise ValueError(recipe)
    non_ddi = pl.col("r") != "drug_drug"
    if recipe == "lite_noddi":
        return t1.filter(non_ddi)
    background = t1.filter(non_ddi)
    supported = pl.concat([background["a"], background["b"]]).unique().implode()
    return t1.filter(non_ddi | ~pl.col("a").is_in(supported) | ~pl.col("b").is_in(supported))


def make_variant(src: Path, dst: Path, recipe: str) -> dict:
    if src.resolve() == dst.resolve():
        raise ValueError("variant needs its own directory")
    t1 = _read(src / "train1.txt")
    kept = reduce_background(t1, recipe)
    dst.mkdir(parents=True, exist_ok=True)
    for f in COPY:
        if (src / f).exists():
            shutil.copy2(src / f, dst / f)
    kept.write_csv(dst / "train1.txt", separator="\t", include_header=False)
    parts = [kept] + [_read(src / f) for f in ("train2.txt", "valid.txt", "test.txt")]
    used = pl.concat([part[col] for part in parts for col in ("a", "b")]).unique()
    for name in ("entity_types.txt", "entity_names.txt", "entity_all_info.tsv"):
        header = name.endswith(".tsv")
        data = pl.read_csv(src / name, separator="\t", has_header=header, infer_schema_length=0)
        active = data.filter(pl.col(data.columns[0]).cast(pl.Int64).is_in(used.implode()))
        if active.height != len(used) or active[active.columns[0]].n_unique() != len(used):
            raise ValueError(f"{name} does not match active graph IDs")
        if recipe == "lite_supported" and data.height != active.height:
            raise ValueError(f"{name} does not match active graph IDs")
        if active.height == data.height:
            shutil.copy2(src / name, dst / name)
        else:
            active.write_csv(dst / name, separator="\t", include_header=header)
    stats = json.loads((src / "split_stats.json").read_text())
    stats.update(recipe=recipe, train1_before=t1.height, train1_triples=kept.height, entities=len(used),
                 train1_by_relation=dict(sorted(kept.group_by("r").len().iter_rows())))
    if "brg_edges" in stats:
        stats["brg_edges"] -= (t1.height - kept.height) // 2
    (dst / "split_stats.json").write_text(json.dumps(stats, indent=1))
    return {"recipe": recipe, "train1_before": t1.height, "train1_after": kept.height, "entities": len(used)}


if __name__ == "__main__":
    print(make_variant(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]))
