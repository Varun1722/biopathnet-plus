"""Copy the small provenance tables a release user needs next to the split directories (data/release/<v>/tables/)."""
from __future__ import annotations

import shutil

import polars as pl

from .areas import AREA_DOID, area_nodes_orig, area_test_list_orig
from .arms import VERSION, RELEASE, Graph
from .kg import INTERIM

COPY = {
    "ot_assoc/plus_disease_protein_flagged.parquet": "plus_disease_protein_flagged.parquet",
    "ot_assoc/ot_assoc_stats.json": "ot_assoc_stats.json",
    "plus/group_coherence.parquet": "plus_group_coherence.parquet",
    "labels/labels_medic.parquet": "labels_medic.parquet",
    "labels/labels_ec.parquet": "labels_ec.parquet",
    "labels/labels_repurposedrugs.parquet": "labels_repurposedrugs.parquet",
    "labels/plus_union_provenance.parquet": "labels_plus_union_provenance.parquet",
    "labels/labels_stats.json": "labels_stats.json",
}


def main() -> None:
    out = RELEASE / VERSION / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for src, dst in COPY.items():
        if (INTERIM / src).exists():
            shutil.copy2(INTERIM / src, out / dst)
    for pattern in ("*.parquet", "*.json", "*.csv"):
        for p in sorted((INTERIM / "direction").glob(pattern)):
            shutil.copy2(p, out / f"direction_{p.name}")
    for g in ("orig", "plus"):
        shutil.copy2(INTERIM / g / "nodes.parquet", out / f"nodes_{g}.parquet")
        shutil.copy2(INTERIM / g / "disease_members.parquet", out / f"disease_members_{g}.parquet")
    o = Graph("orig")
    src = dict(zip(o.nodes["idx"], o.nodes["src"]))
    rows = []
    for a in AREA_DOID:
        R, T = area_nodes_orig(a, o.nodes), area_test_list_orig(a)
        for n in sorted(R | T):
            rows.append({"area": a, "node_index_orig": n, "in_holdout_clean": n in R,
                         "in_holdout_txgnn_code": n in R and src[n] != "MONDO_grouped", "in_curated_test_list": n in T})
    (pl.DataFrame(rows).join(o.nodes.select(pl.col("idx").alias("node_index_orig"), pl.col("id").alias("node_id"), "name", "src"), on="node_index_orig")
     .write_parquet(out / "area_holdout_nodes_orig.parquet"))
    print(f"{len(list(out.iterdir()))} files in {out}")


if __name__ == "__main__":
    main()
