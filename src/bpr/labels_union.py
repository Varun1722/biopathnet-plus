"""Supervision for arm A2: union of label sources in PrimeKG-Plus node space with explicit conflict rules.

Sources (training only; Every Cure list stays an evaluation set):
  orig   original PrimeKG labels carried to Plus nodes (certain mappings only, see Graph.disease_map_from)
  plus   PrimeKG-Plus native labels
  medic  MeDIC on-label indications and contraindications (bpr.labels), without the rows whose drug id was ambiguous
         (salt / parent confusions: megestrol vs megestrol acetate, ...)
Conflict rules, applied per (drug, disease-node) pair after the union:
  indication + contraindication            -> pair dropped from supervision (sources disagree)
  contraindication + off-label use         -> pair dropped
  indication + off-label use               -> indication (on-label wins)
Held-out diseases never reach supervision (area_split removes every label on a held-out node), so the union cannot
leak test diseases; the evaluation truth is unchanged and identical across arms.
"""
from __future__ import annotations

import polars as pl

from .arms import Graph
from .kg import INTERIM

MEDIC = INTERIM / "labels" / "labels_medic.parquet"


def reconciled_supervision(plus: Graph, orig: Graph) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Returns (supervision [relation, x_index, y_index], provenance table, counts)."""
    src = {
        "orig": plus.map_node_labels(orig, orig.labels),
        "plus": plus.labels,
        "medic": plus.map_member_labels(
            pl.read_parquet(MEDIC).filter(~pl.col("drug_map_method").list.eval(pl.element().str.contains("conflict")).list.any())
            .select("drugbank_id", "mondo", "relation")),
    }
    allp = pl.concat([d.with_columns(pl.lit(k).alias("src")) for k, d in src.items()])
    per = allp.group_by("x_index", "y_index").agg(
        (pl.col("relation") == "indication").any().alias("ind"),
        (pl.col("relation") == "contraindication").any().alias("con"),
        (pl.col("relation") == "off-label use").any().alias("off"),
        pl.col("src").unique().sort().alias("sources"),
    )
    conflict = (pl.col("ind") & pl.col("con")) | (pl.col("con") & pl.col("off"))
    per = per.with_columns(
        conflict.alias("conflict"),
        pl.when(pl.col("ind")).then(pl.lit("indication"))
        .when(pl.col("con")).then(pl.lit("contraindication"))
        .otherwise(pl.lit("off-label use")).alias("relation"),
    )
    keep = per.filter(~pl.col("conflict"))
    sup = keep.select("relation", "x_index", "y_index")
    prov = per.select("x_index", "y_index", "relation", "conflict", pl.col("sources").list.join("+").alias("sources"))
    counts = {
        "source_rows": {k: d.height for k, d in src.items()},
        "union_pairs": per.height,
        "conflicts_dropped": int(per["conflict"].sum()),
        "supervision": sup.group_by("relation").len().sort("relation").to_dicts(),
        "supervision_pairs": sup.height,
        "medic_only_pairs": per.filter(pl.col("sources") == pl.lit(["medic"])).height,
        "plus_carried_orig_pairs": src["orig"].height,
    }
    return sup, prov, counts


if __name__ == "__main__":
    import json
    o, p = Graph("orig"), Graph("plus")
    sup, prov, counts = reconciled_supervision(p, o)
    print(json.dumps(counts, indent=1))
    (INTERIM / "labels").mkdir(exist_ok=True)
    prov.write_parquet(INTERIM / "labels" / "plus_union_provenance.parquet")
