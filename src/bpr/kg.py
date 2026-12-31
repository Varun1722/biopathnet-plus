"""PrimeKG-schema graph loading: node table, canonical (one-direction) edges, disease members.

Both PrimeKG (no_dup_kg.csv) and PrimeKG-Plus (primekg_plus.csv) store edges in both
directions with the same relation name (no_dup_kg.csv lacks one of the two rows for 2,656 edges).
BioPathNet/NBFNet adds inverse relations itself, so the dataset keeps ONE canonical direction per edge.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PLUS_DIR = RAW / "primekg_plus" / "PrimeKG-Plus_release" / "dataset"
GRAPH_CSV = {
    "orig": PLUS_DIR / "baseline" / "no_dup_kg.csv",
    "plus": PLUS_DIR / "primekg_plus.csv",
}

LABEL_RELATIONS = ["indication", "contraindication", "off-label use"]

# Canonical orientation: (x_type, y_type). Homogeneous relations keep one row per unordered pair.
ORIENT = {
    "anatomy_protein_present": ("anatomy", "gene/protein"),
    "anatomy_protein_absent": ("anatomy", "gene/protein"),
    "bioprocess_protein": ("biological_process", "gene/protein"),
    "cellcomp_protein": ("cellular_component", "gene/protein"),
    "molfunc_protein": ("molecular_function", "gene/protein"),
    "pathway_protein": ("pathway", "gene/protein"),
    "phenotype_protein": ("effect/phenotype", "gene/protein"),
    "disease_protein": ("disease", "gene/protein"),
    "disease_phenotype_positive": ("disease", "effect/phenotype"),
    "disease_phenotype_negative": ("disease", "effect/phenotype"),
    "drug_effect": ("drug", "effect/phenotype"),
    "drug_protein": ("drug", "gene/protein"),
    "exposure_disease": ("exposure", "disease"),
    "exposure_protein": ("exposure", "gene/protein"),
    "exposure_bioprocess": ("exposure", "biological_process"),
    "exposure_molfunc": ("exposure", "molecular_function"),
    "exposure_cellcomp": ("exposure", "cellular_component"),
    "indication": ("drug", "disease"),
    "contraindication": ("drug", "disease"),
    "off-label use": ("drug", "disease"),
}
EDGE_COLS = [
    "relation", "display_relation", "x_index", "x_id", "x_type", "x_name", "x_source",
    "y_index", "y_id", "y_type", "y_name", "y_source",
]


def load_edges(graph: str) -> pl.DataFrame:
    """All directed rows as published (both directions). Indices cast to Int64."""
    df = pl.read_csv(GRAPH_CSV[graph], infer_schema_length=0)
    assert df.columns == EDGE_COLS, df.columns
    return df.with_columns(pl.col("x_index").cast(pl.Int64), pl.col("y_index").cast(pl.Int64))


def node_table(edges: pl.DataFrame) -> pl.DataFrame:
    """Unique nodes: idx, id, type, name, src. idx is the graph's own node index."""
    xs = edges.select(
        pl.col("x_index").alias("idx"), pl.col("x_id").alias("id"), pl.col("x_type").alias("type"),
        pl.col("x_name").alias("name"), pl.col("x_source").alias("src"),
    )
    ys = edges.select(
        pl.col("y_index").alias("idx"), pl.col("y_id").alias("id"), pl.col("y_type").alias("type"),
        pl.col("y_name").alias("name"), pl.col("y_source").alias("src"),
    )
    nodes = pl.concat([xs, ys]).unique().sort("idx")
    assert nodes["idx"].n_unique() == nodes.height, "node index not unique"
    return nodes


def canonical_edges(edges: pl.DataFrame) -> pl.DataFrame:
    """One direction per undirected edge. Returns relation, x_index, y_index (+types)."""
    parts = []
    for rel, g in edges.group_by("relation", maintain_order=True):
        rel = rel[0]
        if rel in ORIENT:
            tx, ty = ORIENT[rel]
            # rows in the reversed orientation are flipped, not dropped: some edges are published in one direction only
            fwd = g.filter((pl.col("x_type") == tx) & (pl.col("y_type") == ty)).select("x_index", "y_index")
            rev = g.filter((pl.col("x_type") == ty) & (pl.col("y_type") == tx)).select(pl.col("y_index").alias("x_index"), pl.col("x_index").alias("y_index"))
            assert fwd.height + rev.height == g.height, rel
            kept = pl.concat([fwd, rev]).unique().with_columns(pl.lit(rel).alias("relation"), pl.lit(tx).alias("x_type"), pl.lit(ty).alias("y_type"))
        else:  # homogeneous: symmetric or parent-child stored both ways
            assert g["x_type"].n_unique() == 1 and (g["x_type"] == g["y_type"]).all(), rel
            lo = pl.min_horizontal("x_index", "y_index")
            hi = pl.max_horizontal("x_index", "y_index")
            kept = g.with_columns(lo.alias("_lo"), hi.alias("_hi")).unique(subset=["_lo", "_hi"], keep="first")
            kept = kept.with_columns(pl.col("_lo").alias("x_index"), pl.col("_hi").alias("y_index")).drop("_lo", "_hi")
            kept = kept.filter(pl.col("x_index") != pl.col("y_index"))
        parts.append(kept.select("relation", "x_index", "y_index", "x_type", "y_type"))
    return pl.concat(parts)


def disease_members(nodes: pl.DataFrame) -> pl.DataFrame:
    """node idx -> member MONDO CURIEs. MONDO_grouped ids are '_'-joined member ids."""
    d = nodes.filter(pl.col("type") == "disease").select("idx", "id", "src")
    d = d.with_columns(pl.col("id").str.split("_").alias("m")).explode("m")
    return d.select(
        pl.col("idx").alias("node_index"),
        pl.col("src").alias("node_source"),
        pl.format("MONDO:{}", pl.col("m").str.zfill(7)).alias("mondo"),
    )


def build_interim(graph: str) -> dict:
    out = INTERIM / graph
    out.mkdir(parents=True, exist_ok=True)
    edges = load_edges(graph)
    nodes = node_table(edges)
    canon = canonical_edges(edges)
    members = disease_members(nodes)
    nodes.write_parquet(out / "nodes.parquet")
    canon.write_parquet(out / "edges_canonical.parquet")
    members.write_parquet(out / "disease_members.parquet")
    return {"graph": graph, "rows": edges.height, "nodes": nodes.height, "canonical_edges": canon.height}


if __name__ == "__main__":
    for g in ("orig", "plus"):
        print(build_interim(g))
