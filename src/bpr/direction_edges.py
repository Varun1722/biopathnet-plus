"""Direction-aware edge types from bpr.ot_direction, in a graph's node space.

drug_gene_{decrease,increase,modulate}   (drug -> gene)  sign of the drug's effect on target activity (OT mechanism of action)
gene_disease_{lof_risk,gof_risk,lof_protective}  (disease -> gene, same orientation as disease_protein)
        loss/gain of function of the gene raises/lowers disease risk (OT genetic evidence with a direction field)

They are ADDITIONAL relations next to drug_protein / disease_protein: nothing is removed or relabelled.
A signed edge only ANNOTATES an unsigned edge that is visible in the arm's background graph, so the direction arm differs
from its parent in the sign alone: no new drug-target or gene-disease pair enters the graph (ChEMBL mechanisms would add
about 3,400 drug-target pairs to PrimeKG-Plus, mostly protein-family and complex expansions), and nothing hidden by the
random 2-hop mask comes back. A pair that carries two different signs at node level is ambiguous and gets none.
"""
from __future__ import annotations

import polars as pl

from .arms import Graph
from .kg import INTERIM

DIR = INTERIM / "direction"
DRUG_CLASSES = ["decrease", "increase", "modulate"]  # `other` (replacement protein, vaccine antigen, ...) has no sign
GD_REL = {"lof_increases_risk": "gene_disease_lof_risk", "gof_increases_risk": "gene_disease_gof_risk",
          "lof_decreases_risk": "gene_disease_lof_protective"}  # `conflicting` pairs are dropped


def _genes(g: Graph) -> pl.DataFrame:
    return g.nodes.filter(pl.col("type") == "gene/protein").select(pl.col("idx").alias("gene_idx"), pl.col("id").alias("ncbi_gene_id"))


def _one_sign(e: pl.DataFrame) -> pl.DataFrame:
    pair = ["x_index", "y_index"]
    return e.join(e.group_by(pair).len().filter(pl.col("len") == 1), on=pair, how="semi")


def drug_gene_edges(g: Graph, release: str, visible_drug_protein: pl.DataFrame) -> pl.DataFrame:
    """(relation, x_index=drug, y_index=gene), only where (drug, gene) is a visible drug_protein edge."""
    col = "in_plus" if g.name == "plus" else "in_orig"
    t = pl.read_parquet(DIR / f"drug_gene_action_{release}.parquet").filter(pl.col(col) & pl.col("action_class").is_in(DRUG_CLASSES))
    e = (t.join(g.drug_id, on="drugbank_id").join(_genes(g), on="ncbi_gene_id")
         .select(pl.format("drug_gene_{}", pl.col("action_class")).alias("relation"), pl.col("drug_idx").alias("x_index"), pl.col("gene_idx").alias("y_index"))
         .unique())
    return _one_sign(e).join(visible_drug_protein.select("x_index", "y_index"), on=["x_index", "y_index"], how="semi")


def gene_disease_edges(g: Graph, visible_disease_protein: pl.DataFrame) -> pl.DataFrame:
    """(relation, x_index=disease node, y_index=gene), only where (disease, gene) is a visible disease_protein edge."""
    terms = pl.read_parquet(INTERIM / "labels" / "mondo_terms.parquet").select("mondo", pl.col("replaced_by").list.first().alias("cur"))
    members = g.members.join(terms, on="mondo", how="left").select("node_index", pl.coalesce("cur", "mondo").alias("mondo"))
    t = (pl.read_parquet(DIR / "gene_disease_direction_26.06_combined.parquet")
         .filter(pl.col("direction").is_in(list(GD_REL))))
    e = (t.join(_genes(g), on="ncbi_gene_id").join(members, on="mondo")
         .select(pl.col("direction").replace_strict(GD_REL, return_dtype=pl.Utf8).alias("relation"),
                 pl.col("node_index").alias("x_index"), pl.col("gene_idx").alias("y_index")).unique())
    return _one_sign(e).join(visible_disease_protein.select("x_index", "y_index"), on=["x_index", "y_index"], how="semi")
