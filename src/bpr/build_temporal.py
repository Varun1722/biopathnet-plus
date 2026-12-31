"""Temporal (prospective) arms: train on what was known at T0 = Open Targets 21.06 (2021-06-30), predict pairs that appear later.

No disease is held out and no edge is masked at random: the background graph is the whole original PrimeKG, the
supervision is every original label, validation / test are emerging approved indications (bpr.temporal) that are
absent from PrimeKG and from OT 21.06 at any phase. PrimeKG-Plus is NOT used: it contains 2025 knowledge.

T0      original PrimeKG graph + original labels.
T1_ot   T0 + Open Targets 21.06 disease_protein edges (score >= 0.1 without the known_drug datasource) + OT 21.06
        approved drug-disease pairs as extra labels. Everything in it existed on 2021-06-30.
T2_dir  T1 + signed drug->gene action edges from OT 21.06 mechanisms of action (signs on existing drug_protein edges
        only). The gene->disease direction layer is not used: its evidence (OT 26.06) post-dates T0.

Emerging pairs are judged at NODE level: a grouped disease node stands for several MONDO diseases, so a (drug, node)
pair is dropped when any member disease had the drug in OT 21.06 at any phase, and it is dated by the earliest release
in which any member pair was approved.

test.txt is the primary definition after VALID_END; test_ext_tierA.txt / test_tierB.txt are looser, noisier supersets
for sensitivity analysis; test_meta.parquet carries tier, flags, first-seen release and sources of every pair.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

import polars as pl

from .arms import RELEASE, Graph, write_bpn
from .direction_edges import drug_gene_edges
from .kg import INTERIM
from .split import SplitResult

VERSION = "v0.1"
VALID_END = "24.06"  # balances valid and test (bpr.temporal report, section 6)
OT_THRESHOLD = 0.1
TEMP = INTERIM / "temporal"


@dataclass
class Emerging:
    valid: pl.DataFrame
    test: pl.DataFrame
    test_ext_a: pl.DataFrame
    test_b: pl.DataFrame
    meta: pl.DataFrame


def _members_current(orig: Graph) -> pl.DataFrame:
    """node_index -> member MONDO ids in the current id space (obsolete ids follow replaced_by)."""
    terms = pl.read_parquet(INTERIM / "labels" / "mondo_terms.parquet").select("mondo", pl.col("replaced_by").list.first().alias("cur"))
    return orig.members.join(terms, on="mondo", how="left").select("node_index", pl.coalesce("cur", "mondo").alias("mondo")).unique()


def emerging_sets(orig: Graph, valid_end: str = VALID_END) -> Emerging:
    rel = pl.read_parquet(TEMP / "releases.parquet").sort("date").with_row_index("ri")
    rank = dict(zip(rel["release"], rel["ri"]))
    pair = ["x_index", "y_index"]
    e = pl.read_parquet(TEMP / "labels_emerging.parquet").join(orig.drug_id, on="drugbank_id")
    e = e.with_columns(
        pl.lit("indication").alias("relation"), pl.col("drug_idx").alias("x_index"), pl.col("node_index_orig").alias("y_index"),
        pl.col("first_seen_release").replace_strict(rank, return_dtype=pl.Int64).alias("ri_member"))
    # node-level history over every member pair Open Targets has ever listed
    hist = (pl.read_parquet(TEMP / "pair_first_seen.parquet").join(orig.drug_id, on="drugbank_id").join(_members_current(orig), on="mondo")
            .group_by(pl.col("drug_idx").alias("x_index"), pl.col("node_index").alias("y_index"))
            .agg(pl.col("first_any_release").replace_strict(rank, return_dtype=pl.Int64).min().alias("node_first_any"),
                 pl.col("first_approved_release").replace_strict(rank, return_dtype=pl.Int64, default=None).min().alias("node_first_approved")))
    tier_first = pl.col("ri_member").min().over([*pair, "tier"])  # tier A is dated by approval, tier B by its own (weaker) evidence
    e = e.join(hist, on=pair, how="left").with_columns(
        pl.when(pl.col("tier") == "A").then(pl.min_horizontal(tier_first, "node_first_approved")).otherwise(tier_first).alias("ri"),
        (pl.col("node_first_any") == rank["21.06"]).fill_null(False).alias("node_known_at_t0"))
    after = pl.col("ri") > rank[valid_end]
    live = (pl.col("window") != "excluded") & ~pl.col("node_known_at_t0")  # not a T0 pair or contraindication, inside the series
    cols = ["relation", "x_index", "y_index"]
    pick = lambda cond: e.filter(cond).select(cols).unique()  # noqa: E731
    meta = e.select(*cols, "drugbank_id", "mondo", "tier", "primary", "primary_repurposing", "first_seen_release", "first_seen_date",
                    "flags", "sources", "drug_approved_t0", "drug_first_approval_year_t0", "txgnn_areas", "node_known_at_t0",
                    (pl.when(after).then(pl.lit("test")).otherwise(pl.lit("valid"))).alias("split"))
    return Emerging(
        valid=pick(pl.col("primary") & live & ~after), test=pick(pl.col("primary") & live & after),
        test_ext_a=pick((pl.col("tier") == "A") & live & after), test_b=pick((pl.col("tier") == "B") & live & after), meta=meta)


def ot_t0_edges(orig: Graph) -> pl.DataFrame:
    """OT 21.06 gene-disease associations without known_drug, as orig-node disease_protein edges not already in PrimeKG."""
    terms = pl.read_parquet(INTERIM / "labels" / "mondo_terms.parquet").select(
        "mondo", pl.col("replaced_by").list.first().alias("cur"))
    members = orig.members.join(terms, on="mondo", how="left").select(
        "node_index", pl.coalesce("cur", "mondo").alias("mondo"))
    genes = orig.nodes.filter(pl.col("type") == "gene/protein").select(pl.col("idx").alias("y_index"), pl.col("id").alias("ncbi_gene_id"))
    ot = pl.read_parquet(INTERIM / "ot_assoc" / "ot_assoc_21.06.parquet").filter(pl.col("overall_no_known_drug") >= OT_THRESHOLD)
    new = (ot.join(genes, on="ncbi_gene_id").join(members, on="mondo")
           .select(pl.lit("disease_protein").alias("relation"), pl.col("node_index").alias("x_index"), "y_index").unique())
    have = orig.non_label.filter(pl.col("relation") == "disease_protein")
    return new.join(have, on=["relation", "x_index", "y_index"], how="anti")


def ot_t0_labels(orig: Graph) -> pl.DataFrame:
    """OT 21.06 approved (phase 4) pairs in orig node space, as extra indication labels."""
    terms = pl.read_parquet(INTERIM / "labels" / "mondo_terms.parquet").select("mondo", pl.col("replaced_by").list.first().alias("cur"))
    members = orig.members.join(terms, on="mondo", how="left").select(
        "node_index", pl.coalesce("cur", "mondo").alias("mondo"))
    ot = pl.read_parquet(TEMP / "ot_indications_21.06.parquet").filter(pl.col("is_approved")).select("drugbank_id", "mondo").unique()
    return (ot.join(orig.drug_id, on="drugbank_id").join(members, on="mondo")
            .select(pl.lit("indication").alias("relation"), pl.col("drug_idx").alias("x_index"), pl.col("node_index").alias("y_index")).unique())


def merge_labels(base: pl.DataFrame, extra: pl.DataFrame) -> pl.DataFrame:
    """Union with the A2 conflict rules: a pair that is both a contraindication and an indication / off-label use is
    dropped (this also removes the 123 pairs that conflict inside original PrimeKG); on-label wins over off-label."""
    k = ["x_index", "y_index"]
    allp = pl.concat([base, extra])
    per = allp.group_by(k).agg((pl.col("relation") == "indication").any().alias("ind"),
                               (pl.col("relation") == "contraindication").any().alias("con"),
                               (pl.col("relation") == "off-label use").any().alias("off"))
    per = per.filter(~((pl.col("ind") & pl.col("con")) | (pl.col("con") & pl.col("off"))))
    return per.select(
        pl.when(pl.col("ind")).then(pl.lit("indication")).when(pl.col("con")).then(pl.lit("contraindication"))
        .otherwise(pl.lit("off-label use")).alias("relation"), *k)


def build() -> None:
    orig = Graph("orig")
    em = emerging_sets(orig)
    sup0 = orig.labels
    extra_labels = ot_t0_labels(orig)
    extra_edges = ot_t0_edges(orig)
    sup1 = merge_labels(sup0, extra_labels)
    # emerging pairs must never be training knowledge
    clash = em.valid.vstack(em.test).join(sup1, on=["x_index", "y_index"], how="inner").height
    assert clash == 0, f"{clash} emerging pairs are already supervision"
    print(f"emerging: valid {em.valid.height} test {em.test.height} tierA-ext {em.test_ext_a.height} tierB {em.test_b.height}; "
          f"T1 adds {sup1.height - sup0.height} labels and {extra_edges.height} disease_protein edges", flush=True)
    t1_graph = pl.concat([orig.non_label, extra_edges])
    arms = {
        "T0_primekg": (orig.non_label, sup0),
        "T1_ot_t0": (t1_graph, sup1),
        "T2_ot_t0_dir": (pl.concat([t1_graph, drug_gene_edges(orig, "21.06", orig.non_label.filter(pl.col("relation") == "drug_protein"))]), sup1),
    }
    for arm, (brg, sup) in arms.items():
        res = SplitResult(brg=brg, train=sup, valid=em.valid, test=em.test,
                          stats={"valid_end": VALID_END, "t0_release": "21.06", "test_pairs_primary": em.test.height})
        meta = {"arm": arm, "area": "temporal", "seed": 0, "graph": "orig", "version": VERSION, "holdout": "temporal",
                "double_homogeneous": True}
        out = RELEASE / VERSION / "temporal" / arm
        c = write_bpn(res, orig, out, orig.homo, meta)
        for name, df in (("test_ext_tierA.txt", em.test_ext_a), ("test_tierB.txt", em.test_b)):
            df.select("x_index", "relation", "y_index").sort("x_index", "y_index").write_csv(out / name, separator="\t", include_header=False)
        em.meta.write_parquet(out / "test_meta.parquet")
        print(f"{arm:12s} train1={c['train1_triples']:>8d} train2={c['train2_triples']:>6d} valid={c['valid_triples']:>4d} test={c['test_triples']:>4d}", flush=True)


if __name__ == "__main__":
    build()
