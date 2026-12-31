"""Graph / label variants of the PrimeKG-Plus zero-shot arms, derived from the A1 split so that arms differ in one factor.

A1c  = A1 with the leak-dependent Open Targets disease_protein edges removed from the background graph
       (edges that pass OT score 0.1 only through the `known_drug` / ChEMBL clinical-precedence datasource).
A2   = A1c graph + reconciled supervision (orig carried + Plus native + MeDIC, conflicts dropped); same held-out
       nodes, same test pairs, same random 2-hop masking realisation as A1.
A3   = A2 + direction-aware relations (bpr.direction_edges): signed drug->gene actions and signed gene->disease
       risk direction, added next to the unsigned edges. Same labels and test pairs as A2.
Every arm shares test.txt, so they are scored on identical pairs.
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace

import polars as pl

from .areas import AREA_DOID
from .arms import VERSION, RELEASE, Graph, build_area_arm, write_bpn
from .direction_edges import drug_gene_edges, gene_disease_edges
from .kg import INTERIM
from .labels_union import reconciled_supervision
from .split import SplitResult, split_valid

OT = INTERIM / "ot_assoc" / "plus_disease_protein_flagged.parquet"


def leak_edges() -> pl.DataFrame:
    fl = pl.read_parquet(OT).filter(pl.col("leak_dependent"))
    return fl.select(pl.lit("disease_protein").alias("relation"),
                     pl.col("disease_node_index_plus").alias("x_index"), pl.col("gene_node_index_plus").alias("y_index"))


def derive_a1c(res: SplitResult, leak: pl.DataFrame) -> SplitResult:
    brg = res.brg.join(leak, on=["relation", "x_index", "y_index"], how="anti")
    stats = {**res.stats, "removed_leak_dependent_edges_in_brg": res.brg.height - brg.height, "brg_edges": brg.height}
    return replace(res, brg=brg, stats=stats)


def derive_a2(res: SplitResult, sup: pl.DataFrame, held_out: set[int], seed: int) -> SplitResult:
    pairs = ["x_index", "y_index"]
    pool = sup.filter(~pl.col("y_index").is_in(pl.Series(sorted(held_out)).implode()))
    pool = pool.join(res.hidden_labels.select(pairs), on=pairs, how="anti")  # same random 2-hop hiding as A1
    train, valid = split_valid(pool, seed)
    stats = {**res.stats, "train_labels": train.height, "valid_labels": valid.height}
    return replace(res, train=train, valid=valid, stats=stats)


def derive_a3(res: SplitResult, edges: pl.DataFrame) -> SplitResult:
    by_rel = dict(sorted(edges.group_by("relation").len().iter_rows()))
    return replace(res, brg=pl.concat([res.brg, edges]), stats={**res.stats, "brg_edges": res.brg.height + edges.height, "direction_edges_by_relation": by_rel})


def build(areas: list[str], seeds: list[int]) -> None:
    orig, plus = Graph("orig"), Graph("plus")
    sup_a1 = plus.map_node_labels(orig, orig.labels)
    sup_a2, prov, lab_counts = reconciled_supervision(plus, orig)
    leak = leak_edges()
    print(f"A2 supervision {sup_a2.height} pairs (A1: {sup_a1.height}); conflicts dropped {lab_counts['conflicts_dropped']}; "
          f"leak edges {leak.height}", flush=True)
    for area in areas:
        for seed in seeds:
            t = time.time()
            res1, aux = build_area_arm(plus, orig, area, sup_a1, seed)
            res1c = derive_a1c(res1, leak)
            res2 = derive_a2(res1c, sup_a2, aux["R"], seed)
            dir_edges = pl.concat([
                drug_gene_edges(plus, "25.09", res2.brg.filter(pl.col("relation") == "drug_protein")),
                gene_disease_edges(plus, res2.brg.filter(pl.col("relation") == "disease_protein")),
            ])
            res3 = derive_a3(res2, dir_edges)
            for arm, res in (("A1c_plus_noleak", res1c), ("A2_plus_noleak_labels", res2), ("A3_plus_noleak_labels_dir", res3)):
                meta = {"arm": arm, "area": area, "seed": seed, "graph": "plus", "version": VERSION,
                        "holdout": "clean", "double_homogeneous": True}
                c = write_bpn(res, plus, RELEASE / VERSION / "zs_area" / arm / f"{area}_{seed}", plus.homo, meta)
                print(f"{arm:22s} {area:20s} seed={seed} train1={c['train1_triples']:>8d} train2={c['train2_triples']:>6d} "
                      f"valid={c['valid_triples']:>5d} test={c['test_triples']:>5d}", flush=True)
            print(f"  ({time.time()-t:.0f}s)", flush=True)


if __name__ == "__main__":
    areas = sys.argv[1].split(",") if len(sys.argv) > 1 else list(AREA_DOID)
    build(areas, [42])
