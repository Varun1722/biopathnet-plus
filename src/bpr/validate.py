"""Validate a BioPathNet-format split directory. Raises AssertionError on any violation.

Mirrors what BioPathNet's `biomedical` loader needs (3 tab-separated fields, every entity typed) and adds the
leakage checks that matter for a zero-shot split.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl

from .kg import LABEL_RELATIONS

SCHEMA = {"a": pl.Int64, "r": pl.Utf8, "b": pl.Int64}


def _read(p: Path) -> pl.DataFrame:
    return pl.read_csv(p, separator="\t", has_header=False, new_columns=["a", "r", "b"], schema_overrides=SCHEMA) \
        if p.stat().st_size else pl.DataFrame(schema=SCHEMA)


def validate(d: Path, held_out_nodes: set[int] | None = None) -> dict:
    t1, t2, va, te = (_read(d / f) for f in ("train1.txt", "train2.txt", "valid.txt", "test.txt"))
    out: dict = {"dir": str(d), "train1": t1.height, "train2": t2.height, "valid": va.height, "test": te.height}

    # --- loader requirements -------------------------------------------------
    for name, df in (("train1", t1), ("train2", t2), ("valid", va), ("test", te)):
        assert df.height == df.unique().height, f"duplicate triples in {name}"
        assert df.select(pl.col("r").is_null().any()).item() is False
    ent = pl.read_csv(d / "entity_types.txt", separator="\t", has_header=False, new_columns=["idx", "type_id"])
    assert ent["idx"].n_unique() == ent.height, "entity_types: duplicate entities"
    used = pl.concat([x.select(pl.col("a").alias("i")) for x in (t1, t2, va, te)] + [x.select(pl.col("b").alias("i")) for x in (t1, t2, va, te)]).unique()
    missing = used.join(ent, left_on="i", right_on="idx", how="anti")
    assert missing.height == 0, f"{missing.height} entities without type"
    info = pl.read_csv(d / "entity_all_info.tsv", separator="\t", infer_schema_length=0)
    assert info.height == ent.height
    types = dict(zip(info["idx"].cast(pl.Int64), info["node_type"]))

    # --- relation / type consistency ------------------------------------------
    tt = pl.DataFrame({"i": list(types.keys()), "t": list(types.values())})
    sig = (t1.join(tt, left_on="a", right_on="i").rename({"t": "ta"}).join(tt, left_on="b", right_on="i").rename({"t": "tb"})
             .group_by("r").agg(pl.struct("ta", "tb").n_unique().alias("n_sig")))
    assert sig["n_sig"].max() == 1, f"relations with mixed endpoint types: {sig.filter(pl.col('n_sig') > 1)['r'].to_list()}"
    assert set(va["r"]) <= set(LABEL_RELATIONS) and set(te["r"]) <= set(LABEL_RELATIONS) and set(t2["r"]) <= set(LABEL_RELATIONS)
    assert not (set(t1["r"]) & set(LABEL_RELATIONS)), "label relations leaked into the background graph"
    for name, df in (("train2", t2), ("valid", va), ("test", te)):
        bad = df.filter(pl.col("a").replace_strict(types, return_dtype=pl.Utf8) != "drug").height
        bad += df.filter(pl.col("b").replace_strict(types, return_dtype=pl.Utf8) != "disease").height
        assert bad == 0, f"{name}: label triples must be drug -> disease"

    # --- leakage: test pairs never appear in supervision or validation -------------
    # The published-split arm reproduces TxGNN's incomplete hold-out on purpose: report the leak instead of asserting.
    stats_path = d / "split_stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    mode = stats.get("holdout", "clean")
    if stats.get("version") == "v0.2":
        assert ent.height == used.height == stats["entities"], "inactive or unlisted entities"
        assert set(types) == set(ent["idx"]), "inconsistent entity metadata"
        for name, df in (("train1", t1), ("train2", t2), ("valid", va), ("test", te)):
            assert stats[f"{name}_triples"] == df.height, f"stale {name} count"
            assert stats[f"{name}_by_relation"] == dict(df.group_by("r").len().iter_rows()), name
        assert list(map(int, (d / "validation_diseases.txt").read_text().splitlines())) == sorted(set(va["b"]))
        if mode == "clean":
            assert stats["validation_unit"] == "disease"
            assert not set(t2["b"]).intersection(va["b"]), "validation diseases leak into supervision"
    published = mode == "txgnn"
    te_dis = te["b"].unique()
    leak: dict = {}

    def pairs(df: pl.DataFrame) -> pl.DataFrame:
        return df.select("a", "b").unique()
    for name, df in (("train2", t2), ("valid", va)):
        leak[f"test_pairs_also_in_{name}"] = pairs(te).join(pairs(df), on=["a", "b"], how="inner").height
        # test diseases carry no other supervision/validation label of any relation
        leak[f"{name}_labels_on_test_diseases"] = df.filter(pl.col("b").is_in(te_dis.implode())).height
    if stats.get("version") == "v0.2":
        assert not (leak["test_pairs_also_in_train2"] or leak["test_pairs_also_in_valid"]), leak
    if published:
        out["published_split_leak"] = leak
    elif mode == "temporal":  # diseases are known by design; only the pairs themselves must be unseen
        assert leak["test_pairs_also_in_train2"] == 0 and leak["test_pairs_also_in_valid"] == 0, f"leakage: {leak}"
        out["test_diseases_with_train_labels"] = leak["train2_labels_on_test_diseases"]
    else:
        assert not any(leak.values()), f"leakage: {leak}"
    out["test_diseases"] = te_dis.len()
    if held_out_nodes is not None and mode == "clean":
        for name, df in (("train2", t2), ("valid", va)):
            n = df.filter(pl.col("b").is_in(list(held_out_nodes))).height
            assert n == 0, f"{name} has labels on held-out nodes: {n}"
    # test drugs/diseases must be reachable in the message-passing graph
    bg_nodes = pl.concat([t1.select(pl.col("a").alias("i")), t1.select(pl.col("b").alias("i"))]).unique()
    bg = bg_nodes["i"].implode()
    out["test_diseases_without_background_edges"] = te_dis.filter(~te_dis.is_in(bg)).len()
    out["test_drugs_without_background_edges"] = te["a"].unique().filter(~te["a"].unique().is_in(bg)).len()
    out["train1_by_relation_top"] = dict(t1.group_by("r").len().sort("len", descending=True).head(5).iter_rows())
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(validate(Path(p)))
