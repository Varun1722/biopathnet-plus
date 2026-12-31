"""Independent review of data/release/<version>: re-derives every expectation from the RAW graph CSVs and the
provenance tables instead of reusing the build code (bpr.arms / bpr.split / bpr.validate).

    uv run python scripts/review_release.py            # prints one line per check that fails, writes docs/reports/review.json

Each check returns a count of violations; 0 everywhere means the release is internally consistent.
`info` entries are measurements, not pass/fail.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "data" / "release" / "v0.2"
RAW = ROOT / "data" / "raw" / "primekg_plus" / "PrimeKG-Plus_release" / "dataset"
CSV = {"orig": RAW / "baseline" / "no_dup_kg.csv", "plus": RAW / "primekg_plus.csv"}
LABELS = ["indication", "contraindication", "off-label use"]
DIRECTION = ["drug_gene_decrease", "drug_gene_increase", "drug_gene_modulate",
             "gene_disease_lof_risk", "gene_disease_gof_risk", "gene_disease_lof_protective"]
T = ["a", "r", "b"]
SCHEMA = {"a": pl.Int64, "r": pl.Utf8, "b": pl.Int64}


def read(p: Path) -> pl.DataFrame:
    if not p.exists() or p.stat().st_size == 0:
        return pl.DataFrame(schema=SCHEMA)
    return pl.read_csv(p, separator="\t", has_header=False, new_columns=T, schema_overrides=SCHEMA)


class Raw:
    """Raw graph as published: directed rows, node table, drug->disease labels, disease members."""

    def __init__(self, g: str):
        df = pl.read_csv(CSV[g], infer_schema_length=0).with_columns(pl.col("x_index").cast(pl.Int64), pl.col("y_index").cast(pl.Int64))
        self.directed = df.select(pl.col("x_index").alias("a"), pl.col("relation").alias("r"), pl.col("y_index").alias("b")).unique()
        n = pl.concat([df.select(pl.col(f"{s}_index").alias("idx"), pl.col(f"{s}_id").alias("id"), pl.col(f"{s}_type").alias("type"),
                                 pl.col(f"{s}_name").alias("name"), pl.col(f"{s}_source").alias("src")) for s in "xy"]).unique()
        assert n["idx"].n_unique() == n.height
        self.nodes = n
        self.type = dict(zip(n["idx"], n["type"]))
        self.labels = df.filter(pl.col("relation").is_in(LABELS) & (pl.col("x_type") == "drug")).select(
            pl.col("x_index").alias("a"), pl.col("relation").alias("r"), pl.col("y_index").alias("b")).unique()
        self.homo = set(df.filter(pl.col("x_type") == pl.col("y_type"))["relation"].unique())
        d = n.filter(pl.col("type") == "disease").with_columns(pl.col("id").str.split("_").alias("m")).explode("m")
        self.members = d.select(pl.col("idx").alias("node"), pl.col("m").cast(pl.Int64).alias("mondo"))
        self.drug = n.filter(pl.col("type") == "drug").select(pl.col("idx").alias("drug"), pl.col("id").alias("dbid"))


def anti(x: pl.DataFrame, y: pl.DataFrame, on=T) -> pl.DataFrame:
    return x.join(y, on=on, how="anti")


def pairs(df: pl.DataFrame) -> pl.DataFrame:
    return df.select("a", "b").unique()


def member_labels(raw: Raw, lab: pl.DataFrame) -> pl.DataFrame:
    """(dbid, r, mondo) rows: a node label expanded to the node's member diseases."""
    return lab.join(raw.drug, left_on="a", right_on="drug").join(raw.members, left_on="b", right_on="node").select("dbid", "r", "mondo", "b")


def review_dir(d: Path, raws: dict[str, Raw], hold: pl.DataFrame, tabs: dict) -> dict:
    st = json.loads((d / "split_stats.json").read_text())
    g, arm, area, mode = st["graph"], st["arm"], st["area"], st["holdout"]
    raw, orig = raws[g], raws["orig"]
    t1, t2, va, te = (read(d / f) for f in ("train1.txt", "train2.txt", "valid.txt", "test.txt"))
    c: dict = {}      # violation counts
    info: dict = {}   # measurements

    # ---- 1. file hygiene ---------------------------------------------------------------------------------------
    for name, df in (("train1", t1), ("train2", t2), ("valid", va), ("test", te)):
        c[f"{name}_duplicate_triples"] = df.height - df.unique().height
        c[f"{name}_null_cells"] = sum(df.null_count().row(0))
        c[f"{name}_self_loops"] = df.filter(pl.col("a") == pl.col("b")).height
    c["stats_json_counts_differ"] = int((st["train1_triples"], st["train2_triples"], st["valid_triples"], st["test_triples"]) != (t1.height, t2.height, va.height, te.height))

    # ---- 2. entities -------------------------------------------------------------------------------------------
    ent = pl.read_csv(d / "entity_all_info.tsv", separator="\t", infer_schema_length=0).with_columns(pl.col("idx").cast(pl.Int64))
    used = pl.concat([x.select(pl.col(k).alias("idx")) for x in (t1, t2, va, te) for k in ("a", "b")]).unique()
    c["entities_used_but_untyped"] = anti(used, ent, on="idx").height
    c["entities_typed_but_unused"] = anti(ent.select("idx"), used, on="idx").height
    j = ent.join(raw.nodes, on="idx", how="left")
    c["entity_info_differs_from_raw_graph"] = j.filter((pl.col("node_id") != pl.col("id")) | (pl.col("node_type") != pl.col("type")) | pl.col("id").is_null()).height
    et = pl.read_csv(d / "entity_types.txt", separator="\t", has_header=False, new_columns=["idx", "tid"])
    c["entity_types_rows_differ"] = abs(et.height - ent.height) + anti(et, ent.with_columns(pl.col("type_id").cast(pl.Int64).alias("tid")), on=["idx", "tid"]).height
    en = pl.read_csv(d / "entity_names.txt", separator="\t", has_header=False, new_columns=["idx", "name"], quote_char=None, infer_schema_length=0)
    c["entity_names_rows_differ"] = abs(en.height - ent.height)

    # ---- 3. relation / type signatures --------------------------------------------------------------------------
    ty = pl.DataFrame({"idx": list(raw.type.keys()), "t": list(raw.type.values())})
    sig = t1.join(ty, left_on="a", right_on="idx").rename({"t": "ta"}).join(ty, left_on="b", right_on="idx").rename({"t": "tb"})
    c["train1_relations_with_mixed_types"] = sig.group_by("r").agg(pl.struct("ta", "tb").n_unique().alias("n")).filter(pl.col("n") > 1).height
    c["train1_label_relations"] = t1.filter(pl.col("r").is_in(LABELS)).height
    for name, df in (("train2", t2), ("valid", va), ("test", te)):
        s = df.join(ty, left_on="a", right_on="idx").rename({"t": "ta"}).join(ty, left_on="b", right_on="idx").rename({"t": "tb"})
        c[f"{name}_not_drug_to_disease"] = s.filter((pl.col("ta") != "drug") | (pl.col("tb") != "disease")).height + df.filter(~pl.col("r").is_in(LABELS)).height
    # homogeneous relations stored in both directions, heterogeneous in exactly one
    homo = t1.filter(pl.col("r").is_in(list(raw.homo)))
    rev = t1.select(pl.col("b").alias("a"), "r", pl.col("a").alias("b"))
    c["homogeneous_triples_without_reverse"] = anti(homo, rev).height
    c["heterogeneous_triples_stored_both_ways"] = t1.filter(~pl.col("r").is_in(list(raw.homo))).join(rev, on=T, how="semi").height

    # ---- 4. background graph against the raw graph ---------------------------------------------------------------
    raw_any = pl.concat([raw.directed, raw.directed.select(pl.col("b").alias("a"), "r", pl.col("a").alias("b"))]).unique()
    foreign = anti(t1, raw_any)
    info["train1_triples_not_in_raw_graph"] = dict(sorted(foreign.group_by("r").len().iter_rows()))
    allowed = set(DIRECTION) if arm.startswith(("A3", "T2")) else set()
    if arm.startswith(("T1", "T2")):
        allowed |= {"disease_protein"}  # Open Targets 21.06 associations
    c["train1_unexpected_foreign_relations"] = foreign.filter(~pl.col("r").is_in(list(allowed))).height
    und_raw = raw_any.filter(~pl.col("r").is_in(LABELS)).filter(pl.col("a") < pl.col("b")).height + 0  # one row per unordered pair and relation
    und_t1 = pl.concat([t1, rev]).unique().filter(~pl.col("r").is_in(DIRECTION)).filter(pl.col("a") < pl.col("b"))
    info["raw_edges_absent_from_train1"] = und_raw - und_t1.join(raw_any, on=T, how="semi").height
    info["hidden_non_label_edges_per_stats"] = st.get("hidden_non_label_edges", 0) + st.get("removed_leak_dependent_edges_in_brg", 0)

    # ---- 5. supervision / validation / test consistency ----------------------------------------------------------
    both_sides = pairs(t2).join(pairs(va), on=["a", "b"], how="semi").height
    te_in_sup = pairs(te).join(pairs(pl.concat([t2, va])), on=["a", "b"], how="semi").height
    if mode == "txgnn":  # the published split works on edges, not pairs; reported, not asserted
        info["published_split_pairs_in_both_train2_and_valid"] = both_sides
        c["published_split_test_pairs_in_train2_or_valid"] = te_in_sup
    else:
        c["pairs_in_both_train2_and_valid"] = both_sides
        c["test_pairs_in_train2_or_valid"] = te_in_sup
    multi = pl.concat([t2, va]).group_by("a", "b").agg(pl.col("r").unique().sort().alias("rs")).filter(pl.col("rs").list.len() > 1)
    info["train_valid_pairs_with_several_relations"] = dict(multi.with_columns(pl.col("rs").list.join("+")).group_by("rs").len().iter_rows())
    multi_te = te.group_by("a", "b").agg(pl.col("r").unique().sort().alias("rs")).filter(pl.col("rs").list.len() > 1)
    info["test_pairs_with_several_relations"] = dict(multi_te.with_columns(pl.col("rs").list.join("+")).group_by("rs").len().iter_rows())
    parts = pl.concat([read(d / f) for f in ("test_indi.txt", "test_contra.txt", "test_off.txt")])
    c["test_parts_differ_from_test"] = anti(parts, te).height + anti(te, parts).height + (parts.height - te.height)
    c["test_eval_not_subset_of_test"] = anti(read(d / "test_eval.txt"), te).height

    te_dis = te["b"].unique()
    sup = pl.concat([t2, va])
    if mode == "clean":
        c["validation_diseases_present_in_training"] = len(set(t2["b"]) & set(va["b"]))
        c["frozen_validation_ids_differ"] = int(sorted(set(va["b"])) != list(map(int, (d / "validation_diseases.txt").read_text().splitlines())))
    if mode in ("clean", "txgnn"):
        h = hold.filter(pl.col("area") == area)
        R_orig = h.filter(pl.col("in_holdout_clean" if mode == "clean" else "in_holdout_txgnn_code"))["node_index_orig"]
        T_orig = h.filter(pl.col("in_curated_test_list"))["node_index_orig"]
        held_m = orig.members.filter(pl.col("node").is_in(R_orig.implode()))["mondo"].unique()
        R = raw.members.filter(pl.col("mondo").is_in(held_m.implode()))["node"].unique() if g == "plus" else R_orig
        info["held_out_nodes"] = R.len()
        on_test = sup.filter(pl.col("b").is_in(te_dis.implode())).height
        on_R = sup.filter(pl.col("b").is_in(R.implode())).height
        # member level: a supervised disease node that shares a MONDO member with a test disease node
        te_m = raw.members.filter(pl.col("node").is_in(te_dis.implode()))["mondo"].unique()
        sup_nodes = sup["b"].unique()
        shared = raw.members.filter(pl.col("node").is_in(sup_nodes.implode()) & pl.col("mondo").is_in(te_m.implode()))["node"].n_unique()
        nm = raw.nodes.filter(pl.col("type") == "disease").select("idx", pl.col("name").str.to_lowercase().str.strip_chars().alias("ln"))
        te_names = nm.filter(pl.col("idx").is_in(te_dis.implode()))["ln"]
        same_name = nm.filter(pl.col("idx").is_in(sup_nodes.implode()) & ~pl.col("idx").is_in(te_dis.implode()) & pl.col("ln").is_in(te_names.implode())).height
        if mode == "clean":
            c["supervision_labels_on_test_diseases"] = on_test
            c["supervision_labels_on_held_out_nodes"] = on_R
            c["supervised_nodes_sharing_a_member_with_test_disease"] = shared
            c["supervised_nodes_with_same_name_as_test_disease"] = same_name
            c["test_diseases_outside_held_out_set"] = te_dis.filter(~te_dis.is_in(R.implode())).len()
        else:
            info["published_split_leak"] = {"supervision_labels_on_test_diseases": on_test, "supervised_nodes_sharing_member": shared}

        # ---- 6. test truth re-derived from the raw ORIGINAL graph ---------------------------------------------------
        truth = orig.labels.filter(pl.col("b").is_in(T_orig.implode()) & pl.col("b").is_in(R_orig.implode()))
        if g == "orig" and mode == "clean":
            c["test_differs_from_raw_truth"] = anti(te, truth).height + anti(truth, te).height
        elif g == "orig":
            extra = anti(te, truth)  # published split: randomly masked labels of listed diseases outside R
            c["test_extra_pairs_not_raw_labels_of_listed_diseases"] = anti(extra, orig.labels.filter(pl.col("b").is_in(T_orig.implode()))).height
            c["test_missing_raw_truth"] = anti(truth, te).height
            info["test_stray_pairs_outside_R"] = extra.height
        else:
            # every Plus test pair must be an original truth label of a disease node wholly contained in the Plus node
            tm = member_labels(orig, truth)                                   # dbid, r, mondo, b(orig node)
            pm = member_labels(raw, te).rename({"b": "pnode"})                # dbid, r, mondo, pnode
            size = orig.members.group_by("node").len().rename({"len": "n"})
            hit = tm.join(pm, on=["dbid", "r", "mondo"]).group_by("dbid", "r", "b", "pnode").len().join(size, left_on="b", right_on="node")
            ok = hit.filter(pl.col("len") == pl.col("n")).select("dbid", "r", "pnode").unique()
            te_k = te.join(raw.drug, left_on="a", right_on="drug").select("dbid", "r", pl.col("b").alias("pnode"))
            c["test_pairs_without_original_truth"] = anti(te_k, ok, on=["dbid", "r", "pnode"]).height
            info["original_truth_pairs"] = truth.height
            info["original_truth_pairs_carried"] = hit.filter(pl.col("len") == pl.col("n")).select("dbid", "r", "b").unique().height
            # a Plus test node must not also hold a disease that is not held out
            mixed = raw.members.filter(pl.col("node").is_in(te_dis.implode()) & ~pl.col("mondo").is_in(held_m.implode()))
            info["test_nodes_containing_non_held_out_members"] = mixed["node"].n_unique()

        # ---- 7. supervision provenance -----------------------------------------------------------------------------
        if g == "orig":
            c["supervision_not_raw_labels"] = anti(sup, orig.labels).height
        elif arm.startswith(("A1",)):
            sm = member_labels(raw, sup).rename({"b": "pnode"})
            om = member_labels(orig, orig.labels)
            size = orig.members.group_by("node").len().rename({"len": "n"})
            hit = om.join(sm, on=["dbid", "r", "mondo"]).group_by("dbid", "r", "b", "pnode").len().join(size, left_on="b", right_on="node")
            ok = hit.filter(pl.col("len") == pl.col("n")).select("dbid", "r", "pnode").unique()
            sk = sup.join(raw.drug, left_on="a", right_on="drug").select("dbid", "r", pl.col("b").alias("pnode"))
            c["supervision_without_original_label"] = anti(sk, ok, on=["dbid", "r", "pnode"]).height
        else:
            prov = tabs["union"].filter(~pl.col("conflict")).select(pl.col("x_index").alias("a"), pl.col("relation").alias("r"), pl.col("y_index").alias("b"))
            c["supervision_not_in_union_table"] = anti(sup, prov).height
            conf = tabs["union"].filter(pl.col("conflict")).select(pl.col("x_index").alias("a"), pl.col("y_index").alias("b"))
            c["supervision_pairs_flagged_conflicting"] = pairs(sup).join(conf, on=["a", "b"], how="semi").height
            c["supervision_pairs_with_several_relations"] = multi.height
            info["supervision_by_source"] = dict(sorted(sup.join(tabs["union"].select(pl.col("x_index").alias("a"), pl.col("y_index").alias("b"), "sources"), on=["a", "b"])
                                                        .group_by("sources").len().iter_rows()))
    else:  # temporal
        c["emerging_pairs_already_raw_labels"] = pairs(pl.concat([va, te])).join(pairs(orig.labels), on=["a", "b"], how="semi").height
        c["supervision_missing_raw_labels"] = pairs(orig.labels).join(pairs(t2), on=["a", "b"], how="anti").height if arm.startswith("T0") else 0
        if arm.startswith("T0"):
            c["supervision_not_raw_labels"] = anti(t2, orig.labels).height
        meta = pl.read_parquet(d / "test_meta.parquet")
        rel = tabs["releases"].sort("date").with_row_index("ri")
        rank = dict(zip(rel["release"], rel["ri"]))
        m = meta.with_columns(pl.col("first_seen_release").replace_strict(rank, return_dtype=pl.Int64).alias("ri"))
        key = lambda df: df.select(pl.col("a").alias("x_index"), pl.col("b").alias("y_index"))  # noqa: E731
        mt = m.join(key(te), on=["x_index", "y_index"], how="semi")
        mv = m.join(key(va), on=["x_index", "y_index"], how="semi")
        # member rows may be older than the node-level approval (a phase-3 trial listed years before approval); only a row
        # dated at T0 itself would be a leak
        c["emerging_pairs_with_a_member_row_first_seen_at_t0"] = pl.concat([mt, mv]).filter(pl.col("ri") <= rank[st["t0_release"]]).height
        c["test_or_valid_pairs_without_metadata"] = (te.height - mt.select("x_index", "y_index").unique().height) + (va.height - mv.select("x_index", "y_index").unique().height)
        # node level: no member disease of the node had this drug in Open Targets at T0, at any phase
        hist = (tabs["pfs"].join(orig.drug, on="dbid").join(tabs["members_current"], on="mondo")
                .group_by(pl.col("drug").alias("a"), pl.col("node").alias("b")).agg(
                    pl.col("first_any_release").replace_strict(rank, return_dtype=pl.Int64).min().alias("any"),
                    pl.col("first_approved_release").replace_strict(rank, return_dtype=pl.Int64, default=None).min().alias("app")))
        known = hist.filter(pl.col("any") == rank[st["t0_release"]])
        # dated by the earliest release in which ANY member pair of the node was approved
        c["test_pairs_approved_by_valid_end_at_node_level"] = pairs(te).join(hist.filter(pl.col("app") <= rank[st["valid_end"]]), on=["a", "b"], how="semi").height
        c["valid_pairs_not_approved_inside_valid_window_at_node_level"] = pairs(va).join(
            hist.filter((pl.col("app") > rank[st["t0_release"]]) & (pl.col("app") <= rank[st["valid_end"]])), on=["a", "b"], how="anti").height
        c["emerging_pairs_known_to_open_targets_at_t0"] = pairs(pl.concat([va, te])).join(known, on=["a", "b"], how="semi").height
        for extra in ("test_ext_tierA.txt", "test_tierB.txt"):
            c[f"{extra}_pairs_known_at_t0_or_in_supervision"] = pairs(read(d / extra)).join(known, on=["a", "b"], how="semi").height + \
                pairs(read(d / extra)).join(pairs(t2), on=["a", "b"], how="semi").height
        info["test_first_seen"] = dict(sorted(mt.group_by("first_seen_release").len().iter_rows()))
        info["test_diseases_with_supervision"] = te_dis.filter(te_dis.is_in(t2["b"].unique().implode())).len()

    # ---- 8. connectivity of the evaluated nodes -------------------------------------------------------------------
    deg = pl.concat([t1.select(pl.col("a").alias("i")), t1.select(pl.col("b").alias("i"))]).group_by("i").len()
    dd = pl.DataFrame({"i": te_dis}).join(deg, on="i", how="left").with_columns(pl.col("len").fill_null(0))
    dr = pl.DataFrame({"i": te["a"].unique()}).join(deg, on="i", how="left").with_columns(pl.col("len").fill_null(0))
    info["test_diseases"] = te_dis.len()
    info["test_diseases_without_background_edge"] = dd.filter(pl.col("len") == 0).height
    info["test_pairs_on_isolated_disease"] = te.filter(pl.col("b").is_in(dd.filter(pl.col("len") == 0)["i"].implode())).height
    info["test_drugs_without_background_edge"] = dr.filter(pl.col("len") == 0).height
    info["test_pairs_on_isolated_drug"] = te.filter(pl.col("a").is_in(dr.filter(pl.col("len") == 0)["i"].implode())).height
    info["test_disease_degree_median"] = dd["len"].median()
    sd = pl.concat([t2.select(pl.col("a").alias("i")), t2.select(pl.col("b").alias("i"))]).unique()
    info["supervision_nodes_without_background_edge"] = anti(sd, deg, on="i").height

    # ---- 9. direction layer -----------------------------------------------------------------------------------
    dirs = t1.filter(pl.col("r").is_in(DIRECTION))
    if dirs.height:
        dp = t1.filter(pl.col("r") == "drug_protein").select("a", "b")
        gp = t1.filter(pl.col("r") == "disease_protein").select("a", "b")
        dg = dirs.filter(pl.col("r").str.starts_with("drug_gene"))
        gd = dirs.filter(pl.col("r").str.starts_with("gene_disease"))
        c["signed_drug_gene_without_visible_drug_protein"] = anti(dg, dp, on=["a", "b"]).height
        c["signed_gene_disease_without_visible_disease_protein"] = anti(gd, gp, on=["a", "b"]).height
        c["gene_disease_pairs_with_two_signs"] = gd.group_by("a", "b").len().filter(pl.col("len") > 1).height
        c["drug_gene_pairs_with_two_signs"] = dg.group_by("a", "b").len().filter(pl.col("len") > 1).height
        info["direction_edges"] = dict(sorted(dirs.group_by("r").len().iter_rows()))
    else:
        c["direction_edges_in_arm_without_direction"] = 0
    # ---- 10. leak-dependent Open Targets edges --------------------------------------------------------------------
    if g == "plus":
        leak = tabs["leak"]
        n = t1.filter(pl.col("r") == "disease_protein").join(leak, on=["a", "b"], how="semi").height
        if arm.startswith("A1_"):
            info["leak_dependent_edges_present"] = n
        else:
            c["leak_dependent_edges_present"] = n
        # ---- 11. Plus groups that merge unrelated diseases are not used ----------------------------------------------
        bad = tabs["bad_nodes"]
        c["triples_on_wrongly_merged_group_nodes"] = sum(df.filter(pl.col("a").is_in(bad) | pl.col("b").is_in(bad)).height for df in (t1, t2, va, te))
    return {"dir": str(d.relative_to(REL)), "arm": arm, "area": area, "violations": {k: v for k, v in c.items() if v}, "checks": len(c), "info": info}


def cross_arm(tabs: dict) -> dict:
    """Arms must differ in exactly one factor."""
    c: dict = {}
    info: dict = {}
    c["plus: left-out node is not a group newly formed in Plus"] = tabs["bad_not_new"]
    z = REL / "zs_area"
    for area_dir in sorted((z / "A1_plus").iterdir()):
        a = area_dir.name
        f = lambda arm, name: read(z / arm / a / name)  # noqa: E731
        t1 = {arm: f(arm, "train1.txt") for arm in ("A1_plus", "A1c_plus_noleak", "A2_plus_noleak_labels", "A3_plus_noleak_labels_dir")}
        same = lambda x, y: int(anti(x, y).height + anti(y, x).height + abs(x.height - y.height) > 0)  # noqa: E731  (row order differs between arms)
        for arm in ("A1c_plus_noleak", "A2_plus_noleak_labels", "A3_plus_noleak_labels_dir"):
            c[f"{a}: {arm} test differs from A1"] = same(f(arm, "test.txt"), f("A1_plus", "test.txt"))
        removed = anti(t1["A1_plus"], t1["A1c_plus_noleak"])
        c[f"{a}: A1c adds edges to A1"] = anti(t1["A1c_plus_noleak"], t1["A1_plus"]).height
        c[f"{a}: A1c removes edges that are not flagged leak-dependent"] = removed.filter(pl.col("r") != "disease_protein").height + \
            removed.filter(pl.col("r") == "disease_protein").join(tabs["leak"], on=["a", "b"], how="anti").height
        c[f"{a}: A2 graph differs from A1c"] = anti(t1["A2_plus_noleak_labels"], t1["A1c_plus_noleak"]).height + anti(t1["A1c_plus_noleak"], t1["A2_plus_noleak_labels"]).height
        added = anti(t1["A3_plus_noleak_labels_dir"], t1["A2_plus_noleak_labels"])
        c[f"{a}: A3 adds non-direction edges"] = added.filter(~pl.col("r").is_in(DIRECTION)).height
        c[f"{a}: A3 removes edges"] = anti(t1["A2_plus_noleak_labels"], t1["A3_plus_noleak_labels_dir"]).height
        for name in ("train2.txt", "valid.txt"):
            c[f"{a}: A1c {name} differs from A1"] = same(f("A1c_plus_noleak", name), f("A1_plus", name))
            c[f"{a}: A3 {name} differs from A2"] = same(f("A3_plus_noleak_labels_dir", name), f("A2_plus_noleak_labels", name))
        s1 = pl.concat([f("A1_plus", "train2.txt"), f("A1_plus", "valid.txt")])
        s2 = pl.concat([f("A2_plus_noleak_labels", "train2.txt"), f("A2_plus_noleak_labels", "valid.txt")])
        lost = anti(pairs(s1), pairs(s2), on=["a", "b"])
        conf = tabs["union"].filter(pl.col("conflict")).select(pl.col("x_index").alias("a"), pl.col("y_index").alias("b"))
        rest = anti(lost, conf, on=["a", "b"])
        info[f"{a}: A1 pairs absent from A2 (recorded conflict / other)"] = [lost.height - rest.height, rest.height]
        common = read(z / "A0_primekg" / a / "test_common.txt")
        c[f"{a}: A0 test_common not subset of A0 test"] = anti(common, f("A0_primekg", "test.txt")).height
        c[f"{a}: A0 test_common size differs from Plus test"] = int(common.height != f("A1_plus", "test.txt").height)
    t = REL / "temporal"
    if not t.exists():
        return {"violations": {k: v for k, v in c.items() if v}, "checks": len(c), "info": info}
    for name in ("valid.txt", "test.txt"):
        c[f"temporal: {name} differs between arms"] = same(read(t / "T0_primekg" / name), read(t / "T1_ot_t0" / name)) + same(read(t / "T0_primekg" / name), read(t / "T2_ot_t0_dir" / name))
    a0, a1, a2 = (read(t / arm / "train1.txt") for arm in ("T0_primekg", "T1_ot_t0", "T2_ot_t0_dir"))
    c["temporal: T1 removes T0 edges"] = anti(a0, a1).height
    c["temporal: T1 adds non disease_protein edges"] = anti(a1, a0).filter(pl.col("r") != "disease_protein").height
    c["temporal: T2 adds non drug_gene edges or removes edges"] = anti(a2, a1).filter(~pl.col("r").str.starts_with("drug_gene")).height + anti(a1, a2).height
    s0, s1 = read(t / "T0_primekg" / "train2.txt"), read(t / "T1_ot_t0" / "train2.txt")
    lost = anti(pairs(s0), pairs(s1), on=["a", "b"])
    info["temporal: T0 supervision pairs absent from T1 (label conflicts)"] = lost.height
    return {"violations": {k: v for k, v in c.items() if v}, "checks": len(c), "info": info}


def main() -> int:
    raws = {g: Raw(g) for g in CSV}
    tb = REL / "tables"
    leak = pl.read_parquet(tb / "plus_disease_protein_flagged.parquet").filter(pl.col("leak_dependent")).select(
        pl.col("disease_node_index_plus").alias("a"), pl.col("gene_node_index_plus").alias("b")).unique()
    terms = pl.read_parquet(ROOT / "data" / "interim" / "labels" / "mondo_terms.parquet").select(
        pl.col("mondo").str.replace("MONDO:", "").cast(pl.Int64).alias("m"), pl.col("replaced_by").list.first().alias("cur"))
    mc = raws["orig"].members.join(terms, left_on="mondo", right_on="m", how="left").select(
        "node", pl.coalesce("cur", pl.format("MONDO:{}", pl.col("mondo").cast(pl.Utf8).str.zfill(7))).alias("mondo")).unique()
    # Plus groups left out of the Plus arms; cross-checked against the raw graphs: each must be a grouped node whose
    # member set does not exist as a group in original PrimeKG
    gc = pl.read_parquet(tb / "plus_group_coherence.parquet").filter(pl.col("n_unrelated") > 0)
    bad_nodes = gc["node_index"].implode()
    orig_groups = raws["orig"].nodes.filter(pl.col("src") == "MONDO_grouped")["id"].implode()
    hit = raws["plus"].nodes.filter(pl.col("idx").is_in(bad_nodes))
    bad_not_new = (gc.height - hit.height) + hit.filter((pl.col("src") != "MONDO_grouped") | pl.col("id").is_in(orig_groups)).height
    tabs = {"leak": leak, "union": pl.read_parquet(tb / "labels_plus_union_provenance.parquet"), "members_current": mc,
            "bad_nodes": bad_nodes, "bad_not_new": bad_not_new}
    if (REL / "temporal").exists():
        tabs.update(releases=pl.read_parquet(tb / "temporal_releases.parquet"),
                    pfs=pl.read_parquet(tb / "temporal_pair_first_seen.parquet").rename({"drugbank_id": "dbid"}))
    hold = pl.read_parquet(tb / "area_holdout_nodes_orig.parquet")
    man = json.loads((REL / "MANIFEST.json").read_text())["files"]
    bad_sha = [k for k, v in man.items() if not (REL / k).exists() or hashlib.sha256((REL / k).read_bytes()).hexdigest() != v["sha256"]]
    out = {"manifest_files": len(man), "manifest_mismatches": bad_sha, "dirs": [], "cross_arm": cross_arm(tabs)}
    for d in sorted(p.parent for p in REL.rglob("split_stats.json")):
        r = review_dir(d, raws, hold, tabs)
        out["dirs"].append(r)
        print(f"{r['dir']:62s} checks {r['checks']:2d}  violations {r['violations'] or 'none'}", flush=True)
    print("cross-arm:", out["cross_arm"]["checks"], "checks, violations", out["cross_arm"]["violations"] or "none")
    print("manifest:", len(man), "files,", len(bad_sha), "mismatches")
    (ROOT / "docs" / "reports" / "review.json").write_text(json.dumps(out, indent=1, default=str))
    n_bad = sum(len(r["violations"]) for r in out["dirs"]) + len(out["cross_arm"]["violations"]) + len(bad_sha)
    print("TOTAL violated checks:", n_bad)
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
