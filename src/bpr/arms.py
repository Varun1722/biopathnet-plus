"""Arm construction: label mapping across graphs, area splits, BioPathNet-format writer."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from .areas import AREA_DOID, area_nodes_orig, area_test_list_orig
from .kg import INTERIM, LABEL_RELATIONS, ORIENT
from .split import SplitResult, area_split, double_homogeneous

VERSION = "v0.2"
RELEASE = INTERIM.parent / "release"
# fixed type ids so that every arm uses the same encoding
TYPE_ID = {t: i for i, t in enumerate(sorted([
    "anatomy", "biological_process", "cellular_component", "disease", "drug", "effect/phenotype",
    "exposure", "gene/protein", "molecular_function", "pathway"]))}


class Graph:
    """One PrimeKG-schema graph in canonical form (see bpr.kg).

    prune: PrimeKG-Plus grouped disease nodes that merge unrelated diseases (bpr.groups) are left out with all their
    edges and labels; the node indices of the remaining nodes do not change."""

    def __init__(self, name: str, prune: bool = True):
        self.name = name
        d = INTERIM / name
        self.nodes = pl.read_parquet(d / "nodes.parquet")
        self.members = pl.read_parquet(d / "disease_members.parquet")
        edges = pl.read_parquet(d / "edges_canonical.parquet")
        if name == "plus" and prune:
            bad = pl.read_parquet(d / "group_coherence.parquet").filter(pl.col("n_unrelated") > 0)["node_index"].implode()
            self.nodes = self.nodes.filter(~pl.col("idx").is_in(bad))
            self.members = self.members.filter(~pl.col("node_index").is_in(bad))
            edges = edges.filter(~pl.col("x_index").is_in(bad) & ~pl.col("y_index").is_in(bad))
        self.n_nodes = int(self.nodes["idx"].max()) + 1
        self.homo = set(edges["relation"].unique().to_list()) - set(ORIENT)
        self.labels = edges.filter(pl.col("relation").is_in(LABEL_RELATIONS)).select("relation", "x_index", "y_index")
        self.non_label = edges.filter(~pl.col("relation").is_in(LABEL_RELATIONS)).select("relation", "x_index", "y_index")
        self.total_directed_rows = 2 * edges.height  # every undirected edge is published as two directed rows
        self.drug_id = self.nodes.filter(pl.col("type") == "drug").select(pl.col("idx").alias("drug_idx"), pl.col("id").alias("drugbank_id"))

    def labels_member(self, labels: pl.DataFrame | None = None) -> pl.DataFrame:
        """(drugbank_id, mondo, relation, from_group) for graph labels; group nodes expand to all members.
        Member-level view for audits only: expanding a group label to every member overstates it."""
        lab = self.labels if labels is None else labels
        size = self.members.group_by("node_index").len().rename({"len": "n_members"})
        j = (lab.join(self.drug_id, left_on="x_index", right_on="drug_idx")
                .join(self.members, left_on="y_index", right_on="node_index")
                .join(size, left_on="y_index", right_on="node_index"))
        return j.select("drugbank_id", "mondo", "relation", (pl.col("n_members") > 1).alias("from_group")).unique()

    def disease_map_from(self, src: "Graph") -> pl.DataFrame:
        """src disease node -> this graph's node, only when ALL members of the src node sit in ONE node here
        (union semantics: a group label means 'some member has it', so it carries over to a node that contains the
        whole group, never to a finer split). Columns: src_node, dst_node."""
        j = src.members.select(pl.col("node_index").alias("src_node"), "mondo").join(
            self.members.select(pl.col("node_index").alias("dst_node"), "mondo"), on="mondo", how="left")
        g = j.group_by("src_node").agg(
            pl.col("dst_node").null_count().alias("n_missing"),
            pl.col("dst_node").drop_nulls().n_unique().alias("n_dst"),
            pl.col("dst_node").drop_nulls().first().alias("dst_node"),
        )
        return g.filter((pl.col("n_missing") == 0) & (pl.col("n_dst") == 1)).select("src_node", "dst_node")

    def drug_map_from(self, src: "Graph") -> pl.DataFrame:
        return src.drug_id.join(self.drug_id, on="drugbank_id").select(
            pl.col("drug_idx").alias("src_drug"), pl.col("drug_idx_right").alias("dst_drug"))

    def map_node_labels(self, src: "Graph", labels: pl.DataFrame) -> pl.DataFrame:
        """labels in src node space -> this graph's node space (certain mappings only)."""
        if src.name == self.name:
            return labels
        dm, gm = self.disease_map_from(src), self.drug_map_from(src)
        j = labels.join(dm, left_on="y_index", right_on="src_node").join(gm, left_on="x_index", right_on="src_drug")
        return j.select("relation", pl.col("dst_drug").alias("x_index"), pl.col("dst_node").alias("y_index")).unique()

    def map_member_labels(self, lm: pl.DataFrame) -> pl.DataFrame:
        """member-native labels (drugbank_id, mondo, relation), e.g. MeDIC -> (relation, x_index, y_index).
        A member maps to the node containing it (exact under union semantics)."""
        j = lm.join(self.drug_id, on="drugbank_id").join(
            self.members.select("mondo", pl.col("node_index").alias("dis_idx")), on="mondo")
        return j.select("relation", pl.col("drug_idx").alias("x_index"), pl.col("dis_idx").alias("y_index")).unique()

    def nodes_for_members(self, mondo: set[str]) -> set[int]:
        return set(self.members.filter(pl.col("mondo").is_in(list(mondo)))["node_index"].to_list())


def eval_truth(orig: Graph, area: str, holdout: str = "clean") -> tuple[pl.DataFrame, set[int], set[int]]:
    """Original-PrimeKG evaluation labels (orig node space), held-out node set R, curated test-disease nodes T.

    holdout="clean": R = every node under the Disease Ontology root, incl. MONDO_grouped nodes; test = labels of T∩R.
    holdout="txgnn": reproduces the published split. TxGNN's DataSplitter.get_nodes_for_doid never returns
        MONDO_grouped nodes (pandas int64 vs str `isin` in the group lookup), so R holds only individual MONDO nodes.
    """
    R = area_nodes_orig(area, orig.nodes)
    T_file = area_test_list_orig(area)
    if holdout == "txgnn":
        src = dict(zip(orig.nodes["idx"], orig.nodes["src"]))
        R = {n for n in R if src[n] != "MONDO_grouped"}
    T = T_file & R  # TxGNN only ever tests diseases it actually held out
    return orig.labels.filter(pl.col("y_index").is_in(list(T))), R, T_file


def build_area_arm(
    g: Graph, orig: Graph, area: str, supervision: pl.DataFrame | None, seed: int,
    extra_edges: pl.DataFrame | None = None, holdout: str = "clean", non_label: pl.DataFrame | None = None,
) -> tuple[SplitResult, dict]:
    """supervision: training labels already in g's node space (None = g's native labels).
    Held-out set and test truth are always derived from ORIGINAL-PrimeKG labels (same pairs for every arm)."""
    truth, R_orig, T_file = eval_truth(orig, area, holdout)
    assert holdout == "clean" or g.name == "orig", "the published-split variant only exists on the original graph"
    held_members = orig.members.filter(pl.col("node_index").is_in(list(R_orig)))["mondo"].unique().to_list()
    R = g.nodes_for_members(set(held_members)) if g.name != "orig" else set(R_orig)  # plus: any node touching a held-out member
    labels = g.labels if supervision is None else supervision
    test = g.map_node_labels(orig, truth)
    canon = g.non_label if non_label is None else non_label  # e.g. Plus without leak-dependent OT edges
    if extra_edges is not None:
        canon = pl.concat([canon, extra_edges])
    res = area_split(canon, g.n_nodes, labels, R, test, seed, g.total_directed_rows, g.homo, pair_disjoint_valid=holdout == "clean")
    if holdout == "txgnn":  # randomly hidden label edges of listed test diseases outside R also reach the test set
        stray = res.hidden_labels.filter(pl.col("y_index").is_in(list(T_file - R)))
        res.test = pl.concat([res.test, stray.select(res.test.columns)]).unique()
        res.stats["test_labels"] = res.test.height
        res.stats["stray_test_labels_outside_R"] = stray.height
    res.stats.update({
        "area": area, "graph": g.name, "holdout": holdout, "held_out_nodes": len(R),
        "test_truth_pairs_orig_nodes": truth.height, "test_pairs_this_graph": res.test.height,
    })
    return res, {"R": R}


def write_bpn(res: SplitResult, g: Graph, out: Path, homo: set[str], meta: dict, drop_relations: set[str] | None = None) -> dict:
    """Write BioPathNet's `biomedical` dataset files (train1=BRG, train2=supervision, valid, test)."""
    out.mkdir(parents=True, exist_ok=True)
    brg = res.brg
    if drop_relations:
        brg = brg.filter(~pl.col("relation").is_in(list(drop_relations)))
    brg = double_homogeneous(brg, homo)
    rng = np.random.default_rng(meta["seed"])

    def dump(df: pl.DataFrame, name: str, shuffle: bool = True) -> None:
        d = df.select("x_index", "relation", "y_index").sort("x_index", "relation", "y_index")
        if shuffle:
            d = d[rng.permutation(d.height)]
        d.write_csv(out / name, separator="\t", include_header=False)

    dump(brg, "train1.txt"); dump(res.train, "train2.txt"); dump(res.valid, "valid.txt"); dump(res.test, "test.txt")
    test = res.test.sort("relation", "x_index", "y_index")  # polars unique/join output is unordered; keep every derived file deterministic
    for rel, fn in (("indication", "test_indi.txt"), ("contraindication", "test_contra.txt"), ("off-label use", "test_off.txt")):
        dump(test.filter(pl.col("relation") == rel), fn, shuffle=False)
    # query list: one row per (relation, disease) and per (relation, drug), as in BioPathNet's test_eval.txt
    ty = test.unique(subset=["relation", "y_index"], keep="first", maintain_order=True)
    tx = test.unique(subset=["relation", "x_index"], keep="first", maintain_order=True)
    dump(pl.concat([ty, tx]).unique(), "test_eval.txt", shuffle=False)

    used = pl.concat([brg, res.train, res.valid, res.test]).select(pl.col("x_index").alias("i")).vstack(
        pl.concat([brg, res.train, res.valid, res.test]).select(pl.col("y_index").alias("i"))).unique()
    ent = g.nodes.join(used, left_on="idx", right_on="i").sort("idx")
    ent = ent.with_columns(pl.col("type").replace_strict(TYPE_ID, return_dtype=pl.Int64).alias("type_id"))
    ent.select("idx", "type_id").write_csv(out / "entity_types.txt", separator="\t", include_header=False)
    ent.select("idx", pl.col("name").str.replace_all(r"[\t\n]", " ")).write_csv(out / "entity_names.txt", separator="\t", include_header=False)
    ent.select("idx", pl.col("id").alias("node_id"), "name", pl.col("type").alias("node_type"), "type_id", pl.col("src").alias("node_source")) \
        .write_csv(out / "entity_all_info.tsv", separator="\t")
    if meta.get("version") == VERSION:
        ids = res.valid["y_index"].unique().sort()
        (out / "validation_diseases.txt").write_text("".join(f"{int(i)}\n" for i in ids))
    counts = {
        "train1_triples": brg.height, "train2_triples": res.train.height, "valid_triples": res.valid.height,
        "test_triples": res.test.height, "entities": ent.height,
        "train1_by_relation": dict(sorted(brg.group_by("relation").len().iter_rows())),
        "train2_by_relation": dict(sorted(res.train.group_by("relation").len().iter_rows())),
        "valid_by_relation": dict(sorted(res.valid.group_by("relation").len().iter_rows())),
        "test_by_relation": dict(sorted(res.test.group_by("relation").len().iter_rows())),
    }
    (out / "split_stats.json").write_text(json.dumps({**meta, **res.stats, **counts}, indent=1, default=str))
    return counts
