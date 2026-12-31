"""CPU audits of a split directory: leakage channels + trivial-baseline floor.

Channels (indication test pairs unless stated):
  same-node residue            test disease node with any label in train2/valid        (must be 0, enforced in validate)
  ontology relatives           drug has a train2 label (same relation) on a parent/child (N1) or N1/N2 relative of the test disease
  similar-disease transfer     rank drugs by the 10 diseases sharing most genes in the background graph (arXiv:2612.32820 rule)
  popularity                   rank drugs by number of train2 indications
Metrics: filtered rank of every test positive among all drug nodes (pessimistic ties), MRR, Hits@k, per-disease Recall@k.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

from .ranking import query_metrics, summarize

SCHEMA = {"a": pl.Int64, "r": pl.Utf8, "b": pl.Int64}


def _read(p: Path) -> pl.DataFrame:
    return pl.read_csv(p, separator="\t", has_header=False, new_columns=["a", "r", "b"], schema_overrides=SCHEMA)


def audit(split_dir: Path, nodes: pl.DataFrame | None = None, relation: str = "indication", topk_donors: int = 10,
          *, candidates=None, targets=None, known=None, exclude_donors=(), query_file: Path | None = None) -> dict:
    """The active vocabulary comes from the four actual files, never the parent node table."""
    t1, t2, va, te = (_read(split_dir / f) for f in ("train1.txt", "train2.txt", "valid.txt", "test.txt"))
    info = pl.read_csv(split_dir / "entity_all_info.tsv", separator="\t", infer_schema_length=0)
    universe = set(info.filter(pl.col("node_type") == "drug")["idx"].cast(pl.Int64))
    active = set(pl.concat([f[c] for f in (t1, t2, va, te) for c in ("a", "b")]).unique())
    universe &= active
    if candidates is not None and not set(candidates) <= universe:
        raise ValueError("candidates missing from loader vocabulary")
    drugs = np.array(sorted(universe if candidates is None else candidates))
    d_pos = {int(d): k for k, d in enumerate(drugs)}
    n_drug = len(drugs)

    if known is None:
        known = pl.concat([t2, va, te])
    known = known.filter(pl.col("r") == relation)
    te_r = (te if targets is None else targets).filter(pl.col("r") == relation)
    tr_r = t2.filter(pl.col("r") == relation)
    if exclude_donors:
        tr_r = tr_r.filter(~pl.col("b").is_in(sorted(exclude_donors)))
    test_dis = sorted(set(te_r["b"]))
    out = {"split": split_dir.name, "candidates": n_drug, "relation": relation, "test_pairs": te_r.height, "test_diseases": len(test_dis)}
    if te_r.height == 0:
        return out

    # --- ontology relatives (disease_disease edges in the background graph, both directions stored) ---
    dd = t1.filter(pl.col("r") == "disease_disease")
    adj: dict[int, set[int]] = {}
    for a, b in zip(dd["a"].to_list(), dd["b"].to_list()):
        adj.setdefault(a, set()).add(b)
    lab_by_dis: dict[int, set[int]] = {}
    for a, b in zip(tr_r["a"].to_list(), tr_r["b"].to_list()):
        lab_by_dis.setdefault(b, set()).add(a)
    n1_hit = n2_hit = 0
    for d, t in zip(te_r["a"].to_list(), te_r["b"].to_list()):
        n1 = adj.get(t, set())
        n2 = set().union(*(adj.get(x, set()) for x in n1)) - {t} if n1 else set()
        if any(d in lab_by_dis.get(x, ()) for x in n1):
            n1_hit += 1
        if any(d in lab_by_dis.get(x, ()) for x in (n1 | n2)):
            n2_hit += 1
    out["pairs_with_drug_labelled_on_ontology_N1"] = n1_hit / te_r.height
    out["pairs_with_drug_labelled_on_ontology_N1_N2"] = n2_hit / te_r.height

    # --- popularity ---
    pop = np.zeros(n_drug)
    for d in tr_r["a"].to_list():
        if d in d_pos:
            pop[d_pos[d]] += 1

    # --- similar-disease transfer: disease x gene from disease_protein in the background graph ---
    dp = t1.filter(pl.col("r") == "disease_protein")
    dis_ids = sorted(set(dp["a"].to_list()) | set(lab_by_dis) | set(test_dis))
    d_idx = {d: i for i, d in enumerate(dis_ids)}
    genes = sorted(set(dp["b"].to_list()))
    g_idx = {g: i for i, g in enumerate(genes)}
    rows = [d_idx[a] for a in dp["a"].to_list()]
    cols = [g_idx[b] for b in dp["b"].to_list()]
    G = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(dis_ids), len(genes)))
    donors = sorted(lab_by_dis)
    donor_rows = np.array([d_idx[d] for d in donors], dtype=np.int64)
    D = sp.lil_matrix((len(donors), n_drug), dtype=np.float32)
    for k, dn in enumerate(donors):
        for dr in lab_by_dis[dn]:
            if dr in d_pos:
                D[k, d_pos[dr]] = 1
    D = D.tocsr()

    res = {"popularity": [], "similar_disease_top10": []}
    details = []
    for t in test_dis:
        targets_t = set(te_r.filter(pl.col("b") == t)["a"])
        skip = set(known.filter(pl.col("b") == t)["a"]) - targets_t
        eligible = ~np.isin(drugs, list(skip))
        positives = np.isin(drugs[eligible], list(targets_t))
        if positives.sum() != len(targets_t):
            raise ValueError("target absent from candidates")
        ov = (G[d_idx[t]] @ G[donor_rows].T).toarray().ravel()
        ov[np.array(donors, dtype=int) == t] = 0
        top = np.argsort(-ov, kind="stable")[:topk_donors]
        top = top[ov[top] > 0]
        transfer = np.asarray(D[top].multiply(ov[top][:, None]).sum(axis=0)).ravel() if len(top) else np.zeros(n_drug)
        for name, score in (("popularity", pop), ("similar_disease_top10", transfer)):
            q = query_metrics(score[eligible], positives)
            res[name].append(q)
            details.append({"method": name, "disease": t, "drug_ids": sorted(targets_t), **q, "ranks": q["ranks"].tolist()})
    for name, queries in res.items():
        out[name] = summarize(queries)
        out[name]["mrr"] = out[name]["pair_mrr"]  # Backward compatible for the historical comparison.
    if query_file:
        query_file.write_text(json.dumps(details, sort_keys=True))
    return out


if __name__ == "__main__":
    import sys

    from .kg import INTERIM

    graph = sys.argv[1]
    nodes = pl.read_parquet(INTERIM / graph / "nodes.parquet")
    for p in sys.argv[2:]:
        print(json.dumps(audit(Path(p), nodes), indent=1))
