"""Does the direction layer carry signal before any model is trained?

For every (drug, disease) pair whose drug has a signed target and whose disease has a signed risk gene, check for a
mechanism path drug -sign-> gene <-sign- disease:
  concordant  inhibit a gain-of-function risk gene, or activate a loss-of-function risk gene (the drug opposes the risk mechanism)
  discordant  activate a gain-of-function risk gene, or inhibit a loss-of-function risk gene
and compare the rate among indications, contraindications and all other pairs. A sign-shuffled control (random permutation of
both sign families within log-degree bins) gives the null. Plus graph, 25.09 mechanisms, 26.06 genetic direction, union supervision labels.
"""
from __future__ import annotations

import json

import numpy as np
import polars as pl
import scipy.sparse as sp

from .arms import Graph
from .direction_edges import drug_gene_edges, gene_disease_edges
from .kg import INTERIM
from .labels_union import reconciled_supervision


def mat(e: pl.DataFrame, rel: str, shape: tuple[int, int]) -> sp.csr_matrix:
    r = e.filter(pl.col("relation") == rel)
    return sp.csr_matrix((np.ones(r.height, dtype=np.float32), (r["x_index"].to_numpy(), r["y_index"].to_numpy())), shape=shape)


def paths(dg: pl.DataFrame, gd: pl.DataFrame, n: int):
    dec, inc = mat(dg, "drug_gene_decrease", (n, n)), mat(dg, "drug_gene_increase", (n, n))
    gof, lof = mat(gd, "gene_disease_gof_risk", (n, n)), mat(gd, "gene_disease_lof_risk", (n, n))
    gof += mat(gd, "gene_disease_lof_protective", (n, n))
    conc = (dec @ gof.T + inc @ lof.T).tocsr()
    disc = (inc @ gof.T + dec @ lof.T).tocsr()
    return conc, disc


def rate(m: sp.csr_matrix, x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.array(x), np.array(y)  # polars hands out read-only views, scipy fancy indexing needs writable arrays
    return float((np.asarray(m[x, y]).ravel() > 0).mean()) if len(x) else float("nan")


def shuffle_signs(edges: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
    """Permute one signed family without changing its endpoints or binned degrees."""
    edges = edges.sort("x_index", "y_index")
    strata = []
    for endpoint in ("x_index", "y_index"):
        _, index, degree = np.unique(edges[endpoint].to_numpy(), return_inverse=True, return_counts=True)
        strata.append(np.floor(np.log2(degree[index])).astype(int))
    signs = edges["relation"].to_numpy().copy()
    for pair in sorted(set(zip(*strata))):
        ix = np.flatnonzero((strata[0] == pair[0]) & (strata[1] == pair[1]))
        signs[ix] = rng.permutation(signs[ix])
    return edges.with_columns(pl.Series("relation", signs))


def main() -> None:
    orig, plus = Graph("orig"), Graph("plus")
    sup, _, _ = reconciled_supervision(plus, orig)
    dp = plus.non_label.filter(pl.col("relation") == "disease_protein")
    dg, gd = drug_gene_edges(plus, "25.09", plus.non_label.filter(pl.col("relation") == "drug_protein")), gene_disease_edges(plus, dp)
    dg = dg.filter(pl.col("relation") != "drug_gene_modulate")
    n = plus.n_nodes
    conc, disc = paths(dg, gd, n)
    drugs = np.unique(dg["x_index"].to_numpy())
    dis = np.unique(gd["x_index"].to_numpy())
    sub = sup.filter(pl.col("x_index").is_in(pl.Series(drugs).implode()) & pl.col("y_index").is_in(pl.Series(dis).implode()))
    # Shuffle each binary-sign family separately.
    rng = np.random.default_rng(0)
    conc0, disc0 = paths(shuffle_signs(dg, rng), shuffle_signs(gd, rng), n)
    assert (conc0 + disc0 != conc + disc).nnz == 0
    # all pairs among signed drugs x signed diseases (sampled)
    xs, ys = rng.choice(drugs, 200_000), rng.choice(dis, 200_000)
    known = set(zip(sup["x_index"].to_list(), sup["y_index"].to_list()))
    keep = np.array([(a, b) not in known for a, b in zip(xs.tolist(), ys.tolist())])
    xs, ys = xs[keep], ys[keep]
    out = {"signed_drugs": len(drugs), "signed_diseases": len(dis), "drug_gene_edges": dg.height, "gene_disease_edges": gd.height,
           "random_unlabelled_pairs": int(len(xs)),
           "unlabelled": {"concordant": rate(conc, xs, ys), "discordant": rate(disc, xs, ys),
                          "concordant_signs_shuffled": rate(conc0, xs, ys), "discordant_signs_shuffled": rate(disc0, xs, ys)}}
    for rel in ("indication", "contraindication", "off-label use"):
        r = sub.filter(pl.col("relation") == rel)
        x, y = r["x_index"].to_numpy(), r["y_index"].to_numpy()
        out[rel] = {"pairs": r.height, "concordant": rate(conc, x, y), "discordant": rate(disc, x, y),
                    "concordant_signs_shuffled": rate(conc0, x, y), "discordant_signs_shuffled": rate(disc0, x, y)}
    p = INTERIM / "direction" / "direction_check.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    from .arms import VERSION, RELEASE  # coverage of the built direction arms, if they exist
    cov = {d.name.rsplit("_", 1)[0]: coverage(d) for d in sorted((RELEASE / VERSION / "zs_area" / "A3_plus_noleak_labels_dir").glob("*_42"))}
    (INTERIM / "direction" / "direction_coverage_test_pairs.json").write_text(json.dumps(cov, indent=1))
    print(json.dumps(cov, indent=1))


def coverage(split_dir) -> dict:
    """Share of the arm's test pairs (per relation) with a concordant / discordant signed mechanism path and with any drug-gene-disease path."""
    from pathlib import Path
    from .audit import _read
    d = Path(split_dir)
    t1, te, va = (_read(d / f) for f in ("train1.txt", "test.txt", "valid.txt"))
    n = int(max(f[k].max() for f in (t1, te, va) for k in ("a", "b"))) + 1
    sig = t1.filter(pl.col("r").str.starts_with("drug_gene_") | pl.col("r").str.starts_with("gene_disease_")).rename({"a": "x_index", "b": "y_index", "r": "relation"})
    conc, disc = paths(sig, sig, n)
    un = t1.filter(pl.col("r").is_in(["drug_protein", "disease_protein"]))
    dpm = sp.csr_matrix((np.ones(un.filter(pl.col("r") == "drug_protein").height, dtype=np.float32),
                         (un.filter(pl.col("r") == "drug_protein")["a"].to_numpy(), un.filter(pl.col("r") == "drug_protein")["b"].to_numpy())), shape=(n, n))
    gdm = sp.csr_matrix((np.ones(un.filter(pl.col("r") == "disease_protein").height, dtype=np.float32),
                         (un.filter(pl.col("r") == "disease_protein")["a"].to_numpy(), un.filter(pl.col("r") == "disease_protein")["b"].to_numpy())), shape=(n, n))
    anyp = (dpm @ gdm.T).tocsr()
    out = {}
    for part, table in (("test", te), ("valid", va)):
        out[part] = {}
        for rel in ("indication", "contraindication", "off-label use"):
            r = table.filter(pl.col("r") == rel)
            if not r.height:
                out[part][rel] = {"pairs": 0}
                continue
            x, y = r["a"].to_numpy().copy(), r["b"].to_numpy().copy()
            hit = np.asarray((conc + disc)[x, y]).ravel() > 0
            out[part][rel] = {"pairs": r.height, "diseases": len(np.unique(y)),
                              "any_sign_pairs": int(hit.sum()), "any_sign_diseases": len(np.unique(y[hit])),
                              "any_target_gene_disease_path": rate(anyp, x, y),
                              "concordant": rate(conc, x, y), "discordant": rate(disc, x, y)}
    return out


if __name__ == "__main__":
    main()
