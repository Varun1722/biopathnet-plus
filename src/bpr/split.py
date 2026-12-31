"""TxGNN-style zero-shot disease-area split, re-implemented on canonical edges.

Reproduces the *effective* behaviour of TxGNN's DataSplitter + create_split as used by BioPathNet's
reproduce/primekg/01_get_datasplit.py:
  1. R = held-out disease nodes (all drug-disease labels of R leave training; only R∩T is evaluated).
  2. A random sample of directed rows from the 2-hop neighbourhood of R is hidden so that
     (5% of all directed rows) - (directed label rows touching R) rows are drawn. TxGNN's undirected
     de-duplication makes a drawn row hide its edge only if it is in the kept orientation
     (heterogeneous relations) or if BOTH directions are drawn (homogeneous relations).
     A draw applies to all parallel relations at those endpoints. Label edges inside the pool can be hidden too (they leave training and are never evaluated).
  3. Clean arms reserve whole diseases for validation. The historical arm samples label rows by relation.
  4. Background graph (BRG) = every non-label edge that is not hidden. Validation edges of non-label
     relations stay in the BRG (BioPathNet merges them back).
BioPathNet's loader stores homogeneous relations in both directions; `double_homogeneous` mimics that.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b

import numpy as np
import polars as pl

from .kg import LABEL_RELATIONS

KEY = ["relation", "x_index", "y_index"]
MASK_FRAC = 0.05
VALID_FRAC = 0.125


@dataclass
class SplitResult:
    brg: pl.DataFrame          # relation, x_index, y_index (non-label edges kept, one canonical direction)
    train: pl.DataFrame        # supervision label edges: relation, x_index (drug), y_index (disease)
    valid: pl.DataFrame
    test: pl.DataFrame
    stats: dict
    hidden_labels: pl.DataFrame | None = None  # label edges hidden by the random 2-hop draw (TxGNN lets some reach test)


def split_valid(train_pool: pl.DataFrame, seed: int, pair_disjoint: bool = True) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Assign clean validation by stable disease ID across label variants, or by edge for A0q."""
    train_pool = train_pool.sort(KEY)
    if pair_disjoint:
        diseases = train_pool["y_index"].unique().to_list()
        if len(diseases) < 2:
            return train_pool, train_pool.clear()
        # Independent of row order and of extra diseases present in another label source.
        def bucket(disease: int) -> int:
            return int.from_bytes(blake2b(f"{seed}:{disease}".encode(), digest_size=8).digest(), "big")

        chosen = [d for d in diseases if bucket(d) < VALID_FRAC * 2**64]
        if not chosen or len(chosen) == len(diseases):
            chosen = sorted(diseases, key=bucket)[:max(1, round(VALID_FRAC * len(diseases)))]
        mask = pl.col("y_index").is_in(chosen)
        return train_pool.filter(~mask), train_pool.filter(mask)

    parts_v, parts_t = [], []
    for rel in LABEL_RELATIONS:
        g = train_pool.filter(pl.col("relation") == rel)
        if g.height == 0:
            continue
        k = round(VALID_FRAC * g.height)
        perm = np.random.default_rng(seed + 1).permutation(g.height)
        parts_v.append(g[perm[:k]])
        parts_t.append(g[perm[k:]])
    train = pl.concat(parts_t) if parts_t else train_pool.clear()
    valid = pl.concat(parts_v) if parts_v else train_pool.clear()
    return train, valid


def two_hop_mask(x: np.ndarray, y: np.ndarray, n: int, seeds: np.ndarray) -> np.ndarray:
    """Boolean node mask: seeds plus everything within 2 undirected hops (PyG k_hop_subgraph, symmetric graph)."""
    m = np.zeros(n, dtype=bool)
    m[seeds] = True
    for _ in range(2):
        previous = m.copy()
        m[y[previous[x]]] = True
        m[x[previous[y]]] = True
    return m


def area_split(
    canon: pl.DataFrame,
    n_nodes: int,
    labels: pl.DataFrame,
    held_out_nodes: set[int],
    test_pairs: pl.DataFrame,
    seed: int,
    total_directed_rows: int,
    homogeneous_relations: set[str],
    pair_disjoint_valid: bool = True,
) -> SplitResult:
    """canon: non-label canonical edges (relation, x_index, y_index).
    labels: supervision candidates (relation, x_index=drug, y_index=disease), arm node space.
    test_pairs: evaluation truth in arm node space (relation, x_index, y_index) - subset of labels of held-out nodes.
    """
    rng = np.random.default_rng(seed)
    canon, labels, test_pairs = canon.sort(KEY), labels.sort(KEY), test_pairs.sort(KEY)  # deterministic row order
    R = np.fromiter(sorted(held_out_nodes), dtype=np.int64)
    cx, cy = canon["x_index"].to_numpy(), canon["y_index"].to_numpy()
    lx, ly = labels["x_index"].to_numpy(), labels["y_index"].to_numpy()

    # pool = induced subgraph on the 2-hop neighbourhood of R over ALL edges (labels included)
    ax = np.concatenate([cx, lx]); ay = np.concatenate([cy, ly])
    pool_nodes = two_hop_mask(ax, ay, n_nodes, R)
    c_in = pool_nodes[cx] & pool_nodes[cy]
    l_in = pool_nodes[lx] & pool_nodes[ly]
    n_pool = int(c_in.sum() + l_in.sum())

    labels_touch_R = np.isin(ly, R)
    n_label_rows_R = 2 * int(labels_touch_R.sum())
    n_draw = max(round(MASK_FRAC * total_directed_rows) - n_label_rows_R, 0)
    n_draw = min(n_draw, 2 * n_pool)
    draw = rng.choice(2 * n_pool, size=n_draw, replace=False)
    fwd = np.zeros(n_pool, dtype=bool); rev = np.zeros(n_pool, dtype=bool)
    fwd[draw[draw < n_pool]] = True
    rev[draw[draw >= n_pool] - n_pool] = True

    # pool order: canon pool edges first, then label pool edges
    is_homo_pool = np.concatenate([
        canon["relation"].is_in(list(homogeneous_relations)).to_numpy()[c_in],
        np.zeros(int(l_in.sum()), dtype=bool),
    ])
    # Hide parallel relations together for a sampled endpoint pair. Homogeneous
    # rows are canonical, so both sampled orientations are required there.
    inside = np.concatenate([c_in, l_in])
    keys = ax[inside].astype(np.int64) * n_nodes + ay[inside]
    hide_forward = np.isin(keys, keys[fwd], kind="sort")
    hide_reverse = np.isin(keys[is_homo_pool], keys[is_homo_pool & rev], kind="sort")
    hidden_pool = hide_forward
    hidden_pool[is_homo_pool] &= hide_reverse
    n_c_pool = int(c_in.sum())
    hidden_c = np.zeros(len(cx), dtype=bool); hidden_c[np.flatnonzero(c_in)[hidden_pool[:n_c_pool]]] = True
    hidden_l = np.zeros(len(lx), dtype=bool); hidden_l[np.flatnonzero(l_in)[hidden_pool[n_c_pool:]]] = True

    brg = canon.filter(pl.Series(~hidden_c))
    lab_visible = labels.filter(pl.Series(~hidden_l))
    in_R = lab_visible["y_index"].is_in(list(held_out_nodes))
    train_pool = lab_visible.filter(~in_R)

    train, valid = split_valid(train_pool, seed, pair_disjoint_valid)

    test = test_pairs  # all labels of held-out curated test diseases; never hidden (TxGNN adds them to test explicitly)
    stats = {
        "seed": seed,
        "validation_unit": "disease" if pair_disjoint_valid else "edge",
        "mask_pool": "all_edges",
        "draw_unit": "directed_relation_rows",
        "mask_unit": "directed_endpoints",
        "n_nodes_pool": int(pool_nodes.sum()),
        "pool_edges": n_pool,
        "n_draw_directed_rows": int(n_draw),
        "hidden_non_label_edges": int(hidden_c.sum()),
        "hidden_label_edges": int(hidden_l.sum()),
        "label_edges_on_held_out_nodes": int(labels_touch_R.sum()),
        "brg_edges": brg.height,
        "train_labels": train.height,
        "valid_labels": valid.height,
        "test_labels": test.height,
    }
    return SplitResult(brg=brg, train=train, valid=valid, test=test, stats=stats, hidden_labels=labels.filter(pl.Series(hidden_l)))


def double_homogeneous(brg: pl.DataFrame, homogeneous_relations: set[str]) -> pl.DataFrame:
    """BioPathNet/TxGNN store homogeneous relations in both directions."""
    h = brg.filter(pl.col("relation").is_in(list(homogeneous_relations)))
    rev = h.select("relation", pl.col("y_index").alias("x_index"), pl.col("x_index").alias("y_index"))
    return pl.concat([brg, rev])
