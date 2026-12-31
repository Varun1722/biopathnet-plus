import polars as pl

from bpr.direction_edges import _one_sign
from bpr.kg import canonical_edges


def rows(rel, pairs, tx, ty):
    return pl.DataFrame({"relation": rel, "x_index": [p[0] for p in pairs], "y_index": [p[1] for p in pairs], "x_type": tx, "y_type": ty})


def test_canonical_edges_keeps_an_edge_published_in_one_direction_only():
    edges = pl.concat([
        rows("disease_protein", [(1, 10), (2, 11)], "disease", "gene/protein"),
        rows("disease_protein", [(10, 1), (12, 3)], "gene/protein", "disease"),      # (3, 12) exists only reversed
        rows("protein_protein", [(10, 11), (11, 10), (12, 12)], "gene/protein", "gene/protein"),  # symmetric pair + self loop
    ])
    c = canonical_edges(edges)
    dp = set(c.filter(pl.col("relation") == "disease_protein").select("x_index", "y_index").iter_rows())
    assert dp == {(1, 10), (2, 11), (3, 12)}
    assert c.filter(pl.col("relation") == "protein_protein").select("x_index", "y_index").rows() == [(10, 11)]


def test_a_pair_with_two_signs_gets_no_signed_edge():
    e = pl.DataFrame({"relation": ["drug_gene_decrease", "drug_gene_increase", "drug_gene_decrease"], "x_index": [1, 1, 2], "y_index": [5, 5, 5]})
    assert _one_sign(e).rows() == [("drug_gene_decrease", 2, 5)]
