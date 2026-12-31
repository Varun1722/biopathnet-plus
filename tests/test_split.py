import numpy as np
import polars as pl

from bpr.split import area_split, double_homogeneous


def toy():
    rng = np.random.default_rng(0)
    drugs, diseases, genes = range(0, 20), range(20, 60), range(60, 160)
    canon = pl.concat([
        pl.DataFrame({"relation": "drug_protein", "x_index": rng.choice(drugs, 300), "y_index": rng.choice(genes, 300)}),
        pl.DataFrame({"relation": "disease_protein", "x_index": rng.choice(diseases, 400), "y_index": rng.choice(genes, 400)}),
        pl.DataFrame({"relation": "protein_protein", "x_index": rng.choice(genes, 500), "y_index": rng.choice(genes, 500)}),
    ]).unique()
    # labels stay a small share of all edges, as in PrimeKG, otherwise the 5% masking budget is used up by the held-out labels
    lab = pl.DataFrame({"relation": rng.choice(["indication", "contraindication"], 60), "x_index": rng.choice(drugs, 60),
                        "y_index": rng.choice(diseases, 60)}).unique(subset=["x_index", "y_index"])
    return canon, lab


def run(seed):
    canon, lab = toy()
    held = set(range(20, 30))
    test = lab.filter(pl.col("y_index").is_in(list(range(20, 26))))
    total = 2 * (canon.height + lab.height)
    return canon, lab, held, test, area_split(canon, 160, lab, held, test, seed, total, {"protein_protein"})


def test_held_out_diseases_leave_training_and_test_is_untouched():
    canon, lab, held, test, res = run(1)
    for part in (res.train, res.valid):
        assert not part["y_index"].is_in(list(held)).any()
    assert res.test.sort(["relation", "x_index", "y_index"]).equals(test.sort(["relation", "x_index", "y_index"]))
    assert res.brg.join(canon, on=["relation", "x_index", "y_index"], how="anti").height == 0  # BRG only keeps real edges
    assert res.brg.height < canon.height and test.height > 0  # random 2-hop masking hid something


def test_same_seed_same_split_and_other_seed_differs():
    a, b, c = run(7)[4], run(7)[4], run(8)[4]
    assert a.brg.sort(["relation", "x_index", "y_index"]).equals(b.brg.sort(["relation", "x_index", "y_index"]))
    assert a.valid.equals(b.valid)
    assert not a.brg.sort(["relation", "x_index", "y_index"]).equals(c.brg.sort(["relation", "x_index", "y_index"]))


def test_double_homogeneous_only_mirrors_homogeneous_relations():
    brg = pl.DataFrame({"relation": ["protein_protein", "drug_protein"], "x_index": [1, 2], "y_index": [3, 4]})
    out = double_homogeneous(brg, {"protein_protein"})
    assert out.height == 3 and out.filter((pl.col("relation") == "protein_protein") & (pl.col("x_index") == 3)).height == 1


def test_clean_split_keeps_every_relation_of_a_pair_on_one_side():
    from bpr.split import split_valid
    rng = np.random.default_rng(3)
    base = pl.DataFrame({"relation": "indication", "x_index": rng.integers(0, 40, 400), "y_index": rng.integers(100, 140, 400)}).unique()
    pool = pl.concat([base, base.head(60).with_columns(pl.lit("off-label use").alias("relation"))])  # 60 pairs carry two relations
    pair = ["x_index", "y_index"]
    train, valid = split_valid(pool, seed=5)
    assert train.height + valid.height == pool.height and valid.height > 0
    assert valid.join(train, on=pair, how="semi").height == 0
    edge_train, edge_valid = split_valid(pool, seed=5, pair_disjoint=False)  # TxGNN's behaviour, kept for the published-split arm
    assert edge_valid.join(edge_train, on=pair, how="semi").height > 0
