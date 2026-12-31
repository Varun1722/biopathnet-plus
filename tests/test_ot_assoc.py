import polars as pl
import pytest

from bpr.ot_assoc import MAXHS, _hs_overall


def test_hs_overall_weights_rank_and_exclusion():
    ds = pl.DataFrame({
        "diseaseId": ["d"] * 3 + ["e"], "targetId": ["t"] * 3 + ["t"],
        "datasourceId": ["chembl", "europepmc", "eva", "chembl"], "score": [0.5, 0.9, 0.8, 0.7],
    })
    w = {"chembl": 1.0, "europepmc": 0.2, "eva": 1.0}
    r = {x["diseaseId"]: x["score"] for x in _hs_overall(ds, w).iter_rows(named=True)}
    # weighted sorted desc: 0.8, 0.5, 0.18 -> 0.8 + 0.5/4 + 0.18/9
    assert r["d"] == pytest.approx((0.8 + 0.5 / 4 + 0.18 / 9) / MAXHS)
    assert r["e"] == pytest.approx(0.7 / MAXHS)
    no_kd = {x["diseaseId"]: x["score"] for x in _hs_overall(ds, w, frozenset({"chembl"})).iter_rows(named=True)}
    assert no_kd["d"] == pytest.approx((0.8 + 0.18 / 4) / MAXHS) and "e" not in no_kd
