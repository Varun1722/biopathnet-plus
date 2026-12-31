"""CPU checks for signed-path arithmetic and paired comparison input."""
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from bpr.direction_check import paths, shuffle_signs


def triples(rows):
    return pl.DataFrame(rows, schema=["x_index", "relation", "y_index"], orient="row")


def test_direction_counts_both_signs_and_ignores_modulation():
    drugs = triples([
        (drug, f"drug_gene_{effect}", gene)
        for drug, effect in enumerate(("decrease", "increase", "modulate"))
        for gene in (8, 9, 10)
    ])
    diseases = triples([
        (3, "gene_disease_gof_risk", 8),
        (4, "gene_disease_lof_risk", 9),
        (5, "gene_disease_lof_protective", 10),
        (6, "gene_disease_gof_risk", 8),
        (6, "gene_disease_lof_risk", 9),
        (6, "gene_disease_lof_protective", 10),
    ])
    opposing, same = paths(drugs, diseases, 11)
    np.testing.assert_array_equal(opposing[:3, 3:7].toarray(), [[1, 0, 1, 2], [0, 1, 0, 1], [0, 0, 0, 0]])
    np.testing.assert_array_equal(same[:3, 3:7].toarray(), [[0, 1, 0, 1], [1, 0, 1, 2], [0, 0, 0, 0]])


def by_degree_bin(edges):
    rows = list(edges.iter_rows())
    head_degree = Counter(i for i, _, _ in rows)
    tail_degree = Counter(j for _, _, j in rows)
    return Counter((head_degree[i].bit_length(), tail_degree[j].bit_length(), r) for i, r, j in rows)


def test_sign_shuffle_preserves_support_and_degree_bin_frequencies():
    drugs = triples([
        (0, "drug_gene_increase", 8), (0, "drug_gene_decrease", 9),
        (1, "drug_gene_decrease", 8), (1, "drug_gene_increase", 9),
        (2, "drug_gene_decrease", 10),
    ])
    diseases = triples([
        (3, "gene_disease_gof_risk", 8), (3, "gene_disease_lof_risk", 9),
        (4, "gene_disease_lof_risk", 8), (4, "gene_disease_lof_protective", 9),
        (5, "gene_disease_gof_risk", 10),
    ])
    actual = paths(drugs, diseases, 11)
    shuffled_drugs = shuffle_signs(drugs, np.random.default_rng(0))
    shuffled_diseases = shuffle_signs(diseases, np.random.default_rng(0))
    for before, after in ((drugs, shuffled_drugs), (diseases, shuffled_diseases)):
        assert not before.equals(after)
        assert set(before.select("x_index", "y_index").iter_rows()) == set(after.select("x_index", "y_index").iter_rows())
        assert by_degree_bin(before) == by_degree_bin(after)
    assert shuffled_drugs.equals(shuffle_signs(drugs.reverse(), np.random.default_rng(0)))
    shuffled = paths(shuffled_drugs, shuffled_diseases, 11)
    assert ((actual[0] + actual[1]) != (shuffled[0] + shuffled[1])).nnz == 0


@pytest.fixture
def paired_scores(tmp_path):
    module_path = Path(__file__).resolve().parents[1] / "gpu_kit" / "compare.py"
    spec = importlib.util.spec_from_file_location("kit_compare", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runs = []
    for arm, scores in (("A0", [1.0, 0.5]), ("A0_blind", [0.5, 0.5])):
        run = tmp_path / arm
        run.mkdir()
        (run / "run.json").write_text(json.dumps({
            "arm": arm, "test": {}, "model_seed": 42, "split_seed": 42, "batch": 8,
            "sha256": "test-fixture", "recipe": "lite_supported", "candidates": 2, "torch": "test-fixture",
        }))
        for relation in ("indication", "contraindication", "off-label use"):
            np.savez(
                run / f"test-{relation.replace(' ', '_')}.npz",
                diseases=[20, 21], drugs=[10, 11], positive=[[True, False], [False, True]],
                eligible=[[True, True], [True, True]], relation=relation, split="test",
                **{key: scores for key in ("mrr", "ap", "recall@20", "recall@100")},
            )
        runs.append(run)
    return module.compare, runs


def test_comparison_uses_disease_pairs_and_requires_ordered_runs(paired_scores):
    compare, runs = paired_scores
    result = compare(runs)
    indication = result["test"]["indication"]
    assert result["unit"] == "disease" and indication["diseases"] == 2
    assert indication["mrr"] == {"difference": 0.25, "ci95": [0.0, 0.5]}
    with pytest.raises(ValueError, match="ordered runs"):
        compare(runs[::-1])
    record = runs[1] / "run.json"
    settings = json.loads(record.read_text())
    settings.pop("test")
    record.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="completed"):
        compare(runs)


@pytest.mark.parametrize("field", ["model_seed", "split_seed", "batch", "sha256", "recipe", "candidates", "torch"])
def test_comparison_rejects_unmatched_run_settings(paired_scores, field):
    compare, runs = paired_scores
    record = runs[1] / "run.json"
    settings = json.loads(record.read_text())
    settings[field] = "mismatch"
    record.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match=f"unmatched {field}"):
        compare(runs)


@pytest.mark.parametrize(
    "field", ["diseases", "drugs", "positive", "eligible", "relation", "split"],
)
def test_comparison_rejects_unmatched_cohort(paired_scores, field):
    compare, runs = paired_scores
    archive = runs[1] / "test-indication.npz"
    with np.load(archive) as saved:
        arrays = dict(saved)
    values = arrays[field]
    if values.dtype.kind == "b":
        arrays[field] = ~values
    elif values.dtype.kind in "US":
        arrays[field] = np.array("mismatch")
    else:
        arrays[field] = values + 1
    np.savez(archive, **arrays)
    with pytest.raises(ValueError, match=f"unmatched {field}"):
        compare(runs)
