"""Independent regression tests for the scoring and data contracts."""
import json

import numpy as np
import polars as pl
import pytest

from bpr.ranking import query_metrics, summarize
from bpr.split import area_split, split_valid, two_hop_mask
from bpr.variants import make_variant


@pytest.mark.parametrize("leaves", [127, 128, 255, 256])
def test_two_hops_through_high_degree_hub(leaves):
    hub, second, third, disconnected = range(leaves, leaves + 4)
    seeds = np.arange(leaves)
    # Edges arrive in either orientation. The second hop is the last eligible vertex.
    src = np.concatenate((seeds[::2], np.full(leaves // 2, hub), [second, second]))
    dst = np.concatenate((np.full((leaves + 1) // 2, hub), seeds[1::2], [hub, third]))
    expected = np.ones(disconnected + 1, dtype=bool)
    expected[[third, disconnected]] = False

    actual = two_hop_mask(src, dst, len(expected), seeds)
    np.testing.assert_array_equal(actual, expected)


def test_two_hops_count_duplicate_edges_once_for_reachability():
    src = np.array([0] * 256 + [2, 2])
    dst = np.array([1] * 256 + [1, 3])
    actual = two_hop_mask(src, dst, 5, np.array([0, 4]))
    np.testing.assert_array_equal(actual, [True, True, True, False, True])


def test_validation_controls_whole_diseases_and_preserves_rows():
    pool = pl.DataFrame(
        [(rel, drug, disease)
         for disease in range(20, 36)
         for rel in ("indication", "contraindication", "off-label use")
         for drug in range(3)],
        schema=["relation", "x_index", "y_index"],
        orient="row",
    )
    train, valid = split_valid(pool, seed=42)

    assert train.height and valid.height
    assert not set(train["y_index"]) & set(valid["y_index"])
    assert pl.concat([train, valid]).sort(pool.columns).equals(pool.sort(pool.columns))

    shuffled_train, shuffled_valid = split_valid(pool.reverse(), seed=42)
    assert train.sort(pool.columns).equals(shuffled_train.sort(pool.columns))
    assert valid.sort(pool.columns).equals(shuffled_valid.sort(pool.columns))

    old_train, old_valid = split_valid(pool, seed=42, pair_disjoint=False)
    assert set(old_train["y_index"]) & set(old_valid["y_index"])
    assert pl.concat([old_train, old_valid]).sort(pool.columns).equals(pool.sort(pool.columns))

    test = pool.filter(pl.col("y_index") == 35)
    background = pl.DataFrame(
        [("disease_protein", disease, 36) for disease in range(20, 36)],
        schema=pool.schema,
        orient="row",
    )
    result = area_split(background, 37, pool, {35}, test, 42, 2 * (len(pool) + len(background)), set())
    assert 35 not in result.train["y_index"] and 35 not in result.valid["y_index"]
    assert result.test.sort(pool.columns).equals(test.sort(pool.columns))


@pytest.mark.parametrize("seed", [0, 9])
def test_validation_reserves_a_disease_when_only_two_are_available(seed):
    pool = pl.DataFrame({
        "relation": ["indication"] * 2,
        "x_index": [0, 0],
        "y_index": [20, 21],
    })
    train, valid = split_valid(pool, seed)
    assert train.height == valid.height == 1
    assert train["y_index"].item() != valid["y_index"].item()


def test_validation_keeps_the_only_disease_in_training():
    pool = pl.DataFrame({
        "relation": ["indication"],
        "x_index": [0],
        "y_index": [20],
    })
    train, valid = split_valid(pool, seed=42)
    assert train.equals(pool)
    assert valid.equals(pool.clear())


@pytest.mark.parametrize(
    "seed,drawn_rows,hidden_background,hidden_labels",
    [
        (21, 1, set(), True),
        (0, 1, set(), False),
        (23, 1, set(), False),
        (69, 2, {"disease_disease"}, False),
        (11, 1, {"disease_protein"}, False),
        (5, 1, set(), False),
    ],
    ids=[
        "parallel-forward", "parallel-reverse", "homogeneous-one-way", "homogeneous-two-way",
        "heterogeneous-forward", "heterogeneous-reverse",
    ],
)
def test_masking_samples_directed_rows_and_hides_parallel_relations_together(
    seed, drawn_rows, hidden_background, hidden_labels,
):
    schema = ["relation", "x_index", "y_index"]
    background = pl.DataFrame(
        [("disease_disease", 30, 31), ("disease_protein", 30, 40), ("protein_protein", 40, 41)],
        schema=schema,
        orient="row",
    )
    labels = pl.DataFrame(
        [("contraindication", 10, 31), ("indication", 10, 31)],
        schema=schema,
        orient="row",
    )
    # The directed rows of the five eligible edges are indexed 0–4 and 5–9.
    result = area_split(
        background, 42, labels, {30}, labels.clear(), seed, drawn_rows * 20,
        {"disease_disease", "protein_protein"},
    )

    assert result.stats["n_draw_directed_rows"] == drawn_rows
    assert set(background["relation"]) - set(result.brg["relation"]) == hidden_background
    expected_labels = set(labels["relation"]) if hidden_labels else set()
    assert set(result.hidden_labels["relation"]) == expected_labels
    assert set(result.train["relation"]) == set(labels["relation"]) - expected_labels


def test_mrr_filters_other_positives_and_ap_groups_tied_scores():
    stats = query_metrics(
        np.array([0.1, 0.8, 0.9, 0.8, 0.9]),
        np.array([True, False, True, True, False]),
    )
    np.testing.assert_array_equal(stats["ranks"], [3, 2, 3])
    assert stats["mrr"] == pytest.approx(7 / 18)
    assert stats["ap"] == pytest.approx(8 / 15)


@pytest.mark.parametrize("tied", [False, True])
def test_recall_counts_only_whole_ties_within_the_cutoff(tied):
    scores = np.arange(105, 0, -1, dtype=float)
    positives = np.zeros(len(scores), dtype=bool)
    positives[[0, 19, 99, 104]] = True
    if tied:
        scores[20] = scores[19]
        scores[100] = scores[99]

    stats = query_metrics(scores, positives)
    assert stats["recall@20"] == (0.25 if tied else 0.50)
    assert stats["recall@100"] == (0.50 if tied else 0.75)


@pytest.mark.parametrize(
    "scores,positives,reason",
    [
        ([1.0, 0.0], [False, False], "positive"),
        ([], [], "positive"),
        ([1.0, 0.0], [True], "shape"),
        ([[1.0, 0.0]], [[True, False]], "shape"),
        ([1.0, np.nan], [True, False], "finite"),
        ([np.inf, 0.0], [True, False], "finite"),
        ([1.0, -np.inf], [True, False], "finite"),
    ],
    ids=["empty-positive", "empty-pool", "unaligned", "matrices", "nan", "posinf", "neginf"],
)
def test_invalid_query_input_fails(scores, positives, reason):
    with pytest.raises(ValueError, match=reason):
        query_metrics(np.array(scores), np.array(positives, dtype=bool))


def test_query_requires_boolean_positive_mask():
    with pytest.raises(ValueError, match="Boolean"):
        query_metrics(np.array([1.0, 0.0]), np.array([1, 0]))


def test_summary_keeps_macro_and_pair_metrics_distinct():
    short_query = query_metrics(np.array([0.9, 0.5]), np.array([True, False]))
    long_query = query_metrics(np.array([0.9, 0.5, 0.2]), np.array([False, True, True]))
    result = summarize([short_query, long_query])
    assert result["diseases"] == 2 and result["pairs"] == 3
    assert result["macro_mrr"] == pytest.approx(3 / 4)
    assert result["pair_mrr"] == pytest.approx(2 / 3)
    assert result["ap"] == pytest.approx(19 / 24)
    assert result["hits@1"] == pytest.approx(1 / 3)

    with pytest.raises(ValueError, match="empty evaluation"):
        summarize([])


@pytest.fixture
def full_graph(tmp_path):
    source = tmp_path / "full"
    source.mkdir()
    kept = [
        "10\tdrug_protein\t50", "11\tdrug_protein\t50", "61\tdisease_protein\t50",
        "11\tdrug_drug\t12", "12\tdrug_drug\t11",
        "10\tdrug_drug\t13", "13\tdrug_drug\t10",
        "10\tdrug_drug\t14", "14\tdrug_drug\t10",
    ]
    pruned = ["10\tdrug_drug\t11", "11\tdrug_drug\t10"]
    (source / "train1.txt").write_text("\n".join(kept + pruned) + "\n")
    labels = {
        "train2.txt": "13\tindication\t60\n",
        "valid.txt": "11\tindication\t62\n",
        "test.txt": "12\tindication\t61\n",
    }
    for name, text in labels.items():
        (source / name).write_text(text)

    node_types = {10: 4, 11: 4, 12: 4, 13: 4, 14: 4, 50: 7, 60: 3, 61: 3, 62: 3}
    (source / "entity_types.txt").write_text("".join(f"{node}\t{kind}\n" for node, kind in node_types.items()))
    (source / "entity_names.txt").write_text("".join(f"{node}\tNode {node}\n" for node in node_types))
    type_names = {3: "disease", 4: "drug", 7: "gene/protein"}
    (source / "entity_all_info.tsv").write_text(
        "idx\tnode_id\tname\tnode_type\ttype_id\tnode_source\n"
        + "".join(f"{node}\t{node}\tNode {node}\t{type_names[kind]}\t{kind}\ttest\n"
                  for node, kind in node_types.items())
    )
    (source / "split_stats.json").write_text(json.dumps({
        "train1_triples": 11, "entities": len(node_types), "brg_edges": 7,
        "train2_triples": 1, "valid_triples": 1, "test_triples": 1,
        "train1_by_relation": {"drug_drug": 8, "drug_protein": 2, "disease_protein": 1},
    }))
    return source, kept, labels, node_types


def test_lite_supported_uses_background_support_and_preserves_vocabulary(tmp_path, full_graph):
    source, kept, labels, node_types = full_graph
    destination = tmp_path / "lite"
    make_variant(source, destination, "lite_supported")

    assert sorted((destination / "train1.txt").read_text().splitlines()) == sorted(kept)
    for name in (*labels, "entity_types.txt", "entity_names.txt", "entity_all_info.tsv"):
        assert (destination / name).read_bytes() == (source / name).read_bytes()
    stats = json.loads((destination / "split_stats.json").read_text())
    assert stats["train1_triples"] == len(kept)
    assert stats["entities"] == len(node_types)
    assert stats["train1_by_relation"] == {"drug_drug": 6, "drug_protein": 2, "disease_protein": 1}
    assert stats["brg_edges"] == 6


def test_lite_noddi_drops_only_unused_vocabulary_rows(tmp_path, full_graph):
    source, kept, _, node_types = full_graph
    destination = tmp_path / "lite"
    make_variant(source, destination, "lite_noddi")
    assert sorted((destination / "train1.txt").read_text().splitlines()) == sorted(
        row for row in kept if "\tdrug_drug\t" not in row
    )
    stats = json.loads((destination / "split_stats.json").read_text())
    assert stats["entities"] == len(node_types) - 1
    assert (destination / "entity_types.txt").read_text().splitlines() == [
        f"{node}\t{kind}" for node, kind in node_types.items() if node != 14
    ]


@pytest.mark.parametrize("metadata_row", ["missing", "unused", "duplicate_replaces_active_id"])
def test_lite_supported_rejects_mismatched_metadata(tmp_path, full_graph, metadata_row):
    source, _, _, _ = full_graph
    metadata = source / "entity_types.txt"
    rows = metadata.read_text().splitlines()
    if metadata_row == "missing":
        rows.remove("14\t4")
    elif metadata_row == "unused":
        rows.append("99\t4")
    else:
        rows[rows.index("14\t4")] = "13\t4"
    metadata.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="entity_types.txt does not match active graph IDs"):
        make_variant(source, tmp_path / "lite", "lite_supported")


def test_variant_rejects_unsupported_recipe_and_in_place_writes(tmp_path, full_graph):
    source, _, _, _ = full_graph
    with pytest.raises(ValueError, match="unknown recipe"):
        make_variant(source, tmp_path / "lite", "unknown recipe")
    with pytest.raises(ValueError, match="own directory"):
        make_variant(source, source, "lite_supported")
