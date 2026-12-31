"""Prepare the paired oncology experiment plus the A0q protocol diagnostic."""
import json
import shutil

import numpy as np
import polars as pl

from bpr.arms import RELEASE, VERSION, Graph
from bpr.audit import audit
from bpr.kg import ROOT
from bpr.validate import _read, validate
from bpr.variants import make_variant

KIT = ROOT / "gpu_kit"
BASE = RELEASE / VERSION
AREA = "cell_proliferation"
ARMS = {"A0": "A0_primekg", "A0q": "A0q_primekg_published_split"}


def neighborhoods(graph, drugs):
    """Exact sorted (direction, relation, neighbor) multisets including inverse messages."""
    blocks = []
    for sense, (head, tail) in enumerate((("a", "b"), ("b", "a"))):
        block = graph.filter(pl.col(head).is_in(drugs))
        blocks.append(block.select(pl.col(head).alias("id"), pl.col(tail).alias("neighbor"),
                                   pl.col("r"), pl.lit(sense).alias("side")))
    edges = pl.concat(blocks)
    code = {r: i for i, r in enumerate(sorted(set(edges["r"])))}
    edges = edges.with_columns(pl.col("r").replace_strict(code).alias("r")).sort("id", "side", "r", "neighbor")
    data = edges.to_numpy().astype(np.int64)
    pos = np.searchsorted(data[:, 0], np.array(drugs))
    groups = {}
    result = {}
    for drug, start, stop in zip(drugs, pos, [*pos[1:], len(data)]):
        key = data[start:stop, 1:].tobytes()
        result[drug] = (groups.setdefault(key, drug), int(stop - start))
    return result


def prepare_arm(name, source, path):
    make_variant(source, path, "lite_supported")
    validate(path)
    info = pl.read_csv(path / "entity_all_info.tsv", separator="\t", infer_schema_length=0)
    drugs = sorted(info.filter(pl.col("node_type") == "drug")["idx"].cast(pl.Int64))
    t1, t2, va, te = [_read(path / f"{s}.txt") for s in ("train1", "train2", "valid", "test")]
    background = neighborhoods(t1, drugs)
    labels = neighborhoods(pl.concat([t1, t2]), drugs)
    with (path / "candidates.tsv").open("w") as f:
        print("drug", "blind_group", "blind_degree", "label_group", "label_degree", sep="\t", file=f)
        for d in drugs:
            print(d, *background[d], *labels[d], sep="\t", file=f)
    print(name, "candidates", len(drugs), "isolated in background", sum(deg == 0 for _, deg in background.values()))
    return set(drugs), te, pl.concat([t2, va, te])


def main():
    paths = {name: KIT / "data" / f"{name}_cp" for name in ARMS}
    datasets = [prepare_arm(name, BASE / "zs_area" / arm / f"{AREA}_42", paths[name]) for name, arm in ARMS.items()]
    # Validation is drawn after random masking. Exclude masked known labels on those
    # diseases from evaluation competitors without restoring them to either graph.
    valid = _read(paths["A0"] / "valid.txt")
    raw = Graph("orig").labels.select(pl.col("x_index").alias("a"), pl.col("relation").alias("r"),
                                      pl.col("y_index").alias("b"))
    filters = raw.join(valid.select("b").unique(), on="b", how="semi").join(valid, on=valid.columns, how="anti")
    filters.sort(valid.columns).write_csv(paths["A0"] / "validation_filters.tsv", separator="\t", include_header=False)
    (drugs, test, known), (qd, qt, qk) = datasets
    report = KIT / "controls"
    report.mkdir(exist_ok=True)
    common = sorted(drugs & qd)
    shared = test.join(qt, on=test.columns, how="semi").sort(test.columns)
    union = pl.concat([known, qk]).unique().sort(test.columns)
    holdout = pl.read_parquet(BASE / "tables/area_holdout_nodes_orig.parquet")
    donors = sorted(holdout.filter((pl.col("area") == AREA) & pl.col("in_holdout_clean"))["node_index_orig"])
    shared.write_csv(report / "protocol_targets.tsv", separator="\t")
    union.write_csv(report / "protocol_known.tsv", separator="\t")
    for name, ids in (("protocol_candidates", common), ("area_donors", donors)):
        (report / f"{name}.txt").write_text("".join(f"{d}\n" for d in ids))
    results = {}
    for rel in ("indication", "contraindication", "off-label use"):
        results[rel] = audit(paths["A0"], relation=rel, query_file=report / f"{rel.replace(' ', '_')}.json")
    for name, arm, exclude in (("common_A0", "A0", []), ("common_A0q", "A0q", []),
                               ("common_A0q_donors_removed", "A0q", donors)):
        results[name] = audit(paths[arm], candidates=common, targets=shared, known=union, exclude_donors=exclude,
                              query_file=report / f"{name}.json")
    for name, result in results.items():
        print(name, result["test_pairs"], result["test_diseases"], result["candidates"],
              result["popularity"]["macro_mrr"], result["similar_disease_top10"]["macro_mrr"])
    (report / "baselines.json").write_text(json.dumps(results, indent=2, sort_keys=True))
    shutil.copyfile(ROOT / "src/bpr/ranking.py", KIT / "ranking.py")


if __name__ == "__main__":
    main()
