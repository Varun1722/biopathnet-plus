"""Build zero-shot disease-area arms (BioPathNet format) for graphs orig / plus.

A0_primekg   : original PrimeKG graph + its native labels (BioPathNet/TxGNN protocol re-implemented).
A1_plus      : PrimeKG-Plus graph + ORIGINAL labels carried over to Plus nodes (isolates the graph effect).
Both arms share held-out diseases (member level), evaluation truth pairs and seed. A0 also gets
`test_common.txt` = the subset of its test pairs that exist in A1's node space, so that every arm can be scored
on identical pairs.
"""
from __future__ import annotations

import sys
import time

import polars as pl

from .areas import AREA_DOID
from .arms import VERSION, RELEASE, Graph, build_area_arm, eval_truth, write_bpn



def build(areas: list[str], seeds: list[int], arms: list[str]) -> list[dict]:
    orig, plus = Graph("orig"), Graph("plus")
    sup_plus = plus.map_node_labels(orig, orig.labels)
    print(f"orig labels {orig.labels.height} -> plus-carried {sup_plus.height} "
          f"(plus-native {plus.labels.height})", flush=True)
    dm, gm = plus.disease_map_from(orig), plus.drug_map_from(orig)
    rows = []
    for area in areas:
        for seed in seeds:
            for arm in arms:
                t = time.time()
                holdout = "clean"
                if arm == "A0_primekg":
                    g, sup = orig, None
                elif arm == "A0q_primekg_published_split":
                    g, sup, holdout = orig, None, "txgnn"
                elif arm == "A1_plus":
                    g, sup = plus, sup_plus
                else:
                    raise ValueError(arm)
                res, _ = build_area_arm(g, orig, area, sup, seed, holdout=holdout)
                out = RELEASE / VERSION / "zs_area" / arm / f"{area}_{seed}"
                meta = {"arm": arm, "area": area, "seed": seed, "graph": g.name, "version": VERSION,
                        "holdout": holdout, "double_homogeneous": True}
                counts = write_bpn(res, g, out, g.homo, meta)
                if arm == "A0_primekg":
                    truth, _R, _T = eval_truth(orig, area)
                    common = truth.join(dm, left_on="y_index", right_on="src_node").join(gm, left_on="x_index", right_on="src_drug")
                    common.select("x_index", "relation", "y_index").sort("x_index", "relation", "y_index").write_csv(out / "test_common.txt", separator="\t", include_header=False)
                    counts["test_common_triples"] = common.height
                rows.append({"arm": arm, "area": area, "seed": seed, **{k: v for k, v in counts.items() if not k.endswith("_by_relation")}})
                print(f"{arm:12s} {area:20s} seed={seed} train1={counts['train1_triples']:>8d} train2={counts['train2_triples']:>6d} "
                      f"valid={counts['valid_triples']:>5d} test={counts['test_triples']:>5d} "
                      f"common={counts.get('test_common_triples', counts['test_triples'])} ({time.time()-t:.0f}s)", flush=True)
    return rows


if __name__ == "__main__":
    areas = sys.argv[1].split(",") if len(sys.argv) > 1 else list(AREA_DOID)
    build(areas, [42], ["A0_primekg", "A0q_primekg_published_split", "A1_plus"])
