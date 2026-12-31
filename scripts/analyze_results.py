"""Paired intervals, control comparisons and failure analysis for the v0.2 L40S runs.

A0 against A0_blind, model seeds 42 and 43, oncology holdout. CPU only. Reads the run folders in
results/l40s, the controls in gpu_kit/controls and the cohort in gpu_kit/data/A0_cp, and writes
docs/reports/results_v0.2.json. Each figure is first reproduced from run.json, comparison.json or
baselines.json, so a changed input fails loudly instead of producing a plausible wrong table.
"""
import json
from collections import Counter, defaultdict

import numpy as np
import polars as pl
from scipy.stats import rankdata

from bpr.kg import ROOT
from bpr.ranking import query_metrics

RUNS = ROOT / "results/l40s"
KIT = ROOT / "gpu_kit"
COHORT = KIT / "data/A0_cp"
OUT = ROOT / "docs/reports/results_v0.2.json"
SEEDS = (42, 43)
ARMS = ("A0", "A0_blind")
RELS = ("indication", "contraindication", "off-label use")
METRICS = ("mrr", "ap", "recall@20", "recall@100")
GROUPS = (("seed42", (42,)), ("seed43", (43,)), ("pooled", SEEDS))
METHODS = ("popularity", "similar_disease_top10")


def run_dir(arm, seed):
    (path,) = RUNS.glob(f"train-{arm}-seed{seed}-*")
    return path


def load(arm, seed, rel):
    with np.load(run_dir(arm, seed) / f"test-{rel.replace(' ', '_')}.npz") as z:
        return {k: z[k] for k in z.files}


def boot(delta):
    """Same resampling as gpu_kit/compare.py: 10,000 disease resamples, seed 42."""
    n = len(delta)
    ix = np.random.default_rng(42).integers(n, size=(10000, n))
    lo, hi = np.quantile(delta[ix].mean(1), [.025, .975])
    return {"diseases": n, "difference": float(delta.mean()), "ci95": [float(lo), float(hi)]}


def ratio_ci(num, den):
    """Disease-clustered 95% interval of sum(num) / sum(den) for pair-level means."""
    n = len(num)
    ix = np.random.default_rng(42).integers(n, size=(10000, n))
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = num[ix].sum(1) / den[ix].sum(1)
    lo, hi = np.nanquantile(draws, [.025, .975])
    return [float(lo), float(hi)]


def candidate_table():
    """Columns: drug, blind_group, blind_degree, label_group, label_degree."""
    return np.loadtxt(COHORT / "candidates.tsv", delimiter="\t", skiprows=1, dtype=np.int64)


def triples(path, relations):
    frame = pl.read_csv(path, separator="\t", has_header=False, new_columns=["a", "r", "b"],
                        schema_overrides={"a": pl.Int64, "r": pl.Utf8, "b": pl.Int64})
    return frame.filter(pl.col("r").is_in(relations))


def labels(path, relation):
    out = defaultdict(set)
    for drug, disease in triples(path, [relation]).select("a", "b").iter_rows():
        out[disease].add(drug)
    return out


def mean_of(data, arm, seeds, rel, metric):
    return np.mean([data[(arm, s, rel)][metric] for s in seeds], axis=0)


def close(a, b, what, tol=1e-9):
    assert abs(a - b) < tol, f"{what}: {a} != {b}"


def paired_contrasts(data):
    out = {}
    for rel in RELS:
        for tag, seeds in GROUPS:
            out[f"{rel}/{tag}"] = {m: boot(mean_of(data, "A0", seeds, rel, m) - mean_of(data, "A0_blind", seeds, rel, m))
                                   for m in METRICS}
    for seed in SEEDS:  # the kit's own comparison.json must be reproduced exactly
        (pair,) = RUNS.glob(f"pair-train-seed{seed}-*")
        kit = json.loads((pair / "comparison.json").read_text())["test"]
        for rel in RELS:
            for m in METRICS:
                mine, theirs = out[f"{rel}/seed{seed}"][m], kit[rel][m]
                close(mine["difference"], theirs["difference"], f"comparison {rel} {m}")
                close(mine["ci95"][0], theirs["ci95"][0], f"comparison {rel} {m} low")
                close(mine["ci95"][1], theirs["ci95"][1], f"comparison {rel} {m} high")
    return out


def control_contrasts(data, ctrl, diseases):
    base = json.loads((KIT / "controls/baselines.json").read_text())["indication"]
    for method in METHODS:
        close(np.mean([ctrl[method][d]["mrr"] for d in diseases]), base[method]["macro_mrr"], f"baseline {method}")
    out = {}
    for tag, seeds in GROUPS:
        out[tag] = {}
        for metric in ("mrr", "recall@20"):
            for arm in ARMS:
                model = mean_of(data, arm, seeds, "indication", metric)
                for method in METHODS:
                    control = np.array([ctrl[method][d][metric] for d in diseases])
                    out[tag][f"{metric}: {arm} minus {method}"] = boot(model - control)
    return out


def unique_subset(data, drugs):
    """The design's alternative-explanation check: positives whose drug has a unique background neighbourhood."""
    groups = candidate_table()[:, 1]
    counts = Counter(groups)
    unique = np.array([counts[g] == 1 for g in groups])
    out, per = {}, {}
    for arm in ARMS:
        for seed in SEEDS:
            z = data[(arm, seed, "indication")]
            subset = z["positive"] & unique
            keep = subset.any(1)
            per[(arm, seed)] = np.array([(1.0 / r[m]).mean() for r, m in zip(z["ranks"][keep], subset[keep])])
            record = json.loads((run_dir(arm, seed) / "run.json").read_text())["test"]["indication"]["blind"]
            close(per[(arm, seed)].mean(), record["unique_macro_mrr"], f"unique macro {arm} {seed}")
            assert int(subset.sum()) == record["unique_pairs"] and int(keep.sum()) == record["unique_diseases"]
            out[f"{arm}/seed{seed}"] = {"pairs": int(subset.sum()), "diseases": int(keep.sum()), "macro_mrr": float(per[(arm, seed)].mean())}
    for tag, seeds in GROUPS:
        a = np.mean([per[("A0", s)] for s in seeds], axis=0)
        b = np.mean([per[("A0_blind", s)] for s in seeds], axis=0)
        out[f"A0 minus A0_blind/{tag}"] = boot(a - b)
    return out


def route_tables(data, ctrl, drugs, diseases):
    """Stratify test pairs by what a path-following model could use from the visible graph."""
    graph = triples(COHORT / "train1.txt", ["disease_disease", "disease_protein", "drug_protein"])
    near, genes, targets = defaultdict(set), defaultdict(set), defaultdict(set)
    for a, r, b in graph.iter_rows():
        (near if r == "disease_disease" else genes if r == "disease_protein" else targets)[a].add(b)
    donors = labels(COHORT / "train2.txt", "indication")

    def flags(disease, drug):
        return (any(drug in donors.get(x, ()) for x in near.get(disease, ())),
                bool(genes.get(disease, set()) & targets.get(drug, set())))

    valid = labels(COHORT / "valid.txt", "indication")  # reproduces the counts in docs/RESEARCH_DESIGN.md
    v = [flags(d, r) for d, rs in valid.items() for r in rs]
    check = {"pairs": len(v), "neighbour": sum(f[0] for f in v), "protein": sum(f[1] for f in v), "both": sum(f[0] and f[1] for f in v)}
    assert check == {"pairs": 882, "neighbour": 450, "protein": 164, "both": 94}, check

    z = data[("A0", 42, "indication")]
    pi, pj = np.argwhere(z["positive"]).T
    pair_disease, pair_drug = diseases[pi], drugs[pj]
    f = np.array([flags(d, r) for d, r in zip(pair_disease, pair_drug)])
    assert int(f[:, 0].sum()) == 205, int(f[:, 0].sum())  # design: 205 of 1,005 test indications
    pop_vec = defaultdict(int)
    for ds in donors.values():
        for r in ds:
            pop_vec[r] += 1
    pop = np.array([pop_vec[r] for r in pair_drug])
    ctrl_rank = {m: {(row["disease"], d): rk for row in ctrl[m].values() for d, rk in zip(row["drug_ids"], row["ranks"])} for m in METHODS}
    fully = candidate_table()[:, 4] == 0

    def without_isolated(zz, drop=fully):  # post hoc: drop edge-less competitors; row-major order matches np.argwhere
        out = []
        for s, e, p in zip(zz["scores"], zz["eligible"], zz["positive"]):
            keep = e & ~(drop & ~p)
            out.append(1.0 / query_metrics(s[keep], p[keep])["ranks"])
        return np.concatenate(out)

    recip = {f"{arm}/seed{s}": 1.0 / data[(arm, s, "indication")]["ranks"][pi, pj] for arm in ARMS for s in SEEDS}
    assert np.allclose(without_isolated(z, np.zeros_like(fully)), recip["A0/seed42"])  # the pair order assumption holds
    alt = {f"{arm}/seed{s}": without_isolated(data[(arm, s, "indication")]) for arm in ARMS for s in SEEDS}
    for table_ in (recip, alt):
        for arm in ARMS:
            table_[f"{arm}/pooled"] = np.mean([table_[f"{arm}/seed{s}"] for s in SEEDS], axis=0)
        for m in METHODS:
            table_[m] = np.array([1.0 / ctrl_rank[m][(d, r)] for d, r in zip(pair_disease, pair_drug)])

    def table(masks, recip):
        rows = {}
        for name, mask in masks.items():
            row = {"pairs": int(mask.sum()), "diseases": len(set(pi[mask]))}
            for key in ("A0/pooled", "A0_blind/pooled", "popularity", "similar_disease_top10"):
                num = np.bincount(pi, weights=recip[key] * mask, minlength=len(diseases))
                den = np.bincount(pi, weights=mask.astype(float), minlength=len(diseases))
                row[key] = {"pair_mrr": float(num.sum() / den.sum()), "ci95": ratio_ci(num, den)}
            rows[name] = row
        return rows

    near_only, gene_only, both = f[:, 0] & ~f[:, 1], ~f[:, 0] & f[:, 1], f[:, 0] & f[:, 1]
    routes = {"neighbour route": f[:, 0], "protein route": f[:, 1], "either route": f[:, 0] | f[:, 1], "no route": ~(f[:, 0] | f[:, 1]),
              "neighbour only": near_only, "protein only": gene_only, "both": both}
    bins = {"drug has 0 training indications": pop == 0, "1 to 2": (pop >= 1) & (pop <= 2), "3 to 9": (pop >= 3) & (pop <= 9), "10 or more": pop >= 10}
    return {"validation_route_check": check, "test_pairs": len(pi),
            "by_route": table(routes, recip), "by_drug_popularity": table(bins, recip),
            "by_route_without_isolated": table(routes, alt), "by_drug_popularity_without_isolated": table(bins, alt)}, pop_vec


def blind_prior(data, ctrl, drugs, diseases, pop_vec):
    """Is the label-blind model ranking drugs the same way for every disease?"""
    pop = np.array([pop_vec[d] for d in drugs], dtype=float)
    pop_rank = rankdata(pop)
    base = json.loads((KIT / "controls/baselines.json").read_text())["indication"]["popularity"]["macro_mrr"]

    def macro(scores, z):
        rows = [query_metrics((scores if scores.ndim == 1 else scores[i])[z["eligible"][i]], z["positive"][i][z["eligible"][i]])["mrr"]
                for i in range(len(z["diseases"]))]
        return float(np.mean(rows))

    z0 = data[("A0", 42, "indication")]
    close(macro(pop, z0), base, "popularity through the model's own eligible masks")
    out = {"popularity_macro_mrr": macro(pop, z0)}
    for arm in ARMS:
        for seed in SEEDS:
            z = data[(arm, seed, "indication")]
            g = z["scores"].mean(0)  # one ranking per model, identical for every disease
            ranks = rankdata(z["scores"], axis=1)
            centred, g_centred = ranks - ranks.mean(1, keepdims=True), rankdata(g) - rankdata(g).mean()
            per_disease = centred @ g_centred / (np.linalg.norm(centred, axis=1) * np.linalg.norm(g_centred))
            p_centred = pop_rank - pop_rank.mean()
            to_pop = centred @ p_centred / (np.linalg.norm(centred, axis=1) * np.linalg.norm(p_centred))
            out[f"{arm}/seed{seed}"] = {
                "own_macro_mrr": float(z["mrr"].mean()),
                "disease_agnostic_macro_mrr": macro(g, z),
                "mean_spearman_with_disease_agnostic_ranking": float(per_disease.mean()),
                "mean_spearman_with_popularity": float(to_pop.mean()),
                "spearman_of_agnostic_ranking_with_popularity": float(np.corrcoef(rankdata(g), pop_rank)[0, 1]),
            }
    return out


def hubs_and_isolation(data, ctrl, drugs, diseases, names):
    """Which drugs fill the top of every ranking, and how much do edge-less candidates cost?

    The sensitivity runs are post hoc. The frozen protocol keeps every candidate in every ranking.
    """
    cand = candidate_table()
    assert np.array_equal(cand[:, 0], drugs)
    background, fully = cand[:, 2] == 0, cand[:, 4] == 0  # no edges without labels / no edges even with labels
    out = {"candidates": len(drugs), "isolated_in_background": int(background.sum()), "isolated_even_with_labels": int(fully.sum()), "hubs": {}}
    for (arm, seed), z in ((k[:2], v) for k, v in data.items() if k[2] == "indication"):
        masked = np.where(z["eligible"], z["scores"], -np.inf)
        top1, top10 = masked.argmax(1), np.argsort(-masked, axis=1)[:, :10]
        first, ten = Counter(top1.tolist()), Counter(top10.ravel().tolist())
        tenth = np.sort(masked, axis=1)[:, -10]
        out["hubs"][f"{arm}/seed{seed}"] = {
            "fully_isolated_max_score_spread_within_a_disease": float(np.ptp(z["scores"][:, fully], axis=1).max()),
            "share_of_diseases_where_the_isolated_score_reaches_the_top10": float((z["scores"][:, fully].max(1) >= tenth).mean()),
            "distinct_top1_drugs": len(first), "top1_share_of_most_common_drug": first.most_common(1)[0][1] / len(top1),
            "top10_slots_held_by_background_isolated": float(background[top10].mean()),
            "top10_slots_held_by_fully_isolated": float(fully[top10].mean()),
            "most_frequent_in_top10": [{"drug": names[int(drugs[j])], "diseases": k, "top1_of": first.get(j, 0),
                                        "background_isolated": bool(background[j]), "fully_isolated": bool(fully[j])} for j, k in ten.most_common(5)]}

    def per_disease(z, drop):  # drop edge-less competitors, but never a drug that is itself a target
        rows = []
        for s, e, p in zip(z["scores"], z["eligible"], z["positive"]):
            keep = e & ~(drop & ~p)
            rows.append(query_metrics(s[keep], p[keep])["mrr"])
        return np.array(rows)

    rule = np.array([ctrl["similar_disease_top10"][d]["mrr"] for d in diseases])
    out["sensitivity"] = {}
    for label, drop in (("all candidates (primary)", np.zeros(len(drugs), dtype=bool)),
                        ("without the 6 drugs isolated even with labels", fully),
                        ("without the 130 drugs isolated in the background", background)):
        mrr = {(a, s): per_disease(data[(a, s, "indication")], drop) for a in ARMS for s in SEEDS}
        pooled = {a: np.mean([mrr[(a, s)] for s in SEEDS], axis=0) for a in ARMS}
        out["sensitivity"][label] = {
            "macro_mrr": {f"{a}/seed{s}": float(v.mean()) for (a, s), v in mrr.items()},
            "A0 minus A0_blind (pooled)": boot(pooled["A0"] - pooled["A0_blind"]),
            "A0 minus similar_disease_top10 (pooled)": boot(pooled["A0"] - rule),
            "A0_blind minus similar_disease_top10 (pooled)": boot(pooled["A0_blind"] - rule)}
    return out


def failure_cases(data, ctrl, drugs, diseases, names):
    z = data[("A0", 42, "indication")]
    per = {arm: mean_of(data, arm, SEEDS, "indication", "mrr") for arm in ARMS}
    for m in METHODS:
        per[m] = np.array([ctrl[m][d]["mrr"] for d in diseases])
    edges = (0.01, 0.1, 0.5)
    out = {"mrr_bins": {k: [int(((v >= lo) & (v < hi)).sum()) for lo, hi in zip((0, *edges), (*edges, 2))] for k, v in per.items()},
           "mrr_bin_edges": ["<0.01", "0.01-0.1", "0.1-0.5", ">=0.5"],
           "a0_below_transfer": int((per["A0"] < per["similar_disease_top10"]).sum()),
           "a0_below_popularity": int((per["A0"] < per["popularity"]).sum()),
           "a0_blind_below_popularity": int((per["A0_blind"] < per["popularity"]).sum()),
           "seed_agreement": {}, "diseases": len(diseases)}
    for arm in ARMS:
        a, b = (data[(arm, s, "indication")]["mrr"] for s in SEEDS)
        out["seed_agreement"][arm] = {"pearson": float(np.corrcoef(a, b)[0, 1]),
                                      "spearman": float(np.corrcoef(rankdata(a), rankdata(b))[0, 1]),
                                      "mean_abs_difference": float(np.abs(a - b).mean())}
    n_pos = z["positive"].sum(1)

    def row(i):
        top = np.argsort(-np.where(z["eligible"][i], z["scores"][i], -np.inf), kind="stable")[:3]
        hits = np.flatnonzero(z["positive"][i])
        return {"disease": int(diseases[i]), "name": names[int(diseases[i])], "positives": int(n_pos[i]),
                **{k: round(float(v[i]), 4) for k, v in per.items()},
                "targets": [{"drug": names[int(drugs[j])], "a0_seed42_rank": int(z["ranks"][i, j])} for j in hits[:3]],
                "a0_seed42_top3": [names[int(drugs[j])] for j in top]}

    order = np.argsort(per["A0"], kind="stable")
    gap = per["similar_disease_top10"] - per["A0"]
    out["a0_worst"] = [row(i) for i in order[:10]]
    out["rule_beats_a0_most"] = [row(i) for i in np.argsort(-gap, kind="stable")[:10]]
    out["a0_beats_rule_most"] = [row(i) for i in np.argsort(gap, kind="stable")[:5]]
    return out


def main():
    if not COHORT.exists():
        raise SystemExit(f"Missing {COHORT.relative_to(ROOT)}. The data files are not in the repository (see the README, section 'What is not included, and why'); this script needs them.")
    data = {(arm, s, rel): load(arm, s, rel) for arm in ARMS for s in SEEDS for rel in RELS}
    z0 = data[("A0", 42, "indication")]
    diseases, drugs = z0["diseases"], z0["drugs"]
    records = {(a, s): json.loads((run_dir(a, s) / "run.json").read_text()) for a in ARMS for s in SEEDS}
    for key, z in data.items():  # every run scores the same diseases, drugs and positives
        if key[2] == "indication":
            assert np.array_equal(z["diseases"], diseases) and np.array_equal(z["positive"], z0["positive"])
        close(z["mrr"].mean(), records[key[:2]]["test"][key[2]]["macro_mrr"], f"run.json macro_mrr {key}")
    ctrl = defaultdict(dict)
    for r in json.loads((KIT / "controls/indication.json").read_text()):
        ctrl[r["method"]][r["disease"]] = r
    assert set(ctrl["popularity"]) == set(diseases.tolist())

    routes, pop_vec = route_tables(data, ctrl, drugs, diseases)
    names = dict(pl.read_csv(COHORT / "entity_all_info.tsv", separator="\t", infer_schema_length=0)
                 .select(pl.col("idx").cast(pl.Int64), "name").iter_rows())
    runs = {f"{a}/seed{s}": {"best_epoch": r["best_epoch"], "model_seed": r["model_seed"], "epochs_trained": len(r["epochs"]),
                             "validation_macro_mrr": [e["validation"]["macro_mrr"] for e in r["epochs"]]}
            for (a, s), r in records.items()}
    result = {"runs": runs, "paired_contrasts": paired_contrasts(data),
              "controls": control_contrasts(data, ctrl, diseases),
              "unique_neighbourhood": unique_subset(data, drugs),
              "routes": routes, "blind_prior": blind_prior(data, ctrl, drugs, diseases, pop_vec),
              "hubs_and_isolation": hubs_and_isolation(data, ctrl, drugs, diseases, names),
              "failure_cases": failure_cases(data, ctrl, drugs, diseases, names)}
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print("self-checks passed; wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
