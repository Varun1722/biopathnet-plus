"""Checks behind the critique of the v0.2 paper (CPU only; needs gpu_kit/data/A0_cp).

1. The ranking function against a brute-force rank on the real score files.
2. Popularity and the gene-overlap rule rebuilt from the training files. They must reproduce baselines.json.
3. The tie convention. The paper ranks a target behind every drug with an equal score. Here also mid-rank and optimistic.
4. Label-free molecular baselines: score = drug targets that are also genes of the test disease. No treatment labels.
5. Intervals that resample clusters of related diseases instead of single diseases.

Run from the project root: uv run python scripts/critique_checks.py. Writes docs/reports/critique_checks_v0.2.json.
Everything here is a post hoc diagnostic. None of it changes the frozen protocol.
"""
import json
from collections import defaultdict

import numpy as np
import polars as pl
import scipy.sparse as sp

from bpr.kg import ROOT
from bpr.ranking import query_metrics

RUNS, KIT = ROOT / "results/l40s", ROOT / "gpu_kit"
COHORT = KIT / "data/A0_cp"
OUT = ROOT / "docs/reports/critique_checks_v0.2.json"
SEEDS, MODES = (42, 43), ("pessimistic", "mid", "optimistic")


def run_dir(arm, seed):
    (path,) = RUNS.glob(f"train-{arm}-seed{seed}-*")
    return path


def load(arm, seed):
    with np.load(run_dir(arm, seed) / "test-indication.npz") as z:
        return {k: z[k] for k in z.files}


def target_ranks(scores, positive, mode="pessimistic"):
    """Rank of each target among the non-targets. 'pessimistic' is the paper's rule: behind every equal score."""
    neg = np.sort(scores[~positive])
    t = scores[positive]
    right, left = np.searchsorted(neg, t, side="right"), np.searchsorted(neg, t, side="left")
    ties = right - left
    return 1 + (len(neg) - right) + {"pessimistic": ties, "mid": ties / 2, "optimistic": 0}[mode]


def per_disease(scores, z, mode="pessimistic"):
    """One MRR per disease, and every pair's reciprocal rank. scores: [diseases, drugs] or one shared [drugs] vector."""
    mrr, recip = [], []
    for i in range(len(z["diseases"])):
        e = z["eligible"][i]
        r = 1.0 / target_ranks((scores if scores.ndim == 1 else scores[i])[e], z["positive"][i][e], mode)
        mrr.append(r.mean())
        recip.append(r)
    return np.array(mrr), np.concatenate(recip)


def read(path, relations):
    frame = pl.read_csv(path, separator="\t", has_header=False, new_columns=["a", "r", "b"],
                        schema_overrides={"a": pl.Int64, "r": pl.Utf8, "b": pl.Int64})
    return frame.filter(pl.col("r").is_in(relations))


def cluster_ci(delta, labels, reps=10000):
    """95% interval of the mean difference when whole clusters of diseases are resampled. Singletons = the paper's bootstrap."""
    _, inv = np.unique(labels, return_inverse=True)
    k = inv.max() + 1
    sums, size = np.bincount(inv, weights=delta), np.bincount(inv).astype(float)
    ix = np.random.default_rng(42).integers(k, size=(reps, k))
    lo, hi = np.quantile(sums[ix].sum(1) / size[ix].sum(1), [.025, .975])
    return [round(float(lo), 4), round(float(hi), 4)]


def components(n, links):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in links:
        parent[find(a)] = find(b)
    return np.array([find(i) for i in range(n)])


def main():
    if not COHORT.exists():
        raise SystemExit(f"Missing {COHORT.relative_to(ROOT)}. The data files are not in the repository (see the README, section 'What is not included, and why'); this script needs them.")
    z0 = load("A0", 42)
    diseases, drugs = z0["diseases"], z0["drugs"]
    with np.load(run_dir("A0", 42) / "valid-1.npz") as v:  # the validation diseases, only used to pick a rule variant
        vz = {k: v[k] for k in v.files}
    n_dis, n_drug = len(diseases), len(drugs)
    col = {int(d): j for j, d in enumerate(drugs)}
    out = {}

    # 1. brute-force rank check of the shared ranking function, on every disease of one real run
    for i in range(n_dis):
        e = z0["eligible"][i]
        s, p = z0["scores"][i][e], z0["positive"][i][e]
        brute = np.array([1 + (s[~p] >= x).sum() for x in s[p]])
        assert np.array_equal(brute, query_metrics(s, p)["ranks"]) and np.array_equal(brute, target_ranks(s, p))
    out["ranking_function_matches_brute_force"] = True

    # 2. baselines rebuilt from the training files
    bg = read(COHORT / "train1.txt", ["disease_protein", "drug_protein", "protein_protein"])
    lab = read(COHORT / "train2.txt", ["indication"])
    pop, donors = np.zeros(n_drug), defaultdict(set)
    for drug, disease in lab.select("a", "b").iter_rows():
        if drug in col:
            pop[col[drug]] += 1
            donors[disease].add(col[drug])
    dp, tg, pp = (bg.filter(pl.col("r") == r).select("a", "b") for r in ("disease_protein", "drug_protein", "protein_protein"))
    prots = {p: i for i, p in enumerate(sorted(set(dp["b"]) | set(tg["b"]) | set(pp["a"]) | set(pp["b"])))}
    dis_ids = sorted(set(dp["a"]) | set(donors) | set(diseases.tolist()) | set(vz["diseases"].tolist()))
    d_idx = {d: i for i, d in enumerate(dis_ids)}

    def sparse(rows, cols, shape):
        return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=shape)

    G = sparse([d_idx[a] for a in dp["a"]], [prots[b] for b in dp["b"]], (len(dis_ids), len(prots)))
    keep = [(col[a], prots[b]) for a, b in tg.iter_rows() if a in col]
    TG = sparse([r for r, _ in keep], [c for _, c in keep], (n_drug, len(prots)))
    PP = sparse([prots[a] for a in pp["a"]], [prots[b] for b in pp["b"]], (len(prots), len(prots)))
    donor_ids = sorted(donors)
    donor_rows = np.array([d_idx[d] for d in donor_ids])
    D = sp.lil_matrix((len(donor_ids), n_drug), dtype=np.float32)
    for k, d in enumerate(donor_ids):
        D[k, sorted(donors[d])] = 1
    D = D.tocsr()
    gene_df = np.asarray(G.sum(0)).ravel()
    idf = np.log((G.shape[0] + 1) / (1 + gene_df)).astype(np.float32)
    n_targets = np.maximum(np.asarray(TG.sum(1)).ravel(), 1)

    n_genes = np.asarray(G.sum(1)).ravel()

    def rule_scores(ids, k=10, weight="count"):
        """The paper's rule: the k training diseases that share most genes with the disease vote for their drugs, weighted by overlap."""
        scores = np.zeros((len(ids), n_drug))
        for i, t in enumerate(ids):
            ov = (G[d_idx[int(t)]] @ G[donor_rows].T).toarray().ravel().astype(float)
            if weight == "jaccard":
                ov = ov / np.maximum(n_genes[d_idx[int(t)]] + n_genes[donor_rows] - ov, 1)
            ov[np.array(donor_ids) == t] = 0
            top = np.argsort(-ov, kind="stable")[:k]
            top = top[ov[top] > 0]
            scores[i] = np.asarray(D[top].multiply(ov[top][:, None]).sum(0)).ravel() if len(top) else 0
        return scores

    rule = rule_scores(diseases)
    mol = {k: np.zeros((n_dis, n_drug)) for k in ("overlap count", "overlap / sqrt(drug targets)", "IDF-weighted overlap", "two-hop (neighbour genes weigh 0.5)")}
    for i, t in enumerate(diseases):
        g = G[d_idx[int(t)]]
        direct = (g @ TG.T).toarray().ravel()
        mol["overlap count"][i] = direct
        mol["overlap / sqrt(drug targets)"][i] = direct / np.sqrt(n_targets)
        mol["IDF-weighted overlap"][i] = (g.multiply(idf) @ TG.T).toarray().ravel()
        mol["two-hop (neighbour genes weigh 0.5)"][i] = ((g + 0.5 * (g @ PP)) @ TG.T).toarray().ravel()

    base = json.loads((KIT / "controls/baselines.json").read_text())["indication"]
    pop_mrr, _ = per_disease(pop, z0)
    rule_mrr, _ = per_disease(rule, z0)
    assert abs(pop_mrr.mean() - base["popularity"]["macro_mrr"]) < 1e-6, pop_mrr.mean()
    assert abs(rule_mrr.mean() - base["similar_disease_top10"]["macro_mrr"]) < 1e-6, rule_mrr.mean()
    out["baselines_reproduced"] = {"popularity": float(pop_mrr.mean()), "similar_disease_top10": float(rule_mrr.mean())}

    # 3. tie convention, for every method
    methods = {"popularity": pop, "gene-overlap rule": rule, **{f"label-free: {k}": v for k, v in mol.items()}}
    arms = {f"{arm}/seed{s}": load(arm, s)["scores"] for arm in ("A0", "A0_blind") for s in SEEDS}
    out["tie_convention_macro_mrr"] = {}
    out["pair_level_mrr_pessimistic"] = {}
    for name, sc in {**arms, **methods}.items():
        out["tie_convention_macro_mrr"][name] = {m: round(float(per_disease(sc, z0, m)[0].mean()), 4) for m in MODES}
        out["pair_level_mrr_pessimistic"][name] = round(float(per_disease(sc, z0)[1].mean()), 4)

    # 4. label-free molecular baselines against the models (paper's convention, pooled over seeds)
    a0 = np.mean([per_disease(arms[f"A0/seed{s}"], z0)[0] for s in SEEDS], axis=0)
    blind = np.mean([per_disease(arms[f"A0_blind/seed{s}"], z0)[0] for s in SEEDS], axis=0)
    singles = np.arange(n_dis)
    out["label_free_vs_blind"] = {}
    for k, v in mol.items():
        m = per_disease(v, z0)[0]
        out["label_free_vs_blind"][k] = {"macro_mrr": round(float(m.mean()), 4), "minus_A0_blind": round(float((m - blind).mean()), 4),
                                         "ci95": cluster_ci(m - blind, singles), "diseases_scoring_above_blind": int((m > blind).sum())}

    # 5. clusters of related diseases
    pos = [set(np.flatnonzero(z0["positive"][i]).tolist()) for i in range(n_dis)]
    treats = defaultdict(int)
    for s in pos:
        for d in s:
            treats[d] += 1
    pairs = [(i, j) for i in range(n_dis) for j in range(i + 1, n_dis)]
    dd = read(COHORT / "train1.txt", ["disease_disease"])
    pos_of = {int(d): i for i, d in enumerate(diseases)}
    links = {"share any test drug": [(i, j) for i, j in pairs if pos[i] & pos[j]],
             "share a test drug that treats 5 or fewer test diseases": [(i, j) for i, j in pairs if any(treats[d] <= 5 for d in pos[i] & pos[j])],
             "directly linked in the disease graph": [(pos_of[a], pos_of[b]) for a, b in dd.select("a", "b").iter_rows() if a in pos_of and b in pos_of],
             "test-drug sets overlap (Jaccard 0.5 or more)": [(i, j) for i, j in pairs if pos[i] & pos[j] and len(pos[i] & pos[j]) / len(pos[i] | pos[j]) >= 0.5]}
    contrasts = {"A0 minus A0_blind": a0 - blind, "A0_blind minus popularity": blind - pop_mrr, "A0 minus gene-overlap rule": a0 - rule_mrr}
    out["clusters"] = {}
    for scheme, edges in {"each disease on its own (the paper)": [], **links}.items():
        labels = components(n_dis, edges)
        sizes = np.bincount(np.unique(labels, return_inverse=True)[1])
        out["clusters"][scheme] = {"clusters": int(len(sizes)), "largest": int(sizes.max()), "singletons": int((sizes == 1).sum()),
                                   **{name: {"difference": round(float(d.mean()), 4), "ci95": cluster_ci(d, labels)} for name, d in contrasts.items()}}

    # pair level: every test pair counts once, so diseases with many test drugs weigh more
    recip = {arm: np.mean([per_disease(arms[f"{arm}/seed{s}"], z0)[1] for s in SEEDS], axis=0) for arm in ("A0", "A0_blind")}
    recip["popularity"], recip["gene-overlap rule"] = per_disease(pop, z0)[1], per_disease(rule, z0)[1]
    pair_disease = np.concatenate([[i] * int(z0["positive"][i].sum()) for i in range(n_dis)])
    assert len(pair_disease) == len(recip["A0"])
    pair_contrasts = {"A0 minus A0_blind": recip["A0"] - recip["A0_blind"], "A0_blind minus popularity": recip["A0_blind"] - recip["popularity"],
                      "A0 minus gene-overlap rule": recip["A0"] - recip["gene-overlap rule"]}
    out["pair_level"] = {"pairs": len(pair_disease), "mean_reciprocal_rank": {k: round(float(v.mean()), 4) for k, v in recip.items()}, "clusters": {}}
    for scheme, edges in {"each disease on its own (the paper)": [], **links}.items():
        labels = components(n_dis, edges)[pair_disease]
        out["pair_level"]["clusters"][scheme] = {name: {"difference": round(float(d.mean()), 4), "ci95": cluster_ci(d, labels)} for name, d in pair_contrasts.items()}

    # 6. post hoc looks suggested by the reviews. The bins use the test labels, so they describe the benchmark, not a method.
    names = dict(pl.read_csv(COHORT / "entity_all_info.tsv", separator="\t", infer_schema_length=0).select(pl.col("idx").cast(pl.Int64), "name").iter_rows())
    models = {"A0": a0, "A0_blind": blind, "popularity": pop_mrr, "gene-overlap rule": rule_mrr}
    n_pairs = np.array([len(p) for p in pos])
    near = np.array([max(len(pos[i] & t) / len(pos[i] | t) for t in donors.values()) for i in range(n_dis)])
    out["novelty"] = {"by_nearest_training_disease_drug_set_jaccard": {}}
    for lo, hi in ((0, .2), (.2, .5), (.5, .8), (.8, 1.01)):
        m = (near >= lo) & (near < hi)
        out["novelty"]["by_nearest_training_disease_drug_set_jaccard"][f"{lo} to {min(hi, 1)}"] = {
            "diseases": int(m.sum()), "share_of_pairs": round(float(n_pairs[m].sum() / n_pairs.sum()), 3), **{k: round(float(v[m].mean()), 4) for k, v in models.items()}}
    out["novelty"]["diseases_with_jaccard_0.8_or_more"] = int((near >= .8).sum())
    out["novelty"]["share_of_pairs_with_jaccard_0.8_or_more"] = round(float(n_pairs[near >= .8].sum() / n_pairs.sum()), 3)
    out["test_set_shape"] = {"distinct_positive_sets": len({frozenset(p) for p in pos}), "diseases_with_one_test_drug": int((n_pairs == 1).sum()),
                             "diseases_holding_half_of_the_pairs": int(np.searchsorted(np.cumsum(np.sort(n_pairs)[::-1]), n_pairs.sum() / 2) + 1)}
    heme_words = ("leukemi", "leukaemi", "lymphom", "myelom", "myelodysplas", "hodgkin", "myeloproliferative", "waldenstr", "plasmacytoma", "polycythemia", "thrombocythemia", "macroglobulin", "myelofibrosis")
    heme = np.array([any(w in names[int(d)].lower() for w in heme_words) for d in diseases])
    out["haematological_by_name_vs_other"] = {label: {"diseases": int(m.sum()), "pairs": int(n_pairs[m].sum()), **{k: round(float(v[m].mean()), 4) for k, v in models.items()},
                                                      "A0 minus rule": {"difference": round(float((a0 - rule_mrr)[m].mean()), 4), "ci95": cluster_ci((a0 - rule_mrr)[m], np.arange(m.sum()))}}
                                              for label, m in (("haematological", heme), ("other", ~heme))}
    steroid_words = ("prednis", "cortison", "dexamethasone", "betamethasone", "triamcinolone", "hydrocortisone", "fluocin", "clobetasol", "mometasone", "budesonide",
                     "fludrocortisone", "halobetasol", "desonide", "fluorometholone", "loteprednol", "difluprednate", "amcinonide", "diflorasone", "fluticasone",
                     "beclomethasone", "ciclesonide", "paramethasone", "deflazacort", "halcinonide", "alclometasone", "desoximetasone", "flumethasone", "fluandren")
    is_steroid = np.array([any(w in names[int(d)].lower() for w in steroid_words) for d in drugs])
    has = (z0["positive"] & is_steroid).sum(1) > 0
    out["corticosteroids_by_name"] = {"steroid_drugs_among_candidates": int(is_steroid.sum()), "test_pairs": int((z0["positive"] & is_steroid).sum()), "diseases_with_one": int(has.sum()),
                                      "outside_those_diseases": {**{k: round(float(v[~has].mean()), 4) for k, v in models.items()},
                                                                 "A0 minus A0_blind": {"difference": round(float((a0 - blind)[~has].mean()), 4), "ci95": cluster_ci((a0 - blind)[~has], np.arange((~has).sum()))}}}
    neoplasm_words = ("cancer", "carcinoma", "neoplasm", "tumor", "tumour", "leukemi", "leukaemi", "lymphom", "sarcoma", "melanoma", "glioma", "blastoma", "myeloma", "myelodysplas", "adenoma", "hodgkin")
    train_dis = [d for d in donors if any(w in names[int(d)].lower() for w in neoplasm_words)]
    out["neoplasm_like_diseases_still_in_training"] = {"diseases": len(train_dis), "indication_pairs": int(sum(len(donors[d]) for d in train_dis)),
                                                       "all_training_diseases_with_an_indication": len(donors)}
    cand = np.loadtxt(COHORT / "candidates.tsv", delimiter="\t", skiprows=1, dtype=np.int64)
    out["edge_less_drugs"] = [{"drug": names[int(drugs[j])], "test_pairs": int(z0["positive"][:, j].sum()),
                               "diseases": [names[int(diseases[i])] for i in np.flatnonzero(z0["positive"][:, j])][:4]} for j in np.flatnonzero(cand[:, 4] == 0)]
    grid = [(k, w) for k in (3, 5, 10, 20, 50) for w in ("count", "jaccard")]
    val = {f"top{k} {w}": float(per_disease(rule_scores(vz["diseases"], k, w), vz)[0].mean()) for k, w in grid}
    best = max(val, key=val.get)
    kb, wb = int(best.split()[0][3:]), best.split()[1]
    chosen = per_disease(rule_scores(diseases, kb, wb), z0)
    out["rule_variants"] = {"validation_macro_mrr": {k: round(v, 4) for k, v in val.items()}, "chosen_on_validation": best,
                            "per_disease_macro_mrr_of_chosen": [round(float(x), 6) for x in chosen[0]],
                            "test_macro_mrr_of_chosen": round(float(chosen[0].mean()), 4), "test_pair_mrr_of_chosen": round(float(chosen[1].mean()), 4),
                            "A0 minus chosen (per disease)": {"difference": round(float((a0 - chosen[0]).mean()), 4), "ci95": cluster_ci(a0 - chosen[0], np.arange(n_dis))},
                            "A0 minus chosen (per pair)": {"difference": round(float((recip["A0"] - chosen[1]).mean()), 4), "ci95": cluster_ci(recip["A0"] - chosen[1], pair_disease)}}

    # A0 is trained with the other labels of the same disease visible in the graph; a test disease has none.
    lab_all = read(COHORT / "train2.txt", ["indication", "contraindication", "off-label use"])
    with_n = lab_all.join(lab_all.group_by("b").len().rename({"len": "n"}), on="b")
    out["training_labels_with_another_label_of_the_same_disease"] = round(float((with_n["n"] > 1).mean()), 4)

    # well-known first-line drugs of common cancers (chosen after the clinical review, not a random sample)
    ctrl_rank = {r["disease"]: dict(zip(r["drug_ids"], r["ranks"])) for r in json.loads((KIT / "controls/indication.json").read_text()) if r["method"] == "similar_disease_top10"}
    model_ranks = {(a, s): load(a, s)["ranks"] for a in ("A0", "A0_blind") for s in SEEDS}
    by_disease = {names[int(d)].lower(): i for i, d in enumerate(diseases)}
    by_drug = {names[int(d)].lower(): j for j, d in enumerate(drugs)}
    out["known_examples"] = []
    for disease, drug in (("HER2 positive breast carcinoma", "trastuzumab"), ("HER2 positive breast carcinoma", "pertuzumab"), ("non-small cell lung carcinoma (disease)", "gefitinib"),
                          ("pancreatic adenocarcinoma", "gemcitabine"), ("brain glioblastoma", "temozolomide"), ("chronic myelogenous leukemia", "imatinib"),
                          ("ovarian cancer", "cisplatin"), ("non-hodgkin lymphoma", "rituximab")):
        i = by_disease.get(disease.lower()) or next(v for k, v in by_disease.items() if k.startswith(disease.lower()))
        j = by_drug[drug]
        assert z0["positive"][i, j], (disease, drug)
        out["known_examples"].append({"disease": names[int(diseases[i])], "drug": drug, "rule": int(ctrl_rank[int(diseases[i])][int(drugs[j])]),
                                      **{f"{a}_seed{s}": int(model_ranks[(a, s)][i, j]) for a in ("A0", "A0_blind") for s in SEEDS}})

    # training loss per epoch (not in the paper)
    out["mean_training_loss_per_epoch"] = {r.name.split("-bs8")[0]: [round(e["mean_loss"], 3) for e in json.loads((r / "run.json").read_text())["epochs"]]
                                           for r in sorted(RUNS.glob("*-seed4[23]-bs8-*")) if (r / "run.json").exists() and not r.name.startswith("pair")}
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
