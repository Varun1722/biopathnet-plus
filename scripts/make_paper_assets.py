"""Numbers, tables and figures for the paper, generated from the analysis JSON and the run folders.

Run from the repository root:  uv run --with matplotlib python scripts/make_paper_assets.py
Writes paper/generated/*.tex (macros and tables) and paper/figures/*.pdf. The paper text never types a
result by hand: it uses the macros in numbers.tex, so a rerun of the analysis updates the paper.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/l40s"
PAPER = ROOT / "paper"
J = json.loads((ROOT / "docs/reports/results_v0.2.json").read_text())
SEEDS = {"A": 42, "B": 43}  # macro suffix -> model seed
GENERATED, FIGURES = PAPER / "generated", PAPER / "figures"
GENERATED.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
COLORS = {"A0": "#1f6fb4", "A0-blind": "#d9822b", "Popularity": "#9a9a9a", "Gene-overlap rule": "#5a5a5a"}


def num(x, plus=False, digits=3):
    sign = "$-$" if x < 0 else ("$+$" if plus else "")
    return f"{sign}{abs(x):.{digits}f}"


def interval(d, plus=True, digits=3):
    return f"{num(d['difference'], plus, digits)} (95\\% CI {num(d['ci95'][0], False, digits)} to {num(d['ci95'][1], False, digits)})"


def run_dir(arm, seed):
    (path,) = RUNS.glob(f"train-{arm}-seed{seed}-*")
    return path


def per_disease(arm, seed):
    with np.load(run_dir(arm, seed) / "test-indication.npz") as z:
        return z["diseases"], z["mrr"]


def boot_ci(values):
    n = len(values)
    ix = np.random.default_rng(42).integers(n, size=(10000, n))
    return np.quantile(values[ix].mean(1), [.025, .975])


# ---------- macros ----------
macros = {}


def add(name, value):
    assert name.isalpha() and name not in macros, name
    macros[name] = value


ind = J["paired_contrasts"]
ctl = J["controls"]
for tag, suffix in (("pooled", "Pooled"), ("seed42", "SeedA"), ("seed43", "SeedB")):
    d = ind[f"indication/{tag}"]["mrr"]
    add(f"HoneDiff{suffix}", num(d["difference"]))
    add(f"HoneCI{suffix}", f"{num(d['ci95'][0])} to {num(d['ci95'][1])}")
    for metric, label in (("recall@20", "RecallTwenty"),):
        r = ind[f"indication/{tag}"][metric]
        add(f"Hone{label}Diff{suffix}", num(r["difference"]))
    for key, label in (("mrr: A0_blind minus popularity", "HtwoDiff"), ("mrr: A0 minus similar_disease_top10", "HthreeDiff"),
                       ("mrr: A0_blind minus similar_disease_top10", "HthreeBlindDiff"), ("mrr: A0 minus popularity", "APopDiff")):
        d = ctl[tag][key]
        add(f"{label}{suffix}", num(d["difference"]))
        add(f"{label.replace('Diff', 'CI')}{suffix}", f"{num(d['ci95'][0])} to {num(d['ci95'][1])}")
    d = ctl[tag]["recall@20: A0_blind minus popularity"] if "recall@20: A0_blind minus popularity" in ctl[tag] else None
    if d:
        add(f"HtwoRecallDiff{suffix}", num(d["difference"]))
        add(f"HtwoRecallCI{suffix}", f"{num(d['ci95'][0])} to {num(d['ci95'][1])}")
    d = J["unique_neighbourhood"][f"A0 minus A0_blind/{tag}"]
    add(f"UniqueDiff{suffix}", num(d["difference"]))
    add(f"UniqueCI{suffix}", f"{num(d['ci95'][0])} to {num(d['ci95'][1])}")

for rel, label in (("contraindication", "Contra"), ("off-label use", "Off")):
    for tag, suffix in (("pooled", "Pooled"), ("seed42", "SeedA"), ("seed43", "SeedB")):
        d = ind[f"{rel}/{tag}"]["mrr"]
        add(f"{label}Diff{suffix}", num(d["difference"]))
        add(f"{label}CI{suffix}", f"{num(d['ci95'][0])} to {num(d['ci95'][1])}")
    add(f"{label}Diseases", str(ind[f"{rel}/pooled"]["mrr"]["diseases"]))
add("TestDiseases", str(ind["indication/pooled"]["mrr"]["diseases"]))
add("UniqueDiseases", str(J["unique_neighbourhood"]["A0/seed42"]["diseases"]))
add("UniquePairs", str(J["unique_neighbourhood"]["A0/seed42"]["pairs"]))

# model means from the saved per-disease scores, and the two fixed controls
diseases, a0 = per_disease("A0", 42)
means = {}
for arm, key in (("A0", "Azero"), ("A0_blind", "Blind")):
    arrays = {s: per_disease(arm, s)[1] for s in SEEDS.values()}
    means[key] = arrays
    for suffix, seed in SEEDS.items():
        add(f"{key}Mean{suffix}", num(arrays[seed].mean()))
    add(f"{key}MeanPooled", num(np.mean(list(arrays.values()), axis=0).mean()))
    add(f"{key}MeanPooledTwo", num(np.mean(list(arrays.values()), axis=0).mean(), digits=2))
ctrl_rows = json.loads((ROOT / "gpu_kit/controls/indication.json").read_text())
ctrl = {m: np.array([next(r["mrr"] for r in ctrl_rows if r["method"] == m and r["disease"] == d) for d in diseases])
        for m in ("popularity", "similar_disease_top10")}
add("PopMean", num(ctrl["popularity"].mean()))
add("RuleMean", num(ctrl["similar_disease_top10"].mean()))
add("RuleMeanTwo", num(ctrl["similar_disease_top10"].mean(), digits=2))

# blind model as one ranking
bp = J["blind_prior"]
for arm, key in (("A0_blind", "Blind"), ("A0", "Azero")):
    for suffix, seed in SEEDS.items():
        r = bp[f"{arm}/seed{seed}"]
        add(f"{key}Agnostic{suffix}", num(r["disease_agnostic_macro_mrr"]))
        add(f"{key}Spearman{suffix}", num(r["mean_spearman_with_disease_agnostic_ranking"], digits=2))
fc = J["failure_cases"]
add("DisBelowRule", str(fc["a0_below_transfer"]))
add("DisBelowRulePct", f"{100 * fc['a0_below_transfer'] / fc['diseases']:.0f}")
add("DisBelowPop", str(fc["a0_below_popularity"]))
add("BlindBelowPop", str(fc["a0_blind_below_popularity"]))
add("DiseaseTotal", str(fc["diseases"]))
add("AzeroLow", str(fc["mrr_bins"]["A0"][0]))
add("AzeroHigh", str(fc["mrr_bins"]["A0"][3]))
add("SeedAgreementAzero", num(fc["seed_agreement"]["A0"]["pearson"], digits=2))

# routes
for key, label in (("neighbour route", "RouteNear"), ("protein only", "RouteGene"), ("no route", "RouteNone")):
    row = J["routes"]["by_route"][key]
    add(f"{label}Pairs", str(row["pairs"]))
    add(f"{label}PairsPct", f"{100 * row['pairs'] / J['routes']['test_pairs']:.0f}")
    for m, name in (("A0/pooled", "Azero"), ("A0_blind/pooled", "Blind"), ("popularity", "Pop"), ("similar_disease_top10", "Rule")):
        add(f"{label}{name}", num(row[m]["pair_mrr"], digits=2))
alt = J["routes"]["by_route_without_isolated"]["no route"]
add("RouteNoneAzeroClean", num(alt["A0/pooled"]["pair_mrr"], digits=2))
for key, label in (("drug has 0 training indications", "UseZero"), ("10 or more", "UseMany")):
    row = J["routes"]["by_drug_popularity"][key]
    add(f"{label}Pairs", str(row["pairs"]))
    add(f"{label}PairsPct", f"{100 * row['pairs'] / J['routes']['test_pairs']:.0f}")
    for m, name in (("A0/pooled", "Azero"), ("similar_disease_top10", "Rule"), ("popularity", "Pop")):
        add(f"{label}{name}", num(row[m]["pair_mrr"], digits=2 if "10" in key else 3))
add("TestPairs", str(J["routes"]["test_pairs"]))

controls = json.loads((ROOT / "gpu_kit/controls/baselines.json").read_text())["indication"]
add("RelativeDirect", f"{100 * controls['pairs_with_drug_labelled_on_ontology_N1']:.0f}")
add("RelativeTwo", f"{100 * controls['pairs_with_drug_labelled_on_ontology_N1_N2']:.0f}")

# edge-less drugs
hub = J["hubs_and_isolation"]
top_blind = [x["diseases"] for x in hub["hubs"]["A0_blind/seed42"]["most_frequent_in_top10"][:4]]
add("BlindTopLow", str(min(top_blind)))
add("BlindTopHigh", str(max(top_blind)))
add("Candidates", f"{hub['candidates']:,}".replace(",", "{,}"))
add("IsolatedBackground", str(hub["isolated_in_background"]))
add("IsolatedFully", str(hub["isolated_even_with_labels"]))
for suffix, seed in SEEDS.items():
    h = hub["hubs"][f"A0/seed{seed}"]
    add(f"TopTenShare{suffix}", f"{100 * h['top10_slots_held_by_fully_isolated']:.0f}")
    add(f"ReachTop{suffix}", f"{100 * h['share_of_diseases_where_the_isolated_score_reaches_the_top10']:.0f}")
    add(f"TopOneClimbazole{suffix}", str(next(x["top1_of"] for x in h["most_frequent_in_top10"] if x["drug"] == "Climbazole")))
sens = hub["sensitivity"]["without the 6 drugs isolated even with labels"]
for suffix, seed in SEEDS.items():
    after, before = sens["macro_mrr"][f"A0/seed{seed}"], hub["sensitivity"]["all candidates (primary)"]["macro_mrr"][f"A0/seed{seed}"]
    add(f"AzeroClean{suffix}", num(after))
    add(f"AzeroGain{suffix}", num(after - before))
add("HoneCleanDiff", num(sens["A0 minus A0_blind (pooled)"]["difference"]))
add("HoneCleanCI", f"{num(sens['A0 minus A0_blind (pooled)']['ci95'][0])} to {num(sens['A0 minus A0_blind (pooled)']['ci95'][1])}")
add("HthreeCleanDiff", num(sens["A0 minus similar_disease_top10 (pooled)"]["difference"]))
add("HthreeCleanCI", f"{num(sens['A0 minus similar_disease_top10 (pooled)']['ci95'][0])} to {num(sens['A0 minus similar_disease_top10 (pooled)']['ci95'][1])}")

# runs, epochs and compute
records = {(a, s): json.loads((run_dir(a, s) / "run.json").read_text()) for a in ("A0", "A0_blind") for s in SEEDS.values()}
(ext_dir,) = RUNS.glob("extend-A0_blind-seed42-*")
ext = json.loads((ext_dir / "run.json").read_text())
val = {k: [e["validation"]["macro_mrr"] for e in r["epochs"]] for k, r in records.items()}
val[("A0_blind", 42)] += [e["validation"]["macro_mrr"] for e in ext["epochs"]]
assert [e["epoch"] for e in ext["epochs"]] == [4, 5]
add("BlindValFirst", num(val[("A0_blind", 42)][0], digits=3))
add("BlindBestVal", num(max(val[("A0_blind", 42)]), digits=3))
add("BlindLastVal", num(val[("A0_blind", 42)][-1], digits=3))
add("AzeroValFirst", num(val[("A0", 42)][0], digits=3))
add("AzeroValBest", num(max(val[("A0", 42)]), digits=3))
add("HoursMain", f"{sum(r['elapsed_seconds'] for r in records.values()) / 3600:.0f}")
add("HoursExt", f"{sum(e['batches'] * e['seconds_per_batch'] for e in ext['epochs']) / 3600:.0f}")
per_epoch = [e["batches"] * e["seconds_per_batch"] / 3600 for r in records.values() for e in r["epochs"]]
add("HoursPerEpoch", f"{np.mean(per_epoch):.1f}")
add("Params", f"{records[('A0', 42)]['parameters']:,}".replace(",", "{,}"))
add("TorchVersion", records[("A0", 42)]["torch"].split("+")[0])
add("CudaVersion", records[("A0", 42)]["cuda"])
add("GpuName", records[("A0", 42)]["gpu"])

(GENERATED / "numbers.tex").write_text("% Generated by scripts/make_paper_assets.py. Do not edit.\n" + "".join(
    f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))


# ---------- tables ----------
def write(name, lines):
    (GENERATED / name).write_text("% Generated by scripts/make_paper_assets.py. Do not edit.\n" + "\n".join(lines) + "\n")


rows = []
for tag, label in (("seed42", "42"), ("seed43", "43"), ("pooled", "Average of both")):
    d, r = ind[f"indication/{tag}"]["mrr"], ind[f"indication/{tag}"]["recall@20"]
    suffix = {"seed42": "A", "seed43": "B", "pooled": "Pooled"}[tag]
    rows.append(f"{label} & {macros['AzeroMean' + suffix]} & {macros['BlindMean' + suffix]} & {interval(d)} & {interval(r)} \\\\")
write("table_main.tex", ["\\begin{tabular}{lcccc}", "\\toprule",
                         "Model seed & \\Afull & \\Ablind & MRR difference & Recall@20 difference \\\\", "\\midrule", *rows,
                         "\\bottomrule", "\\end{tabular}"])

rows = []
for key, label in (("mrr: A0 minus popularity", "\\Afull{} minus popularity"), ("mrr: A0_blind minus popularity", "\\Ablind{} minus popularity"),
                   ("mrr: A0 minus similar_disease_top10", "\\Afull{} minus gene-overlap rule"),
                   ("mrr: A0_blind minus similar_disease_top10", "\\Ablind{} minus gene-overlap rule")):
    rows.append(f"{label} & " + " & ".join(interval(ctl[t][key]) for t in ("seed42", "seed43", "pooled")) + " \\\\")
write("table_controls.tex", ["\\begin{tabular}{lccc}", "\\toprule", "Comparison (MRR) & Seed 42 & Seed 43 & Average of both \\\\", "\\midrule",
                             *rows, "\\bottomrule", "\\end{tabular}"])

rows = []
for title, key in (("Where does a path exist?", "by_route"), ("How often is the drug used in training?", "by_drug_popularity")):
    rows.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{title}}}}} \\\\")
    order = (("neighbour route", "A related disease has this drug"), ("protein only", "Only a shared gene"), ("no route", "No path of either kind")) \
        if key == "by_route" else (("drug has 0 training indications", "Drug never used in training"), ("1 to 2", "1 to 2 diseases"),
                                   ("3 to 9", "3 to 9 diseases"), ("10 or more", "10 or more diseases"))
    for k, label in order:
        r = J["routes"][key][k]
        cells = (r[m]["pair_mrr"] for m in ("A0/pooled", "A0_blind/pooled", "popularity", "similar_disease_top10"))
        rows.append(f"{label} & {r['pairs']} & " + " & ".join("$<$0.01" if c < 0.01 else f"{c:.2f}" for c in cells) + " \\\\")
    if key == "by_route":
        rows.append("\\midrule")
write("table_routes.tex", ["\\begin{tabular}{lccccc}", "\\toprule", "Group of test pairs & Pairs & \\Afull & \\Ablind & Popularity & Rule \\\\", "\\midrule",
                           *rows, "\\bottomrule", "\\end{tabular}"])

rows = []
for suffix, seed in SEEDS.items():
    h = hub["hubs"][f"A0/seed{seed}"]
    before = hub["sensitivity"]["all candidates (primary)"]["macro_mrr"][f"A0/seed{seed}"]
    rows.append(f"\\Afull, seed {seed} & {100 * h['share_of_diseases_where_the_isolated_score_reaches_the_top10']:.0f}\\% & "
                f"{100 * h['top10_slots_held_by_fully_isolated']:.0f}\\% & {before:.3f} & {sens['macro_mrr'][f'A0/seed{seed}']:.3f} \\\\")
for suffix, seed in SEEDS.items():
    h = hub["hubs"][f"A0_blind/seed{seed}"]
    before = hub["sensitivity"]["all candidates (primary)"]["macro_mrr"][f"A0_blind/seed{seed}"]
    rows.append(f"\\Ablind, seed {seed} & {100 * h['share_of_diseases_where_the_isolated_score_reaches_the_top10']:.0f}\\% & "
                f"{100 * h['top10_slots_held_by_fully_isolated']:.0f}\\% & {before:.3f} & {sens['macro_mrr'][f'A0_blind/seed{seed}']:.3f} \\\\")
write("table_isolated.tex", ["\\begin{tabular}{lcccc}", "\\toprule",
                             "Model & Diseases where the shared score & Top-10 places & MRR, all & MRR, six drugs \\\\",
                             " & reaches the top 10 & held by the six drugs & candidates & removed \\\\", "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"])

rows = []
for a, s in (("A0", 42), ("A0_blind", 42), ("A0", 43), ("A0_blind", 43)):
    name = "\\Afull" if a == "A0" else "\\Ablind"
    rows.append(f"{name}, seed {s} & " + " & ".join(f"{v:.3f}" for v in val[(a, s)]) + " & --" * (5 - len(val[(a, s)])) + " \\\\")
write("table_epochs.tex", ["\\begin{tabular}{lccccc}", "\\toprule", "Run & Epoch 1 & Epoch 2 & Epoch 3 & Epoch 4 & Epoch 5 \\\\", "\\midrule", *rows,
                           "\\bottomrule", "\\end{tabular}"])

def tex(text):
    for a, b in (("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#")):
        text = text.replace(a, b)
    return text


worst = fc["a0_worst"][:5]
rows = [f"{tex(r['name'].capitalize())} & {r['positives']} & {r['A0']:.4f} & "
        + "; ".join(f"{tex(t['drug'])} ({t['a0_seed42_rank']})" for t in r["targets"][:2]) + " & "
        + ", ".join(tex(d) for d in r["a0_seed42_top3"]) + " \\\\" for r in worst]
write("table_cases_worst.tex", ["\\begin{tabular}{>{\\raggedright\\arraybackslash}p{3.6cm}c>{\\raggedright\\arraybackslash}p{1.4cm}>{\\raggedright\\arraybackslash}p{3.4cm}>{\\raggedright\\arraybackslash}p{3.4cm}}", "\\toprule",
                                "Disease & Test drugs & \\Afull{} MRR & True drug (rank in \\Afull{}, seed 42) & Top three predicted by \\Afull{} \\\\",
                                "\\midrule", *rows, "\\bottomrule", "\\end{tabular}"])
wanted = ["ovarian endometrioid adenocarcinoma", "lymphoma", "mantle cell lymphoma", "myeloid leukemia"]
chosen = [r for w in wanted for r in fc["rule_beats_a0_most"] if r["name"] == w]
assert len(chosen) == len(wanted)
rows = [f"{tex(r['name'].capitalize())} & {r['positives']} & {r['A0']:.2f} & {r['similar_disease_top10']:.2f} \\\\" for r in chosen]
rows.append("\\midrule")
rows += [f"{tex(r['name'].capitalize())} & {r['positives']} & {r['A0']:.2f} & {r['similar_disease_top10']:.4f} \\\\" for r in fc["a0_beats_rule_most"][:2]]
write("table_cases_rule.tex", ["\\begin{tabular}{lccc}", "\\toprule", "Disease & Test drugs & \\Afull{} MRR & Rule MRR \\\\", "\\midrule", *rows,
                               "\\bottomrule", "\\end{tabular}"])

rows = []
for rel, label in (("indication", "Indication"), ("contraindication", "Contraindication"), ("off-label use", "Off-label use")):
    arrays = {}
    for arm in ("A0", "A0_blind"):
        vals = []
        for seed in SEEDS.values():
            with np.load(run_dir(arm, seed) / f"test-{rel.replace(' ', '_')}.npz") as z:
                vals.append(z["mrr"])
        arrays[arm] = np.mean(vals, axis=0)
    d = ind[f"{rel}/pooled"]["mrr"]
    rows.append(f"{label} & {d['diseases']} & {arrays['A0'].mean():.3f} & {arrays['A0_blind'].mean():.3f} & {interval(d)} \\\\")
write("table_relations.tex", ["\\begin{tabular}{lcccc}", "\\toprule", "Relation & Diseases & \\Afull & \\Ablind & MRR difference \\\\", "\\midrule", *rows,
                              "\\bottomrule", "\\end{tabular}"])

# ---------- figures ----------
pooled = {"A0": np.mean(list(means["Azero"].values()), axis=0), "A0-blind": np.mean(list(means["Blind"].values()), axis=0),
          "Popularity": ctrl["popularity"], "Gene-overlap rule": ctrl["similar_disease_top10"]}
fig, ax = plt.subplots(figsize=(5.2, 3.0))
names = ["Popularity", "A0-blind", "Gene-overlap rule", "A0"]
for i, name in enumerate(names):
    v = pooled[name]
    lo, hi = boot_ci(v)
    ax.bar(i, v.mean(), color=COLORS[name], width=0.62, yerr=[[v.mean() - lo], [hi - v.mean()]], capsize=3, error_kw={"lw": 1})
    ax.text(i, hi + 0.012, f"{v.mean():.2f}", ha="center", fontsize=8)
for i, (key, arm) in enumerate((("Blind", "A0-blind"), ("Azero", "A0"))):
    xs = names.index(arm)
    for offset, seed in ((-0.12, 42), (0.12, 43)):
        ax.plot(xs + offset, means[key][seed].mean(), "o", color="white", mec="black", ms=3.5, zorder=5)
ax.set_xticks(range(4), names)
ax.set_ylabel("Mean reciprocal rank (179 test diseases)")
ax.set_ylim(0, 0.55)
fig.tight_layout()
fig.savefig(FIGURES / "fig_main.pdf")
plt.close(fig)

items = [("A0 minus A0-blind", ind["indication/pooled"]["mrr"]),
         ("A0 minus A0-blind\n(drugs with unique neighbourhoods)", J["unique_neighbourhood"]["A0 minus A0_blind/pooled"]),
         ("A0 minus A0-blind\n(six edge-less drugs removed)", sens["A0 minus A0_blind (pooled)"]),
         ("A0 minus gene-overlap rule", ctl["pooled"]["mrr: A0 minus similar_disease_top10"]),
         ("A0-blind minus popularity", ctl["pooled"]["mrr: A0_blind minus popularity"])]
fig, ax = plt.subplots(figsize=(5.4, 2.7))
for i, (label, d) in enumerate(reversed(items)):
    ax.plot(d["ci95"], [i, i], color="black", lw=1.6)
    ax.plot(d["difference"], i, "o", color="black", ms=4)
    ax.text(max(d["ci95"]) + 0.01, i, f"{d['difference']:+.3f}", va="center", fontsize=8)
ax.axvline(0, color="#b00020", lw=1, ls="--")
ax.set_yticks(range(len(items)), [label for label, _ in reversed(items)])
ax.set_xlabel("Difference in MRR (95% interval)")
ax.set_xlim(-0.08, 0.6)
fig.tight_layout()
fig.savefig(FIGURES / "fig_forest.pdf")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), gridspec_kw={"width_ratios": [3, 4]})
groups = (("neighbour route", "A related\ndisease has\nthis drug"), ("protein only", "Only a\nshared gene"), ("no route", "No path"))
methods = (("A0/pooled", "A0"), ("A0_blind/pooled", "A0-blind"), ("popularity", "Popularity"), ("similar_disease_top10", "Gene-overlap rule"))
width = 0.2
for j, (m, name) in enumerate(methods):
    axes[0].bar(np.arange(3) + (j - 1.5) * width, [J["routes"]["by_route"][k][m]["pair_mrr"] for k, _ in groups], width, color=COLORS[name], label=name)
axes[0].set_xticks(range(3), [g for _, g in groups], fontsize=7.5)
axes[0].set_ylabel("MRR over test pairs")
axes[0].set_title("By available path", fontsize=9)
use = (("drug has 0 training indications", "0"), ("1 to 2", "1-2"), ("3 to 9", "3-9"), ("10 or more", "10+"))
for j, (m, name) in enumerate(methods):
    axes[1].bar(np.arange(4) + (j - 1.5) * width, [J["routes"]["by_drug_popularity"][k][m]["pair_mrr"] for k, _ in use], width, color=COLORS[name])
axes[1].set_xticks(range(4), [u for _, u in use])
axes[1].set_xlabel("Diseases the drug treats in training", fontsize=8)
axes[1].set_title("By how often the drug is used", fontsize=9)
axes[0].legend(fontsize=7, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(FIGURES / "fig_routes.pdf")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.7), gridspec_kw={"width_ratios": [1, 1.2]})
runs = [("A0", 42), ("A0", 43), ("A0_blind", 42), ("A0_blind", 43)]
labels = [f"{'A0' if a == 'A0' else 'A0-blind'}\nseed {s}" for a, s in runs]
axes[0].bar(range(4), [100 * hub["hubs"][f"{a}/seed{s}"]["top10_slots_held_by_fully_isolated"] for a, s in runs],
            color=[COLORS["A0"]] * 2 + [COLORS["A0-blind"]] * 2)
axes[0].set_xticks(range(4), labels, fontsize=7)
axes[0].set_ylabel("Top-10 places held by the\nsix edge-less drugs (%)")
base = hub["sensitivity"]["all candidates (primary)"]["macro_mrr"]
for j, (a, s) in enumerate(runs[:2]):
    axes[1].bar(j * 3, base[f"{a}/seed{s}"], 0.8, color="#8fb8de")
    axes[1].bar(j * 3 + 1, sens["macro_mrr"][f"{a}/seed{s}"], 0.8, color=COLORS["A0"])
axes[1].set_xticks([0.5, 3.5], ["A0, seed 42", "A0, seed 43"])
axes[1].set_ylabel("MRR of A0")
axes[1].bar(0, 0, color="#8fb8de", label="All candidates")
axes[1].bar(0, 0, color=COLORS["A0"], label="Six drugs removed")
axes[1].legend(fontsize=7, frameon=False, loc="upper left")
axes[1].set_ylim(0, 0.7)
fig.tight_layout()
fig.savefig(FIGURES / "fig_isolated.pdf")
plt.close(fig)
print("wrote", len(macros), "macros,", len(list(GENERATED.glob('table_*.tex'))), "tables,", len(list(FIGURES.glob('*.pdf'))), "figures")
