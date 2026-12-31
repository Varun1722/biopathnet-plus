"""Why do graph-isolated drugs get one fixed score in BioPathNet (NBFNet)? Tests hypothesis H.

H: a drug with no incident edges that is not the query head has, at every layer, a hidden state that
depends only on the weights. Its final logit MLP([h, query-relation vector]) is therefore the SAME for
every query disease. Its rank depends only on how the other drugs' logits compare with that constant.

Part A (saved scores only): spread of the isolated drugs' logits over the 179 test diseases, the
constant, and where it ranks among each disease's eligible drugs.
Part B (training labels): do the isolated drugs carry training labels?
Part C (weights): evaluate the layer code by hand for an edge-less non-head node and compare with the
saved logits of all four checkpoints. The real model code is not imported (it needs TorchDrug and
CUDA kernels); the hand version follows biopathnet/layer.py GeneralizedRelationalConv, the vendored
copy at gpu_kit/vendor. A hand version that reproduces the saved logits of 4 checkpoints to float32
precision is the validation.

Needs the cohort files (gpu_kit/data/A0_cp) and the four best.pt weights (results/l40s/<run>/best.pt, from
Hugging Face; see the README). Run from the project root:
    uv run --quiet --with numpy --with torch python scripts/check_isolated_layers.py
CPU only, about 1 GB of RAM, under a minute.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "gpu_kit/data/A0_cp"
RUNS = {  # (arm, seed) -> run folder name; best.pt lives in results/l40s/<run>/
    ("A0", 42): "train-A0-seed42-bs8-1798561575653957177",
    ("A0", 43): "train-A0-seed43-bs8-1798652464088659765",
    ("A0_blind", 42): "train-A0_blind-seed42-bs8-1798588818995041087",
    ("A0_blind", 43): "train-A0_blind-seed43-bs8-1798661486328124522",
}
EPS = 1e-6  # GeneralizedRelationalConv.eps

for needed in (DATA, *(REPO / "results/l40s" / run / "best.pt" for run in RUNS.values())):
    if not needed.exists():
        raise SystemExit(f"Missing {needed.relative_to(REPO)}. The data files are not in the repository and the weights are in the Hugging Face repository (see the README); this script needs both.")


def load_scores(arm, seed):
    return np.load(REPO / "results/l40s" / RUNS[arm, seed] / "test-indication.npz")


# ----------------------------------------------------------------------------- data
cand = np.loadtxt(DATA / "candidates.tsv", delimiter="\t", skiprows=1, dtype=np.int64)
drugs = cand[:, 0]
isolated = {"A0": cand[:, 4] == 0,        # no edge even with training labels in the graph (A0 graph)
            "A0_blind": cand[:, 2] == 0}  # no edge in the background graph only (A0-blind graph)
print("isolated drugs: A0 graph", isolated["A0"].sum(), "| A0-blind graph", isolated["A0_blind"].sum())
assert isolated["A0"].sum() == 6 and isolated["A0_blind"].sum() == 130

# Independent check of the degrees: an entity is edge-less if it is never head or tail in the graph files.
def touched(files):
    seen = set()
    for f in files:
        with open(DATA / f) as fh:
            for line in fh:
                h, _, t = line.rstrip("\n").split("\t")
                seen.add(int(h)); seen.add(int(t))
    return seen

bg, lab = touched(["train1.txt"]), touched(["train1.txt", "train2.txt"])
assert np.array_equal(isolated["A0_blind"], np.array([d not in bg for d in drugs]))
assert np.array_equal(isolated["A0"], np.array([d not in lab for d in drugs]))

# ----------------------------------------------------------------------------- Part B
print("\n== B. training labels (train2.txt: drug, relation, disease) ==")
lab_by_rel = {}
with open(DATA / "train2.txt") as fh:
    for line in fh:
        d, r, _ = line.rstrip("\n").split("\t")
        lab_by_rel.setdefault(int(d), {}).setdefault(r, 0)
        lab_by_rel[int(d)][r] += 1
for arm in ("A0", "A0_blind"):
    ids = drugs[isolated[arm]]
    with_label = [d for d in ids if d in lab_by_rel]
    with_ind = [d for d in ids if lab_by_rel.get(d, {}).get("indication", 0) > 0]
    print(f"{arm}: {len(ids)} isolated drugs, {len(with_label)} have a training label of any relation, "
          f"{len(with_ind)} have a training indication (positive for the test relation)")
assert not any(d in lab_by_rel for d in drugs[isolated["A0"]])        # A0's six never appear as positives
assert any(d in lab_by_rel for d in drugs[isolated["A0_blind"]])      # A0-blind's isolated drugs do

# ----------------------------------------------------------------------------- Part A
print("\n== A. saved test logits (179 diseases x 7870 drugs) ==")
consts, facts = {}, {}
for (arm, seed) in RUNS:
    z = load_scores(arm, seed)
    s, elig = z["scores"], z["eligible"]
    assert np.array_equal(z["drugs"], drugs)
    iso = isolated[arm]
    block = s[:, iso]
    over_diseases = np.ptp(block, axis=0).max()        # same drug, spread over the 179 diseases
    within = np.ptp(block, axis=1).max()               # same disease, spread over the isolated drugs
    c = float(block[0, 0])
    consts[arm, seed] = c
    assert within == 0 and over_diseases == 0, (arm, seed, within, over_diseases)
    assert elig[:, iso].all()                          # isolated drugs are eligible for every disease
    other = ~iso
    above = np.array([(s[i][elig[i] & other] > c).sum() for i in range(len(s))])
    n_other = np.array([(elig[i] & other).sum() for i in range(len(s))])
    n_iso = int(iso.sum())
    # rank of the constant: ties rank behind all tied drugs (the paper's rule), so the group's rank is
    # 1 + (# non-isolated drugs strictly above) + (# isolated drugs - 1) for the best-placed member... report both ends.
    best_rank, worst_rank = 1 + above, above + n_iso
    pct_beaten = 100 * (1 - above / n_other)           # % of the other eligible drugs scoring at or below the constant
    q = lambda v: f"min {v.min():.1f}  median {np.median(v):.1f}  max {v.max():.1f}"
    print(f"{arm} seed {seed}: constant logit {c:.4f}; spread over diseases {over_diseases:g}, within disease {within:g}")
    print(f"    other eligible drugs scoring above it, per disease: {q(above)}")
    print(f"    best rank of the group (1+above): {q(best_rank)};  worst (ties behind): {q(worst_rank)}")
    print(f"    % of the other eligible drugs at or below it: {q(pct_beaten)}")
    print(f"    share of diseases where the constant is above the 90th / 50th percentile of the other drugs' logits: "
          f"{np.mean(above <= 0.1 * n_other):.1%} / {np.mean(above <= 0.5 * n_other):.1%}")
    med_other = np.median([np.median(s[i][elig[i] & other]) for i in range(len(s))])
    med_pos = np.median(s[z["positive"]])
    print(f"    median logit of the other eligible drugs {med_other:.3f}; median logit of the test positives {med_pos:.3f}; "
          f"constant is {c - med_other:+.2f} above the first, {c - med_pos:+.2f} vs the second")
    facts[f"{arm}/seed{seed}"] = {"isolated_drugs": n_iso, "constant_logit": c, "spread_over_diseases": float(over_diseases),
                                  "median_logit_other_drugs": float(med_other), "median_logit_test_positives": float(med_pos),
                                  "share_of_diseases_above_90th_percentile": float(np.mean(above <= 0.1 * n_other))}
    if arm == "A0":  # the headline of the paper: in A0 the constant sits near the top of every ranking
        assert np.mean(above <= 0.01 * n_other) > 0.5

# ----------------------------------------------------------------------------- Part C
def relation_index(name):
    """Relation ids follow first appearance in train1.txt, then train2.txt (datasets.biomedical.load_tsvs)."""
    order = {}
    for f in ("train1.txt", "train2.txt"):
        with open(DATA / f) as fh:
            for line in fh:
                order.setdefault(line.split("\t", 2)[1], len(order))
    return order[name], len(order)


def isolated_logit(sd, query_relation, trace=False):
    """Logit of an edge-less node that is not the query head, from the layer code (eval path).

    Nothing here sees a disease, a drug id or the graph. The query vector enters only the final MLP:
    inside the layers it only scales edge messages (relation_linear(query)), and this node has no edges.
    """
    h = torch.zeros(32)  # layer input = boundary condition = 0 for every non-head node
    states = []
    for k in range(6):
        w, b = sd[f"layers.{k}.linear.weight"], sd[f"layers.{k}.linear.bias"]
        # message_and_aggregate with no incoming edges: sum = sq_sum = 0, max/min = max/min(empty, boundary=0) = 0,
        # degree_out + 1 = 1, so mean = 0, max = 0, min = 0, std = sqrt(clamp(0 - 0, eps)) = 1e-3.
        mean = torch.zeros(32); mx = torch.zeros(32); mn = torch.zeros(32)
        std = torch.full((32,), EPS).sqrt()
        # PNA degree scalers: scale = log(degree+1)/mean_over_nodes(...) = 0 for degree 0, so the three scalers
        # are [1, 0, 1/clamp(0, min=1e-2)] = [1, 0, 100]. The mean over nodes does not matter: 0 / x = 0.
        scales = torch.tensor([1.0, 0.0, 1.0 / max(0.0, 1e-2)])
        features = torch.stack([mean, mx, mn, std], dim=-1).flatten()            # [32*4], channel-major
        update = (features.unsqueeze(-1) * scales.unsqueeze(0)).flatten()        # [32*4*3]
        out = F.linear(torch.cat([h, update]), w, b)                             # combine: linear on [input, update]
        out = F.layer_norm(out, (32,), sd[f"layers.{k}.layer_norm.weight"], sd[f"layers.{k}.layer_norm.bias"], 1e-5)
        out = F.relu(out)
        h = out + h                                                              # short_cut (dims match)
        states.append(h.clone())
    feat = torch.cat([h, sd["query.weight"][query_relation]])                    # node_query = query embedding
    z = F.relu(F.linear(feat, sd["mlp.layers.0.weight"], sd["mlp.layers.0.bias"]))
    logit = F.linear(z, sd["mlp.layers.1.weight"], sd["mlp.layers.1.bias"]).item()
    return (logit, states) if trace else logit


print("\n== C. hand evaluation of the layer code with the real weights ==")
ind, n_rel = relation_index("indication")
assert n_rel == 30
# Test queries are (disease, inverse-indication, drug): the drug is the tail, the disease is the head
# (negative_sample_to_tail sends r to r + num_relation).
q_inv = ind + n_rel
print(f"relation 'indication' = id {ind}; test query relation = inverse, id {q_inv} of {2 * n_rel}")
for (arm, seed), run in RUNS.items():
    sd = torch.load(REPO / "results/l40s" / run / "best.pt", map_location="cpu", weights_only=True)
    with torch.no_grad():
        logit, states = isolated_logit(sd, q_inv, trace=True)
        saved = consts[arm, seed]
        # Other relations' query vectors would give other constants: the right id is what reproduces the saved score.
        others = [isolated_logit(sd, r) for r in range(2 * n_rel) if r != q_inv]
    print(f"{arm} seed {seed}: hand logit {logit:.6f}  saved {saved:.6f}  |diff| {abs(logit - saved):.2e}; "
          f"min |diff| to any other query relation {min(abs(o - saved) for o in others):.2e}")
    assert abs(logit - saved) < 1e-4 * max(1.0, abs(saved)), "hand evaluation does not reproduce the saved constant"
    facts[f"{arm}/seed{seed}"]["hand_minus_saved"] = float(abs(logit - saved))
    assert min(abs(o - saved) for o in others) > 1e-3   # the match is specific to the indication query
    # the hidden state is non-trivial (not all zero) and identical for any query: it was computed without one
    assert all(float(s.abs().sum()) > 0 for s in states)
    allq = [logit] + others
    print(f"    constant over all 60 query vectors: min {min(allq):.3f} max {max(allq):.3f} (the query enters only the final MLP)")
    print("    hidden-state norms per layer:", [round(float(s.norm()), 3) for s in states])

# ----------------------------------------------------------------------------- Part D
print("\n== D. how often training shows the network the 'edge-less tail' state (counts only; the link to the "
      "level of the constant is an inference, not tested) ==")
# Training removes the positive edge (drug, relation, disease) from the graph before message passing
# (NeuralBellmanFordNetwork.remove_easy_edges). A positive whose drug has no other edge is then an edge-less tail.
# A0: background-isolated drugs (train1) with exactly one train2 edge. A0-blind: every background-isolated drug, always.
deg1, deg2, tri = {}, {}, []
for f, deg in (("train1.txt", deg1), ("train2.txt", deg2)):
    with open(DATA / f) as fh:
        for line in fh:
            h, r, t = line.rstrip("\n").split("\t")
            deg[int(h)] = deg.get(int(h), 0) + 1; deg[int(t)] = deg.get(int(t), 0) + 1
            if f == "train2.txt":
                tri.append((int(h), r))
for rel in ("indication", "contraindication", "off-label use"):
    t = [d for d, r in tri if r == rel]
    a0 = sum(1 for d in t if deg1.get(d, 0) == 0 and deg2[d] == 1)
    bl = sum(1 for d in t if deg1.get(d, 0) == 0)
    print(f"{rel}: {len(t)} training labels; edge-less-tail positives: A0 {a0}, A0-blind {bl} "
          f"(per epoch about half of these are scored as tails; each such query also samples 64 random drugs as negatives)")
n_ind = sum(1 for _, r in tri if r == "indication")
print(f"indication queries per epoch ~{n_ind // 2} tail-side; edge-less-tail negatives per epoch ~ {n_ind // 2 * 64 * 6 / 7870:.0f} (A0, 6 drugs) "
      f"and ~{n_ind // 2 * 64 * 130 / 7870:.0f} (A0-blind, 130 drugs), vs positives above")

(REPO / "docs/reports/isolated_layers_v0.2.json").write_text(json.dumps(facts, indent=2, sort_keys=True) + "\n")
print("\nAll assertions passed: H holds on the saved scores and on the weights (see report for the caveats).")
