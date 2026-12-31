# Critique of the v0.1 paper, and what changed in v0.2

Date: 31 December 2026. The paper in `paper/` is now the v0.2 text. This file records what the critique found, what we checked ourselves, and what we changed.

## Short version

- **The main result holds.** Taking the known drug–disease labels out of the graph drops MRR from 0.418 to 0.033 (difference +0.385, 95% CI 0.320 to 0.449). The gap survives every check we ran: counting pairs instead of diseases (+0.242), resampling groups of related diseases (lowest bound 0.25), removing the corticosteroid diseases (+0.422), removing the six edge-less drugs (+0.442), and the tie rule (it moves MRR by at most 0.0007).
- **Four secondary claims in the first version were too strong.** "The model beats a simple rule by 0.076", "the blind model is indistinguishable from popularity and has learned nothing else", "the model depends on known treatments", and "none of our conclusions change when the edge-less drugs are removed". The paper now says what the evidence supports (section 3).
- **The setting is narrower than the first version said.** Most training labels are contraindications, about 80 other neoplasm-like diseases stay in training, and for 57% of test pairs a training disease has nearly the same drug list. Where no similar training disease exists, nothing works.
- **We ran no new GPU job.** Everything below is CPU analysis of the saved scores and weights, plus a re-reading of the paper. Experiments the reviewers asked for that need a GPU are listed in section 7.

## 1. How the critique was done

Five independent reviewers, each starting from the repository and data with no knowledge of our conclusions, and each with a different brief:

| Reviewer | Brief |
|---|---|
| StatReview | statistics: bootstrap, dependence between diseases, metric choice, seeds |
| MLReview | graph-ML method and reproducibility: controls, training recipe, a try at rebuilding from the repository |
| ClinicalReview | clinical and data curation: labels, drug classes, what the benchmark really tests |
| LayerCheck | model internals: why six drugs with no edges get one shared score |
| RefCheck | whether the ten references exist and support the sentences that cite them |

**These reviewers are AI agents. No human statistician, clinician or ML reviewer has read the paper.** Their drug and disease classes are hand-made lists and name matches, not curated sets.

We also audited our own analysis code (`scripts/analyze_results.py`, `src/bpr/ranking.py`): the bootstrap is a correct paired percentile bootstrap over diseases (seed 42, 10,000 resamples); the ranking function matches a brute-force rank on every disease of one run; the saved score files reproduce their stored per-disease MRR exactly (maximum difference 0, all 20 files).

Every finding below carries one of three tags:

- **Verified**: we recomputed it ourselves. The code is `scripts/critique_checks.py` and `scripts/check_isolated_layers.py`, and the numbers are in `docs/reports/critique_checks_v0.2.json` and `isolated_layers_v0.2.json`. The script rebuilds popularity (0.03849) and the gene-overlap rule (0.34233) from raw data and asserts that they match before it computes anything else.
- **Reviewer-reported**: one reviewer's number, which we did not recompute.
- **Untested idea**: a hypothesis, stated as such.

StatReview built its own clusters of related diseases. Its intervals for the rule comparison match ours to within 0.002 (disease-graph links: −0.008 to 0.148 against our −0.008 to 0.147; overlapping drug sets: −0.017 to 0.161 against our −0.019 to 0.160). Two independent implementations agree.

## 2. What held up

| Result | Evidence | Tag |
|---|---|---|
| A0 minus A0-blind is +0.385 | per pair +0.242 (0.173 to 0.324); linked diseases resampled together 0.316 to 0.461; overlapping drug sets 0.253 to 0.500; outside the corticosteroid diseases +0.422 (0.354 to 0.491) | Verified |
| Ties do not matter | mid-rank instead of "behind all ties" moves the models and popularity by at most 0.0007 and the rule by 0.006 | Verified |
| The blind model is not hiding label-free signal that a simple method could use | four label-free molecular baselines score 0.005 to 0.012, each 0.022 to 0.028 below the blind model; at most 20 of 179 diseases score above it | Verified |
| A boosted label-free model reaches only about popularity | 0.042 on test; validation 0.055 against 0.0488 for popularity | Reviewer-reported (MLReview) |
| The six edge-less drugs get one score for every disease | spread 0 in the saved scores; a hand calculation of the layers reproduces the score to 4.2e-7 for all four checkpoints | Verified |
| The blind result is not an artefact of the candidate list | restricting to the 170 candidates with a neoplasm-like indication in training or validation: A0 0.42, blind 0.05, popularity 0.051 | Reviewer-reported (ClinicalReview) |
| All ten references are real | | Verified by RefCheck. The DOI, article number, version and commit details we changed were checked by us against Crossref, DataCite and GitHub. |

## 3. What did not hold, and what the paper says now

| v0.1 claim | What the checks show | Tag | v0.2 wording |
|---|---|---|---|
| "A0 beats a simple gene-overlap rule, by only 0.076" | The sign depends on how we average. Per disease +0.076 (0.026 to 0.126); per pair −0.077 (−0.162 to +0.010). Resampling groups of related diseases puts zero inside the interval (−0.008 to 0.146, −0.019 to 0.160). A rule variant chosen on validation diseases only (3 most similar diseases, Jaccard weights) scores 0.524, and A0 minus it is −0.106 (−0.152 to −0.062) per disease and −0.291 (−0.379 to −0.195) per pair. | Verified | "The model does not clearly beat a simple rule." The tuned rule is shown in the abstract, the methods table, Figure 1 and Figure 2. |
| "A0-blind is indistinguishable from popularity" and "has learned popularity and no more" | The per-disease interval does include zero (−0.017 to +0.006), but we never set a margin. Per pair the blind model is worse: 0.068 against 0.118 (−0.050, −0.075 to −0.021), and that interval includes zero under group resampling. The blind model's single ranking correlates with popularity at only 0.56 and 0.55. In seed 42 its most frequent top-10 drugs are four corticosteroids; in seed 43 the most frequent is sorafenib. Outside the 21 corticosteroid diseases both methods score near zero (0.0185, 0.0083). | Verified | "Close to, and not better than, popularity." "One general ranking that is partly like popularity, and little else." |
| "Known treatments" | 23,637 of 32,600 training labels (73%) are contraindications; 7,073 are indications. No arm uses only one kind. | Verified | "Known drug–disease labels" in the title and text. The paper says it did not separate the kinds. |
| Hides "all cancers"; a test of finding new treatments | The held-out area is TxGNN's "cell proliferation", which includes benign growths. 81 other neoplasm-like diseases with 615 indications stay in training. For 98 test diseases (57% of pairs) a training disease has a drug-set overlap of 0.8 or more with the test disease, and A0 scores 0.65 there. For 33 diseases (13% of pairs) no training disease overlaps by more than 0.2, and A0 scores 0.019, no better than the blind model (0.013). The bins use the test labels, so they describe the benchmark and not a method. | Verified | New table (novelty strata) and a sentence in the Data section. The conclusion now says the model reuses known labels of similar diseases. |
| Edge-less drugs: "none of our conclusions change" | The margin over the rule rises from 0.076 to 0.133 when the six are removed. Removal is a rank offset of up to six places for every correct drug below them. A0 minus blind goes from 0.385 to 0.442. | Verified | "The main comparison does not change, but the comparison with the rule does." |
| Edge-less drugs: why the score is high | The tie is explained by the layer equations (verified). The level is a learned number. A0's constant (−0.53, −0.62 logits) is about 3.8 to 4.0 above the median drug (−4.35, −4.65). Our one idea is training exposure: the edge being predicted is hidden during training, so a drug whose only edges are labels looks edge-less for that query. | Level: **untested idea**. Tie: verified. | The paper states the tie and the numbers, and calls the cause an untested idea. It does not claim the real TorchDrug code was run (our layer code is a hand re-implementation, checked against the saved logits). |
| "No grouped node is hidden" | The lookup returns no grouped node, but a few can still be hidden by the random mask. The 0.47 against 0.39 figure compares a split we rebuilt with the problem left in against ours. It is not the authors' released split. | Verified from `docs/reports/txgnn_holdout.md` | New wording. The statement that the split also hides 5% of all edges is added. |
| "A failure analysis that explains the result" | Section 6.1 describes a pattern. It does not show why. | Verified | "Describes". |
| Appendix C: worst cases are "mostly targeted drugs" | A weak pattern at most (targeted and biologic drugs: pair MRR 0.365 and 0.299; cytotoxic and hormonal drugs: 0.40 and 0.324). Several of the five worst diseases have a single test drug. | Reviewer-reported | Removed. The text says only that the five worst cases have one or two test drugs each. |
| "The repository contains the code and checksums needed to rebuild the data" | Not tested. No script fetches the PrimeKG-Plus bundle or the TxGNN files, `data/release/v0.2/MANIFEST.json` is not in the repository, and `DATA_REBUILD.md` and `DATASET_CARD.md` give different command sequences. | Reviewer-reported (MLReview), consistent with what we see in the tree | "We have not tested a rebuild from the raw sources." |

## 4. What we added to the paper's limitations

1. **A reduced recipe.** Published configuration (`config/primekg/cell_proliferation.yaml`, commit b051a90): batch 16, 8 epochs, hidden dimensions 32 × 6, 64 negatives, adversarial temperature 1, learning rate 0.001, full graph. Ours: batch 8, 1 to 3 epochs, slimmed graph. No published number was reproduced, so we cannot say what the published budget would give.
2. **Mixed labels, not audited.** Most are contraindications. Climbazole is a test drug for "seborrheic keratosis", which looks like a mix-up with seborrheic dermatitis (our reading).
3. **About 81 other cancer-like diseases stay in training**, and the test measures transfer inside cancer.
4. **The test diseases are not independent**: 104 distinct sets of test drugs among 179 diseases, 58 diseases with a single test drug, 25 diseases holding half the pairs.
5. **The blind model's training loss stays high** (0.605, 0.581, 0.570 over three epochs; 0.564 and 0.558 in the extension; A0 falls from 0.257 to 0.201). An optimisation problem is not excluded. The label-free baselines argue against a large hidden signal.
6. **A0 is trained with other labels of the same disease visible** (99% of training labels), a condition that never occurs at test. This may hurt A0 on new diseases. Untested.
7. **The design order cannot be shown.** The design document and the first baselines were written before training, but our git history was reorganised.
8. **Exploratory analysis.** The similarity groups, the name-based disease and drug classes, the example diseases, the removal of edge-less drugs and the two added baselines were chosen after the main results.
9. **Data licences.** Not settled; the data files are not published.

## 5. Reviewer findings we did not verify, and so did not state as fact in the paper

- 18 of the 179 test diseases are benign or not neoplastic by name (keratoses, haemangiomas, fibrocystic disease, angiomyolipoma, aldosteronism, neurofibromatosis, and others). The paper says only that the area holds benign growths, with one example we checked.
- 76% of test pairs (762 of 1,005) are an antineoplastic for a neoplasm, which is the drug's original use; 16% are corticosteroids; 8% are other drugs. This comes from a hand-made list of about 270 drug names.
- Obsolete or withdrawn drugs count as correct answers (tretamine, uracil mustard, plicamycin, olaratumab), and generic nodes ("cancer", "carcinoma") carry other diseases' drug lists.
- "Seborrheic keratosis" has 40 positives that look like the seborrheic dermatitis list. We checked only the climbazole pair.
- Nine ovarian test diseases share an identical 15-drug list, which looks like labels passed down from a parent node.
- Eight systemic corticosteroids share one label ("palliative management of leukemias and lymphomas"), so one clinical fact becomes eight positives.
- The blind model's scores follow graph degree (Spearman 0.73 to 0.75) more than the number of training indications (0.56 to 0.57).
- Recall@100 is worse for the blind model than for popularity (−0.091, −0.153 to −0.028), while the per-positive AUC is better (+0.034, +0.011 to +0.060).
- The same grouped-node lookup also fails under pandas 1.5.3, so the failure may not depend on the pandas version (MLReview). The BioPathNet authors used TxGNN commit 1000aac, and we checked f378c51; the lookup lines are the same (RefCheck).
- A cluster sign-flip test gives p = 0.099 for the rule comparison, against p = 0.003 for independent diseases (StatReview).
- Across the 34 diseases with 10 or more positives (62% of the pairs) A0 loses to the rule by −0.19; across 145 diseases with 9 or fewer it wins by +0.13 to +0.15 (StatReview). This would explain why the sign flips between per-disease and per-pair averages.

## 6. A note on epoch counts

StatReview and MLReview both raised that seed 42 ran 3 epochs per model and seed 43 ran 1. The paper states what ran, and says the 5-epoch extension only tested whether more epochs raise validation MRR (it did not, and its test arrays are identical to the 3-epoch run, which we checked array by array). We chose not to list the epoch difference as a limitation. We report the numbers here so that the reader can judge:

- Both A0 seeds use their epoch-1 checkpoint. They differ by 0.023 per disease (0.052 per pair).
- The A0-blind seeds differ by 0.014 per disease (0.068 per pair), and blind's validation MRR was still rising from epoch 1 to epoch 3 on seed 42 (0.035, 0.038, 0.049).
- So epoch and seed noise cannot be separated.
- This affects only the "close to popularity" margin (about ±0.01). It does not affect the main result: the A0 minus A0-blind difference is +0.389 on seed 42 and +0.380 on seed 43.

## 7. Not done

The ordered list with costs, and the steps to restore the laptop-only files, are in [../FIXES_BEFORE_SUBMISSION.md](../FIXES_BEFORE_SUBMISSION.md).

Needs a GPU (or a full forward pass of the real model):

1. **Inference-time ablation**: A0's trained weights with the label edges dropped at test time. This needs no training and is the most informative missing analysis, because it separates "the model reads the labels" from "a model trained without them is a different model". Our hand layer code is validated only for an edge-less node and one relation, so it cannot do this.
2. **Indication-only and contraindication-only label arms**, and **shuffled or partial label edges** (25%, 50%, 75%).
3. **A blind arm at the published 8 epochs and batch 16**, with a planted-signal check that the blind pipeline can learn a disease-specific ranking when one exists.
4. **Six-drug controls** (six random drugs, six hub drugs removed), and an A0 variant whose six drugs get one weak edge. The second tests the training-exposure idea.
5. **An A0 variant trained with all labels of the query disease hidden.**
6. **A replication of one published BioPathNet number** on the published split.
7. **Matched epochs on at least three seeds**, with a seed-and-cluster interval.

Needs a person:

8. **A clinician check of the test labels**, and a comparison of A0's top 10 for about 15 common cancers with first-line guidelines.
9. **A tested data rebuild** from the raw sources, with a fetch script and the missing manifest.

## 8. Review of the new scripts

What this change does: it adds `scripts/critique_checks.py` (recomputes the new checks from raw data and writes `critique_checks_v0.2.json`), `scripts/check_isolated_layers.py` (re-implements the layer for an edge-less node and compares with the saved logits, writes `isolated_layers_v0.2.json`), extends `scripts/make_paper_assets.py` to turn both JSON files into macros, four tables and two changed figures, and makes the three scripts that need data stop with a clear message when it is missing.

**Must fix:** none open. Three defects were found and fixed while reviewing the rendered paper: the sentence on the blind model's edge-less drugs said their shared score is "lower than that of most drugs" when it is above the median (it never reaches the top 10); a few results in the text were typed and are now macros; and `check_isolated_layers.py` had an absolute path on this machine.

**Should fix:**

1. `check_isolated_layers.py` hard-codes four run-folder names. *Fix:* find each folder by arm and seed. *If we skip it:* re-creating the runs breaks the script with a clear missing-file message.
2. Some data-description numbers in the paper text are typed, not generated: validation set size (154 diseases, 882 indications), graph size (3,981,318 edges), the holdout audit (92 of 2,475 nodes, 272 labels, 179 against 157 diseases, 0.47 against 0.39), and the pandas version. They come from `docs/RESEARCH_DESIGN.md`, `docs/reports/l40s_preflight_v0.2.json` and `docs/reports/txgnn_holdout.md`. *If we skip it:* they can drift from those files. All results are generated.
3. `critique_checks.py` has one function of about 200 lines. *If we skip it:* harder to read; it is a one-off audit with a comment per section.

**Nice to have:** a test that runs the generator and compares its output with the committed tables.

**Verdict:** fine to commit. **Lean:** a one-off audit that does what it says. **Not checked:** the real TorchDrug forward pass (the layer check is a hand re-implementation, matched on four checkpoints and one query relation), and a rebuild of the data.

## 9. Reproduce the checks

```bash
# needs gpu_kit/data/A0_cp (not in this repository) and results/l40s
uv run python scripts/critique_checks.py                       # about 5 s, writes docs/reports/critique_checks_v0.2.json
# also needs the four best.pt files from the Hugging Face repository, in results/l40s/<run>/
uv run --with torch python scripts/check_isolated_layers.py    # about 10 s, writes docs/reports/isolated_layers_v0.2.json
# needs only this repository
uv run --no-project --with numpy --with matplotlib python scripts/make_paper_assets.py
```

Both check scripts assert their claims and stop if one fails. Re-running them gave byte-identical JSON files.
