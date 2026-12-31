# Results: how much does BioPathNet rely on known drug–disease links?

**Oncology holdout · PrimeKG v0.2 · model seeds 42 and 43 · 31 December 2026**

Both arms were trained on the L40S as frozen in [the design](../RESEARCH_DESIGN.md) and [the training plan](../NEXT_STEPS.md), except that seed 43 used one epoch per arm instead of three (Section 1). A0 lets the model follow training drug–disease links during propagation. A0_blind removes them from the propagation graph and keeps them as supervision. Every number here is produced by `scripts/analyze_results.py` and stored in [results_v0.2.json](results_v0.2.json). The script first reproduces the kit's own `comparison.json` for both seeds, the CPU control scores, the 947-positive unique-neighbourhood figures and the route counts in the design (450, 164 and 94 on validation, 205 on test). A drifting input stops it.

## Verdicts

| Question | Result | Verdict |
|---|---|---|
| **H1.** Does access to clinical edges help? | A0 minus A0_blind on test indication macro MRR is **+0.385** (95% CI 0.320 to 0.449). Seed 42: +0.389. Seed 43: +0.380. Both intervals are far above zero. | **Supported** |
| **H2.** Does the model keep signal without clinical edges, beyond drug popularity? | A0_blind minus popularity is **−0.005** (95% CI −0.017 to +0.006). Seed 42: +0.002. Seed 43: −0.013. Both intervals include zero. | **Not supported.** A0_blind is not better than popularity per disease, and it is worse per pair (0.068 against 0.118). |
| **Practical.** Is the neural model worth it against the ten-disease gene-overlap rule? | A0 minus the rule is **+0.076** (95% CI 0.026 to 0.126) per disease and **−0.077** (−0.162 to +0.010) per pair. The per-disease interval includes zero when related diseases are resampled together. A rule variant chosen on validation diseases scores 0.524. A0_blind minus the rule is −0.309 (95% CI −0.371 to −0.249). | **Not shown.** A0 does not clearly beat a simple rule. It is above the untuned rule per disease only, and only with label access. |
| **Alternative.** Does loss of drug distinguishability explain the gap? | On the 947 positives with unique background neighbourhoods the gap is +0.387 (95% CI 0.321 to 0.453), the same as the full +0.385. | **Not supported** |

**Update, 31 December.** An independent critique changed how the H2 and practical verdicts should be read. The numbers in this file stand. See [critique_v0.2.md](critique_v0.2.md) for what was checked and what the paper now says.

The conclusion is limited to this oncology split and to these two training seeds. It does not establish clinical efficacy, a biological mechanism, or the effect of repairing the split.

## 1. Runs

| Run | Seed | Epochs trained | Best epoch | Validation macro MRR by epoch | Test indication macro MRR |
|---|---:|---:|---:|---|---:|
| A0 | 42 | 3 | 1 | 0.442, 0.422, 0.442 | 0.429 |
| A0_blind | 42 | 3 | 3 | 0.035, 0.038, 0.049 | 0.040 |
| A0 | 43 | 1 | 1 | 0.424 | 0.406 |
| A0_blind | 43 | 1 | 1 | 0.035 | 0.026 |

- **Epochs by seed.** Seed 42 trained 3 epochs per arm and seed 43 trained 1 epoch per arm, to save GPU time. A0 peaked at epoch 1 in both seeds. A0_blind peaked at epoch 3 in seed 42, and its epoch-1 validation score is the same in both seeds (0.0355 and 0.0354).
- **Epoch check.** Seed 42 A0_blind continued to 5 epochs from `best.pt`. This was only a test of whether more epochs raise validation MRR. It was a warm restart with Adam reset. Validation was 0.043 and 0.045, below the epoch-3 best of 0.049, so more epochs did not help. The scored checkpoint stayed epoch 3 and its test scores are identical to the first run.
- **Compute.** Four runs took 20.4 h (seed 42: 15.3 h, seed 43: 5.1 h). The seed 42 extension took about 5.1 h more.

## 2. Primary result: paired disease bootstrap

The unit is the disease. Each interval uses 10,000 resamples with seed 42, the same procedure as `gpu_kit/compare.py`. The pooled rows average the two seeds per disease before resampling. Seed variation is shown by the two seed rows, not by the intervals.

**Indication, 179 test diseases.** Mean macro MRR: A0 0.429 / 0.406 / 0.418 and A0_blind 0.040 / 0.026 / 0.033, for seed 42 / seed 43 / pooled.

| | A0 minus A0_blind, MRR | AP | Recall@20 | Recall@100 |
|---|---|---|---|---|
| Seed 42 | +0.389 (0.322 to 0.456) | +0.425 (0.359 to 0.490) | +0.485 (0.411 to 0.557) | +0.510 (0.442 to 0.576) |
| Seed 43 | +0.380 (0.315 to 0.446) | +0.414 (0.350 to 0.477) | +0.473 (0.403 to 0.542) | +0.477 (0.409 to 0.545) |
| Pooled | **+0.385 (0.320 to 0.449)** | +0.420 (0.355 to 0.483) | +0.479 (0.409 to 0.547) | +0.494 (0.429 to 0.557) |

**Other relations**, macro MRR difference:

| Relation | Diseases | A0 / A0_blind, pooled | Seed 42 | Seed 43 | Pooled |
|---|---:|---|---|---|---|
| Contraindication | 93 | 0.450 / 0.044 | +0.416 (0.322 to 0.508) | +0.395 (0.300 to 0.486) | +0.406 (0.312 to 0.495) |
| Off-label use | 91 | 0.565 / 0.014 | +0.627 (0.531 to 0.718) | +0.475 (0.379 to 0.568) | +0.551 (0.463 to 0.637) |

All six seed-level intervals exclude zero. The two seeds agree on indications and contraindications. Off-label use differs by 0.15 between seeds, and only 91 diseases back it.

## 3. Controls (H2 and the practical comparison)

Popularity (0.0385) and the gene-overlap rule (0.3423) were fixed before training. The comparisons below are paired by disease, which turns the design's descriptive comparison into an interval. All values are indication macro MRR differences.

| Comparison | Seed 42 | Seed 43 | Pooled |
|---|---|---|---|
| A0 minus popularity | +0.391 (0.324 to 0.458) | +0.368 (0.300 to 0.435) | +0.379 (0.313 to 0.446) |
| A0_blind minus popularity | +0.002 (−0.007 to 0.012) | −0.013 (−0.029 to 0.003) | −0.005 (−0.017 to 0.006) |
| A0 minus gene-overlap rule | +0.087 (0.038 to 0.137) | +0.064 (0.013 to 0.117) | +0.076 (0.026 to 0.126) |
| A0_blind minus gene-overlap rule | −0.302 (−0.365 to −0.241) | −0.316 (−0.378 to −0.256) | −0.309 (−0.371 to −0.249) |

Recall@20 agrees: A0_blind minus popularity is +0.013 (−0.008 to 0.036) and A0 minus the rule is +0.078 (0.027 to 0.131), both pooled. The design set no equivalence margin, so we say A0_blind is indistinguishable from popularity, not equal to it.

## 4. Failure analysis

### 4.1 The label-blind arm learned one drug ranking for every disease

- For A0_blind, each disease's score vector has a mean Spearman correlation of 0.97 (seed 42) and 0.98 (seed 43) with the model's own cross-disease average ranking. For A0 the figure is 0.92.
- Ranking every disease by that single average gives A0_blind 0.036 and 0.029, against its real 0.040 and 0.026. For A0 the single ranking gives 0.027 and 0.028 against its real 0.429 and 0.406. A0's disease-specific scores carry nearly all of its accuracy. A0_blind's carry none that we can measure.
- A0_blind's top 10 is the same few drugs for almost every disease. In seed 42, betamethasone, methylprednisolone, triamcinolone and dexamethasone appear for 162 to 166 of 179 diseases. In seed 43, sorafenib appears for 108.
- A0_blind scores below popularity on 85 of 179 diseases, about half.

### 4.2 Where A0 works and where it fails

Pair-level MRR over the 1,005 test indications, both seeds pooled. A route means the visible graph offers a path: a neighbouring disease with the same drug as a training indication, or a gene shared by the disease and the drug. The 95% intervals resample diseases and are for A0 only.

| Stratum | Pairs | A0 | A0_blind | Popularity | Gene-overlap rule |
|---|---:|---|---:|---:|---:|
| Neighbour route, with or without a gene route | 205 | **0.768** (0.612 to 0.930) | 0.068 | 0.129 | 0.530 |
| Gene route only | 194 | 0.308 (0.218 to 0.413) | 0.091 | 0.032 | 0.399 |
| **No route** | 606 | **0.157** (0.120 to 0.204) | 0.061 | 0.142 | 0.337 |
| Drug has 0 training indications | 123 | 0.005 (0.002 to 0.011) | 0.016 | 0.000 | 0.000 |
| 1 to 2 training indications | 219 | 0.434 (0.336 to 0.533) | 0.025 | 0.001 | 0.204 |
| 3 to 9 | 228 | 0.325 (0.249 to 0.410) | 0.025 | 0.004 | 0.382 |
| 10 or more | 435 | 0.328 (0.242 to 0.432) | 0.128 | 0.270 | **0.594** |

- **A0's strength is route-dependent.** With a visible neighbour route A0 scores 0.77. With no route at all, which covers 60% of pairs, it scores 0.16. This is consistent with A0 using training links as steps in a path.
- **Cold-start drugs are unreachable.** 123 pairs (12%) involve drugs with no training indication. Nothing ranks them (A0 0.005).
- **The rule beats A0 on widely used drugs.** For drugs with at least 10 training indications the rule scores 0.594 and A0 0.328.
- **Per disease:** A0's macro MRR is below 0.01 on 41 of 179 diseases and at least 0.5 on 72. It is below the rule on 41 diseases and below popularity on 27. Across seeds A0's per-disease scores correlate 0.93 (Pearson).

### 4.3 Edge-less drugs flood A0's rankings

Six candidates (of 7,870) have no edges at all in A0's graph, even counting training labels. A further 124 have no background edges but do have label edges. The six get one shared score per disease, identical to the last digit.

| | A0 seed 42 | A0 seed 43 | A0_blind (both seeds) |
|---|---:|---:|---:|
| Diseases where that score reaches the top 10 | 84% | 89% | 0% |
| Top-10 slots held by those six drugs | 48% | 52% | 0% |
| Top-1 prediction is Climbazole | 36 diseases | 66 diseases | 0 |

The frozen protocol keeps these drugs in every ranking, so **the headline numbers above include this effect**. A post hoc sensitivity run removes the six as competitors, never removing a drug that is itself a target. A0_blind does not change.

| | A0 seed 42 | A0 seed 43 | A0 minus A0_blind, pooled | A0 minus gene-overlap rule, pooled |
|---|---:|---:|---|---|
| All candidates (primary) | 0.429 | 0.406 | +0.385 (0.320 to 0.449) | +0.076 (0.026 to 0.126) |
| Without the 6 drugs | 0.474 | 0.477 | +0.442 (0.376 to 0.507) | +0.133 (0.084 to 0.184) |

- The flooding costs A0 0.044 and 0.071 macro MRR. It also explains most of the gap between the two seeds, which almost vanishes (0.474 and 0.477). In the 1-epoch seed 43 model the edge-less score reaches the top 10 more often (89% of diseases against 84%).
- With the six removed, A0's no-route MRR rises to 0.250 (0.193 to 0.320). That is still below the rule's 0.337. All route and popularity strata are in `routes.*_without_isolated` in the JSON.
- Why the six share one score, checked in the layers (`scripts/check_isolated_layers.py`): an edge-less drug receives no messages, so its score depends only on the weights and the query relation, which is the same for every test disease. A hand calculation reproduces the saved score to 4.2e-7 for all four checkpoints. Why the shared level is high is not known. An untested idea is in the critique.

### 4.4 Disease-level cases

A0's five worst diseases each have one or two positives. A0 ranks the true drug in the thousands, and in two of the five cases (CLL / SLL and laryngeal carcinoma) its top three are all edge-less drugs. Ranks are A0 seed 42.

| Disease | Positives | A0 MRR | True drug (rank) | A0 top 3 |
|---|---:|---:|---|---|
| Neuroendocrine neoplasm | 1 | 0.0002 | lutetium Lu 177 dotatate (6411) | avelumab, flutamide, climbazole |
| CLL / SLL | 2 | 0.0002 | idelalisib (4071), duvelisib (5422) | climbazole, clortermine, padeliporfin |
| Epithelioid sarcoma | 1 | 0.0002 | tazemetostat (4273) | olaratumab, pazopanib, tasonermin |
| Neurofibromatosis | 1 | 0.0002 | selumetinib (3385) | everolimus, avelumab, sulfadiazine |
| Laryngeal squamous cell carcinoma | 1 | 0.0004 | cetuximab (1535) | climbazole, clortermine, padeliporfin |

The gene-overlap rule wins where a training disease has almost the same drug list.

| Disease | Positives | A0 | Rule | What happens |
|---|---:|---:|---:|---|
| Six ovarian carcinoma subtypes | 15 each | 0.14 to 0.28 | 1.00 | A0 ranks cisplatin 1st but doxorubicin 8th to 11th |
| Lymphoma | 20 | 0.08 | 0.93 | A0 ranks the corticosteroid targets about 14th |
| Mantle cell lymphoma | 25 | 0.07 | 0.70 | A0 ranks the corticosteroid targets 17th to 20th |
| Myeloid leukemia | 17 | 0.36 | 1.00 | A0 ranks the first three targets 3rd |

A0 beats the rule most where the rule scores near zero, such as testicular germ cell tumor (4 positives, A0 1.00, rule 0.0001). The rule benefits from near-copy relatives in training: in `gpu_kit/controls/baselines.json`, 20% of indication test pairs have the drug labelled on a direct ontology relative in training, and 48% within two steps. A0 can use the same relatives, so neither number is a pure zero-shot result.

## 5. Conclusions against the hypotheses

1. **H1 holds.** Removing training links from propagation drops oncology indication MRR from about 0.42 to about 0.03. This is consistent across seeds, relations, metrics, the unique-neighbourhood subset and the isolated-drug sensitivity run.
2. **H2 does not hold.** Without the labels in the graph the model did not beat drug popularity per disease (it is worse per pair) and ranks drugs almost identically for every disease. In this protocol, nearly all measurable oncology accuracy is lost when training links are removed from propagation.
3. **The practical case is not made.** A0 is ahead of the ten-disease gene-overlap rule by 0.08 per disease (0.13 once edge-less drugs are removed) but behind it by 0.08 per pair, and the per-disease interval includes zero when related diseases are resampled together. A rule variant chosen on validation diseases scores 0.524 and beats A0 by 0.11 per disease. The rule is better on 23% of diseases and on widely used drugs, and A0 is weak where no route exists or the drug has no training indication.
4. **Loss of distinguishability is not the explanation.** The gap is unchanged on positives with unique drug neighbourhoods.
5. **Edge-less drugs are a real failure of A0's scoring.** They distort rankings and the seed comparison. Future runs should report results both ways, or fix how the model scores them.
6. **Where the model works.** Only where a similar training disease has nearly the same drugs: MRR 0.65 for the 98 diseases whose best drug-set overlap with a training disease is 0.8 or more. For the 33 diseases with no similar training disease (overlap below 0.2) it scores 0.019. These bins use the test labels, so they describe the benchmark and not a method.

## 6. Limits

- Two model seeds, one split seed and one random mask. Intervals describe disease sampling, not training variance.
- The test diseases are not independent (104 distinct sets of test drugs among 179 diseases). The intervals in this file treat them as independent. Intervals that resample groups of related diseases are in the paper and the critique, and they are wider.
- A reduced recipe: batch size 8 and 1 to 3 epochs against the published 16 and 8, and a slimmed graph. No published number was reproduced.
- 73% of the training labels are contraindications, and no arm uses one kind of label only.
- Sections 4.1 to 4.4 and the sensitivity run are exploratory. The route and popularity strata were not prespecified, and the sensitivity run is post hoc.
- No multiple-comparison correction across relations and metrics. The primary outcome is indication macro MRR.
- A0_blind used A0's recipe without tuning. A different recipe might retain signal. Five epochs with no gain argues against simple undertraining, but an optimisation failure is not excluded.
- The gene-overlap rule and popularity use the full candidate list with ties ranked last. The model arms use the same convention.

## Where things are

The run folders and the checksum list `CHECKSUMS-pt.txt` are in `results/l40s/` and on the `l40s-results` branch of `Varun1722/biopathnet-plus`. The four `best.pt` weights (about 1.9 MB each) are in the private Hugging Face repo `Neptunevg/biopathnet-plus`. Reproduce with `uv run python scripts/analyze_results.py`.
