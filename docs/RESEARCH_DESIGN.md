# How much does BioPathNet rely on known drug–disease links?

**Proposed study, before full training · PrimeKG v0.2 · 29 December 2026**

The first experiment asks whether a model can rank known treatments for a disease whose clinical labels have all been withheld. We change whether it can follow drug–disease links learned about **other diseases**. We measure how much ranking quality changes and how much remains.

The contribution of this phase is a corrected evaluation and a controlled measurement of an existing BioPathNet architecture. Both runs use the same correction. Estimating the effect of the historical split defect requires a separate comparison.

## 1. Research questions and decisions

| Question | Prediction or comparison | Interpretation |
|---|---|---|
| **Primary** · Does access to clinical edges help? | H1 predicts positive Δ, defined as the indication MRR of A0 minus the indication MRR of A0_blind. | A positive difference favours access. A negative difference favours exclusion. Compare the full training and scoring procedures, since each model learns its own weights. |
| **Secondary** · Does the model retain signal without clinical edges in its paths? | H2 predicts A0_blind exceeds drug popularity, which scored 0.03849. | Beating popularity shows predictive information beyond that rule. Phenotype, ontology and other curation patterns can contribute. |
| **Practical comparison** · Is the neural model worth the additional complexity here? | Compare both models against a rule that transfers known indications from up to ten training diseases sharing the most genes. Its MRR is 0.34233 and its Recall@20 is 0.48477. | If only A0 wins, the observed advantage relies on clinical-edge access under this protocol. If neither wins, the simpler rule remains competitive on this task. |

**Check an alternative explanation.** Removing clinical edges can make distinct drugs look identical. Recompute the gap on the same 947 positives whose drugs have unique background neighbourhoods. Keep all eligible drugs in the rankings. If the gap shrinks sharply, loss of distinguishability is a plausible contributor. This check alone cannot identify a biological mechanism.

The [CPU reference scores](../gpu_kit/controls/baselines.json) above are from the full A0 indication cohort. They were known before training. The GPU preflight measured feasibility. It produced no test performance estimates.

## 2. What the two models see

For the oncology holdout, the disease node and its background links remain visible. Both training sets exclude every clinical label on held-out diseases. This is transductive prediction with a disease-level label holdout. The historical two-hop sampling procedure uses labels when constructing its pool, so this experiment does not establish independence from all clinical information.

| Component | [A0 · reference](../gpu_kit/configs/A0.yaml) | [A0_blind · proposed variant](../gpu_kit/configs/A0_blind.yaml) |
|---|---:|---:|
| Background triples | 3,981,318 | 3,981,318 |
| Training triples used for learning and strict negative sampling | 32,600 | 32,600 |
| Training triples also in the propagation graph | 32,600 | 0 |
| Validation or test labels in the propagation graph | 0 | 0 |
| Trainable parameters | 466,753 | 466,753 |
| Drug candidates | 7,870 | 7,870 |

The only config difference is `train2_in_factgraph`. Its scope includes 7,073 indications, 23,637 contraindications and 1,890 off-label uses. The treatment question here concerns the combined contribution of those three relation types. The upstream model also masks the queried training edge during a training batch. Counts are before this temporary mask and inverse expansion.

### A real example of the switch

For validation disease 39540 and candidate drug 14019, the following paths exist in the packaged data. Arrows indicate the direction of message flow, including inverse relations.

~~~text
39540 → shared protein 4315 → drug 14019      available in both
39540 → related disease 29854 → drug 14019    last link available only in A0
~~~

The model never sees the direct indication for disease 39540. The indication linking drug 14019 to disease 29854 still teaches both models. Only A0 can also use that link as a step along a path.

Among 882 validation indications, 450 have a direct disease-neighbour route using an indication from training, 164 have a shared-protein route and 94 have both. Count each pair once per route type using the visible `disease_disease` and `disease_protein` edges, training indications and visible `drug_protein` edges. A route's availability says nothing about its learned weight. The comparable disease-neighbour route covers 205 of 1,005 test indications. The difference in coverage is a reason to report validation and test performance separately.

## 3. Proposed architecture

1. **Ask a disease-to-drug question.** For indication ranking, use the inverse of the stored drug-to-disease relation. Initialize the disease with a learned 32-value query vector. Other node states start at zero.
2. **Pass messages six times.** Each NBFNet layer multiplies the sending node state by a query-dependent vector for the edge type (DistMult). PNA summarizes the mean, minimum, maximum and standard deviation at three degree scales. A projection, layer normalization, ReLU and residual addition produce the next 32-value state.
3. **Score all drugs.** Concatenate each drug's final 32 values with the 32 query values. The same 64 → 64 → 1 network produces one ranking score per drug. Scores are uncalibrated.
4. **Train separately.** Use binary cross-entropy, 64 strict same-type negative samples per training triple, adversarial temperature 1, Adam at 0.001, batch size 8 and three epochs. Sampling treats missing links as unknowns used for training. A withheld positive can be sampled as a negative.

## 4. What completes this phase

Use the fixed data split 42 and two paired model seeds, 42 and 43. Make no tuning decisions from test results between seeds. Select the earliest best epoch for each run by validation indication MRR on 154 diseases. Then score the 1,005 known indications for 179 test diseases. Report contraindications and off-label use separately.

The primary outcome is **disease-macro filtered mean reciprocal rank**. For each known indication, exclude the disease's other known indicated drugs and calculate one divided by rank. Average within each disease first, then weight diseases equally. Recall@20, Recall@100 and average precision evaluate the full eligible list with the targets competing together.

Report both seed-specific differences and their paired 95% disease-bootstrap intervals from 10,000 resamples. Show training-seed variation separately. Consistently positive intervals support H1. Consistently negative intervals favour exclusion. Mixed directions or wide intervals crossing zero warrant an inconclusive result. Equivalence would require a prespecified practical margin. The paired script computes intervals for the model contrast. The CPU comparisons are descriptive unless separately paired by disease.

Finish with both comparisons, the fixed unique-neighbourhood check and a conclusion limited to this oncology split. The experiment remains informative if the proposed variant scores lower. It cannot establish clinical efficacy, discover a causal mechanism, isolate a particular donor path, or measure the effect of repairing the split.

**A later architectural question.** Does drug-action polarity add information beyond the mere availability of annotations? Compare a frozen A2 score, that score plus unsigned annotation support, and then the same score with opposing versus matching signs on the same edges. Use shuffled signs as a control. Only four A3 validation indications have signed evidence. The present runs do not fit sign weights or change the message-passing layer.

See the [training plan](NEXT_STEPS.md), [verified GPU measurements](reports/l40s_preflight_v0.2.json), [scoring code](../gpu_kit/evaluate.py) and [paired comparison](../gpu_kit/compare.py).
