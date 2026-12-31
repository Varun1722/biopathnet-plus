# Independent review of the BioPathNet architecture and training plan

29 December 2026 · BPR v0.1 revision 3 · cell proliferation · split seed 42 · one L40S, 40 hours

**Decision — keep the backbone, hold scored training, defer the signed convolution.** The most informative experiment is a matched pair of runs that measure how much drug ranking depends on clinical label edges. The present split generator, graph reduction and evaluation code would make that result hard to interpret.

This reviews [the design](../PAPER_NOTES.md#8c-proposed-architecture-draft-of-2026-12-29-nothing-run), [the run plan](../NEXT_STEPS.md), [the release](../../DATASET_CARD.md), the actual archive and [BioPathNet at b051a90](https://github.com/emyyue/BioPathNet/tree/b051a9003a1363b5655cdb7dfdad60609c0e4fe3). **Kit** below means the shipped data. **Replay** means a temporary rebuild changing only two-hop reachability. The replay is a diagnostic, with the original validation procedure still in place. No production data or training code was changed.

## What I would train

| Component | Decision | Reason |
|---|---|---|
| Backbone | Keep six 32-wide [NBFNet](https://arxiv.org/abs/2106.06935) layers, query-dependent DistMult, PNA, layer normalization, ReLU and residuals. | A reproducible reference. Four hops already reach 946 of 1,005 indication pairs on replay A0 without drug–drug or label edges. Six reach 951. Reachability alone cannot establish the best depth. |
| Readout | Keep the MLP on the final candidate state and the query embedding. | A disease query scores every drug in one propagation. Save raw scores with stable drug and disease IDs. |
| Learning | Keep the three relation types, binary cross-entropy, 64 strict same-type sampled negatives, adversarial temperature 1 and Adam at 0.001 for the first pair. | Keep supervision fixed. A sampled missing link is an unknown. A contraindication has its own query relation and is not a verified negative indication. |
| Primary contrast | Use the same rebuilt A0 graph with `train2_in_factgraph` on and off. Keep `include_factgraph: yes` in both. | This isolates access to training labels during propagation. The model still learns from the same clinical labels in both runs. |
| Direction | First test an explicit two-hop feature against annotation availability on the same graph. | Exact polarity is cheap to compute. The proposed tie is a regularizer whose effect would otherwise be difficult to identify. |

[Model lines 111–205](https://github.com/emyyue/BioPathNet/blob/b051a9003a1363b5655cdb7dfdad60609c0e4fe3/biopathnet/model.py#L111-L205) initialize the source with the query relation, all other nodes with zero, then gather the requested candidates. The kit stores `drug, indication, disease`. To rank drugs for a disease, use **head prediction**, implemented by reversing the query. The other direction ranks diseases for a drug.

### What the switch actually measures

I loaded the kit with the upstream CPU loader. A0 has 454,017 parameters, 3,042,775 propagation triples with labels and 3,009,675 without, before inverse expansion. The blind arm removes **all 33,100** training labels, including contraindications and off-label use. Its separate supervision graph keeps the labels for strict negative sampling. At fixed seed the two arms sampled identical negatives for all 1,024 positions in one batch. See [graph construction](https://github.com/emyyue/BioPathNet/blob/b051a9003a1363b5655cdb7dfdad60609c0e4fe3/biopathnet/task.py#L55-L96) and [negative sampling](https://github.com/emyyue/BioPathNet/blob/b051a9003a1363b5655cdb7dfdad60609c0e4fe3/biopathnet/task.py#L339-L417).

As an architecture contribution, this switch has limited novelty because upstream already implements it. The stronger question is how much treatment-edge access matters under a rigorously defined holdout.

The valid claim is **reliance on clinical label edges in a graph where test diseases and background facts are visible**. In replay A0 without those labels or drug–drug edges, 115 test indications still have a drug-effect–phenotype–disease route of length two. Only 269 have a direct shared target gene. Ontology, phenotype, degree and curation patterns remain available. A successful prediction or a high-gradient path alone does not demonstrate a mechanism.

## Must fix before a scored run

### 1. Two-hop sampling loses highly connected nodes

[split.py lines 65–74](../../src/bpr/split.py#L65-L74) multiplies an 8-bit integer adjacency matrix by an 8-bit frontier. With 128 seed leaves linked to one hub, the routine returns the hub as unreachable. At 127 it succeeds. The multiplication can wrap before the positive-count check.

I independently expanded both endpoints of each edge twice using Boolean membership. On oncology, the result agreed node for node with an int32 sparse calculation. All 15 base masks checked across the five areas and A0, A0q and A1 differed from the released masks. A1c, A2 and A3 inherit A1's draw.

| Oncology mask | Current reachable nodes | Replay nodes | Current eligible edges | Replay eligible edges |
|---|---:|---:|---:|---:|
| A0, grouped diseases held out | 55,350 | 56,563 | 2,056,678 | 3,688,523 |
| A0q, published-style holdout | 54,433 | 55,619 | 1,967,086 | 3,675,100 |
| A1, Plus | 62,974 | 64,869 | 2,003,143 | 3,609,224 |

These are canonical edges eligible for random masking. The count of omitted nodes in each area shows which splits need to be rebuilt.

| Missing reachable nodes | A0 | A0q | A1 |
|---|---:|---:|---:|
| Cell proliferation | 1,213 | 1,186 | 1,895 |
| Mental health | 1,230 | 1,372 | 1,601 |
| Cardiovascular | 1,107 | 1,248 | 1,579 |
| Anemia | 1,316 | 632 | 840 |
| Adrenal gland | 3 | 1 | 2 |

For oncology, A0 supervision changes from 33,100 to 33,403 triples, with **5,588 old training triples leaving and 5,891 entering**. The A0 test stays at 2,378 triples. A0q test changes from 2,175 to 2,160. Its replay also contains one indication test pair present under off-label use in validation.

**Fix.** Use int32 throughout reachability or the Boolean reference below. This repairs the neighborhood calculation. A separate sensitivity check should compare with a mask drawn from background only, since the historical protocol uses held-out labels when constructing its sampling pool. Test 127, 128, 255 and 256 neighbors and compare real masks against independent traversal. Regenerate the affected area splits, audits, graph variants, manifests and archive under a new revision. Keep the old archive identifiable. The grouped-disease lookup defect is separate and survives this finding.

### 2. The default runner selects a different task

[run.py lines 47–76](https://github.com/emyyue/BioPathNet/blob/b051a9003a1363b5655cdb7dfdad60609c0e4fe3/script/run.py#L47-L76) picks the best validation `mrr` and then evaluates validation again and test. [task.py lines 215–322](https://github.com/emyyue/BioPathNet/blob/b051a9003a1363b5655cdb7dfdad60609c0e4fe3/biopathnet/task.py#L215-L322) pools both directions and all relations. Its AP and AUROC compare each positive with a single randomly sampled negative per direction. The [BioPathNet paper](https://www.nature.com/articles/s41551-025-01598-z) ranks drugs per disease and reports indication and contraindication separately.

In the kit, 4,609 of 4,671 validation rows concern diseases with training labels. On replay it is 4,657 of 4,715. A0 test has zero such diseases. The checkpoint comparison puts most of its weight on familiar diseases. Contraindications also dominate the kit loss by row count, with 24,319 of 33,100 training examples. Keep the loss fixed for the first pair, log performance by relation and test any change in sampling separately. The stock validation filter also reads all known positives, including test, through `self.graph`. On clean disease-to-drug validation the test diseases are disjoint, but the reverse task can share drugs.

**Fix.** For the architecture study reserve whole validation diseases from the non-test pool, withholding their labels across all three relations. Keep identical partitions across each paired comparison. Use training and validation positives only for validation filtering. Keep a separate historical protocol if reproducing the paper. If no new validation split is possible, fix the epoch count before seeing scores and label the run exploratory.

- Primary metric proposed here is disease-macro filtered indication MRR. Rank each known indicated drug against same-type candidates after removing other known indications for that disease. Give ties the pessimistic rank used upstream. Average reciprocal ranks within each disease, then average diseases equally.
- Keep pair-weighted MRR as a secondary comparison. Compute Recall@20, Recall@100 and average precision from one full ranked list per disease with all relevant held-out positives present. Report contraindications separately. Use the same IDs, exclusion rules and ties for CPU baselines.
- There are 179 A0 indication diseases, versus 201 with any relation. Save each score, rank, split, eligibility status, model seed and checkpoint. Bootstrap paired differences by disease. Report variation across training seeds separately. A disease bootstrap at one seed cannot measure training variation.

**Never calibrate with `fast_test` on this runner.** It is off in the kit. [Nested subsets](https://github.com/emyyue/BioPathNet/blob/b051a9003a1363b5655cdb7dfdad60609c0e4fe3/biopathnet/util.py#L99-L111) supply local indices to an absolute edge mask. With `fast_test=8` on A0 blind, I verified all **7,049** validation and test rows remained in propagation, including 1,968 indications. Form the complete graph masks first. Limit training batches and separately sample validation queries afterward.

### 3. Removing drug–drug edges changes what the model can distinguish

[variants.py lines 15–31](../../src/bpr/variants.py#L15-L31) filters triples but copies the original metadata and statistics. [BioPathNet's loader](https://github.com/emyyue/BioPathNet/blob/b051a9003a1363b5655cdb7dfdad60609c0e4fe3/biopathnet/dataset.py#L405-L470) constructs the vocabulary from the four triple files. Thus A0's kit metadata lists 7,808 drugs but the actual loader admits only 6,496 drug candidates. A0q loads 6,475. The CPU [audit](../../src/bpr/audit.py#L38-L44) uses its supplied node table, which can include many more.

There is also a representational limit. For a disease query, two drugs with identical typed neighbors start with the same state and receive identical messages at every layer. There are no drug identity or chemical features to break the tie. I grouped drug IDs by sorted pairs of relation and adjacent node. A positive counts as tied if another drug in its group remains after filtering known indications. Numerical roundoff can obscure exact symmetry.

| A0 replay, labels excluded from propagation | Background rows | Loaded drugs | Indications with an isolated drug | Indications with a structurally tied competitor |
|---|---:|---:|---:|---:|
| Full | 5,689,578 | 7,870 | 7 | 50 |
| Drop every drug–drug edge | 3,024,858 | 6,565 | 54 | 130 |
| Keep drug–drug edges touching drugs with no other background edge | 3,981,332 | 7,870 | 7 | 54 |

Denominator is 1,005 indication pairs. In the middle row, restoring training labels reduces 130 tied positives to 26. A real CPU forward pass at random initialization returned finite scores for all 6,565 drugs. All 304 isolated drugs had one identical score. The 3,629 distinct scores matched the number of distinct neighborhoods on this query. A score decrease after removing clinical labels could therefore reflect loss of drug identity as well as reduced transfer from related diseases. Report a sensitivity analysis on the fixed subset with a unique neighborhood in the label-excluded graph. Keep every eligible drug in the ranking.

**Fix.** Time the full graph first if feasible. The last row is my budget alternative. Determine support from background edges alone, before adding labels, and preserve both directions of the selected interactions. It cut 30% of background rows in the replay. Its accuracy and speed remain unmeasured. Either way, freeze the same candidate IDs for paired runs, report disconnected and tied cases alongside the overall result, and regenerate statistics from the actual files. This is a study of label-edge dependence, so retain the graph choice in the claim.

### 4. A0q versus A0 cannot isolate the donor effect

The groups selected for withholding affect the test set, the random background mask, training labels and validation allocation. In the replay, A0 and A0q share 27,810 training triples and only 636 validation triples. The local [masking logic](../../src/bpr/split.py#L99-L130) samples relation triples, whereas [TxGNN](../../data/raw/txgnn/datasplit.py#L107-L133) samples directed endpoints and [deduplicates by endpoints](../../data/raw/txgnn/utils.py#L80-L121). Call A0q a published-style reconstruction. The kit also shortens training from eight to three epochs.

**CPU check.** On the replay's common 854 indications, 157 diseases and 6,444 loaded drugs, I ranked drugs by training indication count or by indications transferred from the ten diseases sharing the most target genes. Donors were weighted by shared-gene count, excluding self and zero overlap, with donor ties broken by numeric node ID. Each method used the union of known indication positives as the filter, preserving the target itself.

| Training evidence | Popularity, macro MRR | Gene-overlap transfer, macro MRR | Transfer, pair MRR |
|---|---:|---:|---:|
| A0 | 0.0408 | 0.3613 | 0.4315 |
| A0q | 0.0443 | 0.3661 | 0.4612 |
| A0q with the 133 in-area training indications removed | 0.0415 | 0.3436 | 0.4291 |

The transfer baseline changes by **0.0048** across protocols and **0.0225** when removing donors from A0q alone. These are descriptive CPU results on one split. Neither number estimates a BioPathNet effect.

**Fix.** Use A0q versus A0 for protocol sensitivity only. Recompute their shared test triples and drug IDs after rebuilding. `A0/test_common.txt` is for comparisons with Plus. For a cheaper donor-specific measurement, score one fixed A0q checkpoint twice with and without the predefined donor label edges in propagation. Keep the scoring mask, queries and parameters identical. This measures inference dependence. Measuring effects on learning requires retraining under a matched intervention.

## Architecture review of the sign proposal

### 5. Treat the sign tie as parameter sharing

With `dependent: yes`, each layer produces relation vectors from the query. The proposed tie generates opposite **messages** for opposite edge types given the same incoming state. It places no fixed constraint on the final path score. The underlying problem is in [the full update](https://github.com/emyyue/BioPathNet/blob/b051a9003a1363b5655cdb7dfdad60609c0e4fe3/biopathnet/layer.py#L116-L174).

- A bias-free linear map commutes with a global sign flip. The explanation in the design notes about all linear maps is incorrect.
- PNA includes a standard deviation that loses sign, and negation exchanges the roles of maximum and minimum. The biased projection, normalization with learned offsets, ReLU, boundary injection and shortcut also leave path parity unconstrained.
- Even the sign convention within one relation family can be reversed by negating its learned base vector. The network must learn whether opposite drug and risk signs favor the indication query.

The proposed sign convention for risk is internally consistent if the drug acts through the same gene and biological context. A graph-level sign cannot capture changes across tissue, disease stage, dose or target isoform. An opposite sign gives a hypothesis, never proof of benefit. Contraindications can also arise through unrelated risks.

I applied a temporary sign remap to the real relation projections for forward and inverse IDs. A five-node graph contained a drug, shared gene, disease and two isolated candidates. With seed 42 and six layers, the untrained logits for positive/positive and negative/negative paths were 0.2483 and 0.0117. The other two sign combinations gave 0.3415 and 0.0404. Fused and ordinary CPU paths agreed within 0.000001 and backpropagation was finite. This disproves guaranteed cancellation. It says nothing about predictive performance.

If retained later, tie by relation name per layer, query and traversal direction. The stored gene–disease edges actually run **disease to gene**. For disease-to-drug ranking, the drug action edge is traversed in reverse. Use separate forward and inverse parameters, preserve the sign annotation when reading an edge backward, and do not infer reverse causality. Test both [message paths](https://github.com/emyyue/BioPathNet/blob/b051a9003a1363b5655cdb7dfdad60609c0e4fe3/biopathnet/layer.py#L57-L82), the gradient route used by explanations and checkpoint reloads. Save the vocabulary. The kit assigns `indication` ID 28 on A0 and 27 on A0q.

### 6. The available signs support a smaller experiment

[A3 adds parallel triples](../../src/bpr/build_arms.py#L50-L78) on existing endpoints. The replay adds 45,403 triples, including 115 `modulate` edges with no definite sign. This changes PNA degree and message statistics and reveals which pairs have annotations. Comparing A2 with A3 alone cannot assign a gain to polarity. On the replay's slim graph, 86 of 740 A2 indication positives had a tied competitor. That fell to 73 on A3 and **also to 73 with signs erased** while retaining the annotations.

The following counts use [the proposed mapping](../../src/bpr/direction_edges.py#L19-L23). Increase is positive, decrease negative. Gain-of-function risk and loss-of-function protection count as positive risk direction, loss-of-function risk as negative. Exclude modulation, ambiguous and unknown effects from sign arithmetic. This is a mechanistic hypothesis subject to biological context. [Open Targets](https://platform-docs.opentargets.org/evidence) distinguishes the direction on the target from the direction on the trait.

| A3 replay indications | Total pairs | Any signed two-hop path | Opposing risk | Same direction | Diseases with a covered positive |
|---|---:|---:|---:|---:|---:|
| Train | 7,875 | 73 | 41 | 32 | 29 |
| Validation | 1,125 | 6 | 4 | 2 | 6 |
| Test | 740 | 55 | 46 | 9 | 16 |

All 85 signed two-hop paths supporting those 55 test positives used **decrease** on the drug side. This split supplies no direct positive test of an increase opposing loss-of-function risk. The existing [coverage code](../../src/bpr/direction_check.py#L29-L34) omits the protective type. Including it adds two train positives in the replay. The earlier 7% number counted 52 opposing-risk cases in the old release. Any-sign coverage measures a different quantity. Neither is an upper bound on how many scores a six-layer network can change.

On the **original released A3** full graph, I also checked an untuned rule ranking all 9,127 drugs by the number of opposing-risk paths. Its filtered pair MRR was 0.00593, against 0.00609 for counting the same annotated paths with polarity erased. Among the 55 covered positives the figures were 0.07845 and 0.08063. This weak rule provides no evidence of a directional advantage. The neural question remains open. The earlier sign-shuffle diagnostic in [direction_check.py](../../src/bpr/direction_check.py#L42-L69) uses pooled labels, a single global permutation and a different graph from the held-out A3 task. It cannot establish incremental ranking performance within a disease. These test diagnostics are exploratory and should be disclosed in any paper.

### Recommended direction experiment

Use a frozen label-excluded A2 model and compute features from the visible signed A3 annotations. A2 and A3 share the same supervision and base endpoints. Never compare A0 directly with A3 to attribute a change to signs. A0 and A3 differ in graph, candidate population, labels and test cohort.

For each candidate drug and disease, count distinct shared genes with opposing signs (`C`) and same signs (`D`). Preserve both counts when different genes disagree. Evaluate three nested scores.

1. Use the frozen indication logit `s`.
2. Add annotation support with `s + b log(1 + C + D)`.
3. Test polarity with `s + b log(1 + C + D) + w [log(1 + C) − log(1 + D)]`.

The exact product of the two edge signs determines the counts. Both additions vanish when there is no signed path. Fit any weights on out-of-fold predictions for training diseases only, or predeclare a fixed rule before fresh evaluation. The six covered validation positives are too few for a search over settings. If there are insufficient independent examples, report the count diagnostics and defer the fit.

Use the same annotated endpoints and multiplicities for the control. Shuffle signs within each family, preserving counts and degree strata where possible. Compare on the full list of drugs for every disease. Report any-sign coverage and disease counts as secondary diagnostics. Selecting only concordant positives would favor the proposed rule by construction.

Only pursue a learned message change if the signed feature improves on support alone under a locked evaluation. Then compare untied and tied vectors on identical A3 files with matched seeds and shuffled signs. This tests the value of parameter sharing. [FLASH](https://pmc.ncbi.nlm.nih.gov/articles/PMC13192585/) uses signed motifs and a sign-aware training objective. Its results do not validate this particular tie.

## GPU plan after the fixes

1. **Freeze the experiment.** Record the revised split hashes, validation disease list, candidate and filter IDs, graph recipe, primary metric, tie rule, training seeds, and batch and epoch policy. Run the two CPU baselines on the exact evaluation universe. [Alipour's reanalysis](https://arxiv.org/html/2612.32820v1) and the [OREVID preprint](https://www.preprints.org/manuscript/202610.1918/v2) motivate this check. Their results cannot predict the magnitude or direction of our paired difference.
2. **Calibrate on the chosen real graph.** Use a CUDA 11.8 development environment matching the kit wheels, a C++ compiler and `nvcc`. Pin the tested TorchDrug and PyG versions. Run `python -m pip check`, then the toy test. Quote `--gpus '[0]'` in zsh. Start with eight queries, check a smaller batch on memory failure and try 16 only with headroom. Use the same final batch size in paired runs. [PyTorch's extension documentation](https://docs.pytorch.org/docs/main/utils/cpp_extension.html) explains the compiler requirement.
3. **Measure before committing hours.** With the full held-out masks constructed, run warm-up plus 100 measured training batches and one streamed validation sample in each mode. Record step time, allocated and reserved GPU memory, peak host RAM, checkpoint size, validation throughput and finite losses. Do not run the test split during calibration. A bounded call to [Engine.train](https://github.com/DeepGraphLearning/torchdrug/blob/6066fbd82360abb5f270cba1eca560af01b8cc90/torchdrug/core/engine.py#L125-L182) avoids the stock runner's automatic validation and test sequence.
4. **Run A0 and A0 blind as a pair.** Seed 42 identifies the dataset split. Vary model seeds separately. My planning assumption reserves four of the 40 hours for setup, evaluation and recovery. With 36 hours for training runs including routine validation, three pairs fit at six hours per run and two pairs at nine. Above nine hours, prioritize a single pair before adding arms. Use measured end-to-end costs. A one-seed result is exploratory.
5. **Spend any remainder on the question selected in advance.** Prefer additional paired seeds for the architecture claim. An A0q donor intervention serves the benchmark claim. The signed study needs its A2 reference and annotation control. Defer the longer Plus ladder, additional areas and temporal evaluation. The sealed temporal data was left untouched. A1 versus A1c changes a selected set of disease–gene edges. A matched edge-removal control would help separate loss of connectivity from removal of clinical evidence. A1c versus A2 combines new label sources and conflict resolution. It cannot attribute an effect to MeDIC alone. T0 versus T2 also changes both evidence and labels, so use T1 as the intermediate control if revisiting the temporal study.

### Memory and evaluation

The [TorchDrug engine](https://github.com/DeepGraphLearning/torchdrug/blob/6066fbd82360abb5f270cba1eca560af01b8cc90/torchdrug/core/engine.py#L203-L225) accumulates CPU predictions and masks, then concatenates them. Kit A0 validation spans 4,671 × 2 × 127,890 entries. FP32 predictions and Boolean masks alone total 5.56 GiB. With retained lists, concatenated tensors and the evaluator's int64-to-FP32 mask conversion, those arrays can occupy about 24.5 GiB. At batch 16, the six 416-wide PNA linear inputs alone represent about 19 GiB on the GPU. These estimates describe tensor sizes. Actual peaks require measurement.

Stream by unique disease and relation. The current 963 validation indications require 478 unique disease queries. Score all drug candidates once per query, save each ranked list and release the batch. Switching `full_batch_eval` off in the current implementation repeats propagation per 64-candidate chunk, roughly 2,000 chunks per direction on A0.

## Verification record

- All 13 existing dataset tests passed. The split tests lacked a high-degree hub case. Both kit directories passed `bpr.validate`, which checks file and holdout integrity but does not rederive two-hop reachability.
- All 29 archive files matched the working kit. SHA-256 of `gpu_kit.tar.gz` was `69e211661fdc81845f9060e8fcdef6f0317730d9ef77583245cff7b2f26d8df2`. The shell syntax and three rendered configurations passed.
- Real BioPathNet loader, graph masks, sampled negatives, toy training for five epochs, checkpoint reload, CPU sparse kernels, toy sign remap and one untrained real-graph validation query were exercised. The isolated macOS ARM CPU check used Python 3.11, PyTorch 2.0.1 and [TorchDrug source 6066fbd](https://github.com/DeepGraphLearning/torchdrug/tree/6066fbd82360abb5f270cba1eca560af01b8cc90) via the import path. The kit targets Linux and Python 3.10. Its installation, CUDA kernels, GPU memory, real training speed and trained model performance remain unverified.
- The following read-only regression check can reproduce the first failure from the research directory with the existing environment. The assertion fails on revision 3 and should pass after repair.

```python
import numpy as np
from bpr.split import two_hop_mask

leaves = np.arange(128)
hub = 128
mask = two_hop_mask(leaves, np.full(128, hub), 129, leaves)
assert mask[hub], "The hub is one hop from every seed"
```

For the independent two-hop reference, start with only the seed nodes marked. In each of exactly two rounds take a copy of the current Boolean mask. For every edge with either endpoint marked in the copy, mark both endpoints in the result. This avoids integer counts and within-round propagation.
