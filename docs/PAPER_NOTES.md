# Paper notes: what was done, why, and what to cite

## Current protocol, 29 December 2026

Use [the v0.2 runbook](NEXT_STEPS.md) for training, split counts, candidate filters, controls and measurements. The original sections below document v0.1 revision 3 and the design discussion. Section 8c has been superseded.

Training finished on 30 December 2026 for seeds 42 and 43. The results and failure analysis are in [reports/results_v0.2.md](reports/results_v0.2.md).

Status, 31 December 2026: the paper was revised after an independent critique. The critique, with what we verified and what we did not, is in [reports/critique_v0.2.md](reports/critique_v0.2.md). Where this file or `results_v0.2.md` disagree with the paper, the paper and the critique are newer.

The primary contrast is label access during propagation in a transductive disease holdout. A0q changes several aspects of the split and supports protocol sensitivity only. The proposed sign tie shares parameters. A bias-free linear map commutes with global negation, but PNA statistics, learned offsets, activation and residual paths do not enforce sign parity. The new A3 validation set covers only four indicated pairs on four diseases. Defer fitting a polarity score until independent training-disease predictions are available. Use annotation counts and matched sign shuffles before considering a learned sign intervention.

## Historical notes

Purpose: one place for everything the paper will need, so nothing has to be reconstructed later. Rule: when a number, a decision or a caveat changes, change it here in the same sitting and add a line to the log (Sec. 9).
Citation keys in [brackets] are entries of `docs/references.bib`. Numbers are for dataset revision 3 (2026-12-29) and come from the generated reports named next to them; if a report is regenerated, the report wins.
Related files: `DATASET_CARD.md` (what the dataset is), `docs/NEXT_STEPS.md` (GPU plan, runtime and run-count estimates), `docs/STATS.md` (sizes), `docs/reports/` (one report per analysis).

## 1. What we did with the dataset, in order

1. **Took two published graphs.** Original PrimeKG [primekg2023] (129,375 nodes, 4,050,064 edges) and PrimeKG-Plus [primekgplus2026, primekgplus_data2026] (129,317 nodes, 3,841,370 edges), its 2026 update. Both store every edge twice; we keep one row per edge (`bpr.kg`).
2. **Re-implemented the zero-shot split of TxGNN [txgnn2024, txgnn_code] that BioPathNet [biopathnet2026, biopathnet_code] uses.** All diseases of one area (for example all cancers) are hidden in training and used for testing. Five areas, seed 42. Disease areas come from the Disease Ontology [diseaseontology2022], disease ids from MONDO [mondo2022, mondo_journal].
3. **Found that the published split does not hide all diseases of the area** (Sec. 2, finding F1). We ship both the published behaviour (`A0q`) and a corrected split (`A0`).
4. **Moved the labels and test pairs to PrimeKG-Plus** (`A1`). A label is carried only when the whole original disease node sits inside one Plus node.
5. **Found that PrimeKG-Plus contains knowledge of approved drugs inside its disease-gene edges** (F2) by reproducing those edges from Open Targets [opentargets2025] 25.09. `A1c` removes the 18,320 affected edges on the nodes we keep.
6. **Merged three label sources** for `A2`: original PrimeKG labels, PrimeKG-Plus labels, and MeDIC [medic2026] (drug-label indications and contraindications). Pairs on which sources disagree (indication vs contraindication) are dropped: 172. Result: 36,728 training pairs, 3,962 of them from MeDIC alone.
7. **Added direction** for `A3`: a sign on existing drug-target edges (inhibits / activates / modulates, from ChEMBL mechanisms [chembl2024] via Open Targets) and on existing disease-gene edges (loss- or gain-of-function risk, from Open Targets genetic evidence). About 44k signed triples per split. No new drug-target or disease-gene pair is added.
8. **Built a time-based test set** (`temporal/`): train on what was known at 2021-06-30, test on approvals that appear in later Open Targets releases. 71 validation and 91 test pairs.
9. **Reviewed the result twice** (Sec. 4) and fixed what the reviews found (Sec. 5 of the card): six build defects in the first review; in the second, a defect of PrimeKG-Plus itself (F3) that made us remove 486 of its disease nodes.

Deliverable: `data/release/v0.1/`, 33 dataset folders in BioPathNet's file format, 410 files with checksums. Nothing has been trained yet.

## 2. Findings, their evidence, and what is still missing

| id | claim | evidence (all CPU, reproducible) | not yet shown |
|---|---|---|---|
| F1 | The TxGNN disease-area split never holds out grouped disease nodes, so 11% (cancers) to 38% (mental health) of an area's labels stay in training as near-copies of test diseases. | Unmodified TxGNN code run on PrimeKG returns 0 grouped nodes in all five areas (`scripts/verify_txgnn_holdout.py`); cause is a string-vs-integer comparison in `get_nodes_for_doid`. Test-disease counts match the independent reanalysis [reanalysis2026] (159/36/46/11/6 vs their 156/33/43/11/6). `docs/reports/txgnn_holdout.md`. | How much BioPathNet's score drops on the corrected split (`A0q` vs `A0`, GPU). |
| F2 | PrimeKG-Plus leaks approved-drug knowledge through Open Targets' `known_drug` score: 21,247 of its disease-gene edges (8.2%) exist only because of it. | Plus edges reproduced from Open Targets 25.09 at precision 0.991 / recall 0.990; share of indication pairs with a drug-target-gene-disease path: 38.4% in Plus, 25.0% after removal, 30.2% in original PrimeKG. `docs/reports/ot_assoc.md`. | Effect on BioPathNet (`A1` vs `A1c`, GPU). |
| F3 | PrimeKG-Plus merges unrelated diseases into single nodes: 486 of its 1,180 grouped nodes (41%). Breast cancer sits inside "alcohol-related disorders". These nodes carry 12.5% of its disease-gene edges and 23% of its indications. | Name-and-ontology test; 9 of 1,267 groups flagged in original PrimeKG, 0 of the 259 groups Plus inherited unchanged; the test accepts a random disease into a random group in 2.0% of trials. Same file in both Zenodo releases. `docs/reports/plus_grouping.md`. | Nothing for the claim. The cause is an inference from the authors' notebook, not confirmed by them. |
| F4 | Direction signs separate indications from contraindications: a drug that opposes the disease mechanism is on 5.6% of indication pairs, 0.22% of contraindication pairs, 0.57% of random pairs. | Sign-shuffle control gives 3.2% / 0.94%. `bpr.direction_check`. | Whether a graph model uses it. Coverage is 7.0% of cancer test indications and under 1% elsewhere, so any effect will be confined to oncology. |
| F5 | MeDIC adds 3,962 training pairs no other source has, of mixed quality: 10.8% wrong, 23.4% wrong or loose. | 500-pair audit against the regulator label text (Sec. 4). `docs/reports/medic_audit.md`. | Whether the extra labels help (`A1c` vs `A2`, GPU). `A2` also adds Plus's own labels, so it cannot credit MeDIC alone. |

Novelty position (answer given to the question "is building the dataset publishable?"): dataset and benchmark papers are a recognised type (PrimeKG itself is one [primekg2023]), but merging sources is not the contribution. The contributions are F1, F2, F3 and the corrected, checksummed benchmark with paired versions. [reanalysis2026] already reports part of F1 (test diseases left in training supervision, similar-disease baseline); ours adds the root cause in the code and the fix. A reviewer will still want at least one model result showing that the fixes change scores.

## 3. Decisions and their reasons

| decision | reason | date |
|---|---|---|
| Ship the published split (`A0q`) next to the corrected one (`A0`). | The size of the leak is itself a result; it needs both. | first build |
| Test truth is always the original PrimeKG labels, in every version. | Keeps all versions comparable to published numbers and to each other. A model gets no credit for a MeDIC or Plus label on a test disease. | first build |
| One factor changes per version (`A1` -> `A1c` -> `A2` -> `A3`); same held-out diseases, test pairs, random masking and seed. | Paired comparisons need fewer runs to detect a difference. | first build |
| Direction is a sign on an existing edge, never a new edge. | Otherwise "direction" would be confounded with "3,400 more drug-target links"; those links added no path to any test pair. | review 1 |
| In corrected versions a drug-disease pair is on one side only (training or validation), under all its relations. The published-split version keeps TxGNN's behaviour. | Removes a small validation leak (about 1% of validation pairs) without changing the reproduction. | review 1 |
| Temporal pairs are judged per disease node, not per member disease. | A grouped node "knows" a drug if any member disease did. | review 1 |
| Remove the 486 wrongly merged PrimeKG-Plus nodes from the Plus versions (chosen by the project owner over "keep and flag" and "stop using PrimeKG-Plus"). | Training or testing on a node that mixes breast cancer with alcohol-related disorders is not meaningful, and the merge cannot be undone. Cost: test sets shrink by 8% (cancers), 5% (mental health), 17% (cardiovascular). | 2026-12-29 |
| Keep MeDIC labels, but as an optional version (`A2`), not in the headline. | They are training-only, so their errors cannot inflate a score; the with/without comparison measures their value. | 2026-12-29 |
| The temporal set is a side check, not a headline. | 91 pairs, low power, and many read as late curation of old uses. | review 1 |
| Keep the release path `v0.1` and count revisions in the card. | Nothing has been distributed. | review 1 |

Not decided yet (owner's call): which areas to run (cancers only, or plus cardiovascular); slimmed graph without drug-drug edges as default; whether to add direction sources or accept an oncology-only effect; the paper's headline. See `docs/NEXT_STEPS.md`.

## 4. How the dataset was checked

1. **Loader rules** (`bpr.validate`, all 33 folders): file format, no duplicate triples, every node typed, no test pair or held-out disease in training or validation.
2. **Independent re-derivation** (`scripts/review_release.py`): 1,380 checks that rebuild every expectation from the raw graph files without the build code. 0 violations. First run of this script (revision 1) found six defects.
3. **Unit tests**: 13.
4. **Determinism**: rebuilding one area of all six versions reproduces 73 files byte for byte.
5. **MeDIC audit of 500 pairs** (`scripts/medic_audit.py`, `docs/reports/medic_audit.md`, sheet `docs/reports/medic_audit_sheet.csv`):
   - Population: the 4,827 pairs only MeDIC had at revision 2. Sample: 500, seed 20261229; 372 indications, 128 contraindications.
   - Each pair was compared with the label text MeDIC extracted it from (FDA, EMA or PMDA label section).
   - Verdicts: ok / qualifier (true only loosely: the disease is the patient population, a diagnostic use, or narrower than the label) / error (text does not support the pair).
   - Reviewer: an AI assistant (the one that built the dataset), not a clinician. Pairs 0-99 were all read. For pairs 100-499 a model (anthropic/claude-fable-5-2, explicit yes/no questions per pair, cost about 6.4 USD, answers in `docs/reports/medic_audit_screen_answers.json`) screened the rows; the 151 flagged rows were read, the other 249 are recorded as ok. On pairs 0-99 the screen flagged all 11 errors and 14 of 15 qualifiers; its 65 unflagged rows held no error, which bounds the share of errors hidden among unflagged rows at about 5% (rule of three), so the 10.8% could be as high as about 13%.
   - Result: errors 54 of 500 = 10.8% (95% CI 8.4-13.8%); errors or qualifiers 117 = 23.4% (19.9-27.3%). Fully read 100: 11.0% and 26.0%. Indications 11.0% errors, contraindications 10.2%.
   - The earlier informal check of 25 pairs (12% / 24%) agrees, except for its remark that no contraindication was wrong.
   - 400 of the 500 sampled pairs are still in the release after the Plus node removal (11.2% errors among them).
   - Side effect: the audit exposed F3, because label text about breast cancer sat on a node named "alcohol-related disorders".
   - Limit to state: an LLM audited an LLM-extracted list. The sheet has an empty `human_verdict` column; a clinician or pharmacist checking 100 rows would make the number citable.
6. **Limit of checks 1-4**: they compare the release with its sources, so a wrong source passes. F3 is the example.

## 5. Caveats the paper must state

- Only the oncology holdout has been trained (A0 and A0_blind, seeds 42 and 43; [results](reports/results_v0.2.md)). Run times for the other versions are extrapolations (`docs/NEXT_STEPS.md`).
- The Plus versions are PrimeKG-Plus minus 486 disease nodes (among them breast cancer, bipolar disorder, anxiety disorder, chronic kidney disease, pancreatitis, viral hepatitis, Crohn disease, melanoma). Compare original-graph and Plus versions on `test_common.txt` only.
- The rule that finds wrongly merged nodes is a heuristic (shared name word or a specific shared MONDO ancestor); it is lenient, so some bad groups may remain (2% chance per wrongly placed disease).
- Related diseases outside the held-out area can still carry the drug in training: 20% of cancer, 16% of mental-health, 5% of cardiovascular test indications in the corrected split (was 25% / 44% / 33% in the published split). Not closed; see Sec. 6 for how to report it.
- Inherited from the published protocol: labels of held-out diseases outside the curated test list and randomly masked labels are in no file and count as negatives; some test pairs carry two relations; a few test nodes have no edge in the background graph.
- One random-mask realisation (seed 42). Small areas (anemia, adrenal gland) move by about 0.1 MRR between realisations: no statistical claims on them.
- Temporal dates are Open Targets release dates, not approval dates.
- MeDIC-only labels: about 1 in 9 wrong, 1 in 4 wrong or loose (Sec. 4). MeDIC's authors report 96 of 100 indications correct [medic2026]; our sample is the subset no other source confirms, after our ID mapping.
- Open Targets' literature text-mining evidence is still inside the disease-gene scores and can echo drug research.
- Licences are unresolved for redistribution: DrugBank-derived content in PrimeKG [drugbank2024], ChEMBL CC BY-SA 3.0 [chembl2024], UMLS-derived mappings, and PrimeKG-Plus states CC-BY-4.0 on Zenodo but CC0 in its README. Safest release form: build code plus derived tables with attribution.
- Stale reports: `docs/reports/ot_direction.md` and `docs/reports/labels.md` describe PrimeKG-Plus as published and predate the annotate-only direction rule and the node removal.

## 6. What other researchers do in the two situations we discussed

**Related diseases leaking across the split.**
- Leave it: TxGNN and BioPathNet hold out by area only [txgnn2024, biopathnet2026].
- Withhold relatives together: [reanalysis2026] withholds each target disease with its close relatives and related labels.
- Split by similarity cluster so that similar items share a side: DataSAIL [datasail2025].
- Report a realistic split next to the standard one: [kim2023indications] show existing repurposing models degrade once disease granularity is handled.
- Report a trivial baseline (copy drugs from the most similar diseases) so readers can see what the leak alone achieves: [reanalysis2026]; ours is in `bpr.audit`.
- Our plan: keep the split, report every score twice (test pairs with and without a labelled relative in training). Needs a per-pair flag file that is not built yet.

**Noisy training labels.** Common practice (not looked up for MeDIC specifically): train on them but test only on trusted labels (done); run with and without (done: `A1c` vs `A2`); keep only pairs two sources agree on; audit a sample and report the error rate (done, by an AI reviewer). A cheap clean-up the audit suggests: drop MeDIC indication rows of lidocaine and bupivacaine whose text is a corticosteroid indication list (20 of the 54 errors).

## 7. To do before a submission

- [ ] GPU: step 1 of `docs/NEXT_STEPS.md` (measure one epoch), then `A0q` vs `A0`.
- [ ] Load one folder with the real BioPathNet code.
- [ ] Per-test-pair flag "a parent or child disease keeps this drug in training" for stratified scores.
- [ ] Clinician check of 100 rows of `docs/reports/medic_audit_sheet.csv`.
- [ ] Tell the PrimeKG-Plus authors about F2 and F3 (draft below; posting is the owner's decision).
- [ ] If `A2` is run: split it into "Plus labels" and "MeDIC labels" steps, and apply the lidocaine/bupivacaine clean-up.
- [ ] Decide the release form with respect to licences.
- [ ] Regenerate `ot_direction.md` and `labels.md` or mark them as historical.

Draft note to the PrimeKG-Plus authors (github.com/DSDD-UCPH/PrimeKG-Plus):
> In `primekg_plus.csv` (Zenodo 20796545 and 21346181, sha256 43ab2aff…) many `MONDO_grouped` disease nodes merge unrelated diseases. Example: node `592_24656_21698_7254`, named "alcohol-related disorders", contains MONDO:0007254 (breast cancer) and carries its 1,074 disease-gene edges; node `5638_4985_3327_5618_6626_…`, named "anxiety disorder", contains bipolar disorder, diabetic neuropathy and adult liposarcoma. By a name-and-ontology test 486 of the 1,180 grouped nodes are affected (9 of 1,267 in original PrimeKG); none of the 259 groups with the member set of an original PrimeKG group is. `kg_grouped_diseases_bert_map.csv` shows the same assignments (`group_id_source = bert_join`). A possible cause is `rebuild_idx2group_from_review` in `02_disease_grouping.ipynb`, which maps saved cluster decisions to diseases by row index. Separately, 21,247 `disease_protein` edges pass the Open Targets 0.1 threshold only through the `known_drug` datatype, which carries approved-indication knowledge into the graph.

## 8. What each reference is for

| key | used for |
|---|---|
| biopathnet2026, biopathnet_code | the model, its PrimeKG protocol, published split sizes and settings |
| nbfnet2021, astarnet2023, torchdrug2022 | the method BioPathNet builds on; a published timing used for the run-time estimate; its software |
| txgnn2024, txgnn_code | the zero-shot disease-area split and the code with the hold-out defect (F1) |
| primekg2023 | original graph; precedent for a dataset paper |
| primekgplus2026, primekgplus_data2026 | updated graph (preprint and Zenodo record); subject of F2 and F3 |
| opentargets2025 | disease-gene scores (F2), mechanisms and genetic direction (F4), release history (temporal set) |
| chembl2024 | drug mechanisms and indications inside Open Targets; licence |
| medic2026, everycure_indications | extra labels (F5); held-out evaluation list |
| mondo2022, mondo_journal, diseaseontology2022, hgnc2023 | disease and gene identifiers, disease areas, the grouping test (F3) |
| drugbank2024, repurposedrugs2024 | drug identifiers and licence; a small label list shipped with PrimeKG-Plus |
| reanalysis2026 | independent evidence for F1 (its Sec. 3.7 and App. E), similar-disease baseline, one published BioPathNet timing |
| datasail2025, kim2023indications | how others handle similarity leakage and disease granularity (Sec. 6) |
| orevid2026, kgbench2026, cellawaregnn2026, sigmakg | related work to position against; not used in the build |

Bibliography status: every entry was fetched from doi.org, Crossref or arXiv on 2026-12-29, except `kim2023indications` (copied from the PMLR page) and the three code/data entries (title and URL only). Not checked: whether the file compiles; several keys carry a year that differs from the fetched year (for example `medic2026` is dated 2025), and `opentargets2025` points to the 2026 Open Targets paper. Sources still without an entry: Wikidata and openFDA snapshots (cite by URL and date from `docs/reports/labels.md`).

## 8b. Architecture reading notes (2026-12-29)

What was read: the abstract plus the discussion, conclusion and limitations sections of each paper, from the full text (arXiv HTML, Europe PMC, bioRxiv, preprints.org). Exception: [repurposeagent2026], abstract only, because nature.com returned HTTP 503 on every attempt and the paper is not yet in PubMed Central. Nothing here has been run.

| paper | design | what its own limitations / discussion say | consequence for us |
|---|---|---|---|
| [nbfnet2021] | path-based: spread from the query node, score from path summaries | theory assumes a property the neural version breaks; only tested on simple link prediction | base method; no change |
| [biopathnet2026] | NBFNet + background graph used for messages only + negatives of the same node type | "Future improvements might involve excluding message passing over dominant relations such as indications and prioritizing molecular interactions"; score correlates r = 0.81 with how well an area's drugs are connected through known indications; higher run-to-run variance than TxGNN, possibly from no pre-training; future work: denoising graphs, node features | the authors themselves name our main architecture idea; variance means repeat runs matter |
| [txgnn2024] | node embeddings + borrowing from similar diseases | depends on graph quality and outdated content; wants uncertainty estimates | comparator only |
| [astarnet2023] | NBFNet that visits only high-priority nodes | messages fall 14x and 43x, but time and memory only 2.5x and 2.0x, because uneven subgraphs parallelise badly on GPUs | pruning for speed buys about 2x at best, with new code; low priority |
| [adaprop2023] | learned per-query sampling of nodes per layer | no limitations section; conclusion claims gains from learned sampling | same idea as A*Net; cite only |
| [ultra2024] | pre-trained on many graphs, works on unseen relation types | 177k parameters; more pre-training graphs often does not help; test graphs had 1k-120k nodes | ours has 129k nodes and 5.7M edges, at the edge of what was tested; a comparator at most |
| [trix2025] | more expressive version of ULTRA | up to 10x more costly than ULTRA for entity prediction; reports LLMs exploit graph structure poorly in new domains | too costly for our budget; the LLM remark supports caution |
| [kgicl2024] | in-context examples as a prompt graph | scalability named as an open challenge | cite only |
| [kgpfn2026] | in-context model reading intermediate NBFNet states | inference slower than ULTRA | cite only |
| [netmedgpt2026] | transformer over random-walk "sentences" of PrimeKG, masked-token training | admits related diseases can leak between train and test; uses the TxGNN disease areas; direction of effect "may still require further investigation"; needs a post-processing step | a direct competitor on the same split; whether it inherits finding F1 is unchecked |
| [sigmakg] | signed graph model (FLASH): multiplies signs along paths | signs are context-averaged and can flip by tissue, dose or stage; cell-line bias; unobserved pairs assumed negative | the design to borrow for sign-aware messages; same sign caveats apply to our data |
| [cellawaregnn2026] | TxGNN plus single-cell expression edges | ranking metrics only; blood cells only; architecture not tailored | richer graph, not a new architecture |
| [kgbench2026] | benchmark of six standard GNNs on Open Targets | true pairs sit on hub nodes (mean degree about 60 vs 15 for sampled negatives); a GCN without node features reaches AUC 0.82 from degree alone; collapses hierarchically related diseases to stop leakage; suggests text embeddings as future work | report a degree (popularity) baseline; supports our leakage handling |
| [orevid2026] | hand-built path counts + boosted trees | "Most of the signal comes from what already works in related diseases"; a drug acting on a disease gene "carried no measurable signal at the top of the ranking"; shared genes did no better than random gene sets; network proximity beat random but not their model | the strongest warning for our plan: expect scores to fall sharply once indications are removed from message passing; frame it as a measurement, not an improvement |
| [repurposeagent2026] | graph structure + LLM reasoning over mechanisms | abstract only: claims gains over graph-only and LLM-only baselines including TxGNN | not assessable until the full text is read |

Positions taken from this reading:
1. The one architecture change worth GPU hours is removing (or randomly hiding) indication edges from message passing; BioPathNet's authors propose it, and OREVID predicts the price.
2. Sign-aware messages (after FLASH) are the second candidate, cancers only, because sign coverage is 7% there and under 1% elsewhere.
3. Speed-up by pruning is not worth building: about 2x by the A*Net authors' own account.
4. LLM text features or LLM re-ranking would re-import known indications (the model has read the literature), which contradicts the goal and contaminates any test on known indications. No paper read here measures that contamination; this is our own argument.
5. Always report a popularity (degree) baseline next to any model score.

## 8c. Proposed architecture (draft of 2026-12-29, nothing run)

Working name: mechanism-first BioPathNet. Principle: keep the published model wherever a change is not needed, so that every difference in score has one cause.

| part | published BioPathNet | proposal | code needed |
|---|---|---|---|
| backbone | NBFNet: state spreads from the query node for 6 layers of width 32; message = neighbour state x relation vector; aggregation PNA; relation vectors depend on the query | unchanged | none |
| message-passing graph | background graph plus the training labels (`train2_in_factgraph: yes`) | background graph only; labels are supervision, never edges (`train2_in_factgraph: no`, verified in `task.py`) | config switch |
| graph size | full graph | without drug-drug edges (`bpr.variants ... lite_noddi`), 47% fewer edges | exists |
| direction signs | not present; in our A3 data each signed relation is an independent relation type (6 types, 72 to 25,826 edges each) | tied sign vectors: one learned vector per family, used with a plus or a minus. Drug-gene family: `drug_gene_increase` = +v, `drug_gene_decrease` = -v, `drug_gene_modulate` stays free. Gene-disease family: `gene_disease_gof_risk` and `gene_disease_lof_protective` = +w, `gene_disease_lof_risk` = -w. Idea from [sigmakg] | about 25 lines, not written: an index-and-sign remap of `relation_input` in `GeneralizedRelationalConv` (both `message` and `message_and_aggregate`, before the sparse kernel, which stays untouched), plus building the remap from the relation names |
| negatives, loss, scorer | negatives of the same node type; MLP on the state at the candidate | unchanged | none |
| left out on purpose | | LLM text features, pre-training, pruning for speed, disease-similarity module (reasons in Sec. 8b) | |

Correction after reading `biopathnet/layer.py` (commit b051a90): the earlier idea of swapping two halves of the state was dropped. Each layer ends with a learned linear map (`combine`), which commutes with neither a swap nor a sign flip, so "two negatives cancel" cannot be guaranteed by either; it can only be made easy to learn. The sign tie does that with far less code, because a swap would need the sparse CUDA kernel to be called on split graphs.
Expected result, stated before running: removing labels from message passing lowers scores, possibly a lot ([orevid2026]); the question is how much is left and whether signs recover any of it in oncology.

Run ladder on the cancer split (each run about 5-6 h on the slim graph at 3 epochs, an unmeasured estimate). Ready to launch in `gpu_kit/` (configs, slim data, `setup.sh`; BioPathNet pinned to commit b051a90):
1. `A0.yaml`: published BioPathNet on the corrected split. Serves as M0 and as the timing run.
2. `A0q.yaml`: same on the published split (dataset finding F1).
3. `A0_blind.yaml`: run 1 with labels out of message passing (M1).
4. Later, if hours remain: signed data with plain relation types (M2) and with tied sign vectors (M3); needs the unsigned counterpart run with labels out as its reference.
Runs 1-3 take about 15-18 of the 40 hours. No repeat runs fit next to step 4.

## 9. Log

- 2026-12-29, revision 1: dataset built (33 folders).
- 2026-12-29, revision 2: first review; six build defects fixed (card Sec. 5); 1,359 independent checks pass.
- 2026-12-29, revision 3: MeDIC audit of 500 pairs; PrimeKG-Plus grouping defect found (F3); owner chose to remove the 486 nodes; Plus versions rebuilt; 1,380 checks pass, 13 tests pass, 73 files reproduce byte for byte. This file and `docs/references.bib` started.

- 2026-12-29, v0.2. Rebuilt the 30 area splits, corrected overflow and parallel-edge masking, reserved validation diseases, froze the supported graph and ranking contract, and added a bounded paired GPU check. See [the revised plan](NEXT_STEPS.md).
- 2026-12-31, v0.2 results. A0 and A0_blind trained for seeds 42 and 43 (seed 43 with one epoch per arm). Paired intervals, control comparisons and failure analysis in [reports/results_v0.2.md](reports/results_v0.2.md). H1 supported (+0.385 macro MRR), H2 not supported (A0_blind not better than popularity), and six edge-less drugs distort A0's rankings.
- 2026-12-31, v0.2 critique. Five independent AI reviewers (statistics, graph-ML and reproducibility, clinical, layer check, references) and our own code audit. H1 survives every check. The "beats a simple rule" claim, the "indistinguishable from popularity" claim, "known treatments" (73% of the labels are contraindications) and "none of our conclusions change" were too strong and were reworded. New checks: `scripts/critique_checks.py`, `scripts/check_isolated_layers.py`. Paper rewritten; new limitations added. No GPU run. See [reports/critique_v0.2.md](reports/critique_v0.2.md).
