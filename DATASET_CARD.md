# BioPathNet dataset v0.2

This revision supersedes the disease-area training files from v0.1 revision 3. The [current plan](docs/NEXT_STEPS.md), [release counts](docs/STATS.md), [manifest](data/release/v0.2/MANIFEST.json) and [rebuild instructions](README.md) apply to v0.2. The temporal splits stay sealed under v0.1.

* Two synchronous Boolean frontier expansions replace overflowing 8-bit counts. The historical pool includes all edge types, including labels. The mask draws directed relation rows and applies sampled endpoints to all parallel relations. For a homogeneous edge both orientations must be drawn.
* The clean arms use whole-disease validation. A deterministic hash of the seed and numeric node ID allocates each eligible disease with probability 1/8, shared across label versions in the same node space. The historical A0q control retains edge-based validation and an intentionally incomplete grouped-disease holdout. All v0.2 arms exclude cross-relation test pairs from training and validation.
* Full A0 oncology has 5,689,564 background rows. The kit retains drug interactions where either endpoint otherwise has no background connection. Its 3,981,318 rows preserve all 7,870 loaded drugs. There are 32,600 supervision rows, 5,491 validation rows and 2,378 test rows. For validation only, 310 masked known labels on validation diseases are excluded from the competitor lists, including 51 indications. These edges never enter the propagation graph or sampler.
* All 15 underlying masks were independently recomputed. The 30 split directories passed 1,306 raw-data and cross-arm checks. Two builds agreed on 365 data files, excluding metadata while the draw description was being added. All 416 release-manifest entries verified.
* The frozen comparison uses disease-macro filtered indication MRR. The [scoring guide](gpu_kit/README.md) specifies the additional metrics and ties. Signed-path counts include loss-of-function protective evidence, exclude unpolarized modulation, and use a degree-stratified sign permutation. No sign parameters were fit.

## Historical v0.1 revision 3

The following notes are archival. Prior filenames, counts, training guidance and validation claims describe the previous build. Its area splits and slim kit are retired from training.

# BPR v0.1 (revision 3): BioPathNet drug-repurposing splits on cleaned, direction-aware knowledge graphs

Status: built on CPU, reviewed twice and rebuilt on 2026-12-29 (Sec. 5 lists what each review changed). Not yet loaded by the real BioPathNet/TorchDrug code (no CUDA/torchdrug on the build machine); `bpr.validate` mirrors its loader rules.
Everything is deterministic: a second rebuild of one area of every arm matched the manifest byte for byte.
Paper-writing log (decisions, caveats, what to cite): `docs/PAPER_NOTES.md`; bibliography: `docs/references.bib`.

## 1. What is in it

`data/release/v0.1/` (5.4 GB, 33 split directories, 410 files, `MANIFEST.json` has sha256 of every file, `stats.json` / `docs/STATS.md` the counts).

```
zs_area/<arm>/<area>_42/   zero-shot disease-area splits, TxGNN protocol re-implemented, seed 42
temporal/<arm>/            prospective split: train on T0 = 2021-06-30, predict later approvals
tables/                    provenance tables (flagged OT edges, wrongly merged Plus nodes, label sources, emerging labels, direction, node maps, hold-out node lists)
```

Each split directory is a BioPathNet `biomedical` dataset: `train1.txt` (background graph, message passing), `train2.txt` (supervision labels), `valid.txt`, `test.txt`, `entity_types.txt`, plus `entity_names.txt`, `entity_all_info.tsv`, `split_stats.json`, `test_indi/contra/off.txt`, `test_eval.txt`.
Homogeneous relations are stored in both directions, as in BioPathNet's data. Triples are `head<TAB>relation<TAB>tail`, entities are PrimeKG node indices of the arm's graph (original PrimeKG and PrimeKG-Plus number their nodes differently; never mix files of the two).
To read a file with names instead of numbers: `uv run python -m bpr.show <split_dir>/test.txt 20`.

### Arms (zero-shot areas: cell_proliferation, mental_health, cardiovascular, anemia, adrenal_gland)

| arm | graph | supervision labels | difference from the row above |
|---|---|---|---|
| `A0q_primekg_published_split` | original PrimeKG | original | reproduces the published split, including its leak (Sec. 3.1) |
| `A0_primekg` | original PrimeKG | original | complete hold-out: grouped disease nodes are held out too |
| `A1_plus` | PrimeKG-Plus without its 486 wrongly merged disease nodes (Sec. 3.6) | original labels carried to Plus nodes | graph refresh only |
| `A1c_plus_noleak` | same, without the leak-dependent Open Targets edges (18,320 on the nodes kept) | same | known_drug leak removed (Sec. 3.2) |
| `A2_plus_noleak_labels` | same | original + Plus-native + MeDIC, 172 conflicting pairs dropped | label reconciliation (Sec. 3.3) |
| `A3_plus_noleak_labels_dir` | A2 + signed relations | same | signs on existing edges, about 44k signed triples (Sec. 3.4) |

All Plus arms have the same test pairs. `A0_primekg/test_common.txt` is the subset of A0's test pairs that exist in the Plus arms, for scoring A0 on the same pairs.
Held-out diseases, test pairs, random 2-hop masking and seed are shared by A1, A1c, A2, A3; A1c and A3 are exact edits of A1/A2 `train1.txt`, A2 only swaps the label files. Paired comparisons are therefore clean (checked edge by edge in `scripts/review_release.py`).
Test truth is always the ORIGINAL PrimeKG labels on held-out curated test diseases (same protocol as TxGNN/BioPathNet).

### Temporal arms (`temporal/`)

No disease held out, nothing masked: background graph = whole original PrimeKG, supervision = every original label, `valid.txt` / `test.txt` = approvals first seen in Open Targets after T0 that are absent from PrimeKG and from OT 21.06 at any phase, judged per disease node (a grouped node counts as known if any member disease was).
Primary definition, valid end 24.06: valid 71 pairs, test 91 pairs (75 drugs, 67 diseases). Looser sets for sensitivity: `test_ext_tierA.txt` (645), `test_tierB.txt` (2,870); `test_meta.parquet` has tier, flags, first-seen release, sources per pair.
PrimeKG-Plus is not used here (it contains 2025 knowledge).

| arm | graph | labels |
|---|---|---|
| `T0_primekg` | original PrimeKG | original (42,631) |
| `T1_ot_t0` | + 115,454 OT 21.06 disease_protein edges (score >= 0.1 without known_drug) | + OT 21.06 approved pairs, conflicting pairs dropped (44,246) |
| `T2_ot_t0_dir` | T1 + 3,017 signed drug->gene triples from OT 21.06 mechanisms | same as T1 |

### Sizes (full table: `docs/STATS.md`)

cell_proliferation: A0 train1 5.67M, train2 33.1k, test 2,378 pairs / 201 diseases; A1 5.59M, 23.3k, 1,915 / 151; A2 28.4k labels; A3 5.62M.
mental_health 2,042 pairs / 60 diseases (A1: 1,318 / 48); cardiovascular 4,858 / 111 (A1: 3,069 / 86, 87% contraindications); anemia 862 / 19 (A1: 586 / 13); adrenal_gland 339 / 6 (A1: 216 / 5). anemia and adrenal_gland are too small for statistical claims.
Cost lever: `train1` is 47% `drug_drug` triples. `uv run python -m bpr.variants <split_dir> <out_dir> lite_noddi` drops them (5.67M to 3.01M triples in 2 s). BioPathNet's own ablation (removing each of the five largest relations) reports no noticeable indication effect; for contraindications only disease_phenotype_positive and anatomy_protein_present are named as important. This is a cost lever, not a validated equivalence.
BioPathNet flag for the "indications only as supervision" experiment is `task.train2_in_factgraph: no` (exists in `biopathnet/task.py`); no data change.

## 2. Sources and versions

| source | version / identity | use |
|---|---|---|
| PrimeKG original | `dataset/baseline/no_dup_kg.csv` inside the PrimeKG-Plus bundle (8,097,472 rows, 129,375 nodes, 4,050,064 undirected edges); sha256 6aab2c03e18d... (Harvard Dataverse was unreachable) | A0 arms |
| PrimeKG-Plus | Zenodo record 20796545 (v1.0, 2026-06-22), bundle md5 57a1315b6be76e017b97cbe16eb099ab (129,317 nodes, 3,841,370 undirected edges). The later record 21346181 (2026-07-13) ships the identical `primekg_plus.csv` (sha256 43ab2aff0c34...) | A1-A3 |
| MeDIC | matrix-indication-list v1.4.1, matrix-drug-list v2.3.1 (CC-BY-4.0 as stated, not re-verified) | A2 labels |
| Open Targets Platform | 25.09 (associations, mechanisms), 21.06 (T0), 26.06 (genetic direction, clinical indications), 16 releases 21.06-26.06 for dating; CC0 | A1c, A3, temporal |
| MONDO | v2026-12-01 (and v2021-06-01 for the T0 ontology); CC BY 4.0 | all ID mapping, group audit |
| TxGNN | `data_splits/datasplit.py` byte-identical to main (last change f378c51, 2024-03-28), disease_files, DO obo | area definitions |
| HGNC, Wikidata, openFDA | archives and snapshots listed in `docs/reports/*.md` | ID mapping, label audit |

Licences: derived tables inherit the strictest upstream terms (DrugBank-derived content in PrimeKG, ChEMBL CC BY-SA 3.0 for mechanisms and indications, UMLS-derived mappings). Treat the release as research-use only; no redistribution decision has been made. The Plus Zenodo page says CC-BY-4.0 while its README says CC0.

## 3. Findings that shaped the data

### 3.1 TxGNN's disease-area hold-out is incomplete (affects every published BioPathNet/TxGNN zero-shot number)

`DataSplitter.get_nodes_for_doid` never returns grouped (`MONDO_grouped`) disease nodes: the group lookup compares a str array with an int64 column and pandas `isin` does not coerce. Verified by running the unmodified TxGNN file on original PrimeKG (`scripts/verify_txgnn_holdout.py`, pandas 2.2.3): MONDO nodes only, 0 grouped, in all five areas; node counts equal ours minus our grouped nodes exactly (cell_proliferation 2,383 + 92 = 2,475).
Consequence: group nodes carry 11% (cell_proliferation), 28% (cardiovascular), 32% (anemia), 38% (mental_health) of the area's labels and stay in training as near-duplicates of test diseases; a few get into the test set through the random mask and keep their other labels in train2 (cardiovascular: 1,011 train2 labels on test diseases).
Cross-check against the independent reanalysis arXiv:2612.32820 (Sec. 3.7, App. E): our reproduction gives 159/36/46/11/6 indication test diseases for cell_proliferation/mental_health/cardiovascular/anemia/adrenal_gland, they report 156/33/43/11/6; the clean split has 179/39/53/12/6. Details and the similar-disease baseline comparison: `docs/reports/txgnn_holdout.md`.
Split size parity with BioPathNet's supplement (cell_proliferation): train1 5,689,920 published vs 5,675,060 here (-0.3%); train2 33,102 vs 33,237 (published-split arm) / 33,100 (clean). The random split is not bit-reproducible.

### 3.2 PrimeKG-Plus leaks clinical precedence through Open Targets (`docs/reports/ot_assoc.md`)

Plus `disease_protein` edges are reproduced from OT 25.09 `association_overall_direct` with score >= 0.1: precision 0.991, recall 0.990 on the non-original edges (OT 25.12, named in the bioRxiv text, fits worse: 0.852 / 0.840). The overall score includes the `known_drug` datatype (= ChEMBL clinical precedence, i.e. drug-indication knowledge).
21,247 edges of Plus as published (8.2%) pass the threshold only because of it and are not in original PrimeKG; 18,320 of them sit on disease nodes the BPR arms keep and are removed in A1c. Path exposure of original label pairs (drug-target-gene-disease) in Plus as published: indications 38.4%, 25.3% through a leak-dependent edge, 25.0% after cleaning, 30.2% in original PrimeKG; for 34.8% of exposed indications every path is leak-dependent. The flags are a conservative superset (DisGeNET/UMLS inputs of Plus's pipeline were not available).
Not removed: Open Targets' literature text-mining datasource (europepmc), which can also echo drug research; `ot_overall_no_europepmc` in `tables/plus_disease_protein_flagged.parquet` supports a sensitivity arm.

### 3.3 Labels (`docs/reports/labels.md`, `docs/reports/medic_audit.md`)

Indication sets overlap little: original 16,490 vs Plus 14,767 member-level pairs, 6,464 shared (Plus as published). 247 original pairs carry two relations (86 indication + contraindication), Plus 30.
MeDIC: 6,301 indication and 2,070 contraindication pairs map to DrugBank + MONDO (63% / 52% of rows; drug ids are not DrugBank, disease ids often not MONDO); the 38 rows with an ambiguous drug id (salt vs parent) are not used. In A2's union (36,900 pairs, 172 conflicting pairs dropped) 3,962 pairs come from MeDIC alone.
Audit of the MeDIC-only pairs against the regulator label text MeDIC extracted them from (500 random pairs; reviewer is an AI model, not a clinician: 100 pairs read in full, the other 400 screened by a model and the 151 flagged ones read): 10.8% are errors (95% CI 8.4-13.8%) and a further 12.6% are loose ("qualifier": the disease is the patient population, a diagnostic use, or narrower than the label), 23.4% together (19.9-27.3%). Indications 11.0% errors, contraindications 10.2%. The largest error kind (20 of 54) is one pattern: the indication list of a corticosteroid attached to the local anaesthetic packaged with it (lidocaine, bupivacaine); then wrong disease mapping (7), negated mentions (5), hypersensitivity reactions read as contraindicated diseases (4). MeDIC's authors report 96 of 100 sampled indications correct; our sample is the part no other source confirms, after our own ID mapping, so it is expected to be worse.
Automatic cross-check against Open Targets 26.06 (ChEMBL indications), computed before the Plus nodes of Sec. 3.6 were left out: 26% of MeDIC-only indication pairs are approved there for the same or a parent/child disease, against 21% of the indications found only in original PrimeKG and 33% of those found only in Plus. MeDIC has no approval dates; the Every Cure list (2,750 pairs) is kept out of training as an external evaluation set (`tables/labels_ec.parquet`).

### 3.4 Direction layer (`docs/reports/ot_direction.md`, `bpr.direction_check`)

Relations: `drug_gene_{decrease,increase,modulate}` (ChEMBL mechanism action type via OT 25.09) and `gene_disease_{lof_risk,gof_risk,lof_protective}` (OT 26.06 evidence with a direction field: cancer gene census, ClinVar, gene2phenotype, gene burden, intOGen, Orphanet; IMPC mouse knockouts excluded).
A signed triple only annotates an unsigned edge that is visible in the arm's background graph, so A3 differs from A2 in the sign alone: 4,343 of 31,241 Plus drug_protein pairs (13.9%) and about 43.5k disease_protein pairs get a sign, no drug-target or gene-disease pair is new, and a pair with two different signs gets none. (ChEMBL mechanisms would add about 3,400 further drug-target pairs, mostly protein-family and complex expansions; they are left out because they would confound "direction" with "more target edges" and added no concordant path to any test pair.)
Signal check on Plus labels (drugs with a signed target x diseases with a signed risk gene): a drug that opposes the risk mechanism (inhibits a gain-of-function risk gene or activates a loss-of-function one) is on 5.6% of indication pairs, 0.22% of contraindication pairs and 0.57% of random pairs; the opposite sign is on 1.8% / 1.2% / 0.08%; with signs shuffled the rates are 3.2/5.3% (indications) and 0.94/0.48% (contraindications). So the sign separates indications from contraindications.
Coverage is the limit: on A3 test pairs a signed concordant path exists for 7.0% of cell_proliferation indications (discordant on 3.3% of its contraindications) and for under 1% in every other area. Any measurable effect of A3 will be confined to oncology unless more direction sources are added.

### 3.5 Temporal labels (`docs/reports/temporal.md`)

16 OT releases (21.06 to 26.06). 5,700 candidate emerging pairs; the main risk is bulk curation imports (22.06 DailyMed, 26.03 schema change: about 480 first approvals each, removed by a `batch_spike` flag), then ontology-redundant pairs (584 of 1,418 tier-A) and trial-only phase 4. The primary set keeps 91 test pairs, all first approved in releases 25.12 to 26.06 (ChEMBL did not change in OT between 24.06 and 25.09); 54 of them are on drugs already approved at T0 and 36 on drugs first approved by 2012. Dates are OT release dates, not approval dates; 26.x APPROVAL includes any regulator and curated lists, and a sample of the pairs reads as late curation of old uses rather than new approvals. Use the temporal family as a low-power sensitivity benchmark, not as the headline result.

### 3.6 PrimeKG-Plus merges unrelated diseases into one node (`docs/reports/plus_grouping.md`, `bpr.groups`)

PrimeKG and PrimeKG-Plus replace sets of similar diseases by one "grouped" node that carries all their edges and labels. Plus formed its groups anew, and 486 of its 1,180 grouped nodes (41%) contain at least one member that has nothing to do with the group (398: half or more of the members). Examples: breast cancer inside "alcohol-related disorders" (the node carries all 1,074 gene links of breast cancer); bipolar disorder and diabetic neuropathy inside "anxiety disorder"; "pancreatitis" = Tukel syndrome + sweat gland cancer + adult neuronal ceroid lipofuscinosis + two more. The same test flags 9 of 1,267 groups in original PrimeKG, and none of the 259 Plus groups inherited unchanged from it.
The affected nodes carry 12.5% of Plus's disease_protein edges, 23% of its indications and 17% of its contraindications. Both Zenodo releases ship the same file. The per-disease edges are not published, so the merge cannot be undone.
Handling: the BPR Plus arms leave these 486 nodes out with all their edges and labels (`Graph("plus")` in `bpr.arms`; list in `tables/plus_group_coherence.parquet`). Cost: Plus disease nodes 19,884 -> 19,398, test pairs cell_proliferation 2,086 -> 1,915, mental_health 1,394 -> 1,318, cardiovascular 3,707 -> 3,069, anemia and adrenal_gland unchanged. The audits of Plus itself (Sec. 3.2, `labels.md`, `ot_direction.md`) describe the graph as published.
The rule (shared name word, or a specific common MONDO ancestor) is lenient: it accepts a random disease into a random group in 2.0% of trials. It was found through the MeDIC audit, where node names did not match the label text.

## 4. Validation

Three independent layers, all green on this revision:
- `bpr.validate` on all 33 directories (run by `bpr.release`): loader rules (three tab fields, no duplicate triples, every entity typed, label triples drug->disease), one endpoint-type signature per relation, no test pair or test/held-out disease in train2/valid, no label relation in the background graph; temporal arms: no emerging pair in train2/valid. The published-split arm reports its leak instead.
- `scripts/review_release.py`: 1,380 checks that re-derive every expectation from the raw graph CSVs and the provenance tables without the build code; 0 violations, manifest 410 of 410 files match. Among them: every background triple exists in the raw graph (or is an intended addition), test truth equals the raw original labels of the held-out test diseases, every Plus test and supervision pair traces back to an original label of a disease wholly inside the Plus node, no supervised disease shares a MONDO member or a name with a test disease, arms differ only in their intended factor, no leak-flagged edge survives in A1c/A2/A3, no triple touches a wrongly merged Plus node, every signed triple sits on a visible unsigned edge, no emerging pair was known to Open Targets at T0 at node level. Per-directory measurements are in `docs/reports/review.json`.
- `pytest tests` (labels, ot_assoc, temporal, split, kg, groups): 13 pass.
Audit baselines (`bpr.audit`): popularity and similar-disease transfer MRR per arm, parent/child-disease label overlap.
Limit of all three: they compare the release with its sources. A source that is itself wrong (Sec. 3.6) passes them; that one was found by reading label text against node names.

## 5. What the reviews changed

Revision 2 (first review):

| defect found | size | fix |
|---|---|---|
| Edges that the PrimeKG file lists in one direction only were dropped when reducing to one row per edge | 2,651 of 4.05M original edges (2,602 anatomy_protein_present, 9 disease_protein); none in Plus | reversed rows are flipped instead of filtered; A0, A0q and temporal graphs rebuilt; one leak flag turned out to be an original edge (21,248 -> 21,247) |
| Signed drug->gene triples also sat on drug-target pairs that have no unsigned edge, so A3 and T2 added target knowledge, not only direction | 3,398 of 7,744 pairs (A3), 2,625 of 5,642 (T2) | signed triples only annotate visible unsigned edges; signal and test coverage unchanged |
| A disease-gene or drug-gene pair could carry two different signs at node level | 17-20 and 3 pairs per arm | such pairs get no sign |
| Temporal pairs were judged per member disease, not per disease node | 1 test pair known to OT at T0 through another member, 2 dated too late | node-level rule; test 93 -> 91, valid 70 -> 71 |
| A drug-disease pair could be supervised under one relation and validated under another | 33-48 validation pairs per clean arm (about 1%), 0 test pairs | clean arms keep all relations of a pair on one side; the published-split arm keeps TxGNN's behaviour |
| MeDIC rows with an ambiguous drug id were used | 38 rows | dropped |

Revision 3 (MeDIC audit of 500 pairs):

| defect found | size | fix |
|---|---|---|
| PrimeKG-Plus groups that merge unrelated diseases (upstream, Sec. 3.6) | 486 of 1,180 grouped nodes; 8% of cell_proliferation, 5% of mental_health, 17% of cardiovascular Plus test pairs; 9-16% of Plus training labels | nodes left out of A1, A1c, A2, A3; A0, A0q and temporal arms are not affected |
| The informal 25-pair spot-check understated what is wrong with MeDIC-only contraindications ("none of 5 wrong") | 500-pair audit: 10.2% of contraindications are errors | documented (Sec. 3.3); labels kept, A2 stays an optional arm |

No review changed a finding of Sec. 3.1 to 3.5.

## 6. Known gaps and properties to state in a paper

- Not loaded by real BioPathNet/TorchDrug; no GPU runtime measured. Estimated 25-30 h per full-graph run of one arm on one area (8 epochs), scaled from two published timings; see `docs/NEXT_STEPS.md`.
- The Plus arms are not "PrimeKG-Plus as published": 486 disease nodes are missing, among them common diseases (breast cancer, bipolar disorder, anxiety disorder, chronic kidney disease, pancreatitis). A0 -> A1 therefore changes the graph and removes these diseases; compare the two on `test_common.txt` only.
- The hold-out is defined by the Disease Ontology area, as in TxGNN. A parent or child disease outside the area can still carry the drug in training: 20% of cell_proliferation, 16% of mental_health and 5% of cardiovascular test indications in the clean split (`docs/reports/txgnn_holdout.md`). A stricter split that also holds out ontology relatives is not built.
- Evaluation properties inherited from the published protocol: labels of held-out diseases outside the curated test list, and labels drawn by the random mask, are in no file and therefore count as negatives; some test pairs carry two relations (mental_health A0: 32 pairs, 11 of them indication + contraindication); a few test nodes have no background edge and cannot be reached by a path model (A0 cell_proliferation: 1 disease / 4 pairs, 12 drugs / 31 pairs; A0 cardiovascular 26 drugs / 103 pairs; Plus arms: 1 cardiovascular and 2 mental_health test diseases, 15 / 9 / 5 test drugs in cardiovascular / cell_proliferation / mental_health).
- Upstream duplicates left as published: 61 (original) and 106 (Plus) gene ids appear as two nodes (old and new symbol), and 2 / 4 anatomy ids.
- The TxGNN random split is statistically, not bit-for-bit, reproduced; small areas (anemia, adrenal_gland) move by about 0.1 MRR between mask realisations.
- Single seed (42) built. `bpr.build_core` / `bpr.build_arms` take more seeds, but BioPathNet seed variance still has to be paid for in GPU time.
- Original PrimeKG is dated about 2021-22; T0 is therefore approximate. Plus's DisGeNET build and its UMLS-to-MONDO table were unavailable, so edge flags are approximate (conservative).
- MeDIC mapping loses 37-48% of rows; about one MeDIC-only pair in nine is wrong and one in four is wrong or loose (Sec. 3.3). The audit reviewer was an AI model; a clinician has not checked it (`docs/reports/medic_audit_sheet.csv` has an empty `human_verdict` column for that). Test truth never uses MeDIC or Plus labels, so a model trained on A2 gets no credit for predicting them on test diseases.
- Direction coverage is thin outside oncology (Sec. 3.4). `docs/reports/ot_direction.md` and `docs/reports/labels.md` describe the source tables for Plus as published; their counts predate the annotate-only rule and the removal of the wrongly merged nodes.

## 7. Rebuild

```
uv sync
uv run python -m bpr.kg; uv run python -m bpr.groups; uv run python -m bpr.labels; uv run python -m bpr.ot_assoc; uv run python -m bpr.ot_direction; uv run python -m bpr.temporal
uv run python -m bpr.labels_union; uv run python -m bpr.build_core; uv run python -m bpr.build_arms; uv run python -m bpr.build_temporal; uv run python -m bpr.direction_check
uv run python -m bpr.export_tables; uv run python -m bpr.release; uv run python -m bpr.holdout_audit; uv run python scripts/medic_audit.py report
uv run pytest -q tests;  uv run python scripts/review_release.py;  uv run python -m bpr.validate <split_dir>
```
Raw downloads (not in the release) are cached under `data/raw/`; the OT shards are fetched by the modules, TxGNN files and the Plus bundle by the first-run steps recorded in `docs/reports/`.
`scripts/medic_audit.py build` draws the audit sample; do not re-run it (the verdict file is keyed to the existing sample).
