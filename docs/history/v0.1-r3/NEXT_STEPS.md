# Next step: decisions for the 40 h L40S budget (draft for discussion)

The dataset (`DATASET_CARD.md`) is the deliverable of this phase. Nothing below has been run on a GPU; every time figure is an extrapolation until step 1 is measured.

## What the data already supports without GPU time

| claim | evidence in hand | still needs |
|---|---|---|
| TxGNN/BioPathNet zero-shot splits never hold out grouped diseases (11-38% of area labels stay as donors) | TxGNN's own code run on PrimeKG, counts match an independent reanalysis | effect on BioPathNet MRR (1 pair of runs: `A0q` vs `A0`) |
| PrimeKG-Plus leaks clinical precedence via Open Targets `known_drug` (8.2% of its disease-gene edges) | 21,247 edges flagged, exposure 38.4% to 25.0% for indications | effect on BioPathNet (`A1` vs `A1c`) |
| PrimeKG-Plus merges unrelated diseases into one node (486 of its 1,180 grouped nodes; 23% of its indications sit on them) | name and ontology test, 9 of 1,267 flagged in original PrimeKG, same file in both Zenodo releases (`docs/reports/plus_grouping.md`) | nothing for the claim itself; the Plus arms leave these nodes out, so `A0` vs `A1` must be read on `test_common.txt` |
| Direction signs separate indications from contraindications | OR about 16 on Plus labels, sign-shuffle control | whether a GNN uses it; coverage is 7% of oncology test indications, under 1% elsewhere |
| MeDIC adds supervision | 3,962 union pairs from MeDIC alone; 500-pair audit: 10.8% errors, 23.4% errors or loose pairs (AI reviewer); Open Targets corroboration on par with single-source PrimeKG labels | effect (`A1c` vs `A2`); label noise could cancel the gain; `A2` also adds Plus-native labels, so it cannot credit MeDIC alone |

## Step 1 (about 2 h): calibrate before planning

On one `lite_noddi` cell_proliferation split run 1 epoch with the published config; record seconds per iteration, peak GPU memory, and MRR/Hits@10 after epoch 1. The ladder is set from this number.

### Runtime estimate until then (not measured on an L40S)

Cost model: seconds per epoch = c x (directed message-passing edges) x (training pairs) x (layers / 6), plus about 10% for the validation pass after each epoch (two forward passes per validation pair, taken as one third of the training cost each). Two published timings give c:

| anchor | setup | c (s per edge per training pair) |
|---|---|---|
| NBFNet on FB15k-237, A*Net paper (arXiv:2206.04798, Table 3) | 544,230 edges, 272,115 pairs, 16.8 min per epoch; read as 4 A100 40 GB GPUs (the paper's training setup; one GPU could not reach that speed) | 2.7e-8 |
| BioPathNet code, reanalysis repo of arXiv:2612.32820 (`results/inputs/inputs_summary.csv`) | about 3.0M edges, 857,085 pairs in 86,420.5 s over 13 one-epoch runs, 1 GPU, model not recorded | 3.4e-8 |

Applied to this release (6 layers, hidden 32, batch 16; 4 layers for mental_health and anemia, as in the published configs):

| run | L40S hours (low to high anchor) |
|---|---|
| one arm, one area, full graph (about 11.4M edges), 8 epochs | 25-30 (A3 cell_proliferation: 24.6-30.4) |
| same, 10 epochs | 31-38 |
| same, `lite_noddi` (about 5.7M edges), 8 epochs | 12-15 |
| same, `lite_noddi`, 3 epochs | 5-6 |
| six cell_proliferation arms, `lite_noddi`, 3 epochs | 27-34 |
| final arm (A3), all five areas, full graph, 8 epochs | 113-140 |
| every split directory in the release (33), full graph, 8 epochs | 714-882 |

Caveats:
- Neither anchor is an L40S, which has lower memory bandwidth than an A100; allow roughly 18-45 h for the first row.
- The BioPathNet paper gives no hours in its text, only Fig. 4b, which could not be opened (publisher outage, PMC CAPTCHA).
- Memory: the NBFNet figures in the same A*Net table scale as about 21 GiB per million (nodes x batch); batch 16 on 129k nodes comes to 42-44 GiB against the L40S's 44.7 GiB, so it may not fit. Batch 8 halves memory at about the same total time.
- Three epochs is a budget choice. The paper keeps the best of 8-10 epochs on validation and reports no best-epoch numbers; the reanalysis found epoch 1 best, on a different task.

## Step 2: candidate ladder (cell_proliferation first, cardiovascular if budget allows; 1 seed, then repeat the headline contrasts)

1. `A0q` vs `A0`: how much of the published zero-shot score is leaked donors.
2. `A0` -> `A1` -> `A1c` -> `A2` -> `A3`: one factor per step (graph refresh, leak removal, labels, direction). `A1` to `A3` are paired by construction; `A0` vs `A1` is paired only on `test_common.txt`, because the Plus arms lack the wrongly merged disease nodes.
3. `A3` with `train2_in_factgraph: no`: indications as supervision only.
4. Temporal `T0` vs `T2`: low power (91 test pairs, and they read as late curation of old uses); one pair of runs at most.
CPU comparators (cheap, run in parallel): popularity, similar-disease transfer (`bpr.audit`), metapath + LightGBM, RotatE (PyKEEN); TxGNN retrained once on Plus. Cite R-GCN/HGT rather than rerun.

## Statistics to fix before any run

Unit of analysis is the disease (201 and 111 test diseases), not the pair. Paired bootstrap over diseases for every contrast, Holm correction over the ladder, primary metric filtered MRR on indications (TxGNN-style per-disease AUPRC/Recall@k reported too). Seeds: at least 3 for the headline contrasts if the calibration allows, otherwise say that only split-resampling uncertainty is covered. Sealed temporal test: touch it once.

### How many runs (planning numbers)

Seed noise, from the s.e.m. over five seeds in BioPathNet's Table 1: the SD of indication MRR is about 0.020 for cell_proliferation, 0.018 cardiovascular, 0.013 mental_health, 0.009 anaemia and 0.089 adrenal_gland. Those are 8-10 epoch full-graph runs; shorter runs on the slimmed graph may be noisier.

Smallest MRR difference between two arms detectable with 80% power (two-sample t-test, alpha 0.05, cell_proliferation):

| seeds per arm | 1 | 3 | 5 | 8 | 10 | 20 |
|---|---|---|---|---|---|---|
| detectable difference | none; two single runs differ by up to 0.056 from noise alone | 0.062 | 0.041 | 0.030 | 0.027 | 0.018 |

With Holm correction over six contrasts the first step needs 0.101 (3 seeds) or 0.057 (5 seeds). BioPathNet's own design ablations moved this metric by 0.013 to 0.02, which would take 17 to 39 seeds per arm. An effect of that size (likely for direction, which reaches 6.4% of the test pairs) has to be judged on the covered pairs, not by adding seeds.

| plan | BioPathNet runs | GPU hours (slimmed graph, 3 epochs, 5-6 h per run) |
|---|---|---|
| ideal: 7 arms + 2 controls (shuffled direction signs, random edge removal matched to the leak removal) x 5 seeds x cell_proliferation and cardiovascular; temporal 3 arms x 5 seeds; 2 full-graph checks | about 107 | 580-690 |
| same, with the 7 arms on all five areas as in the published tables | about 212 | 1,100-1,300 |
| minimum credible: the two leak contrasts (A0q, A0, A1, A1c) x 3 seeds on cell_proliferation, the other three arms once | 15 | 70-85 |
| the 40 h budget | about 7 | 40 |

The release holds one split seed (42); further seeds are a CPU-only rebuild with `bpr.build_core` and `bpr.build_arms`.

## Open choices for you

- Areas: cell_proliferation only, or cell_proliferation + cardiovascular (contraindication-heavy, 87%)?
- `lite_noddi` (drop drug_drug, 47% of triples) as the default training graph, validated by one full-graph run on the cheapest arm?
- Is a weak direction effect (oncology only) acceptable as a finding, or do you want more direction sources first (e.g. differential expression sign from Expression Atlas, GWAS effect direction)?
- Temporal family: keep as a sensitivity benchmark or drop to save runs?
