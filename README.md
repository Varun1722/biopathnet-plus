# Does BioPathNet need known treatments?

A controlled test of how much BioPathNet depends on the known drug-disease treatments that sit in its knowledge graph. Held-out cancer diseases, PrimeKG, two training seeds, one NVIDIA L40S.

**Conclusion.** On this benchmark, BioPathNet's accuracy comes almost entirely from the known treatments in its graph. Without them in the graph, the mean reciprocal rank (MRR) falls from 0.418 to 0.033, which is no better than ranking drugs by popularity (0.038). With them, the model beats a simple gene-overlap rule (0.342) by only 0.076, and it works best where a related disease already has the same drug.

## The paper

* `paper/main.pdf` is the compiled paper.
* `paper/overleaf.zip` is the LaTeX source for Overleaf. In Overleaf choose *New Project, Upload Project*, upload the zip, and compile `main.tex` with pdfLaTeX. It uses standard packages and BibTeX only.
* Every result in the paper is a macro or table generated from `docs/reports/results_v0.2.json` by `scripts/make_paper_assets.py`. Nothing is typed by hand.

## Main results (test indications, 179 diseases, MRR)

| | Seed 42 | Seed 43 | Average |
|---|---:|---:|---:|
| A0 (treatments are graph edges) | 0.429 | 0.406 | 0.418 |
| A0-blind (treatments are not graph edges) | 0.040 | 0.026 | 0.033 |
| Difference (95% CI) | +0.389 (0.322 to 0.456) | +0.380 (0.315 to 0.446) | +0.385 (0.320 to 0.449) |

Popularity scores 0.038 and the gene-overlap rule scores 0.342. A0-blind minus popularity is -0.005 (95% CI -0.017 to +0.006). A0 minus the rule is +0.076 (95% CI 0.026 to 0.126). The full write-up, including failure analysis, is in [docs/reports/results_v0.2.md](docs/reports/results_v0.2.md).

## Evidence map: where to check each claim

| Claim | Where it is | How to check |
|---|---|---|
| The two models differ in one setting | `gpu_kit/configs/A0.yaml`, `gpu_kit/configs/A0_blind.yaml` | `diff` the two files: only `train2_in_factgraph` differs |
| What was trained, and how | `results/l40s/train-*/config.json`, `run.json`; `results/l40s/pair-train-*/A0.log`, `A0_blind.log` | read the files. Seeds, epochs, losses, per-epoch validation, GPU and library versions are recorded |
| The kit that ran | `gpu_kit/`, `gpu_kit/SHA256SUMS`; `results/l40s/seed42_kit_as_run/` is the kit exactly as seed 42 used it | seed 43 added an `--epochs` option to `run.py` and `pair.sh` |
| Paired intervals, controls, failure analysis | `docs/reports/results_v0.2.json` and `results_v0.2.md` | rerun `scripts/analyze_results.py` (see below). It first reproduces the kit's own `comparison.json` files and the baseline scores |
| Per-disease scores behind every number | `results/l40s/*/test-*.npz`, `valid-*.npz` | NumPy archives with scores, ranks, positives and per-disease metrics |
| Epoch check | `results/l40s/extend-A0_blind-seed42-*`, paper Table 1 | validation MRR after 5 epochs |
| Model weights | Hugging Face `Neptunevg/biopathnet-plus` (private); checksums in `results/l40s/CHECKSUMS-pt.txt` | see below |
| The holdout problem in the TxGNN split code | `docs/reports/txgnn_holdout.md`, `scripts/verify_txgnn_holdout.py`, `docs/reports/txgnn_get_nodes_for_doid.json` | run the script against TxGNN's code |
| Dataset construction and audits | `DATASET_CARD.md`, `docs/reports/review.json`, `scripts/review_release.py`, `tests/` | `uv run pytest -q tests` (needs the rebuilt data) |
| Study design written before training | `docs/RESEARCH_DESIGN.md`, `docs/NEXT_STEPS.md` | read the files |

## Repository layout

```
paper/        LaTeX source, figures, generated tables, compiled PDF, overleaf.zip
results/l40s/ run folders (scores, metrics, logs), weight checksums, seed-42 kit as run
gpu_kit/      training kit: scripts, configs, CPU controls, lock files (data and vendor sources not included)
src/bpr/      code that builds the dataset variants
scripts/      analysis (analyze_results.py), paper assets, audits, kit packaging
tests/        dataset and runner tests
docs/         study design, plan, notes, reports, references
```

## Reproduce

**1. Check the weights** (needs access to the Hugging Face repo):

```bash
hf download Neptunevg/biopathnet-plus --local-dir hf-weights
cd hf-weights && shasum -a 256 -c ../results/l40s/CHECKSUMS-pt.txt   # every line must say OK
```

**2. Rebuild the paper's numbers, tables and figures** (needs only the files in this repository):

```bash
uv run --no-project --with numpy --with matplotlib python scripts/make_paper_assets.py
cd paper && tectonic main.tex        # or upload paper/overleaf.zip to Overleaf
```

**3. Recompute the analysis from the run outputs.** This also needs the cohort files, which are not in this repository. Rebuild them as described in [docs/DATA_REBUILD.md](docs/DATA_REBUILD.md) and place them under `gpu_kit/data/A0_cp`. Then run:

```bash
uv run python scripts/analyze_results.py
```

The script stops with an error if it cannot reproduce the kit's `comparison.json` files, the control scores, the unique-neighbourhood figures or the route counts in the study design.

**4. Retrain** (about 2.5 GPU hours per epoch per model). Use `gpu_kit/README.md` on a Linux x86-64 host with an L40S, after restoring `gpu_kit/data` and `gpu_kit/vendor`.

## Setup used

* Hardware and software: NVIDIA L40S (48 GB), PyTorch 2.0.1 with CUDA 11.8.
* Model code: BioPathNet commit `b051a9003a1363b5655cdb7dfdad60609c0e4fe3` on TorchDrug commit `6066fbd82360abb5f270cba1eca560af01b8cc90`.
* Seeds: model seeds 42 and 43. The data split seed is 42 for all runs. Seed 42 ran 3 epochs per model. Seed 43 ran 1 epoch per model, to save GPU time. `A0_blind` on seed 42 was continued to 5 epochs only to test whether more epochs raise validation MRR. They did not, and its test scores are identical to the 3-epoch run.

## What is not included, and why

The data files (training graph, labels and candidate lists) are derived from PrimeKG and other sources whose redistribution terms are not settled, so they are not published here. The per-disease score files in `results/` contain drug and disease identifiers and test-label masks. If the licence review requires it, make the repository private or remove `results/` before sharing it more widely. Row-level audit sheets of third-party label text are also left out.

## Licence

Code and text are under the MIT licence (see `LICENSE`). The licence does not cover third-party data.
