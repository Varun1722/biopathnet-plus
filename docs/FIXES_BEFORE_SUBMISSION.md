# Fixes needed before this work can be submitted

Written on 31 December 2026, the day the laptop that holds the data is given up. Read it with [reports/critique_v0.2.md](reports/critique_v0.2.md), which records what the independent reviewers found and which of their findings we verified ourselves.

**Where the work stands.** The paper (`paper/main.pdf`) is a carefully scoped study with one robust result: taking the known drug–disease labels out of BioPathNet's graph drops MRR from 0.418 to 0.033. It fits a workshop now. It is not yet strong enough for a top machine-learning main track. For a claims-versus-evidence venue such as TMLR it needs most of the fixes in sections 3 and 4.

## 1. Where everything is

| What | Where | Note |
|---|---|---|
| Code, docs, paper source, PDF, `overleaf.zip`, run outputs, weight checksums | GitHub `Varun1722/biopathnet-plus`, branch `main` | public |
| The four trained weights (`best.pt`) | Hugging Face `Neptunevg/biopathnet-plus` | private. Checksums: `results/l40s/CHECKSUMS-pt.txt` |
| Cohort data, vendored sources, extra control files, MeDIC audit sheets, raw and built datasets | only on the laptop until you copy them to Drive (section 8) | not published, because the licences are unresolved. Checksums, with no data: `docs/drive-checksums/` |
| A copy of the training kit with its data | the disk of the stopped GPU instance | gone if the instance is deleted |

## 2. How to read the estimates

Every effort figure is an estimate, not a measurement. "AI-h" is attended AI working time. "Manual-equivalent" is AI-h × 30 (the 30:1 rule). GPU hours assume the measured 2.5 hours per epoch per model on one L40S (batch size 8, slimmed graph). Section 10 adds them up.

## 3. Fixes that need no GPU

**A1. Scope the claims to the reduced recipe** (0.2 AI-h)
- Why: this is the first objection a reviewer will raise. The runs used batch size 8, 1 to 3 epochs and a slimmed graph. The published recipe for this area is batch size 16, 8 epochs and the full graph. No published number was reproduced.
- Do: say "under our reduced recipe" in the abstract and the conclusion (it is only in the limitations now), make it the first limitation, and consider it for the title.
- Done when: no sentence in the abstract or conclusion reads as a statement about BioPathNet in general.

**A2. Contact the authors** (0.3 AI-h)
- Why: the grouped-node finding (92 of 2,475 held-out nodes, and 272 labels or 11% that would stay in training) is the most checkable contribution. The paper says "we do not know which pandas version its authors used". A reply would settle it.
- Do: email the TxGNN, BioPathNet and PrimeKG-Plus authors with `docs/reports/txgnn_holdout.md` and `scripts/verify_txgnn_holdout.py`. Ask which pandas version and TxGNN commit they used. A reviewer reported that BioPathNet used TxGNN commit 1000aac, while we checked f378c51 (not verified by us).
- Done when: you have a reply, or the paper says they were contacted.

**A3. Venue format and anonymity** (0.5 AI-h)
- Why: workshops and most conferences are double-blind, and the repository is public under your name.
- Do: pick the venue (section 7), switch to its template, respect its page limit, and make an anonymous mirror of the repository for review. Keep the public repository for after review.

**A4. Your own pass** (you)
- Most of the analysis, code and text was produced by AI agents under your direction. Disclose that as the venue's policy requires. TMLR says a paper that is fully AI-generated with little or no human involvement is unlikely to be accepted.
- Rerun `make_paper_assets.py`, `analyze_results.py`, `critique_checks.py` and `check_isolated_layers.py` yourself (commands in section 9), and read every number in the paper against its generated macro or table.
- Be ready to defend each claim and each limitation as yours.

**A5. Compile on Overleaf** (you, about 6 minutes)
Only tectonic (a XeTeX engine) was tested. Upload `paper/overleaf.zip` to Overleaf, choose pdfLaTeX and compile `main.tex`.

**A6. Make the data rebuild real** (2 AI-h, low confidence)
- Why: an outsider can reproduce the tables and the PDF, but not the analysis, the data or the training. No script fetches the raw bundles. `docs/DATA_REBUILD.md` and `DATASET_CARD.md` give different command sequences and different "lite" recipes (`lite_noddi` against the `lite_supported` that was actually used).
- Do: write a fetch script with pinned versions and hashes for the raw inputs, reconcile the two documents, and rebuild `gpu_kit/data/A0_cp` from raw on a clean machine. Check the result against `docs/drive-checksums/core.sha256`.
- The release manifest that was missing is now `docs/drive-checksums/release_v0.2_MANIFEST.json`. All 416 files in it match the data on disk.

**A7. Code hygiene** (0.5 AI-h)
- In `scripts/check_isolated_layers.py`, find the four run folders by arm and seed instead of four hard-coded names.
- Add a test that runs `make_paper_assets.py` and compares the result with the committed tables.
- Split the 200-line `main()` of `scripts/critique_checks.py` if it grows.

**A8. Related work** (0.3 AI-h)
State what is new against KG-Bench, the BioPathNet reanalysis and OREVID: the controlled one-line ablation of label access, the tuned rule that beats the model per pair, the checked mechanism of the edge-less drugs, and the grouped-node finding. Cite BioPathNet's own r = 0.81 between score and how well an area's drugs connect through known indications (`docs/PAPER_NOTES.md`, section 8b).

**A9. Report more metrics** (0.3 AI-h)
Add Recall@100 and per-positive AUC next to MRR in the methods table. One reviewer reports that the blind model is worse than popularity on Recall@100 (−0.091) and better on AUC (+0.034). We did not verify this.

**A10. Six-drug controls on the saved scores** (0.5 AI-h, CPU only)
Remove six random drugs, and the six most frequent wrong top-10 drugs of the rule, instead of the six edge-less drugs, and report the headline with each. Why: removing any six top-scoring wrong candidates lifts MRR by a rank offset of up to six, so the lead of 0.133 over the rule needs a comparison. Add it to `scripts/critique_checks.py`.

**A11. Replace the shared score instead of removing the drugs** (0.3 AI-h, CPU only)
Report A0's MRR when the six drugs' shared score is replaced by the median, or by the minimum, of the other drugs' scores.

## 4. Experiments that need a GPU

Ordered by value per cost. The kit and the launch instructions are in `gpu_kit/README.md`, `scripts/start-pair.sh` and `docs/NEXT_STEPS.md`. They need the data from section 8.

**B1. Inference-time ablation** (1.5 AI-h, small GPU time)
- Question: does the trained model read the label edges, or does a model trained without them simply differ?
- Do: load A0's weights, drop the label edges from the graph at test time, and rescore. This needs the real TorchDrug forward pass. Our hand re-implementation covers only an edge-less node.
- Done when: MRR of A0 with and without the label edges at test time, both seeds, with paired intervals.

**B2. Matched epochs on three seeds** (0.75 AI-h, about 30 GPU-h)
- Question: how much of the seed spread, and of the blind-against-popularity margin, is epoch noise?
- Do: retrain seed 43 for 3 epochs per arm and train seed 44 for 3 epochs per arm (12 epochs). `run.py` and `pair.sh` already take an `--epochs` option. Report the seeds side by side and a seed-and-cluster interval.

**B3. Label-kind arms** (1.25 AI-h, about 15 GPU-h per arm for two seeds)
- Question: do the indications, the contraindications, or both carry the effect? 73% of the training labels are contraindications.
- Do: build data variants whose graph edges are only the indications, and only the contraindications (code in `src/bpr/`), and train 2 seeds × 3 epochs each. Add a shuffled-edge arm and 25%, 50% and 75% partial arms if time allows.

**B4. Blind arm at the published recipe** (1 AI-h, about 40 GPU-h)
- Question: is the blind result an undertraining artefact? The blind training loss stays near 0.56.
- Do: batch size 16, 8 epochs, full graph, both arms, one seed. Also run a planted-signal check: inject a true disease-specific edge set and show that the blind pipeline can learn a disease-specific ranking when one exists. The full graph was too slow for our budget (that is why it was slimmed), so time one epoch first.

**B5. Weak edge for the six drugs** (1 AI-h, about 15 GPU-h)
- Question: does the training-exposure idea explain the high shared score? During training the edge being predicted is hidden, so a drug whose only edges are labels looks edge-less for that query.
- Do: give the six drugs one weak edge, or drop the 43 labels that make a positive drug edge-less, retrain A0, and see whether the shared score moves.

**B6. Query-disease labels hidden in training** (1 AI-h, about 15 GPU-h)
- Question: does training with the other labels of the same disease visible (99% of the training labels) hurt A0 on new diseases, where none are visible?

**B7. Replicate a published number** (1 AI-h, at least 20 GPU-h)
- Do: train the A0q configuration on the published split and compare it with a number BioPathNet reports for that split. This anchor turns "a reduced recipe" into "BioPathNet" and is the strongest single answer to reviewers.

**B8. Breadth** (3 AI-h, at least 100 GPU-h)
- Do: more disease areas (the splits for anemia, adrenal gland, cardiovascular and mental health are already built in `data/release/v0.2/zs_area/`) and a second model family. This is needed for a top-venue or Datasets & Benchmarks submission.

## 5. Fixes that need a person

- **C1. A clinician checks the labels.** Classify the 179 test diseases (cancer or benign), classify the test drugs (anticancer or other), and compare A0's top 10 for about 15 common cancers with first-line guidelines, with and without the six edge-less drugs.
- **C2. A statistician reads the intervals** and the definitions of the groups of related diseases.
- **C3. A colleague reads the paper cold**, without the critique.

## 6. Reviewer findings still to verify

None of these is stated as fact in the paper. Verify the ones you want to use.

| Finding (reported by one reviewer) | Quick way to verify |
|---|---|
| 18 of the 179 test "cancers" are benign or not neoplastic by name | list the 179 names; C1 classifies them |
| 76% of test pairs are an anticancer drug for a neoplasm | a data-derived version: the share of test pairs whose drug has a neoplasm-like indication in training or validation. Add it to `critique_checks.py` |
| Restricted to the 170 candidates with a neoplasm-like indication, A0 scores 0.42, blind 0.05 and popularity 0.051 | add a candidate-pool restriction to `critique_checks.py` |
| Nine ovarian test diseases share one 15-drug list. "Seborrheic keratosis" has 40 positives that look like the seborrheic dermatitis list | count distinct positive sets by disease name |
| Obsolete or withdrawn drugs (tretamine, plicamycin, olaratumab) count as correct | look the drugs up (C1) |
| Blind scores follow graph degree (Spearman 0.73 to 0.75) more than training indications (0.56 to 0.57) | compute from the saved scores and the training graph |
| The grouped-node lookup also fails under pandas 1.5.3; TxGNN commit 1000aac against f378c51 | run `scripts/verify_txgnn_holdout.py` in a pandas 1.5.3 environment; diff the `datasplit.py` of the two commits |
| A cluster sign-flip test gives p = 0.099 for the rule comparison. A0 loses to the rule by 0.19 on the 34 diseases with 10 or more positives | recompute |

## 7. Where to submit

| Target | Fit | What it needs |
|---|---|---|
| NeurIPS, ICML, ICLR main track | unlikely | a method, or several models and areas plus a replication (B7, B8) |
| NeurIPS Datasets & Benchmarks | only if reframed | a benchmark audit with a corrected split, 3 or more models and 2 or more areas (B8) |
| Workshops | good now | A1 to A3. Most are non-archival with 4 to 8 pages |
| TMLR | good after fixes | A1 to A3, A6, A8 to A11 and B1 to B4 |
| Bioinformatics-type journals | plausible | C1, a second disease area (B8) |
| A formal rebuttal of the BioPathNet paper | not viable | reproducing its published numbers first (B7) |

- TMLR's [criteria](http://www.jmlr.org/tmlr/acceptance-criteria.html) make "claims supported by accurate and convincing evidence" the most important test. They say a gap can be closed by more experiments or by reducing the claims, and that novelty is not required.
- ICLR 2027 workshops run on 29 and 30 April 2027 in San Francisco. The only one whose deadline we checked is "AI for Science: Scientific Workbenches for Discovery": 1 February 2027 AoE, non-archival, 4 to 8 pages, double-blind, OpenReview. It is a loose fit. We have not checked other workshops' deadlines.

## 8. Before the laptop goes away

### 8.1 Copy to Drive

Paths are relative to `~/Desktop/Experiments/biopathnet-research`. Nothing here is on GitHub or Hugging Face.

| Priority | What | Size | Why |
|---|---|---|---|
| 1, must | `gpu_kit/data/` (the cohorts `A0_cp` and `A0q_cp`), `gpu_kit/vendor/`, `gpu_kit/controls/`, `data/interim/`, `docs/reports/medic_audit_*` (3 files), `scripts/watch-*` (3 files) | 0.36 GB, 100 files | every analysis script needs the cohorts. The vendored sources and the control inputs are not on GitHub. The MeDIC sheets hold third-party label text. The watch scripts hold host details, so keep them private |
| 2, should | `data/raw/` | 4.74 GB, 5,550 files | the exact raw inputs: PrimeKG-Plus release, Open Targets, MONDO, HGNC, TxGNN files, openFDA, MeDIC, Wikidata. They can be downloaded again in principle, but there is no fetch script and no pinned version |
| 3, optional | `data/release/` | 9.73 GB, 852 files | the built releases v0.2 (4.7 GB, verified against its manifest) and v0.1 (5.2 GB, superseded). Rebuildable from `data/raw/` only if A6 succeeds |
| skip | `.venv/`, `gpu_kit.tar.gz`, `gpu_kit_v0.1-r3.tar.gz`, caches | | regenerable or stale. Rebuild the kit archive with `scripts/package_kit.py` |

Fewer files upload faster. Pack each tier into one archive and keep the checksum file next to them:

```bash
cd ~/Desktop/Experiments/biopathnet-research
tar -czf ~/Desktop/biopathnet-core.tar.gz    gpu_kit/data gpu_kit/vendor gpu_kit/controls data/interim docs/reports/medic_audit_* scripts/watch-*
tar -czf ~/Desktop/biopathnet-raw.tar.gz     data/raw
tar -czf ~/Desktop/biopathnet-release.tar.gz data/release
shasum -a 256 ~/Desktop/biopathnet-*.tar.gz > ~/Desktop/biopathnet-archives.sha256
```

The `data/raw` folder contains 13 dangling symlinks from the third-party PrimeKG-Plus release (they point into another person's home directory). Archiving them is harmless, and there is nothing behind them to back up.

### 8.2 Sign out and revoke

- GitHub: `gh auth logout` for every account that `gh auth status` lists, then revoke the CLI authorisation on github.com (Settings, Applications). Delete the deploy key (the repository's Settings, Deploy keys).
- Hugging Face: `hf auth logout`, then revoke the tokens at huggingface.co/settings/tokens.
- AWS: remove `~/.aws` credentials and SSO caches, and delete the access keys in IAM. Remove the SSH keys in `~/.ssh` that were used for the GPU instance.
- Overleaf, your browser sessions and any password manager: sign out.

### 8.3 Decisions only you can make

- **Licence of the public `results/*.npz`.** They contain drug and disease identifiers and test-label masks. If the licence review requires it, make the repository private or remove `results/`.
- **Visibility of the Hugging Face weights.** They are private, and the paper says so. Making them public means editing the paper and the README.
- **The gmail address in public commit `96834ff`.** Removing it needs a history rewrite and a force-push. It is your own address, so decide whether it matters.
- **The redundant `l40s-results` branch.** Delete it on GitHub.
- **The stopped GPU instance.** It still bills for its disk. Keep it until you have decided about A6 and the B experiments. Then snapshot or delete it, after the data copy in 8.1 is verified.

## 9. Restore on a new machine

```bash
git clone https://github.com/Varun1722/biopathnet-plus.git && cd biopathnet-plus

# the weights (private: log in as Neptunevg first)
uvx --from huggingface_hub hf download Neptunevg/biopathnet-plus --include "*/best.pt" --local-dir results/l40s
(cd results/l40s && shasum -a 256 -c CHECKSUMS-pt.txt)          # 4 lines must say OK

# the data: put the archives from Drive in the repository root, then
tar -xzf biopathnet-core.tar.gz && tar -xzf biopathnet-raw.tar.gz && tar -xzf biopathnet-release.tar.gz
shasum -a 256 -c docs/drive-checksums/core.sha256    | grep -v ': OK$' || echo "core OK"
shasum -a 256 -c docs/drive-checksums/raw.sha256     | grep -v ': OK$' || echo "raw OK"
shasum -a 256 -c docs/drive-checksums/release.sha256 | grep -v ': OK$' || echo "release OK"

# the analysis, the checks and the paper
uv run python scripts/analyze_results.py
uv run python scripts/critique_checks.py
uv run --with torch python scripts/check_isolated_layers.py
uv run --no-project --with numpy --with matplotlib python scripts/make_paper_assets.py
(cd paper && tectonic main.tex)
```

The restored data, the vendored sources, the extra control files, the MeDIC sheets and the watch scripts are listed in `.gitignore`, so `git status` stays clean. Do not remove those lines.

## 10. Effort

| Group | AI-h | Manual-equivalent hours (× 30) | GPU-h |
|---|---:|---:|---:|
| A1 to A3 (workshop-ready) | 1.0 | 30 | 0 |
| A6 to A11 (no GPU) | 3.9 | 117 | 0 |
| B1 to B3 | 3.5 | 105 | about 46 |
| B4 to B7 | 4.0 | 120 | about 90 |
| B8 | 3.0 | 90 | at least 100 |
| **Total** | **15.4** | **462** | **about 236 or more** |

A "TMLR-ready" set is A1 to A3, A6, A8 to A11 and B1 to B4. It is about 8.9 AI-h (about 267 manual-equivalent hours) and about 86 GPU-h.

A4, A5 and C1 to C3 are your time, or other people's, and are not estimated.
