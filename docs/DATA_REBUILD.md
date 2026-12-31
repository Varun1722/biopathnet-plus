# BioPathNet research

The current area release is **v0.2**. [Training plan](NEXT_STEPS.md) covers the L40S pair, interpretation and launch. [Kit instructions](../gpu_kit/README.md) cover Linux setup and outputs. [Dataset card](../DATASET_CARD.md) records the revision and historical dataset work.

The main experiment holds out all clinical labels for entire diseases and tests how the same BioPathNet model behaves when known treatment edges are available or absent during propagation. The benchmark is transductive. Background disease nodes and other curated evidence remain visible.

## Rebuild from the existing raw and intermediate data

Run from this directory with the project environment. The first two commands write the area splits. The temporal benchmark remains in v0.1.

~~~bash
uv run python -m bpr.build_core
uv run python -m bpr.build_arms
uv run python -m bpr.direction_check
uv run python -m bpr.export_tables
uv run python -m bpr.release
uv run python scripts/review_masks.py
uv run python scripts/review_release.py
uv run python -m bpr.holdout_audit
uv run python scripts/prepare_training.py
uv run pytest -q tests
uv run python scripts/package_kit.py
shasum -a 256 -c gpu_kit.tar.gz.sha256
~~~

The release manifest covers all 30 area splits, statistics and provenance tables. See [counts](STATS.md), [independent raw-data audit](reports/review.json), [mask comparison](reports/mask_audit_v0.2.json) and [CPU controls](../gpu_kit/controls/baselines.json). The stock runner is reserved for mock data. On a machine with the kit dependencies active, use the kit's Python for the additional synthetic test in scripts/test_runner_integration.py.

The first paired study is finished. [Results and failure analysis](reports/results_v0.2.md) cover seeds 42 and 43. Reproduce them with `uv run python scripts/analyze_results.py`, which reads `results/l40s`.

The old archive is gpu_kit_v0.1-r3.tar.gz. [Historical reports](history/v0.1-r3/) and [the independent review](reports/independent_architecture_review_2026-12-29.md) explain the change.
