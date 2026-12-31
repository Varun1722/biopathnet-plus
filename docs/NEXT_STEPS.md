# v0.2 training plan for the oncology holdout

**Critique and revision, 31 December 2026.** The paper was revised after an independent critique, and the experiments it asks for that need a GPU are listed in [reports/critique_v0.2.md](reports/critique_v0.2.md), section 7. The plan below is unchanged.

**Training finished.** Both arms passed the real-graph L40S preflight on 29 December 2026. Seeds 42 and 43 then ran on the L40S, and seed 43 used one epoch per arm. See the [results](reports/results_v0.2.md). The sections below are the plan as it was frozen. The EC2 host's vLLM service is stopped and disabled at boot at the owner's request. The host driver, system CUDA and SLM packages remain in place. A separate project environment supplies the CUDA 11.8 build tools and Python 3.10.

## Run the first pair

On the prepared EC2 host, the following command launches a managed job as ubuntu. It survives a disconnected session. The preflight used the same seed and batch size.

~~~bash
sudo /home/ubuntu/biopathnet-v02-20261229/start-pair.sh 42
~~~

The unit is biopathnet-42. Watch with sudo journalctl -fu biopathnet-42. The launcher checks for GPU users, and pair.sh locks the GPU job directory. The underlying mode is train, seed 42, batch 8. The launcher lives next to gpu_kit on the EC2 host. A copy is in scripts/start-pair.sh for that layout. The [portable setup](../gpu_kit/README.md) supports a new host.

Both arms train from fresh weights. Outputs and logs are under /home/ubuntu/biopathnet-v02-20261229/gpu_kit/experiments. Expect one pair directory with A0.log, A0_blind.log and comparison.json, and one independent run directory per arm containing its resolved config, metrics, best.pt and compressed validation and test predictions. These are selection checkpoints. A failed run starts over. Verify the completed comparison before scheduling the second seed, 43.

## Timing and headroom

| L40S check at batch 8 | A0 | A0_blind |
|---|---:|---:|
| Propagation triples before inverse expansion | 4,013,918 | 3,981,318 |
| Measured seconds per batch | 2.222 | 2.275 |
| Three-epoch estimate including validation and final scoring | 7 h 34 min | 7 h 45 min |
| Peak allocated in final check, MiB | 26,110 | 26,174 |
| Peak reserved in final check, MiB | 29,304 | 29,414 |
| Peak host RSS in timing run, MiB | 1,822 | 1,833 |
| Model-only checkpoint, bytes | 1,878,100 | 1,878,100 |

[Measured runs](reports/l40s_preflight_v0.2.json) used three warm-up batches and 100 timed batches per arm, followed by checkpoint reload and eight validation diseases. A second pass on the packaged code checked optimizer references, actual weight changes, correct peak memory accounting and the same validation path. The two passes used identical configs, data and scoring code. Neither scored test queries with the GPU. The final CUDA toy test and the complete three-epoch synthetic CPU integration test passed. The latter covered checkpoint selection, all three relations and paired comparison.

The projection uses 4,075 batches per epoch and extrapolates validation throughput. Plan for about 15 h 19 min per seed pair. Two pairs project to 30 h 37 min. Reserve four hours out of 40 for setup, evaluation overhead and recovery. Revisit after the first full epoch. Keep batch 8 across both arms. Doubling batch size would put memory headroom at risk. The full 5.69-million-row graph was not timed.

## Study contract

The primary contrast is A0 minus A0_blind in disease-macro filtered indication MRR. It measures reliance on access to training-label edges during propagation. Both arms still learn from those clinical labels. Background connections, phenotype, ontology and degree signals remain. A predictive path alone cannot establish a biological mechanism.

| Setting | Frozen choice |
|---|---|
| Graph and cohort | Original PrimeKG, corrected area holdout including grouped diseases, cell_proliferation, split seed 42, lite_supported |
| Backbone | Six 32-wide query-dependent DistMult NBFNet layers with PNA, residuals, ReLU, layer normalization and MLP, 466,753 parameters |
| Loss | BCE, strict same-type sampling of 64 negatives, adversarial temperature 1, Adam 0.001 |
| Label access | train2_in_factgraph enabled in A0 and disabled in A0_blind. Both retain the background, supervision and the same strict-negative graph |
| Candidates | 7,870 drugs, including isolated and structurally indistinguishable drugs |
| Validation | 882 indication targets on 154 diseases. Reserve all relations of each validation disease. Filter 51 additional masked known indications only during validation |
| Test | 1,005 indication targets on 179 diseases. Score contraindications and off-label use separately |
| Selection | Three full epochs, earliest best validation macro MRR, restore once before test |
| Reporting | Macro and pair MRR, AP, Recall@20 and @100, ties, isolation, unique-neighborhood sensitivity, paired disease bootstrap and separate results by training seed |

Known labels for validation and test diseases never enter supervision, propagation or the sampler's positive-edge index. Unobserved links remain unknown. Upstream same-type corruption can sample withheld positives as negatives. The upstream train-time mask may leave another label on a multi-relation training pair. These are shared training assumptions. The clean train, validation and test disease sets are disjoint across relations. The historical sampling neighbourhood itself includes labels. The [independent mask comparison](reports/mask_audit_v0.2.json) shows that restricting traversal to background reduces eligible oncology background edges from 3,647,185 to 3,091,139. That would constitute a different split.

The slim graph preserves both directions of interactions touching a drug without other background support. Without clinical edges, 7 test indications involve isolated drugs and 54 have indistinguishable non-target competitors. Report the fixed subset of 947 positives with a unique background neighbourhood alongside the primary full ranking. The experiment keeps all candidates in every eligible ranking.

## Reference measurements and later studies

[CPU controls](../gpu_kit/controls/baselines.json) use the same candidates and scoring convention. Popularity achieved 0.03849 macro indication MRR and the ten-disease gene-overlap transfer rule achieved 0.34233. These baselines use static training evidence.

The matched historical diagnostic covers 854 indications, 157 diseases and 7,776 common drugs, using the union of known positives for filtering. Transfer macro MRR was 0.33998 on A0, 0.36661 on A0q and 0.33945 on A0q after excluding in-area donors. The protocol comparison changes the cohort, background mask and validation. Reserve a fixed-checkpoint donor intervention for a separate A0q inference experiment. The historical A0q arm is excluded from the scored launcher. The old test_common file belongs to the Plus comparison.

A3 has only four covered validation indications on four diseases and 55 covered test indications on 16 diseases. No sign weights are fit. The revised path diagnostic counts protective evidence, excludes directionless modulation and shuffles signs within endpoint-degree bins. For a future A2 study, compare the frozen logit with annotation support and then polarity on identical endpoints. Fit additions only on out-of-fold training-disease predictions. Defer a tied-vector model until the polarity feature beats support alone. The temporal benchmark stays sealed.

See the [original independent review](reports/independent_architecture_review_2026-12-29.md), [release audit](reports/review.json), [kit instructions](../gpu_kit/README.md) and [previous plan](history/v0.1-r3/NEXT_STEPS.md).
