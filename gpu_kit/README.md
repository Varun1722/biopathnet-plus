# BioPathNet v0.2 oncology pair

Use this kit on a dedicated Linux x86-64 L40S. The only paired difference is access to training labels during message passing. The model, labels, data order, validation and candidate set are shared.

## Launch

On a fresh host with NVIDIA drivers, run these commands in the extracted directory.

~~~bash
bash setup.sh
bash pair.sh preflight 42 8
~~~

Setup uses a project-local Python 3.10 environment, GCC 11, CUDA 11.8 build tools, PyTorch 2.0.1+cu118 and pinned PyG wheels. It needs curl, bzip2, tar, sha256sum, flock, network access and around 20 GB of free disk for the toolchain and caches. It leaves the host driver and system CUDA untouched. The optional BPR_ENV variable must point to a dedicated project runtime and must be the same for setup and execution. Run as a regular user.

The preflight warms up for three batches, checks that weights change, measures 100 batches, saves and strictly reloads a model checkpoint and scores eight validation diseases for each arm. The preflight weights are disposable. Never substitute the upstream fast_test flag.

To start a scored pair, run the following once in a persistent shell or as a managed job.

~~~bash
bash pair.sh train 42 8
~~~

The wrapper takes mode, model seed and batch size. It runs A0 then A0_blind sequentially under a lock. Change both batch sizes together if needed. Use 43 for the next paired seed. The data split remains 42. Each invocation starts from scratch. A failed process exits nonzero and preserves its completed files. A subsequent run creates a new directory.

## Files and checks

* Both runs use data/A0_cp from v0.2 with lite_supported. The background retains both directions of each drug interaction touching a drug that lacks any other background connection. The 7,870 loaded drugs are verified against candidates.tsv. Candidate groups and degrees are provided under each visibility setting.
* The historical two-hop sampling pool uses all relations. The graph contains held-out disease nodes and background edges. The three clinical label relations for held-out diseases are absent from supervision. The candidate sampler can draw unobserved positives as negatives. This is transductive link prediction.
* Each run checks SHA256SUMS, rejects fast_test, verifies the full propagation and negative-sampling graphs against their expected edge lists, checks optimizer parameter identities, and rejects non-finite losses, scores or weights. Both arms use strict same-type negatives.
* Select the earliest best of three epochs on disease-macro filtered indication MRR. Exclude prior known positives and the same-relation validation-only filters. Other targets are filtered for MRR and remain in the full list for AP and recall. MRR counts equal-scoring negatives ahead, AP groups ties and recall credits a tie only if the whole group fits. Score each test relation separately after checkpoint selection. Score each disease in the inverse drug-to-disease direction with all candidates in a single query.
* experiments contains the resolved config, run.json, model-only weights, validation and test NPZs with raw scores, eligibility, IDs, target flags and filtered ranks. Positive ranks are stored at their drug indices. Zero marks non-targets. Each pair directory has both logs and comparison.json. The comparison checks settings, IDs and eligibility, then resamples diseases 10,000 times for A0 minus A0_blind. This measures within-seed uncertainty. Report variation across seeds separately.
* controls/baselines.json holds untrained CPU references. controls/protocol_* and data/A0q_cp are for a separate historical protocol comparison. A0/test_common.txt concerns graph mapping to Plus. Neither defines the primary paired cohort.

## Sources

The two compressed source snapshots include the original licenses and the portions needed for this kit. BioPathNet comes from https://github.com/emyyue/BioPathNet at b051a9003a1363b5655cdb7dfdad60609c0e4fe3. TorchDrug comes from https://github.com/DeepGraphLearning/torchdrug at 6066fbd82360abb5f270cba1eca560af01b8cc90. The stock script runs only on the bundled toy graph. Use the paired wrapper for research data.
