"""One head query per disease and relation, scored against the frozen drug vocabulary."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from ranking import query_metrics, summarize


def read_labels(path):
    labels = defaultdict(lambda: defaultdict(set))
    with path.open() as stream:
        for drug, relation, disease in csv.reader(stream, delimiter="\t"):
            labels[relation][int(disease)].add(int(drug))
    return labels


class Cohort:
    def __init__(self, path: Path):
        self.path = path
        self.stats = json.loads((path / "split_stats.json").read_text())
        self.splits = {name: read_labels(path / f"{name}.txt") for name in ("train2", "valid", "test")}
        ids = [set().union(*rels.values()) for rels in self.splits.values()]
        if self.stats.get("holdout") != "clean" or self.stats.get("validation_unit") != "disease":
            raise ValueError("paired runs require whole-disease holdout")
        if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
            raise ValueError("disease overlap across label splits")
        if sorted(ids[1]) != list(map(int, (path / "validation_diseases.txt").read_text().splitlines())):
            raise ValueError("validation population changed")
        self.valid_filters = read_labels(path / "validation_filters.tsv")
        if not set().union(*self.valid_filters.values()) <= ids[1]:
            raise ValueError("validation filter includes other diseases")
        candidates = np.loadtxt(path / "candidates.tsv", delimiter="\t", skiprows=1, dtype=np.int64, ndmin=2)
        self.drugs, self.groups, self.degrees, self.label_groups, self.label_degrees = candidates.T
        if len(self.drugs) < 2 or not np.all(np.diff(self.drugs) > 0):
            raise ValueError("candidate IDs must be unique and sorted")
        self.lookup = {d: i for i, d in enumerate(self.drugs)}

    def queries(self, split, relation):
        if split not in ("valid", "test"):
            raise ValueError(split)
        return sorted(self.splits[split][relation])

    def row(self, split, relation, disease, scores):
        targets = self.splits[split][relation][disease]
        known = set(self.splits["train2"][relation].get(disease, ()))
        if split == "test":
            known.update(self.splits["valid"][relation].get(disease, ()))
        else:
            known.update(self.valid_filters[relation].get(disease, ()))
        if known & targets:
            raise ValueError("a target was previously labelled")
        positive = np.zeros(len(self.drugs), dtype=bool)
        eligible = np.ones(len(self.drugs), dtype=bool)
        positive[[self.lookup[d] for d in targets]] = True
        eligible[[self.lookup[d] for d in known if d in self.lookup]] = False
        metrics = query_metrics(scores[eligible], positive[eligible])
        return metrics, positive, eligible


def bind_vocabulary(dataset, cohort, device):
    sample = next(iter(next(iter(cohort.splits["train2"]["indication"].values()))))
    node_type = dataset.graph.node_type.cpu()
    drug_type = node_type[dataset.inv_entity_vocab[str(sample)]]
    actual = sorted(int(dataset.entity_vocab[i]) for i in torch.where(node_type == drug_type)[0].tolist())
    if not np.array_equal(actual, cohort.drugs):
        raise ValueError("candidate IDs differ from BioPathNet loader")
    return torch.tensor([dataset.inv_entity_vocab[str(d)] for d in actual], device=device)


@torch.no_grad()
def evaluate(solver, dataset, cohort, drug_tensor, split, relation, batch_size, output=None, limit=None, graph=None):
    """Stream disease batches. Never invoke upstream's both-direction evaluator."""
    solver.model.eval()
    solver.model.split = split
    model = solver.model.model
    if graph is None:
        graph = solver.model.fact_graph
    diseases = cohort.queries(split, relation)
    if limit is not None:
        if split != "valid":
            raise ValueError("only validation may be sampled")
        diseases = diseases[:limit]
    rows, targets, flags, all_scores = [], [], [], []
    for start in range(0, len(diseases), batch_size):
        batch = diseases[start:start + batch_size]
        t = torch.tensor([dataset.inv_entity_vocab[str(d)] for d in batch], device=solver.device)
        h = drug_tensor.expand(len(batch), -1)
        r = torch.full_like(h, dataset.inv_relation_vocab[relation])
        logits = model(graph, h, t[:, None].expand_as(h), r).cpu().numpy()
        for disease, score in zip(batch, logits):
            metrics, positive, eligible = cohort.row(split, relation, disease, score)
            rows.append(metrics)
            targets.append(positive)
            flags.append(eligible)
            all_scores.append(score)
    report = summarize(rows)
    pos = np.stack(targets)
    eligible = np.stack(flags)
    ranks = np.zeros(pos.shape, dtype=np.int32)
    ranks[pos] = np.concatenate([q["ranks"] for q in rows])
    for name, groups, degrees in (("blind", cohort.groups, cohort.degrees),
                                  ("labels", cohort.label_groups, cohort.label_degrees)):
        counts = Counter(groups)
        unique = np.array([counts[x] == 1 for x in groups])
        subset = pos & unique
        values = [np.mean(1.0 / r[m]) for r, m in zip(ranks, subset) if m.any()]
        tied = 0
        for target, mask in zip(pos, eligible):
            competitors = set(groups[mask & ~target])
            tied += sum(x in competitors for x in groups[target])
        report[name] = {"isolated_pairs": int(pos[:, degrees == 0].sum()), "tied_pairs": int(tied),
                        "unique_pairs": int(subset.sum()), "unique_diseases": len(values),
                        "unique_macro_mrr": float(np.mean(values)) if values else None}
    if output is not None:
        np.savez_compressed(output, diseases=diseases, drugs=cohort.drugs, scores=np.stack(all_scores),
                            eligible=eligible, positive=pos, ranks=ranks, relation=relation, split=split,
                            **{k: [row[k] for row in rows] for k in ("mrr", "ap", "recall@20", "recall@100")})
    return report
