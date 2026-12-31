"""Paired disease bootstrap for a single model seed. Difference is A0 minus A0_blind."""
import json
import sys
from pathlib import Path

import numpy as np


def run_dir(log):
    with log.open() as f:
        for line in f:
            if line.startswith("Run directory "):
                # Resolve relative to the kit, including after copying experiments to another machine.
                return log.parent.parent / Path(line.strip()[len("Run directory "):]).name
    raise ValueError(f"no run directory in {log}")


def compare(paths):
    a, b = [json.loads((d / "run.json").read_text()) for d in paths]
    if [a["arm"], b["arm"]] != ["A0", "A0_blind"] or any("test" not in r for r in (a, b)):
        raise ValueError("expected two completed, ordered runs")
    for key in ("model_seed", "split_seed", "batch", "sha256", "recipe", "candidates", "torch"):
        if a[key] != b[key]:
            raise ValueError(f"unmatched {key}")
    out = {"model_seed": a["model_seed"], "contrast": "A0 minus A0_blind", "bootstrap_seed": 42,
           "replicates": 10000, "unit": "disease", "test": {}}
    for rel in ("indication", "contraindication", "off-label use"):
        files = [d / f"test-{rel.replace(' ', '_')}.npz" for d in paths]
        with np.load(files[0]) as x, np.load(files[1]) as y:
            for key in ("diseases", "drugs", "positive", "eligible", "relation", "split"):
                if not np.array_equal(x[key], y[key]):
                    raise ValueError(f"unmatched {key}")
            n = len(x["diseases"])
            ix = np.random.default_rng(42).integers(n, size=(10000, n))
            metrics = {"diseases": n}
            for key in ("mrr", "ap", "recall@20", "recall@100"):
                delta = x[key] - y[key]
                metrics[key] = {"difference": float(delta.mean()),
                                "ci95": np.quantile(delta[ix].mean(1), [.025, .975]).tolist()}
            out["test"][rel] = metrics
    return out


if __name__ == "__main__":
    pair = Path(sys.argv[1])
    results = compare([run_dir(pair / f"{arm}.log") for arm in ("A0", "A0_blind")])
    (pair / "comparison.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
