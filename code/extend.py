"""Continue a finished A0_blind run from its best.pt for more epochs (undertraining check).

Weights only: Adam moments restart and the sampler uses seed+1000, so this is a warm restart,
not a bit-identical continuation. Selection uses validation only; test is scored once at the end.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from easydict import EasyDict

import run as R
from evaluate import Cohort, evaluate

ARM = "A0_blind"


def main(args):
    R.check_configs()
    digest = R.verify_files()
    src = Path(args.from_run)
    prior = json.loads((src / "run.json").read_text())
    if prior["arm"] != ARM or prior["model_seed"] != args.seed or prior["action"] != "train":
        raise ValueError("--from-run must be a finished seed-matching A0_blind train run")
    start = len(prior["epochs"])
    best = prior["epochs"][prior["best_epoch"] - 1]["validation"]["macro_mrr"]
    if prior["best_epoch"] != start:
        raise ValueError("last epoch is not the best epoch; resume point is ambiguous")

    cfg = EasyDict(yaml.safe_load((R.ROOT / "configs" / f"{ARM}.yaml").read_text()))
    cfg.engine.batch_size = prior["batch"]
    batch = cfg.engine.batch_size
    cfg.dataset.path = str(R.ROOT / cfg.dataset.path)
    cohort = Cohort(Path(cfg.dataset.path))
    seed = args.seed + 1000
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out = R.ROOT / "experiments" / f"extend-{ARM}-seed{args.seed}-bs{batch}-{time.time_ns()}"
    out.mkdir(parents=True, exist_ok=False)
    print(f"Run directory {out}", flush=True)

    solver, ds, drug_ids = R.build(cfg, cohort, ARM)
    net = solver.model.model
    R.reload_weights(net, src / "best.pt")
    common = (solver, ds, cohort, drug_ids)
    record = {"arm": ARM, "model_seed": args.seed, "extension_sampler_seed": seed, "batch": batch, "sha256": digest,
              "action": "extend", "from_run": str(src), "from_epochs": start, "optimizer_state": "reinitialised",
              "baseline_valid_mrr": best, "epochs": []}
    best_epoch = start
    for epoch in range(start + 1, start + args.epochs + 1):
        entry = R.train_steps(solver)
        entry["epoch"] = epoch
        entry["validation"] = evaluate(*common, "valid", "indication", batch, output=out / f"valid-{epoch}.npz")
        record["epochs"].append(entry)
        value = entry["validation"]["macro_mrr"]
        if value > best:
            best, best_epoch = value, epoch
            record["checkpoint_bytes"] = R.checkpoint(net, out / "best.pt")
        record["best_epoch"] = best_epoch
        R.write_json(out / "run.json", record)
        print(f"epoch {epoch} validation macro indication MRR {value:.6f}", flush=True)
    if best_epoch > start:
        R.reload_weights(net, out / "best.pt")
    else:
        R.reload_weights(net, src / "best.pt")
    record["test"] = {rel: evaluate(*common, "test", rel, batch, output=out / f"test-{rel.replace(' ', '_')}.npz")
                      for rel in ("indication", "contraindication", "off-label use")}
    record.update(R.memory(solver.device))
    R.write_json(out / "run.json", record)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-run", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=2)
    a = p.parse_args()
    if not 1 <= a.epochs <= 20:
        p.error("epochs must be 1-20")
    main(a)
