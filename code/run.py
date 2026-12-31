"""Bounded calibration or one paired-study arm. The stock runner is used only for toy data."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from easydict import EasyDict
from torchdrug import core
from biopathnet import dataset, layer, model, task, util  # registers upstream classes

from evaluate import Cohort, bind_vocabulary, evaluate

ROOT = Path(__file__).resolve().parent
ARMS = ("A0", "A0_blind")


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def check_configs():
    configs = [yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text()) for name in ARMS]
    for i, config in enumerate(configs):
        if "fast_test" in config or "checkpoint" in config:
            raise ValueError("fast_test and checkpoint overrides are forbidden")
        if config["task"].pop("train2_in_factgraph") is not (i == 0):
            raise ValueError("label propagation configuration is inconsistent")
        if not config["dataset"]["include_factgraph"] or config["dataset"].get("fact_as_train"):
            raise ValueError("expected train1 as background and train2 as supervision")
    if configs[0] != configs[1]:
        raise ValueError("paired configs differ beyond train2_in_factgraph")


def verify_files():
    path = ROOT / "SHA256SUMS"
    entries = path.read_text().splitlines()
    required = {"run.py", "evaluate.py", "ranking.py", "configs/A0.yaml", "configs/A0_blind.yaml"}
    required.update(f"data/A0_cp/{name}" for name in ("train1.txt", "train2.txt", "valid.txt", "test.txt",
                    "candidates.tsv", "validation_filters.tsv", "validation_diseases.txt", "entity_types.txt", "split_stats.json"))
    if not required.issubset({line.split("  ", 1)[-1] for line in entries}):
        raise ValueError("incomplete checksum manifest")
    for line in entries:
        digest, name = line.split("  ", 1)
        h = hashlib.sha256()
        with (ROOT / name).open("rb") as stream:
            for part in iter(lambda: stream.read(4 << 20), b""):
                h.update(part)
        if h.hexdigest() != digest:
            raise ValueError(f"checksum mismatch for {name}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(cfg, cohort, arm):
    ds = core.Configurable.load_config_dict(cfg.dataset)
    expected = [cohort.stats[f"{k}_triples"] for k in ("train1", "train2", "valid", "test")]
    if list(ds.num_samples) != expected or ds.num_entity != cohort.stats["entities"]:
        raise ValueError("loader and release counts disagree")
    solver = util.build_solver(cfg, ds)
    optimized = {id(p) for group in solver.optimizer.param_groups for p in group["params"]}
    if optimized != {id(p) for p in solver.model.parameters()}:
        raise RuntimeError("optimizer references stale parameters after device transfer")
    # Meter.step resets peak GPU stats after every call. Keep one high-water mark over the entire run.
    solver.meter.silent = True
    base, train = expected[:2]
    expected_train = ds.graph.edge_list[:base + train]
    labels_on = arm == "A0"
    k = solver.model
    if k.train2_in_factgraph != labels_on or len(solver.train_set) != train:
        raise ValueError("incorrect supervision configuration")
    sampling = k.fact_graph if labels_on else k.fact_graph_supervision
    for graph, reference in ((sampling, expected_train),
                             (k.fact_graph, expected_train if labels_on else expected_train[:base])):
        if not torch.equal(graph.edge_list.cpu(), reference.cpu()):
            raise ValueError("validation/test or wrong training edges in graph")
    return solver, ds, bind_vocabulary(ds, cohort, solver.device)


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def train_steps(solver, batches=None):
    losses = []

    def check_loss(module, inputs, result):
        loss = float(result[0].detach())
        if not math.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        losses.append(loss)
        if len(losses) % 100 == 0:
            print(f"{len(losses)} batches, recent mean loss {np.mean(losses[-100:]):.5f}", flush=True)

    hook = solver.model.register_forward_hook(check_loss)
    synchronize()
    start = time.perf_counter()
    try:
        solver.train(num_epoch=1, batch_per_epoch=batches)
    finally:
        hook.remove()
    synchronize()
    elapsed = time.perf_counter() - start
    expected = math.ceil(len(solver.train_set) / solver.batch_size) if batches is None else batches
    if len(losses) != expected:
        raise RuntimeError(f"expected {expected} batches, saw {len(losses)}")
    if not all(torch.isfinite(p).all().item() for p in solver.model.parameters()):
        raise FloatingPointError("non-finite model weights")
    return {"batches": len(losses), "seconds_per_batch": elapsed / len(losses), "mean_loss": float(np.mean(losses)),
            "first_loss": losses[0], "last_loss": losses[-1]}


def memory(device):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    results = {"host_peak_mib": round(rss / (2**20 if sys.platform == "darwin" else 1024))}
    if device.type == "cuda":
        results.update(gpu=torch.cuda.get_device_name(0), allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20),
                       reserved_mib=round(torch.cuda.max_memory_reserved() / 2**20))
    return results


def checkpoint(net, path):
    temp = path.with_suffix(".tmp")
    torch.save(net.state_dict(), temp)
    temp.replace(path)
    return path.stat().st_size


def reload_weights(net, path):
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)


def run(args):
    started = time.perf_counter()
    arm = args.arm
    check_configs()
    digest = verify_files()
    if args.cpu and torch.cuda.is_available():
        raise ValueError("hide the GPU with CUDA_VISIBLE_DEVICES= for CPU-only runs")
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if args.action == "train" and (args.batches != 100 or args.queries != 8 or args.warmup != 3):
        raise ValueError("a scored run may not use calibration limits")
    cfg = EasyDict(yaml.safe_load((ROOT / "configs" / f"{arm}.yaml").read_text()))
    if args.cpu:
        cfg.engine.gpus = None
    if args.epochs:
        cfg.train.num_epoch = args.epochs
    if args.batch_size:
        cfg.engine.batch_size = args.batch_size
    batch = cfg.engine.batch_size
    cfg.dataset.path = str(ROOT / cfg.dataset.path)
    cohort = Cohort(Path(cfg.dataset.path))
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if not args.cpu:
        torch.cuda.reset_peak_memory_stats()
    output = ROOT / "experiments" / f"{args.action}-{arm}-seed{seed}-bs{batch}-{time.time_ns()}"
    output.mkdir(parents=True, exist_ok=False)
    print(f"Run directory {output}", flush=True)
    record = {"arm": arm, "model_seed": seed, "split_seed": cohort.stats["seed"], "batch": batch, "sha256": digest,
              "action": args.action, "torch": str(torch.__version__), "cuda": torch.version.cuda, "recipe": cohort.stats["recipe"]}
    write_json(output / "config.json", cfg)
    solver, ds, drug_ids = build(cfg, cohort, arm)
    net = solver.model.model
    steps = math.ceil(len(solver.train_set) / batch)
    record.update(parameters=sum(p.numel() for p in net.parameters()), propagation_rows=len(solver.model.fact_graph.edge_list),
                  train_steps_per_epoch=steps, candidates=len(drug_ids), load_seconds=time.perf_counter() - started)
    write_json(output / "run.json", record)
    print(json.dumps(record), flush=True)
    weights = output / "best.pt"
    common = (solver, ds, cohort, drug_ids)
    if args.action == "preflight":
        before = [p.detach().clone() for p in net.parameters()]
        record["warmup"] = train_steps(solver, args.warmup)
        change = max(float((p.detach() - old).abs().max()) for p, old in zip(net.parameters(), before))
        del before
        if not change > 0:
            raise RuntimeError("warmup did not update weights")
        record["warmup"]["max_parameter_change"] = change
        print("Warmup", record["warmup"], memory(solver.device), flush=True)
        record["measured"] = train_steps(solver, args.batches)
        record["checkpoint_bytes"] = checkpoint(net, output / "pilot.pt")
        reload_weights(net, output / "pilot.pt")
        synchronize()
        start = time.perf_counter()
        valid = evaluate(*common, "valid", "indication", batch, limit=args.queries, output=output / "valid-sample.npz")
        record["validation_seconds"] = time.perf_counter() - start
        record["validation_diseases"] = valid["diseases"]
        valid_batches = math.ceil(len(cohort.queries("valid", "indication")) / batch)
        # Count query batches for the estimate. Never score the test split here.
        test_batches = sum(math.ceil(len(targets) / batch) for targets in cohort.splits["test"].values())
        eval_sec = record["validation_seconds"] / math.ceil(valid["diseases"] / batch)
        record["estimated_hours"] = (cfg.train.num_epoch * (steps * record["measured"]["seconds_per_batch"]
                                     + valid_batches * eval_sec) + test_batches * eval_sec + record["load_seconds"]) / 3600
    else:
        best = -math.inf
        record["epochs"] = []
        for epoch in range(1, cfg.train.num_epoch + 1):
            entry = train_steps(solver)
            entry["validation"] = evaluate(*common, "valid", "indication", batch, output=output / f"valid-{epoch}.npz")
            record["epochs"].append(entry)
            value = entry["validation"]["macro_mrr"]
            if value > best:
                best = value
                record["checkpoint_bytes"] = checkpoint(net, weights)
                record["best_epoch"] = epoch
            write_json(output / "run.json", record)
            print(f"epoch {epoch} validation macro indication MRR {value:.6f}", flush=True)
        reload_weights(net, weights)
        record["test"] = {rel: evaluate(*common, "test", rel, batch, output=output / f"test-{rel.replace(' ', '_')}.npz")
                          for rel in ("indication", "contraindication", "off-label use")}
    record.update(memory(solver.device))
    record["elapsed_seconds"] = time.perf_counter() - started
    write_json(output / "run.json", record)
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "train"))
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, choices=(2, 4, 8, 16))
    parser.add_argument("--epochs", type=int, help="override num_epoch from the config (recorded in config.json)")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--queries", type=int, default=8)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if not (1 <= args.batches <= 100 and 1 <= args.warmup <= 10 and 1 <= args.queries <= 32):
        parser.error("invalid preflight limits")
    if args.epochs is not None and not 1 <= args.epochs <= 10:
        parser.error("epochs must be 1-10")
    run(args)
