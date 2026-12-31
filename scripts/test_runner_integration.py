"""Exercise both three-epoch training paths and selection on a separate synthetic CPU graph.

Run with the kit Python after sourcing runtime.sh. This test never reads research triples.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def exercise(root):
    kit = Path(__file__).resolve().parents[1] / "gpu_kit"
    for name in ("run.py", "evaluate.py", "ranking.py", "compare.py"):
        shutil.copyfile(kit / name, root / name)
    shutil.copytree(kit / "configs", root / "configs")
    path = root / "data/A0_cp"
    path.mkdir(parents=True)
    types = {**{i: 4 for i in range(16)}, **{i: 3 for i in range(20, 32)}, **{i: 7 for i in range(40, 44)}}
    (path / "entity_types.txt").write_text("".join(f"{i}\t{t}\n" for i, t in types.items()))
    (path / "entity_names.txt").write_text("".join(f"{i}\tn{i}\n" for i in types))
    (path / "candidates.tsv").write_text("drug\tbg\tbd\tlabel\tld\n" + "".join(f"{i}\t{i%4}\t1\t{i}\t1\n" for i in range(16)))
    (path / "validation_diseases.txt").write_text("28\n29\n")
    (path / "validation_filters.tsv").write_text("14\tindication\t28\n")
    rels = ("indication", "contraindication", "off-label use")
    graph = [(i, "drug_protein" if i < 20 else "disease_protein", 40 + i % 4) for i in types if i < 40]
    stats = dict(entities=len(types), validation_unit="disease", holdout="clean", seed=42, recipe="fixture")
    for name, ds in [("train1", []), ("train2", range(20, 28)), ("valid", (28, 29)), ("test", (30, 31))]:
        rows = graph if name == "train1" else [((d + k) % 16, rel, d) for d in ds for k, rel in enumerate(rels)]
        (path / f"{name}.txt").write_text("".join(f"{i}\t{rel}\t{j}\n" for i, rel, j in rows))
        stats[f"{name}_triples"] = len(rows)
    (path / "split_stats.json").write_text(json.dumps(stats))
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n" for p in root.rglob("*") if p.is_file()]
    (root / "SHA256SUMS").write_text("".join(lines))
    logs = root / "experiments/pair"
    logs.mkdir(parents=True)
    for arm in ("A0", "A0_blind"):
        with (logs / f"{arm}.log").open("w") as stream:
            proc = subprocess.run([sys.executable, "run.py", "train", "--cpu", "--arm", arm], cwd=root,
                                  stdout=stream, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        if proc.returncode:
            raise RuntimeError((logs / f"{arm}.log").read_text()[-2000:])
        run = next((root / "experiments").glob(f"train-{arm}-*"))
        record = json.loads((run / "run.json").read_text())
        assert record["best_epoch"] == 1 + max(range(3), key=lambda i: record["epochs"][i]["validation"]["macro_mrr"])
        assert len(record["test"]) == 3 and len(list(run.glob("test-*.npz"))) == 3
        import numpy as np
        with np.load(run / "valid-1.npz") as val:
            assert not val["eligible"][0, 14] and val["eligible"].sum() == 31
        print(arm, record["best_epoch"], record["test"]["indication"]["macro_mrr"])
    subprocess.run([sys.executable, "compare.py", str(logs)], check=True, cwd=root, stdout=subprocess.DEVNULL)
    assert json.loads((logs / "comparison.json").read_text())["test"]["indication"]["diseases"] == 2
    # Rejecting fast_test must happen before any data load. An accidental edit to the
    # packaged files must be rejected even for a pilot.
    check = """import run
run.verify_files()
run.check_configs()
path = run.ROOT / 'configs' / 'A0.yaml'
path.write_text(path.read_text() + '\\nfast_test: 8\\n')
for fn, reason in [(run.check_configs, 'fast_test'), (run.verify_files, 'checksum')]:
    try:
        fn()
    except ValueError as e:
        assert reason in str(e)
    else:
        raise AssertionError(reason)
"""
    subprocess.run([sys.executable, "-c", check], check=True, cwd=root)
    print("Synthetic pairing, filters, checkpoint, scoring, fast_test and checksum checks passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(tmp))
