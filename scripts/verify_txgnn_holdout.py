"""Run TxGNN's own DataSplitter.get_nodes_for_doid on original PrimeKG and report which node sources it returns.

Finding: it returns only MONDO nodes, never MONDO_grouped nodes. Reason: kg_grouped_diseases_bert_map.csv has an int64
`node_id`, the lookup list is `str`, and pandas `query('node_id in @list')` does not coerce, so the group branch is dead code.

    uv run --with pandas==2.2.3 --with numpy --with goatools --with polars --with pyarrow python scripts/verify_txgnn_holdout.py
Needs data/raw/txgnn/* (bpr download step) and data/interim/orig/nodes.parquet (python -m bpr.kg).
"""
import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
RAW, WORK = ROOT / "data/raw/txgnn", ROOT / "data/interim/txgnn_shim"
KG = ROOT / "data/raw/primekg_plus/PrimeKG-Plus_release/dataset/baseline/no_dup_kg.csv"
AREAS = {"cell_proliferation": "14566", "mental_health": "150", "cardiovascular": "1287", "anemia": "2355", "adrenal_gland": "9553"}

pkg, data = WORK / "txgnn_ds", WORK / "data"
pkg.mkdir(parents=True, exist_ok=True); data.mkdir(parents=True, exist_ok=True)
for f in ("datasplit.py", "do_obo_parser.py", "HumanDO.obo", "mondo_references.csv", "kg_grouped_diseases_bert_map.csv"):
    shutil.copy(RAW / f, pkg / f)
(pkg / "__init__.py").touch()
shutil.copy(KG, data / "kg.csv")
nodes = pl.read_parquet(ROOT / "data/interim/orig/nodes.parquet").sort("idx")
nodes.select(pl.col("idx").alias("node_index"), pl.col("id").alias("node_id"), pl.col("type").alias("node_type"),
             pl.col("name").alias("node_name"), pl.col("src").alias("node_source")).write_csv(data / "node.csv", separator="\t")
pl.read_csv(data / "kg.csv", infer_schema_length=0).select("relation", "display_relation", "x_index", "y_index").write_csv(data / "edges.csv")

torch = types.ModuleType("torch"); torch.LongTensor = lambda a: np.asarray(a, dtype=np.int64)  # only used in __init__
sys.modules["torch"] = torch
sys.path.insert(0, str(WORK))
from txgnn_ds.datasplit import DataSplitter  # noqa: E402

ds = DataSplitter(kg_path=str(data))
out = {"pandas": pd.__version__, "grouped_diseases.node_id dtype": str(ds.grouped_diseases.node_id.dtype), "areas": {}}
n = ds.nodes.set_index("node_index")
for area, doid in AREAS.items():
    idx = ds.get_nodes_for_doid(doid)
    out["areas"][area] = n.loc[idx, "node_source"].value_counts().to_dict()
print(json.dumps(out, indent=1))
(ROOT / "docs/reports").mkdir(parents=True, exist_ok=True)
(ROOT / "docs/reports/txgnn_get_nodes_for_doid.json").write_text(json.dumps(out, indent=1))
