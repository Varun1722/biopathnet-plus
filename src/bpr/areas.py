"""TxGNN disease-area definitions, ported from TxGNN's DataSplitter (txgnn/data_splits/datasplit.py).

Area -> Disease Ontology root -> DO descendants -> MONDO (DOID xrefs) -> graph nodes (MONDO + MONDO_grouped).
`R` (held-out set: all drug-disease labels of these nodes leave training) and `T` (curated test list in
TxGNN's disease_files/<area>.csv) are kept separate because TxGNN removes R but only tests on R ∩ T.
"""
from __future__ import annotations

import re

import polars as pl

from .kg import INTERIM, RAW

TXGNN = RAW / "txgnn"
AREA_DOID = {
    "cell_proliferation": "14566",
    "mental_health": "150",
    "cardiovascular": "1287",
    "anemia": "2355",
    "adrenal_gland": "9553",
}


def _norm_id(x: str) -> str:
    """'16222.0' -> '16222'; group ids ('_'-joined) unchanged."""
    return x[:-2] if x.endswith(".0") and "_" not in x else x


def do_children() -> dict[str, set[str]]:
    """Transitive is_a descendants for every DO term (TxGNN closes the relation 20 rounds)."""
    parents: dict[str, set[str]] = {}
    cur = None
    for line in open(TXGNN / "HumanDO.obo", encoding="utf-8"):
        line = line.rstrip()
        if line == "[Term]":
            cur = None
        elif line.startswith("id: DOID:"):
            cur = line[9:]
            parents.setdefault(cur, set())
        elif line.startswith("is_a: DOID:") and cur is not None:
            parents[cur].add(line[11:].split()[0])
    direct: dict[str, set[str]] = {}
    for child, ps in parents.items():
        for p in ps:
            direct.setdefault(p, set()).add(child)
    closure: dict[str, set[str]] = {}

    def desc(t: str, seen: set[str]) -> set[str]:
        if t in closure:
            return closure[t]
        out: set[str] = set()
        for c in direct.get(t, ()):
            if c in seen:
                continue
            out.add(c)
            out |= desc(c, seen | {t})
        closure[t] = out
        return out

    for t in list(direct):
        desc(t, set())
    return closure


def area_nodes_orig(area: str, nodes: pl.DataFrame) -> set[int]:
    """TxGNN's `get_nodes_for_doid` on the ORIGINAL PrimeKG node table. Returns node indices."""
    code = AREA_DOID[area]
    doids = do_children().get(code, set()) | {code}
    xref = pl.read_csv(TXGNN / "mondo_references.csv", infer_schema_length=0)
    mondo = set(
        _norm_id(str(int(m)))
        for m in xref.filter((pl.col("ontology") == "DOID") & pl.col("ontology_id").is_in(list(doids)))["mondo_id"]
    )
    grp = pl.read_csv(TXGNN / "kg_grouped_diseases_bert_map.csv", infer_schema_length=0)
    grp = grp.with_columns(pl.col("node_id").map_elements(_norm_id, return_dtype=pl.Utf8))
    groups = set(grp.filter(pl.col("node_id").is_in(list(mondo)) & (pl.col("node_source") == "MONDO"))["group_id_bert"])
    d = nodes.filter(pl.col("type") == "disease")
    idx1 = d.filter(pl.col("id").is_in(list(mondo)) & (pl.col("src") == "MONDO"))["idx"]
    idx2 = d.filter(pl.col("id").is_in(list(groups)) & (pl.col("src") == "MONDO_grouped"))["idx"]
    return set(idx1.to_list()) | set(idx2.to_list())


def area_test_list_orig(area: str) -> set[int]:
    """Node indices of the ORIGINAL graph containing a disease listed in TxGNN's disease_files/<area>.csv.

    The file lists member MONDO ids; TxGNN maps each member to its (possibly grouped) node.
    """
    f = pl.read_csv(TXGNN / "disease_files" / f"{area}.csv", infer_schema_length=0)
    curies = [f"MONDO:{int(float(x)):07d}" for x in f["node_id"]]
    m = pl.read_parquet(INTERIM / "orig" / "disease_members.parquet")
    return set(m.filter(pl.col("mondo").is_in(curies))["node_index"].to_list())


def members_of(nodes_idx: set[int], graph: str) -> set[str]:
    m = pl.read_parquet(INTERIM / graph / "disease_members.parquet")
    return set(m.filter(pl.col("node_index").is_in(list(nodes_idx)))["mondo"].to_list())


if __name__ == "__main__":
    nodes = pl.read_parquet(INTERIM / "orig" / "nodes.parquet")
    nodes_p = pl.read_parquet(INTERIM / "plus" / "nodes.parquet")
    for a in AREA_DOID:
        R = area_nodes_orig(a, nodes)
        T = area_test_list_orig(a)
        mem = members_of(R, "orig")
        pm = pl.read_parquet(INTERIM / "plus" / "disease_members.parquet")
        plus_nodes = set(pm.filter(pl.col("mondo").is_in(list(mem)))["node_index"].to_list())
        f = pl.read_csv(TXGNN / "disease_files" / f"{a}.csv", infer_schema_length=0)
        print(f"{a:20s} file={f.height:4d}  T(mapped)={len(T):4d}  R={len(R):4d}  T-R={len(T-R):3d}  R-T={len(R-T):3d}  "
              f"members(R)={len(mem):4d}  plus_nodes_touching={len(plus_nodes):4d}")
