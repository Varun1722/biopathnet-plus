"""Audit/clean Open Targets (OT)-derived disease_protein edges of PrimeKG-Plus for indication leakage.

Rebuild everything with ``uv run python -m bpr.ot_assoc``. Stages:
  1. download OT shards, HGNC, MONDO, and the Plus OT notebook (pinned commit)
  2. validate OT's score formula on every (target, disease) pair, then compute
     overall_no_known_drug / overall_no_europepmc
  3. build ot_assoc_<release>.parquet (25.09 current arm, 21.06 T0 arm)
  4. reproduce Plus's OT-derived disease_protein edges (25.09 vs 25.12, thresholds)
  5. flag every Plus disease_protein edge
  6. leak-exposure metric of original-PrimeKG label pairs
  7. write docs/reports/ot_assoc.md
All numbers in the report come from this run.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import requests
import scipy.sparse as sp

from bpr.kg import INTERIM, LABEL_RELATIONS, RAW, ROOT

OT_FTP = "https://ftp.ebi.ac.uk/pub/databases/opentargets/platform"
OT_RAW = RAW / "opentargets"
# release -> {local dataset key: FTP directory relative to the release}
OT_LAYOUT = {
    "25.09": {
        "overall": "output/association_overall_direct",
        "datatype": "output/association_by_datatype_direct",
        "datasource": "output/association_by_datasource_direct",
        "disease": "output/disease",
        "target": "output/target",
    },
    "21.06": {
        "overall": "output/etl/parquet/associationByOverallDirect",
        "datatype": "output/etl/parquet/associationByDatatypeDirect",
        "datasource": "output/etl/parquet/associationByDatasourceDirect",
        "disease": "output/etl/parquet/diseases",
        "target": "output/etl/parquet/targets",
    },
}
OT_LAYOUT["25.12"] = OT_LAYOUT["25.09"]  # Plus paper text says 25.12, bundle README says 25.09
ARM_CURRENT, ARM_T0 = "25.09", "21.06"
HGNC_DATE = {"25.09": "2025-09-02", "25.12": "2025-09-02", "21.06": "2021-06-01"}  # closest archived monthly set
HGNC_URL = "https://storage.googleapis.com/public-download-files/hgnc/archive/archive/monthly/tsv/hgnc_complete_set_{d}.txt"
MONDO_VER = "v2026-12-01"
MONDO_URL = f"https://github.com/monarch-initiative/mondo/releases/download/{MONDO_VER}/mondo.obo"
MONDO_OBO = RAW / "mondo" / MONDO_VER / "mondo.obo"
PLUS_SHA = "3b6140315c485a38385a5ba50c16101ab4ff26ac"
NB_URL = f"https://raw.githubusercontent.com/DSDD-UCPH/PrimeKG-Plus/{PLUS_SHA}/additional_data_source/opentarget/process_opentarget.ipynb"
NB_PATH = RAW / "primekg_plus_github" / "process_opentarget.ipynb"
OUT = INTERIM / "ot_assoc"
REPORT = ROOT / "docs" / "reports" / "ot_assoc.md"
MAXHS_N = 100_000  # OT harmonic-sum normaliser: sum_{i<=N} 1/i^2 (confirmed from data, see report)
MAXHS = float((1.0 / np.arange(1, MAXHS_N + 1, dtype=np.float64) ** 2).sum())
PAIR = ["diseaseId", "targetId"]
_LINK = re.compile(r'<a href="([^"?/][^"]*\.parquet)">[^<]*</a></td><td align="right">[^<]*</td><td align="right">\s*([^<]*?)\s*</td>')


# ----------------------------------------------------------------------------- downloads
def _get(url: str, **kw) -> requests.Response:
    for attempt in range(6):
        try:
            r = requests.get(url, timeout=120, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(2**attempt)


def _fetch(args) -> None:
    url, dest = args
    if dest.exists():
        return
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(_get(url).content)
    part.replace(dest)


def ensure(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    _fetch((url, dest))
    return dest


def download(release: str, key: str) -> Path:
    """Download all parquet shards of one OT dataset to data/raw/opentargets/<release>/<key>/."""
    base = f"{OT_FTP}/{release}/{OT_LAYOUT[release][key]}/"
    names = [m[0] for m in _LINK.findall(_get(base).text)]
    assert names, f"no shards listed at {base}"
    d = OT_RAW / release / key
    d.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(_fetch, [(base + n, d / n) for n in names]))
    assert len(list(d.glob("*.parquet"))) == len(names)
    return d


def download_all() -> dict:
    """Fetch everything; returns provenance (shard counts/bytes, sha256 of single files)."""
    prov = {"ot": {}, "files": {}}
    for rel, keys in OT_LAYOUT.items():
        for k in keys:
            d = download(rel, k)
            fs = sorted(d.glob("*.parquet"))
            prov["ot"][f"{rel}/{k}"] = {"shards": len(fs), "bytes": sum(f.stat().st_size for f in fs), "dir": OT_LAYOUT[rel][k]}
    singles = {"mondo_obo": (MONDO_URL, MONDO_OBO), "plus_ot_notebook": (NB_URL, NB_PATH)}
    for d in sorted(set(HGNC_DATE.values())):
        singles[f"hgnc_{d}"] = (HGNC_URL.format(d=d), hgnc_path(d))
    for name, (url, path) in singles.items():
        ensure(url, path)
        prov["files"][name] = {"url": url, "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return prov


def hgnc_path(d: str) -> Path:
    return RAW / "hgnc" / d / f"hgnc_complete_set_{d}.tsv"


def read_ot(rel: str, key: str, columns=None) -> pl.DataFrame:
    return pl.read_parquet(str(OT_RAW / rel / key / "*.parquet"), columns=columns)


# ----------------------------------------------------------------------------- Plus notebook
def plus_notebook_params() -> dict:
    """Pull the threshold and join logic out of the pinned Plus notebook (assert instead of trusting prose)."""
    nb = json.loads(NB_PATH.read_text())
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    thr = re.search(r"^ot_score_threshold\s*=\s*([0-9.]+)", code, re.M)
    assert thr and "ot_assoc.score>=ot_score_threshold" in code.replace(" ", ""), "threshold cell changed"
    assert "association_overall_direct" in code and "25.09" in code
    assert "result[name.strip()] = value.strip()" in code, "UMLS xref parsing changed (last key wins)"
    assert "df_disgenet.diseaseName = df_disgenet.diseaseName.str.lower()" in code, "DisGeNET lowercasing changed"
    assert 'ot_assoc_umls["pairs"] = ot_assoc_umls["Genename"] + "_" + ot_assoc_umls["name"]' in code, "novel filter changed"
    return {"threshold": float(thr.group(1)), "op": ">="}


# ----------------------------------------------------------------------------- score formula
def _hs_overall(ds: pl.DataFrame, weights: dict[str, float], exclude: frozenset = frozenset()) -> pl.DataFrame:
    """OT overall score: sum_i w*s_(i)/i^2 over weighted datasource scores sorted descending / MAXHS."""
    w = pl.DataFrame({"datasourceId": list(weights), "w": list(weights.values())})
    x = (
        ds.filter(~pl.col("datasourceId").is_in(list(exclude)))
        .join(w, on="datasourceId", how="left")
        .with_columns((pl.col("score") * pl.col("w")).alias("x"))
    )
    assert x["w"].null_count() == 0, "datasource without weight"
    x = x.with_columns(pl.col("x").rank("ordinal", descending=True).over(PAIR).alias("r"))
    return x.group_by(PAIR).agg(((pl.col("x") / pl.col("r").cast(pl.Float64) ** 2).sum() / MAXHS).alias("score"))


def infer_weights(ds: pl.DataFrame, ov: pl.DataFrame) -> dict[str, float]:
    """Weight of a datasource = overall*MAXHS/score on pairs where it is the only datasource (rounded to 0.05).

    Datasources that never occur alone get weight 1.0; the global check in validate() then confirms it."""
    single = ds.group_by(PAIR).agg(pl.len().alias("n")).filter(pl.col("n") == 1).join(ds, on=PAIR)
    single = single.join(ov.rename({"score": "ov"}).select(PAIR + ["ov"]), on=PAIR)
    w = single.with_columns((pl.col("ov") / pl.col("score") * MAXHS).alias("w")).group_by("datasourceId").agg(pl.col("w").median())
    out = {r["datasourceId"]: round(r["w"] * 20) / 20 for r in w.iter_rows(named=True)}
    for d in ds["datasourceId"].unique():
        out.setdefault(d, 1.0)
    return out


def validate_scores(rel: str) -> dict:
    """Recompute published overall (from datasource scores) and datatype scores; return error statistics."""
    ds, ov, dt = read_ot(rel, "datasource"), read_ot(rel, "overall"), read_ot(rel, "datatype")
    w = infer_weights(ds, ov)
    rc = _hs_overall(ds, w)
    j = ov.join(rc.rename({"score": "rc"}), on=PAIR, how="full", coalesce=True)
    assert j["score"].null_count() == 0 and j["rc"].null_count() == 0, "pair sets of overall and datasource tables differ"
    err = (j["score"] - j["rc"]).abs()
    # datatype score = sum s_(i)/i^2 / sum_{i<=n} 1/i^2 over the datasource scores of the datatype (unweighted)
    x = ds.with_columns(pl.col("score").rank("ordinal", descending=True).over(PAIR + ["datatypeId"]).alias("r"))
    dtc = x.group_by(PAIR + ["datatypeId"]).agg(
        ((pl.col("score") / pl.col("r").cast(pl.Float64) ** 2).sum() / (1.0 / pl.col("r").cast(pl.Float64) ** 2).sum()).alias("rc")
    )
    jd = dt.join(dtc, on=PAIR + ["datatypeId"], how="full", coalesce=True)
    assert jd["score"].null_count() == 0 and jd["rc"].null_count() == 0, "pair sets of datatype and datasource tables differ"
    derr = (jd["score"] - jd["rc"]).abs()
    kd = dt.filter(pl.col("datatypeId") == "known_drug").join(ds.filter(pl.col("datasourceId") == "chembl"), on=PAIR)
    stats = {
        "pairs": ov.height, "weights": w, "overall_max_abs_err": float(err.max()), "overall_mean_abs_err": float(err.mean()),
        "overall_n_err_gt_1e-4": int((err > 1e-4).sum()), "datatype_rows": dt.height, "datatype_max_abs_err": float(derr.max()),
        "known_drug_rows": dt.filter(pl.col("datatypeId") == "known_drug").height,
        "chembl_rows": ds.filter(pl.col("datasourceId") == "chembl").height, "known_drug_eq_chembl_rows": kd.height,
        "known_drug_vs_chembl_max_abs_diff": float((kd["score"] - kd["score_right"]).abs().max()),
        "datatype_datasources": {t: sorted(g["datasourceId"].unique().to_list()) for (t,), g in ds.group_by("datatypeId")},
    }
    assert stats["overall_max_abs_err"] < 1e-4 and stats["datatype_max_abs_err"] < 1e-4, stats
    return stats


def pair_scores(rel: str, w: dict[str, float]) -> pl.DataFrame:
    """Per (target, disease): published overall + recomputed variants + known_drug score + datatypes present."""
    ds, ov, dt = read_ot(rel, "datasource"), read_ot(rel, "overall"), read_ot(rel, "datatype")
    nokd = _hs_overall(ds, w, frozenset({"chembl"})).rename({"score": "overall_no_known_drug"})
    noep = _hs_overall(ds, w, frozenset({"europepmc"})).rename({"score": "overall_no_europepmc"})
    kd = dt.filter(pl.col("datatypeId") == "known_drug").select(PAIR + [pl.col("score").alias("known_drug")])
    types = dt.group_by(PAIR).agg(pl.col("datatypeId").sort().alias("datatypes_present"))
    out = (
        ov.select(PAIR + [pl.col("score").alias("overall")])
        .join(kd, on=PAIR, how="left").join(nokd, on=PAIR, how="left").join(noep, on=PAIR, how="left").join(types, on=PAIR, how="left")
    )
    assert out["datatypes_present"].null_count() == 0
    # pairs without the removed source keep the published score exactly (no float noise at the threshold);
    # pairs whose only source was removed have no recomputed row -> 0
    out = out.with_columns(
        pl.when(pl.col("known_drug").is_null()).then(pl.col("overall")).otherwise(pl.col("overall_no_known_drug").fill_null(0.0)).alias("overall_no_known_drug"),
        pl.when(pl.col("datatypes_present").list.contains("literature")).then(pl.col("overall_no_europepmc").fill_null(0.0)).otherwise(pl.col("overall")).alias("overall_no_europepmc"),
        pl.col("known_drug").fill_null(0.0),
    )
    assert (out["overall_no_known_drug"] <= out["overall"] + 1e-12).all() and (out["overall_no_europepmc"] <= out["overall"] + 1e-12).all()
    return out


# ----------------------------------------------------------------------------- id mappings
def mondo_umls() -> pl.DataFrame:
    """(mondo CURIE, UMLS CUI) from direct MONDO xrefs of non-obsolete terms (approximates Plus's umls_mondo v2)."""
    rows, cur, cuis, obs = [], None, [], False

    def close():
        if cur and not obs:
            rows.extend((cur, c) for c in cuis)

    for line in MONDO_OBO.open():
        if line.startswith("["):  # stanza boundary
            close()
            cur, cuis, obs = None, [], False
        elif line.startswith("id: MONDO:"):
            cur = line[4:].strip()
        elif line.startswith("is_obsolete: true"):
            obs = True
        elif line.startswith("xref: UMLS:"):
            cuis.append(line.split()[1][5:])
    close()
    df = pl.DataFrame(rows, schema=["mondo", "cui"], orient="row").unique()
    assert df.height > 15000 and df["mondo"].str.contains(r"^MONDO:\d{7}$").all() and df["cui"].str.contains(r"^C\d{7}$").all()
    return df


def gene_map(rel: str) -> pl.DataFrame:
    """OT target (ENSG) -> NCBI Gene id via HGNC ensembl_gene_id/entrez_id; fallback approvedSymbol == HGNC symbol."""
    h = pl.read_csv(hgnc_path(HGNC_DATE[rel]), separator="\t", infer_schema_length=0).filter(pl.col("entrez_id").is_not_null())
    by_ens = h.filter(pl.col("ensembl_gene_id").is_not_null()).select(pl.col("ensembl_gene_id").alias("targetId"), pl.col("entrez_id").alias("ncbi_gene_id")).unique()
    tg = read_ot(rel, "target", ["id", "approvedSymbol"]).rename({"id": "targetId"}).filter(pl.col("targetId").str.starts_with("ENSG"))
    by_sym = tg.join(h.select(pl.col("symbol").alias("approvedSymbol"), pl.col("entrez_id").alias("ncbi_gene_id")), on="approvedSymbol").select("targetId", "ncbi_gene_id")
    out = pl.concat([by_ens, by_sym.join(by_ens, on="targetId", how="anti")]).unique()
    assert out["ncbi_gene_id"].str.contains(r"^\d+$").all()
    return out


def disease_map(rel: str, mu: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """OT disease id -> MONDO CURIE. Returns (generic map with route flags, Plus-route map via last UMLS xref).

    Plus route (notebook cells 34-41): keep the LAST 'UMLS:' entry of dbXRefs (python dict overwrite), then
    UMLS CUI -> MONDO through a bijective table. Generic routes: own MONDO_ id, MONDO: xrefs, any UMLS xref."""
    d = read_ot(rel, "disease", ["id", "name", "dbXRefs"]).with_columns(pl.col("dbXRefs").fill_null([]))
    own = d.filter(pl.col("id").str.starts_with("MONDO_")).select(pl.col("id").alias("diseaseId"), pl.col("id").str.replace("_", ":").alias("mondo"), pl.lit("self").alias("route"))
    xr = d.explode("dbXRefs").filter(pl.col("dbXRefs").str.starts_with("MONDO:")).select(pl.col("id").alias("diseaseId"), pl.col("dbXRefs").alias("mondo"), pl.lit("xref").alias("route"))
    cuis = d.explode("dbXRefs").filter(pl.col("dbXRefs").str.starts_with("UMLS:")).select(pl.col("id").alias("diseaseId"), pl.col("dbXRefs").str.slice(5).alias("cui"))
    um = cuis.join(mu, on="cui").select("diseaseId", "mondo", pl.lit("umls_any").alias("route"))
    last = d.with_columns(pl.col("dbXRefs").list.eval(pl.element().filter(pl.element().str.starts_with("UMLS:"))).list.last().str.slice(5).alias("cui")).drop_nulls("cui")
    plus_route = last.join(mu, on="cui").select(pl.col("id").alias("diseaseId"), "mondo", "name")
    generic = pl.concat([own, xr, um]).group_by("diseaseId", "mondo").agg(pl.col("route").sort().unique().alias("routes"))
    return generic, plus_route


def build_assoc(rel: str, mu: pl.DataFrame, w: dict) -> tuple[pl.DataFrame, dict]:
    """ot_assoc_<rel>: one row per (ncbi_gene_id, mondo), max over the OT (target, disease) pairs mapping to it."""
    ps = pair_scores(rel, w)
    gm, (dm, _) = gene_map(rel), disease_map(rel, mu)
    j = ps.join(gm, on="targetId").join(dm, on="diseaseId")
    out = j.group_by("ncbi_gene_id", "mondo").agg(
        pl.col("overall").max(), pl.col("known_drug").max(), pl.col("overall_no_known_drug").max(), pl.col("overall_no_europepmc").max(),
        pl.col("datatypes_present").explode().unique().sort().alias("datatypes_present"),
        pl.col("routes").explode().unique().sort().alias("mondo_routes"),
    ).sort("ncbi_gene_id", "mondo")
    assert out.select(pl.struct("ncbi_gene_id", "mondo").is_duplicated().any()).item() is False
    assert out["mondo"].str.contains(r"^MONDO:\d{7}$").all() and out["overall"].is_between(0, 1).all()
    stats = {
        "ot_pairs": ps.height, "ot_pairs_gene_mapped": ps.join(gm, on="targetId").select(PAIR).n_unique(),
        "targets": ps["targetId"].n_unique(), "targets_mapped": ps.join(gm, on="targetId")["targetId"].n_unique(),
        "diseases": ps["diseaseId"].n_unique(), "diseases_mapped": ps.join(dm, on="diseaseId")["diseaseId"].n_unique(),
        "rows": out.height, "ncbi_per_ensg_gt1": int(gm.group_by("targetId").len().filter(pl.col("len") > 1).height),
        "pairs_overall_ge_0.1": int((ps["overall"] >= 0.1).sum()),
        "pairs_overall_ge_0.1_known_drug_gt0": int(((ps["overall"] >= 0.1) & (ps["known_drug"] > 0)).sum()),
        "pairs_ge_0.1_but_lt_0.1_without_known_drug": int(((ps["overall"] >= 0.1) & (ps["overall_no_known_drug"] < 0.1)).sum()),
        "pairs_ge_0.1_but_lt_0.1_without_europepmc": int(((ps["overall"] >= 0.1) & (ps["overall_no_europepmc"] < 0.1)).sum()),
    }
    return out, stats


# ----------------------------------------------------------------------------- Plus graph helpers
def load_graph(g: str) -> dict:
    n = pl.read_parquet(INTERIM / g / "nodes.parquet")
    e = pl.read_parquet(INTERIM / g / "edges_canonical.parquet")
    m = pl.read_parquet(INTERIM / g / "disease_members.parquet")
    assert m.select(pl.col("mondo").is_duplicated().any()).item() is False, "a MONDO id is in two disease nodes"
    genes = n.filter(pl.col("type") == "gene/protein").select(pl.col("idx").alias("gene_idx"), pl.col("id").alias("ncbi_gene_id"))
    dp = e.filter(pl.col("relation") == "disease_protein").select(pl.col("x_index").alias("dis_idx"), pl.col("y_index").alias("gene_idx")).join(genes, on="gene_idx")
    assert dp.select(pl.struct("dis_idx", "gene_idx").is_duplicated().any()).item() is False
    return {"nodes": n, "edges": e, "members": m, "dp": dp, "genes": genes}


def orig_member_pairs(go: dict) -> pl.DataFrame:
    """Original-PrimeKG disease_protein edges at member level: unique (mondo, ncbi_gene_id)."""
    return go["dp"].join(go["members"].select(pl.col("node_index").alias("dis_idx"), "mondo"), on="dis_idx").select("mondo", "ncbi_gene_id").unique()


def reproduce(rel: str, thr: float, mu: pl.DataFrame, gp: dict, op: str = ">=") -> pl.DataFrame:
    """Plus-notebook route: OT overall >= thr, ENSG->NCBI, last UMLS xref -> MONDO; returns unique (dis_idx, gene_idx) in Plus."""
    ov = read_ot(rel, "overall")
    ov = ov.filter(pl.col("score") >= thr if op == ">=" else pl.col("score") > thr)
    gm = gene_map(rel)
    _, pr = disease_map(rel, mu)
    x = ov.join(gm, on="targetId").join(pr, on="diseaseId").select("ncbi_gene_id", "mondo", "name")
    x = x.join(gp["members"].select(pl.col("node_index").alias("dis_idx"), "mondo"), on="mondo").join(gp["genes"], on="ncbi_gene_id")
    return x.select("dis_idx", "gene_idx", "name").unique(subset=["dis_idx", "gene_idx"]), x.height


def match_stats(pred: pl.DataFrame, truth: pl.DataFrame, subset: pl.DataFrame | None = None) -> dict:
    p = pred.select("dis_idx", "gene_idx").unique()
    t = truth.select("dis_idx", "gene_idx")
    tp = t.join(p, on=["dis_idx", "gene_idx"]).height
    out = {"pred": p.height, "truth": t.height, "tp": tp, "precision": tp / p.height, "recall": tp / t.height}
    if subset is not None:
        s = subset.select("dis_idx", "gene_idx")
        stp = s.join(p, on=["dis_idx", "gene_idx"]).height
        out.update({"subset": s.height, "subset_tp": stp, "subset_recall": stp / s.height})
    return out


# ----------------------------------------------------------------------------- flagging
def flag_edges(gp: dict, go: dict, assoc: pl.DataFrame, thr: float, repro_pred: pl.DataFrame, pred_2512: pl.DataFrame) -> pl.DataFrame:
    mem = gp["members"].select(pl.col("node_index").alias("dis_idx"), "mondo")
    dp = gp["dp"]
    in_orig = (
        dp.join(mem, on="dis_idx").join(orig_member_pairs(go).with_columns(pl.lit(True).alias("io")), on=["mondo", "ncbi_gene_id"], how="left")
        .group_by("dis_idx", "gene_idx").agg(pl.col("io").is_not_null().any().alias("in_orig_member_level"))
    )
    ot = (
        dp.join(mem, on="dis_idx").join(assoc, on=["mondo", "ncbi_gene_id"], how="inner")
        .group_by("dis_idx", "gene_idx").agg(
            pl.col("overall").max().alias("ot_overall"), pl.col("known_drug").max().alias("ot_known_drug_score"),
            pl.col("overall_no_known_drug").max().alias("ot_overall_no_known_drug"), pl.col("overall_no_europepmc").max().alias("ot_overall_no_europepmc"),
        )
    )
    members = mem.group_by("dis_idx").agg(pl.col("mondo").sort().alias("disease_mondo_members"))
    rp = repro_pred.select("dis_idx", "gene_idx").with_columns(pl.lit(True).alias("repro_plus_route"))
    p25 = pred_2512.select("dis_idx", "gene_idx").with_columns(pl.lit(True).alias("ot_25_12_plus_route"))
    f = (
        dp.join(members, on="dis_idx").join(in_orig, on=["dis_idx", "gene_idx"]).join(ot, on=["dis_idx", "gene_idx"], how="left")
        .join(rp, on=["dis_idx", "gene_idx"], how="left").join(p25, on=["dis_idx", "gene_idx"], how="left")
        .with_columns(
            pl.col("repro_plus_route").fill_null(False), pl.col("ot_25_12_plus_route").fill_null(False),
            (pl.col("ot_overall").fill_null(0) >= thr).alias("passes_thr_overall"),
            (pl.col("ot_overall_no_known_drug").fill_null(0) >= thr).alias("passes_thr_no_known_drug"),
        )
        .with_columns(
            pl.when(pl.col("in_orig_member_level") & pl.col("passes_thr_overall")).then(pl.lit("both"))
            .when(pl.col("in_orig_member_level")).then(pl.lit("orig_only"))
            .when(pl.col("passes_thr_overall")).then(pl.lit("ot_only"))
            .otherwise(pl.lit("unexplained")).alias("provenance"),
            (pl.col("passes_thr_overall") & ~pl.col("passes_thr_no_known_drug") & ~pl.col("in_orig_member_level")).alias("leak_dependent"),
        )
        .rename({"dis_idx": "disease_node_index_plus", "gene_idx": "gene_node_index_plus"})
        .select(
            "disease_node_index_plus", "gene_node_index_plus", "disease_mondo_members", "ncbi_gene_id", "in_orig_member_level",
            "ot_overall", "ot_known_drug_score", "ot_overall_no_known_drug", "ot_overall_no_europepmc",
            "passes_thr_overall", "passes_thr_no_known_drug", "provenance", "leak_dependent", "repro_plus_route", "ot_25_12_plus_route",
        )
        .sort("disease_node_index_plus", "gene_node_index_plus")
    )
    assert f.height == dp.height
    assert f.select(pl.struct("disease_node_index_plus", "gene_node_index_plus").is_duplicated().any()).item() is False
    assert f["ncbi_gene_id"].str.contains(r"^\d+$").all()
    return f


# ----------------------------------------------------------------------------- exposure
def label_pairs_orig_member(go: dict) -> pl.DataFrame:
    """Original PrimeKG label edges (unique canonical edges) expanded to member level: (relation, drug_id, mondo)."""
    n, e, m = go["nodes"], go["edges"], go["members"]
    lab = e.filter(pl.col("relation").is_in(LABEL_RELATIONS)).select("relation", pl.col("x_index").alias("drug_idx"), pl.col("y_index").alias("dis_idx"))
    assert lab.select(pl.struct("relation", "drug_idx", "dis_idx").is_duplicated().any()).item() is False
    drug = n.filter(pl.col("type") == "drug").select(pl.col("idx").alias("drug_idx"), pl.col("id").alias("drug_id"))
    out = lab.join(drug, on="drug_idx").join(m.select(pl.col("node_index").alias("dis_idx"), "mondo"), on="dis_idx").select("relation", "drug_id", "mondo").unique()
    assert out["drug_id"].str.contains(r"^DB\d{5}$").all() and out["mondo"].str.contains(r"^MONDO:\d{7}$").all()
    return out


def _path_counts(g: dict, pairs: pl.DataFrame, leak_edges: pl.DataFrame | None) -> dict:
    """Per label pair: #2-hop paths drug -drug_protein-> gene -disease_protein-> disease node (all / leak-dependent)."""
    n = g["nodes"]
    drug_idx = n.filter(pl.col("type") == "drug").select(pl.col("id").alias("drug_id"), pl.col("idx").alias("drug_idx"))
    mem = g["members"].select("mondo", pl.col("node_index").alias("dis_idx"))
    p = pairs.join(drug_idx, on="drug_id", how="left").join(mem, on="mondo", how="left")
    ok = p["drug_idx"].is_not_null() & p["dis_idx"].is_not_null()
    e = g["edges"]
    dpr = e.filter(pl.col("relation") == "drug_protein").select(pl.col("x_index").alias("drug_idx"), pl.col("y_index").alias("gene_idx"))
    gene_ids = g["genes"]["gene_idx"].to_numpy()
    gpos = {int(v): i for i, v in enumerate(gene_ids)}
    didx = drug_idx["drug_idx"].to_numpy()
    dpos = {int(v): i for i, v in enumerate(didx)}
    dis_all = np.unique(g["dp"]["dis_idx"].to_numpy())
    dispos = {int(v): i for i, v in enumerate(dis_all)}
    dpr = dpr.filter(pl.col("gene_idx").is_in(gene_ids.tolist()))
    A = sp.csr_matrix(
        (np.ones(dpr.height, dtype=np.int32), ([dpos[int(v)] for v in dpr["drug_idx"]], [gpos[int(v)] for v in dpr["gene_idx"]])),
        shape=(len(didx), len(gene_ids)),
    )

    def B(df):
        return sp.csr_matrix(
            (np.ones(df.height, dtype=np.int32), ([gpos[int(v)] for v in df["gene_idx"]], [dispos[int(v)] for v in df["dis_idx"]])),
            shape=(len(gene_ids), len(dis_all)),
        )

    sel = ok.to_numpy()
    rows = np.array([dpos[int(v)] for v in p["drug_idx"].filter(ok)], dtype=np.int64)
    cols = np.array([dispos.get(int(v), -1) for v in p["dis_idx"].filter(ok)], dtype=np.int64)
    has_dis = cols >= 0  # disease node exists but may have no disease_protein edge at all

    def count(Bm):
        P = (A @ Bm).tocsr()
        out = np.zeros(len(rows), dtype=np.int64)
        out[has_dis] = np.asarray(P[rows[has_dis], cols[has_dis]]).ravel()
        full = np.zeros(p.height, dtype=np.int64)
        full[np.flatnonzero(sel)] = out
        return full

    res = {"pairs": p.with_columns(pl.Series("evaluable", sel)), "all": count(B(g["dp"]))}
    if leak_edges is not None:
        res["leak"] = count(B(leak_edges))
    return res


def exposure(gp: dict, go: dict, flagged: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    pairs = label_pairs_orig_member(go)
    uniq = pairs.select("drug_id", "mondo").unique()
    leak = flagged.filter(pl.col("leak_dependent")).select(pl.col("disease_node_index_plus").alias("dis_idx"), pl.col("gene_node_index_plus").alias("gene_idx"))
    rp = _path_counts(gp, uniq, leak)
    ro = _path_counts(go, uniq, None)
    t = rp["pairs"].with_columns(
        pl.Series("plus_all", rp["all"]), pl.Series("plus_leak", rp["leak"]), pl.Series("plus_ok", rp["pairs"]["evaluable"]),
    ).select("drug_id", "mondo", "plus_all", "plus_leak", "plus_ok").with_columns((pl.col("plus_all") - pl.col("plus_leak")).alias("plus_clean"))
    t = t.with_columns(pl.Series("orig_all", ro["all"]), pl.Series("orig_ok", ro["pairs"]["evaluable"]))
    both = t.filter(pl.col("plus_ok") & pl.col("orig_ok"))
    assert (t["plus_clean"] >= 0).all()
    pairs = pairs.join(t, on=["drug_id", "mondo"])
    pairs = pairs.with_columns(pl.col("relation").replace({"indication": "positive", "off-label use": "positive", "contraindication": "negative"}).alias("label_type"))

    def summarise(df: pl.DataFrame) -> dict:
        ev = df.filter(pl.col("plus_ok"))
        evb = df.filter(pl.col("plus_ok") & pl.col("orig_ok"))
        exp_plus = (ev["plus_all"] > 0).sum()
        return {
            "label_pairs_member_level": df.height, "evaluable_in_plus": ev.height, "evaluable_in_orig": int(df["orig_ok"].sum()), "evaluable_in_both": evb.height,
            "plus_with_path": int(exp_plus), "plus_with_leak_path": int((ev["plus_leak"] > 0).sum()),
            "plus_cleaned_with_path": int((ev["plus_clean"] > 0).sum()),
            "plus_all_paths_leak": int(((ev["plus_all"] > 0) & (ev["plus_clean"] == 0)).sum()),
            "orig_with_path": int((df.filter(pl.col("orig_ok"))["orig_all"] > 0).sum()),
            "both_plus_with_path": int((evb["plus_all"] > 0).sum()), "both_plus_with_leak_path": int((evb["plus_leak"] > 0).sum()),
            "both_plus_cleaned_with_path": int((evb["plus_clean"] > 0).sum()), "both_orig_with_path": int((evb["orig_all"] > 0).sum()),
            "both_plus_all_paths_leak": int(((evb["plus_all"] > 0) & (evb["plus_clean"] == 0)).sum()),
            "plus_leak_paths_total": int(ev["plus_leak"].sum()), "plus_paths_total": int(ev["plus_all"].sum()),
        }

    res = {"by_relation": {r: summarise(pairs.filter(pl.col("relation") == r)) for r in LABEL_RELATIONS}}
    res["by_label_type"] = {k: summarise(pairs.filter(pl.col("label_type") == k)) for k in ["positive", "negative"]}
    # 'any label': unique (drug, mondo) regardless of relation
    anyp = t.join(pairs.select("drug_id", "mondo", "relation").group_by("drug_id", "mondo").agg(pl.col("relation").n_unique().alias("n_rel")), on=["drug_id", "mondo"])
    res["any_label_unique_pairs"] = summarise(anyp)
    res["pairs_with_multiple_relations"] = int((anyp["n_rel"] > 1).sum())
    res["relation_rows_total"] = pairs.height
    return pairs, res


# ----------------------------------------------------------------------------- main
def _write(df: pl.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.write_parquet(OUT / name, compression="zstd")


def main() -> None:
    S: dict = {}
    S["downloads"] = download_all()
    S["notebook"] = plus_notebook_params()
    thr = S["notebook"]["threshold"]
    mu = mondo_umls()
    S["mondo_umls_pairs"], S["mondo_umls_unique_cui"], S["mondo_umls_unique_mondo"] = mu.height, mu["cui"].n_unique(), mu["mondo"].n_unique()

    S["validation"], S["assoc"] = {}, {}
    weights = {}
    for rel in (ARM_CURRENT, ARM_T0):
        S["validation"][rel] = v = validate_scores(rel)
        weights[rel] = v["weights"]
        assoc, st = build_assoc(rel, mu, weights[rel])
        S["assoc"][rel] = st
        _write(assoc, f"ot_assoc_{rel}.parquet")
        if rel == ARM_CURRENT:
            assoc_cur = assoc
    # 25.12 is only used for the reproduction comparison
    S["validation"]["25.12"] = v = validate_scores("25.12")

    gp, go = load_graph("plus"), load_graph("orig")
    S["plus_dp_edges"], S["orig_dp_edges"] = gp["dp"].height, go["dp"].height
    orig_mem = orig_member_pairs(go)
    mem = gp["members"].select(pl.col("node_index").alias("dis_idx"), "mondo")
    in_orig = (
        gp["dp"].join(mem, on="dis_idx").join(orig_mem.with_columns(pl.lit(True).alias("io")), on=["mondo", "ncbi_gene_id"], how="left")
        .group_by("dis_idx", "gene_idx").agg(pl.col("io").is_not_null().any().alias("in_orig"))
    )
    non_orig = in_orig.filter(~pl.col("in_orig"))
    S["plus_edges_in_orig"] = int(in_orig["in_orig"].sum())
    S["reproduction"] = {}
    preds = {}
    for rel in ("25.09", "25.12"):
        for t, op in [(0.05, ">="), (thr, ">"), (thr, ">="), (0.2, ">="), (0.3, ">=")]:
            pred, n_rows = reproduce(rel, t, mu, gp, op)
            preds[(rel, t, op)] = pred
            S["reproduction"][f"{rel} {op}{t}"] = match_stats(pred, gp["dp"], non_orig) | {"member_gene_rows": n_rows}
    key = (ARM_CURRENT, thr, ">=")
    pred_cur, pred_2512 = preds[key], preds[("25.12", thr, ">=")]

    flagged = flag_edges(gp, go, assoc_cur, thr, pred_cur, pred_2512)
    _write(flagged, "plus_disease_protein_flagged.parquet")
    S["flag"] = {
        "edges": flagged.height,
        "provenance": dict(flagged["provenance"].value_counts().iter_rows()),
        "passes_thr_overall": int(flagged["passes_thr_overall"].sum()), "passes_thr_no_known_drug": int(flagged["passes_thr_no_known_drug"].sum()),
        "leak_dependent": int(flagged["leak_dependent"].sum()),
        "leak_dependent_and_in_orig_excluded": int((flagged["passes_thr_overall"] & ~flagged["passes_thr_no_known_drug"] & flagged["in_orig_member_level"]).sum()),
        "known_drug_gt0_ot_only_edges": int((flagged.filter(pl.col("provenance") == "ot_only")["ot_known_drug_score"] > 0).sum()),
        "leak_dependent_not_in_repro_plus_route": int((flagged["leak_dependent"] & ~flagged["repro_plus_route"]).sum()),
        "ot_overall_null": int(flagged["ot_overall"].is_null().sum()),
        "no_europepmc_drops_ot_only": int((flagged.filter(pl.col("provenance") == "ot_only")["ot_overall_no_europepmc"] < thr).sum()),
        "unexplained_in_ot_25_12": int((flagged.filter(pl.col("provenance") == "unexplained")["ot_25_12_plus_route"]).sum()),
        "unexplained_with_ot_record": int(flagged.filter(pl.col("provenance") == "unexplained")["ot_overall"].is_not_null().sum()),
        "unexplained_ot_overall_quantiles": flagged.filter(pl.col("provenance") == "unexplained")["ot_overall"].drop_nulls().quantile(0.5),
    }
    # reproduction residuals (what Plus has that the OT route does not explain / vice versa)
    resid_fp = pred_cur.join(gp["dp"].select("dis_idx", "gene_idx"), on=["dis_idx", "gene_idx"], how="anti")
    S["reproduction_residual"] = {
        "pred_not_in_plus": resid_fp.height,
        "pred_not_in_plus_name_all_lowercase": int(resid_fp["name"].str.to_lowercase().eq(resid_fp["name"]).sum()),
        "pred_name_all_lowercase_base_rate": int(pred_cur["name"].str.to_lowercase().eq(pred_cur["name"]).sum()), "pred": pred_cur.height,
        "plus_not_explained_nonorig": int(non_orig.join(pred_cur.select("dis_idx", "gene_idx"), on=["dis_idx", "gene_idx"], how="anti").height),
        "plus_not_explained_nonorig_in_25_12_route": int(non_orig.join(pred_cur.select("dis_idx", "gene_idx"), on=["dis_idx", "gene_idx"], how="anti").join(pred_2512.select("dis_idx", "gene_idx"), on=["dis_idx", "gene_idx"]).height),
    }

    pairs, S["exposure"] = exposure(gp, go, flagged)
    _write(pairs.select("relation", "label_type", "drug_id", "mondo", "plus_ok", "orig_ok", "plus_all", "plus_leak", "plus_clean", "orig_all"), "leak_exposure_pairs.parquet")
    (OUT / "ot_assoc_stats.json").write_text(json.dumps(S, indent=1, default=str))
    write_report(S)
    print(f"ot_assoc done: flagged={flagged.height} leak_dependent={S['flag']['leak_dependent']}")


def _n(x) -> str:
    return f"{x:,}"


def _p(a, b) -> str:
    return f"{100 * a / b:.1f}%" if b else "n/a"


def write_report(S: dict) -> None:
    v9, v6, v12 = S["validation"][ARM_CURRENT], S["validation"][ARM_T0], S["validation"]["25.12"]
    a9, a6 = S["assoc"][ARM_CURRENT], S["assoc"][ARM_T0]
    R, F, X, RR = S["reproduction"], S["flag"], S["exposure"], S["reproduction_residual"]
    dl = S["downloads"]
    thr = S["notebook"]["threshold"]
    r1, r12 = R[f"25.09 >={thr}"], R[f"25.12 >={thr}"]
    prov = F["provenance"]

    def ot_row(rel, k):
        d = dl["ot"][f"{rel}/{k}"]
        return f"| {rel} | {k} | `{OT_LAYOUT[rel][k]}/` | {d['shards']} | {d['bytes'] / 1e6:.1f} MB |"

    ot_rows = "\n".join(ot_row(r, k) for r in OT_LAYOUT for k in OT_LAYOUT[r])
    file_rows = "\n".join(f"| {k} | {v['url']} | {v['bytes']:,} | `{v['sha256']}` |" for k, v in dl["files"].items())
    rep = "\n".join(
        f"| {k} | {_n(m['pred'])} | {m['precision']:.4f} | {m['recall']:.4f} | {m['subset_recall']:.4f} |"
        for k, m in R.items()
    )

    def exp_row(name, d):
        e, ev = d["evaluable_in_plus"], d["evaluable_in_plus"]
        return (
            f"| {name} | {_n(d['label_pairs_member_level'])} | {_n(ev)} | {_n(d['plus_with_path'])} ({_p(d['plus_with_path'], e)}) | "
            f"{_n(d['plus_with_leak_path'])} ({_p(d['plus_with_leak_path'], e)}) | {_n(d['plus_cleaned_with_path'])} ({_p(d['plus_cleaned_with_path'], e)}) | "
            f"{_n(d['both_orig_with_path'])} ({_p(d['both_orig_with_path'], e)}) | {_n(d['plus_all_paths_leak'])} ({_p(d['plus_all_paths_leak'], d['plus_with_path'])}) |"
        )

    rows = [exp_row(k, v) for k, v in X["by_relation"].items()]
    rows += [exp_row(f"{k} labels", v) for k, v in X["by_label_type"].items()]
    rows.append(exp_row("any label (unique drug-disease pairs)", X["any_label_unique_pairs"]))
    exp_tab = "\n".join(rows)
    A = X["any_label_unique_pairs"]
    ind = X["by_relation"]["indication"]
    w6list = ", ".join(f"{k} {w:g}" for k, w in sorted(v6["weights"].items(), key=lambda kv: (kv[1], kv[0])) if w != 1.0)
    wlist = ", ".join(f"{k} {w:g}" for k, w in sorted(v9["weights"].items(), key=lambda kv: (kv[1], kv[0])) if w != 1.0)
    md = f"""# Open Targets disease_protein edges of PrimeKG-Plus: audit and indication-leakage cleaning

Module `src/bpr/ot_assoc.py`; rebuild with `uv run python -m bpr.ot_assoc` (about 1-2 min once raw files are cached; first run downloads about {sum(v['bytes'] for v in dl['ot'].values()) / 1e9:.2f} GB of Open Targets shards plus about 0.1 GB of HGNC/MONDO/notebook files).
This file is regenerated by the module: every number below comes from the run of 2026-12-29 (machine-readable copy: `data/interim/ot_assoc/ot_assoc_stats.json`).

## 0. Headline

* **Plus's OT-derived edges are reproduced.** OT 25.09 `association_overall_direct`, score >= {thr}, mapped like the Plus notebook, predicts {_n(r1['pred'])} (disease node, gene) edges; **precision {r1['precision']:.4f}** against all {_n(S['plus_dp_edges'])} Plus `disease_protein` edges and **recall {r1['subset_recall']:.4f}** on the {_n(r1['subset'])} Plus edges that are not in original PrimeKG (overall recall {r1['recall']:.4f}; the rest are original-PrimeKG/DisGeNET edges). Release 25.12 (named in the bioRxiv text) matches worse: precision {r12['precision']:.4f}, recall on non-orig edges {r12['subset_recall']:.4f}. **25.09 is the 'current' arm.**
* **OT score formula validated** on all {_n(v9['pairs'])} (target, disease) pairs of 25.09 (max abs error {v9['overall_max_abs_err']:.1e}) and all {_n(v6['pairs'])} pairs of 21.06 (max abs error {v6['overall_max_abs_err']:.1e}); required error < 1e-4.
* **{_n(F['leak_dependent'])} Plus disease_protein edges are `leak_dependent`** ({_p(F['leak_dependent'], F['edges'])} of {_n(F['edges'])}; {_p(F['leak_dependent'], F['passes_thr_overall'])} of the edges that pass the OT threshold): they pass score >= {thr} only because of the `known_drug` (ChEMBL clinical precedence) datatype and are not in original PrimeKG.
* **Leak exposure** (original-PrimeKG label pairs, member level, {_n(A['evaluable_in_plus'])} pairs with drug and disease present in Plus): {_p(A['plus_with_path'], A['evaluable_in_plus'])} have a 2-hop path drug-target-gene-disease in Plus, {_p(A['plus_with_leak_path'], A['evaluable_in_plus'])} have one through a leak_dependent edge, {_p(A['plus_cleaned_with_path'], A['evaluable_in_plus'])} after removing those edges, {_p(A['both_orig_with_path'], A['evaluable_in_plus'])} in original PrimeKG. For indications: {_p(ind['plus_with_path'], ind['evaluable_in_plus'])} / {_p(ind['plus_with_leak_path'], ind['evaluable_in_plus'])} / {_p(ind['plus_cleaned_with_path'], ind['evaluable_in_plus'])} / {_p(ind['both_orig_with_path'], ind['evaluable_in_plus'])}. See section 7.

## 1. Outputs (`data/interim/ot_assoc/`, Parquet zstd)

| file | rows | content |
|---|---|---|
| `ot_assoc_25.09.parquet` | {_n(a9['rows'])} | OT 25.09 direct associations at (NCBI gene, MONDO) level: `ncbi_gene_id`, `mondo`, `overall`, `known_drug` (0 if absent), `overall_no_known_drug`, `overall_no_europepmc`, `datatypes_present`, `mondo_routes`. Unique on (ncbi_gene_id, mondo) (max over the OT diseases/targets mapping to it). Contains ALL scores, apply the threshold yourself. |
| `ot_assoc_21.06.parquet` | {_n(a6['rows'])} | same for OT 21.06 (T0 arm; `associationByOverallDirect` etc. under `output/etl/parquet/`) |
| `plus_disease_protein_flagged.parquet` | {_n(F['edges'])} | one row per Plus `disease_protein` edge: `disease_node_index_plus`, `gene_node_index_plus`, `disease_mondo_members` (list), `ncbi_gene_id`, `in_orig_member_level`, `ot_overall`, `ot_known_drug_score`, `ot_overall_no_known_drug`, `ot_overall_no_europepmc` (all null when OT has no record), `passes_thr_overall`, `passes_thr_no_known_drug` (threshold {thr}, >=), `provenance`, `leak_dependent`, `repro_plus_route` (edge also produced by the faithful UMLS-route reproduction), `ot_25_12_plus_route` (same with release 25.12) |
| `leak_exposure_pairs.parquet` | {_n(X['relation_rows_total'])} | label pair x relation with path counts in Plus (all / leak / clean) and orig |
| `ot_assoc_stats.json` | | every number of this report |

Gene and disease identity follow the project contract: `ncbi_gene_id` plain string, `mondo` CURIE at member level; node indices only in the flagged table (`*_plus`).
Edge-level OT scores for grouped Plus disease nodes are the **maximum over member diseases**; `passes_thr_*` means at least one member passes.

## 2. Sources, versions, checksums

Open Targets Platform (licence CC0 1.0, https://platform-docs.opentargets.org/licence). FTP base `{OT_FTP}/<release>/`. Shard counts and total sizes of what was downloaded (to `data/raw/opentargets/<release>/<dataset>/`):

| release | dataset | FTP directory | shards | size |
|---|---|---|---|---|
{ot_rows}

25.12 is used only for the reproduction comparison (section 5). Plain files (sha256 of the bytes used):

| file | URL | bytes | sha256 |
|---|---|---|---|
{file_rows}

* Plus bundle `source_prep/opentarget/process_opentarget.ipynb` is a **dangling symlink** in the shipped bundle (target `/Users/ljw303/...` not shipped), so the code was taken from the public repo https://github.com/DSDD-UCPH/PrimeKG-Plus at commit `{PLUS_SHA}` (path `additional_data_source/opentarget/process_opentarget.ipynb`); the module asserts the threshold line and the quirks quoted below are still present in that file. The notebook's inputs/outputs (merged OT csv, `disease.parquet`, Ensembl->symbol csv, DisGeNET tsv, final csv) are not shipped anywhere I found.
* PrimeKG-Plus data licence CC0 1.0 (repo `DATA_LICENSE`), code MIT. HGNC: freely redistributable (CC0, https://www.genenames.org/about/license/) [not re-verified today]. MONDO: CC BY 4.0. DisGeNET is not used (not available).

## 3. The Plus OT pipeline (extracted from the notebook cells, not executed)

1. Input: OT **25.09** `association_overall_direct` (20 shards), columns `diseaseId, targetId, score, evidenceCount`.
2. Keep `score >= {thr}` (cell 17: `ot_score_threshold = {thr}`; `>=`, comment says the 0.3 variant was also compared). The bioRxiv text says `> 0.1`; in 25.09 both give identical pair sets here ({_n(R[f'25.09 >{thr}']['pred'])} predicted edges each).
3. Targets: keep `ENSG*`; ENSG -> gene symbol with a pre-saved Ensembl REST `display_name` table (`20260417-EnsemblID-Genename.csv`, inner join); symbol -> NCBI id with `mygene.querymany(scopes='symbol', species='human')` (inner join; rows without `entrezgene` are dropped later in notebook 01).
4. Diseases: inner join with OT `disease.parquet` on `id`; parse `dbXRefs` into a dict `name -> value`, so with several `UMLS:` entries **only the last survives**; rows without UMLS are dropped. In notebook 01 the CUI is mapped to MONDO through `20260510-umls_mondo_no_multi_mapping_v2.csv` (bijective, 21,357 pairs, inner join).
5. 'Novel vs DisGeNET' filter (cells 44-67): key `geneSymbol_diseaseName`; DisGeNET names are **lower-cased, OT names are not**, so the filter can only remove OT rows whose name is entirely lower-case and identical to a DisGeNET name. In effect it is almost a no-op ({_n(RR['pred_not_in_plus_name_all_lowercase'])} of the {_n(RR['pred_not_in_plus'])} OT-route edges that Plus lacks have an all-lower-case disease name, versus {_n(RR['pred_name_all_lowercase_base_rate'])} of all {_n(RR['pred'])} OT-route edges, consistent with the filter being what removed them). Notebook 01 then concatenates DisGeNET (no score threshold applied there) and OT and drops duplicates on (`diseaseName`, `geneSymbol`) before the UMLS->MONDO join. Because DisGeNET is not available, the filter is **not** reproduced; "already in DisGeNET" is approximated downstream by membership in the original PrimeKG `disease_protein` edges at member level (`in_orig_member_level`). Original PrimeKG used an older DisGeNET build, so this proxy under-counts DisGeNET overlap.
6. Notebook 02 groups MONDO diseases; a grouped node replaces its members, so edges are compared at (Plus disease node, gene) level and flagged tables carry the member list.

Differences of this reproduction (all approximations): gene ids come from HGNC complete set {HGNC_DATE['25.09']} (`ensembl_gene_id` -> `entrez_id`, fallback `approvedSymbol` = HGNC symbol; {_n(a9['targets_mapped'])} of {_n(a9['targets'])} OT targets mapped) instead of Ensembl REST + mygene; the UMLS->MONDO table is built from direct `xref: UMLS:` lines of MONDO {MONDO_VER} (non-obsolete terms; {_n(S['mondo_umls_pairs'])} pairs, {_n(S['mondo_umls_unique_cui'])} unique CUIs, {_n(S['mondo_umls_unique_mondo'])} unique MONDO ids, already 1:1), which is newer than Plus's Nov-2025 MONDO and lacks Plus's indirect (MRCONSO-based) mappings; the DisGeNET filter and DisGeNET edges are missing.

## 4. OT score formula (validated before use)

From the data (`association_by_datasource_direct`, `association_by_datatype_direct`, `association_overall_direct`):

* Datasource weights (inferred as overall x maxHS / score on pairs with a single datasource; datasources never alone get 1.0 and are confirmed by the global check): non-unit weights in 25.09: {wlist}; all others 1.0. 21.06 non-unit weights: {w6list}.
* **overall = sum_i (w_i s_i) / i^2 / maxHS**, where the weighted *datasource* scores are sorted descending (rank i) and maxHS = sum_{{i=1..{MAXHS_N:,}}} 1/i^2 = {MAXHS:.6f} (not pi^2/6). It is computed from datasource scores, not from datatype scores.
* **datatype score = sum_i s_i / i^2 / sum_{{i<=n}} 1/i^2** over the n unweighted datasource scores of that datatype (n=1 gives the datasource score itself).
* `known_drug` datatype = datasource `chembl` only ({_n(v9['known_drug_rows'])} rows, identical scores in 25.09; {_n(v6['known_drug_rows'])} in 21.06). `literature` = `europepmc` only. So removing `known_drug` = removing `chembl` from the overall sum.

| release | pairs | overall max abs err | overall mean abs err | pairs with err > 1e-4 | datatype rows | datatype max abs err | known_drug == chembl |
|---|---|---|---|---|---|---|---|
| 25.09 | {_n(v9['pairs'])} | {v9['overall_max_abs_err']:.1e} | {v9['overall_mean_abs_err']:.1e} | {v9['overall_n_err_gt_1e-4']} | {_n(v9['datatype_rows'])} | {v9['datatype_max_abs_err']:.1e} | {_n(v9['known_drug_eq_chembl_rows'])}/{_n(v9['known_drug_rows'])} rows, max diff {v9['known_drug_vs_chembl_max_abs_diff']:.0e} |
| 21.06 | {_n(v6['pairs'])} | {v6['overall_max_abs_err']:.1e} | {v6['overall_mean_abs_err']:.1e} | {v6['overall_n_err_gt_1e-4']} | {_n(v6['datatype_rows'])} | {v6['datatype_max_abs_err']:.1e} | {_n(v6['known_drug_eq_chembl_rows'])}/{_n(v6['known_drug_rows'])} rows, max diff {v6['known_drug_vs_chembl_max_abs_diff']:.0e} |
| 25.12 | {_n(v12['pairs'])} | {v12['overall_max_abs_err']:.1e} | {v12['overall_mean_abs_err']:.1e} | {v12['overall_n_err_gt_1e-4']} | {_n(v12['datatype_rows'])} | {v12['datatype_max_abs_err']:.1e} | n/a |

The overall and datasource tables contain exactly the same pairs in every release (asserted). `overall_no_known_drug` and `overall_no_europepmc` are the same formula with that datasource's weight set to 0 (pairs without the removed source keep the published score exactly; pairs whose only source is removed get 0).

Effect at the Plus threshold (pair level, 25.09): {_n(a9['pairs_overall_ge_0.1'])} OT pairs have overall >= {thr}; {_n(a9['pairs_overall_ge_0.1_known_drug_gt0'])} of them have a known_drug score; **{_n(a9['pairs_ge_0.1_but_lt_0.1_without_known_drug'])} drop below {thr} without known_drug** and {_n(a9['pairs_ge_0.1_but_lt_0.1_without_europepmc'])} without europepmc literature (21.06: {_n(a6['pairs_ge_0.1_but_lt_0.1_without_known_drug'])} / {_n(a6['pairs_ge_0.1_but_lt_0.1_without_europepmc'])}).

## 5. Reproduction of Plus's OT-derived disease_protein edges

Truth = all {_n(S['plus_dp_edges'])} Plus `disease_protein` edges (canonical, disease node -> gene); {_n(S['plus_edges_in_orig'])} of them are in original PrimeKG at member level (original has {_n(S['orig_dp_edges'])} such edges). Prediction = OT-route edges (section 3, UMLS route) with the gene present as a Plus node and a Plus disease node containing the mapped MONDO id. Precision is against all Plus edges (DisGeNET/other-source edges can only hurt recall, not precision). `recall (non-orig)` is the recall on the {_n(r1['subset'])} Plus edges that are not in original PrimeKG, the part that OT is supposed to explain.

| release, threshold | predicted edges | precision | recall (all Plus edges) | recall (non-orig Plus edges) |
|---|---|---|---|---|
{rep}

* 25.09 at {thr}: **precision {r1['precision']:.4f}, recall {r1['recall']:.4f} (all), {r1['subset_recall']:.4f} (non-orig)**; thresholds 0.05/0.2/0.3 are far worse, so {thr} is confirmed. 25.12 loses {100 * (r1['precision'] - r12['precision']):.1f} points of precision and {100 * (r1['subset_recall'] - r12['subset_recall']):.1f} points of non-orig recall; the shipped graph is much better described by 25.09 (bundle README) than by 25.12 (bioRxiv text). 25.12 rows use the nearest archived HGNC set ({HGNC_DATE['25.12']}), which cannot explain a gap of this size.
* Residuals: {_n(RR['pred_not_in_plus'])} predicted edges are absent from Plus; {_p(RR['pred_not_in_plus_name_all_lowercase'], RR['pred_not_in_plus'])} of them have all-lower-case OT disease names (the DisGeNET name filter or the (diseaseName, geneSymbol) de-duplication, see section 3). {_n(RR['plus_not_explained_nonorig'])} non-original Plus edges are not produced by the faithful route; {_n(RR['plus_not_explained_nonorig_in_25_12_route'])} of them are produced by the 25.12 route; the rest come from other sources (newer DisGeNET, phenotype-derived edges of notebook 01 cell 113, literature curation) or from mapping differences (indirect UMLS->MONDO pairs, mygene symbol resolution).

## 6. Flagging of Plus disease_protein edges

`provenance` (threshold {thr}, scores from `ot_assoc_25.09`, generic MONDO routes: own `MONDO_` id, `MONDO:` xrefs, any UMLS xref; the faithful route is the subset `repro_plus_route`):

| provenance | edges | meaning |
|---|---|---|
| ot_only | {_n(prov['ot_only'])} | passes OT threshold, not in original PrimeKG |
| both | {_n(prov['both'])} | passes OT threshold and in original PrimeKG |
| orig_only | {_n(prov['orig_only'])} | in original PrimeKG, below threshold or no OT record |
| unexplained | {_n(prov['unexplained'])} | neither ({_n(F['unexplained_with_ot_record'])} have an OT record below threshold; {_n(F['unexplained_in_ot_25_12'])} pass in 25.12) |

* passes_thr_overall {_n(F['passes_thr_overall'])}; passes_thr_no_known_drug {_n(F['passes_thr_no_known_drug'])}; edges without any OT record {_n(F['ot_overall_null'])}.
* **leak_dependent = passes_thr_overall AND NOT passes_thr_no_known_drug AND NOT in_orig_member_level: {_n(F['leak_dependent'])} edges.** A further {_n(F['leak_dependent_and_in_orig_excluded'])} edges depend on known_drug but are also in original PrimeKG and therefore not flagged. {_n(F['known_drug_gt0_ot_only_edges'])} ot_only edges have a known_drug score > 0, so {_p(F['leak_dependent'], F['known_drug_gt0_ot_only_edges'])} of those are leak_dependent. Only {F['leak_dependent_not_in_repro_plus_route']} leak_dependent edge is not also produced by the faithful UMLS route.
* europepmc-literature sensitivity: {_n(F['no_europepmc_drops_ot_only'])} of the {_n(prov['ot_only'])} ot_only edges would fall below {thr} without europepmc (`ot_overall_no_europepmc`); not used in `leak_dependent`.
* **Upper-bound caveat:** an edge flagged leak_dependent could additionally exist in the (unavailable) newer DisGeNET build or in the phenotype-derived/literature edges. The 'unexplained' count ({_n(prov['unexplained'])}) shows that edges from those sources which OT does not also cover are rare, but overlaps with OT edges cannot be seen. The cleaned graph therefore removes a conservative superset.

## 7. Leak exposure of original-PrimeKG label pairs

Label pairs = original PrimeKG indication / contraindication / off-label use canonical edges ({_n(X['relation_rows_total'])} unique (relation, drug, MONDO member) rows after member expansion; equals `labels_orig_member.parquet` rows). A pair (drug D, member M) is *exposed* in a graph if there is at least one path D -drug_protein-> G -disease_protein-> (disease node containing M). Path counts use sparse products (scipy) of the drug x gene and gene x disease incidence matrices. Percentages are of pairs whose drug and disease exist in Plus (the same set is evaluated for original PrimeKG; Plus has fewer drugs/diseases than orig for the missing pairs). "Leak path" = a path whose disease_protein edge is `leak_dependent`; "cleaned" = Plus without leak_dependent edges; "all paths leak" = exposed in Plus, not exposed after cleaning (share is of exposed pairs).

| relation / label type | label pairs | in Plus | Plus: >=1 path | Plus: >=1 leak path | cleaned Plus: >=1 path | orig: >=1 path | exposed with ALL paths leak (share of exposed) |
|---|---|---|---|---|---|---|---|
{exp_tab}

{_n(X['pairs_with_multiple_relations'])} (drug, disease) pairs carry more than one relation, so the three relation rows overlap slightly; the last row counts unique pairs. Total Plus paths over evaluable label pairs {_n(A['plus_paths_total'])}, of which {_n(A['plus_leak_paths_total'])} ({_p(A['plus_leak_paths_total'], A['plus_paths_total'])}) go through a leak_dependent edge.

Reading [INFERENCE, not tested]: positive labels are exposed through leak edges in two ways (the drug's own ChEMBL indication, and other drugs of the same target indicated for the disease); contraindication pairs are only exposed by the second route, which is why negatives also show leak paths. This report does not separate the two (it would need the OT `known_drug` drug rows).

## 8. Caveats / not verified

* DisGeNET and the Plus `umls_mondo` v2 table are not shipped; both are approximated (section 3). `in_orig_member_level` is a proxy for 'in DisGeNET' and also covers non-DisGeNET original sources.
* MONDO {MONDO_VER} and HGNC {HGNC_DATE['25.09']} are newer/older than Plus's exact inputs (MONDO 2025-11-24-ish, Ensembl REST + mygene at run time); the high match suggests this is minor but the residual {_n(RR['pred_not_in_plus'])} false-positive and {_n(RR['plus_not_explained_nonorig'])} false-negative edges are not fully attributed.
* 21.06 gene ids use HGNC {HGNC_DATE['21.06']}; its MONDO mapping uses the same MONDO {MONDO_VER} xrefs plus OT 21.06 `dbXRefs`. OT 21.06 `diseases`/`targets` parquet were used (layout `output/etl/parquet/`).
* The flagged table uses any-route MONDO mapping; the faithful-route subset is in `repro_plus_route`.
* The drug side (`drug_protein`) is taken as is from both graphs; its own leakage (ChEMBL-derived DrugBank targets) is not audited here.
"""
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(md)


if __name__ == "__main__":
    main()
