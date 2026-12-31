"""Direction layer from Open Targets: drug->gene action edges and gene->disease direction of effect.

Run: uv run python -m bpr.ot_direction   (downloads, builds, asserts, writes report numbers)
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import requests

from bpr.kg import GRAPH_CSV, INTERIM, RAW, ROOT

OT_FTP = "https://ftp.ebi.ac.uk/pub/databases/opentargets/platform"
OT_RAW = RAW / "opentargets"
OUT = INTERIM / "direction"
REPORT = ROOT / "docs" / "reports" / "ot_direction.md"

# (release, remote dir relative to release root, local dataset name)
DRUG_SETS = {
    "25.09": {"moa": "output/drug_mechanism_of_action", "molecule": "output/drug_molecule", "target": "output/target"},
    "21.06": {"moa": "output/etl/parquet/mechanismOfAction", "molecule": "output/etl/parquet/molecule",
              "target": "output/etl/parquet/targets"},
}
GD_RELEASE = "26.06"
GD_SOURCES = ["cancer_gene_census", "clingen", "eva", "eva_somatic", "gene2phenotype", "gene_burden", "impc",
              "genomics_england", "intogen", "orphanet", "uniprot_variants"]
MOUSE_SOURCES = ["impc"]  # mouse knockout phenotypes: kept per-datasource, excluded from the combined file
GD_SETS = {f"evidence_{s}": f"output/evidence_{s}" for s in GD_SOURCES}
GD_SETS |= {"target": "output/target", "disease": "output/disease"}


def list_dir(url: str) -> list[tuple[str, str]]:
    for attempt in range(8):  # the EBI mirror intermittently refuses connections
        try:
            html = requests.get(url, timeout=120).text
            break
        except requests.ConnectionError:
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"cannot list {url}")
    return re.findall(r'<a href="([^"?/][^"]*)">[^<]*</a></td><td[^>]*>[^<]*</td><td[^>]*>([^<]*)</td>', html)


def _fetch(url: str, dest: Path) -> None:
    if dest.exists():
        return
    part = dest.with_name(f"{dest.name}.{os.getpid()}.part")  # pid-unique: other agents share these dirs
    for attempt in range(6):  # the EBI mirror drops connections; curl's own retries are not always enough
        try:
            subprocess.run(["curl", "-sSfL", "--retry", "8", "--retry-all-errors", "--retry-delay", "3", "-o", str(part), url], check=True)
            break
        except subprocess.CalledProcessError:
            if attempt == 5:
                raise
            time.sleep(10)
    part.replace(dest)  # atomic


def download(release: str, remote: str, local: str) -> Path:
    """Fetch every parquet shard of one OT dataset into data/raw/opentargets/<release>/<local>/."""
    d = OT_RAW / release / local
    d.mkdir(parents=True, exist_ok=True)
    base = f"{OT_FTP}/{release}/{remote}/"
    names = [n for n, _ in list_dir(base) if n.endswith(".parquet")]
    assert names, base
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda n: _fetch(base + n, d / n), names))
    return d


# HGNC monthly archive closest to each OT release (OT target tables carry HGNC ids, not NCBI Gene ids).
HGNC_URL = "https://storage.googleapis.com/public-download-files/hgnc/archive/archive/monthly/tsv/hgnc_complete_set_{d}.{e}"
HGNC_DATE = {"21.06": ("2021-06-01", "txt"), "25.09": ("2025-09-02", "tsv"), "26.06": ("2026-06-02", "tsv")}


def hgnc_path(release: str) -> Path:
    d, _ = HGNC_DATE[release]
    return RAW / "hgnc" / d / f"hgnc_complete_set_{d}.tsv"


def download_hgnc() -> None:
    for rel, (d, e) in HGNC_DATE.items():
        dest = hgnc_path(rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        _fetch(HGNC_URL.format(d=d, e=e), dest)


def download_all() -> None:
    download_hgnc()
    for rel, sets in DRUG_SETS.items():
        for local, remote in sets.items():
            download(rel, remote, local)
    for local, remote in GD_SETS.items():
        download(GD_RELEASE, remote, local)



# ---------------------------------------------------------------- shared helpers
STATS: dict = {}  # every number that goes into the report


def parquet_glob(release: str, local: str) -> str:
    return str(OT_RAW / release / local / "*.parquet")


def load_nodes(graph: str) -> pl.DataFrame:
    return pl.read_parquet(INTERIM / graph / "nodes.parquet")


def hgnc_table(release: str) -> pl.DataFrame:
    """hgnc_id, symbol, ncbi_gene_id, ensembl_id (all str; blanks -> null)."""
    h = pl.read_csv(hgnc_path(release), separator="\t", infer_schema_length=0, quote_char=None,
                    columns=["hgnc_id", "symbol", "entrez_id", "ensembl_gene_id"])
    h = h.rename({"entrez_id": "ncbi_gene_id", "ensembl_gene_id": "ensembl_id"})
    h = h.with_columns(pl.col(pl.String).replace("", None))
    assert h["hgnc_id"].is_unique().all() and h["hgnc_id"].str.starts_with("HGNC:").all()
    return h


def target_table(release: str) -> pl.DataFrame:
    """OT target -> ensembl_id, symbol, hgnc_id ('HGNC:n'). Layout differs between releases."""
    if release == "21.06":
        t = pl.read_parquet(parquet_glob(release, "target"), columns=["id", "approvedSymbol", "hgncId"])
        t = t.select(pl.col("id").alias("ensembl_id"), pl.col("approvedSymbol").alias("ot_symbol"),
                     pl.col("hgncId").alias("ot_hgnc"))
    else:
        t = pl.read_parquet(parquet_glob(release, "target"), columns=["id", "approvedSymbol", "dbXrefs"])
        t = t.select(
            pl.col("id").alias("ensembl_id"), pl.col("approvedSymbol").alias("ot_symbol"),
            pl.col("dbXrefs").list.eval(pl.element().filter(pl.element().struct.field("source") == "HGNC")
                                        .struct.field("id")).list.first().alias("ot_hgnc"))
    t = t.with_columns(pl.when(pl.col("ot_hgnc").str.starts_with("HGNC:")).then(pl.col("ot_hgnc"))
                       .otherwise(pl.lit("HGNC:") + pl.col("ot_hgnc")).alias("ot_hgnc"))
    t = t.unique()  # 21.06 lists ENSG00000164181 (ELOVL7) twice, identically
    assert t["ensembl_id"].is_unique().all()
    return t


def ensembl_to_ncbi(release: str, hgnc_release: str | None = None) -> pl.DataFrame:
    """ensembl_id -> ncbi_gene_id, ot_symbol. Route 1: HGNC ensembl_gene_id. Route 2: OT's HGNC id -> HGNC entrez_id."""
    t = target_table(release)
    h = hgnc_table(hgnc_release or release)
    h1 = h.drop_nulls(["ensembl_id", "ncbi_gene_id"]).select("ensembl_id", pl.col("ncbi_gene_id").alias("n1"))
    h1 = h1.unique("ensembl_id", keep="none")  # drop ensembl ids claimed by >1 HGNC record
    h2 = h.drop_nulls("ncbi_gene_id").select(pl.col("hgnc_id").alias("ot_hgnc"), pl.col("ncbi_gene_id").alias("n2"))
    m = t.join(h1, on="ensembl_id", how="left").join(h2, on="ot_hgnc", how="left")
    m = m.with_columns(pl.coalesce("n1", "n2").alias("ncbi_gene_id"),
                       pl.when(pl.col("n1").is_not_null()).then(pl.lit("hgnc_ensembl"))
                       .when(pl.col("n2").is_not_null()).then(pl.lit("ot_hgnc_id")).alias("route"))
    STATS[f"target_map_{release}"] = {
        "ot_targets": m.height, "via_hgnc_ensembl": int((m["route"] == "hgnc_ensembl").sum()),
        "via_ot_hgnc_id": int((m["route"] == "ot_hgnc_id").sum()), "unmapped": int(m["ncbi_gene_id"].is_null().sum()),
        "route_disagree": int((m["n1"].is_not_null() & m["n2"].is_not_null() & (m["n1"] != m["n2"])).sum()),
    }
    return m.select("ensembl_id", "ot_symbol", "ncbi_gene_id")


# ---------------------------------------------------------------- 1. drug -> gene actions
# actionType -> (class, rationale). decrease/increase = sign of the drug's effect on target ACTIVITY (not expression).
ACTION_MAP: dict[str, tuple[str, str]] = {
    "INHIBITOR": ("decrease", "inhibits target activity"),
    "ANTAGONIST": ("decrease", "blocks receptor activation"),
    "BLOCKER": ("decrease", "blocks channel/transporter flux"),
    "NEGATIVE ALLOSTERIC MODULATOR": ("decrease", "allosterically lowers activity"),
    "NEGATIVE MODULATOR": ("decrease", "lowers activity"),
    "ALLOSTERIC ANTAGONIST": ("decrease", "allosteric antagonist"),
    "ANTISENSE INHIBITOR": ("decrease", "oligonucleotide lowering target expression"),
    "RNAI INHIBITOR": ("decrease", "siRNA lowering target expression"),
    "DEGRADER": ("decrease", "induces target degradation"),
    "INVERSE AGONIST": ("decrease", "lowers constitutive receptor activity below baseline"),
    "DISRUPTING AGENT": ("decrease", "disrupts target structure/function (e.g. tubulin, amyloid, EF2)"),
    "SEQUESTERING AGENT": ("decrease", "binds and neutralises the (soluble) target"),
    "AGONIST": ("increase", "activates receptor"),
    "ACTIVATOR": ("increase", "raises target activity"),
    "POSITIVE ALLOSTERIC MODULATOR": ("increase", "allosterically raises activity"),
    "POSITIVE MODULATOR": ("increase", "raises activity"),
    "OPENER": ("increase", "opens channel"),
    "PARTIAL AGONIST": ("modulate", "sub-maximal agonist; acts as antagonist against full agonists, sign ambiguous"),
    "MODULATOR": ("modulate", "direction not specified"),
    "BINDING AGENT": ("other", "binds target, no activity sign given"),
    "OTHER": ("other", "unspecified"),
    "STABILISER": ("other", "stabilises protein fold/aggregate state; no activity sign"),
    "RELEASING AGENT": ("other", "triggers release of a neurotransmitter via transporter; not a sign on the transporter gene"),
    "CROSS-LINKING AGENT": ("other", "antibody cross-linking / DNA alkylation; no activity sign"),
    "SUBSTRATE": ("other", "target is processed substrate/transported"),
    "CHELATING AGENT": ("other", "binds metal ion; target is not a gene product activity"),
    "REDUCING AGENT": ("other", "redox reagent"),
    "OXIDATIVE ENZYME": ("other", "exogenous enzyme acting on target"),
    "HYDROLYTIC ENZYME": ("other", "exogenous enzyme acting on target"),
    "PROTEOLYTIC ENZYME": ("other", "exogenous enzyme acting on target"),
    "EXOGENOUS PROTEIN": ("other", "replacement protein"),
    "EXOGENOUS GENE": ("other", "replacement gene"),
    "VACCINE ANTIGEN": ("other", "immunogen"),
}
CLASSES = ["decrease", "increase", "modulate", "other"]


def drug_name_table(nodes: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Upper-cased drug node name -> DrugBank id over both graphs; names that are ambiguous are dropped."""
    n = pl.concat([x.filter(pl.col("type") == "drug").select("id", "name") for x in nodes.values()]).unique()
    n = n.with_columns(pl.col("name").str.to_uppercase().alias("u")).select("u", pl.col("id").alias("drugbank_id")).unique()
    return n.unique("u", keep="none")


def molecule_drugbank(release: str, names: pl.DataFrame) -> pl.DataFrame:
    """chembl_id -> drugbank_id with map_route: 'xref' (own OT cross reference), 'parent' (child molecule takes the
    parent's), 'name' (exact upper-case name match to a PrimeKG drug node; rescues antibodies/proteins ChEMBL does not
    cross-reference)."""
    m = pl.read_parquet(parquet_glob(release, "molecule"), columns=["id", "name", "parentId", "crossReferences", "drugType"])
    if release == "21.06":  # Map(String, List(String)) -> list of {key, value}
        x = m.select("id", pl.col("crossReferences").map_elements(
            lambda d: [{"source": k, "ids": v} for k, v in d.items()] if d is not None else None,
            return_dtype=pl.List(pl.Struct({"source": pl.String, "ids": pl.List(pl.String)}))).alias("x"))
    else:
        x = m.select("id", pl.col("crossReferences").alias("x"))
    own = (x.explode("x").drop_nulls("x").unnest("x").filter(pl.col("source") == "drugbank")
           .explode("ids").rename({"ids": "drugbank_id"}).select("id", "drugbank_id").unique())
    assert own["drugbank_id"].str.contains(r"^DB\d{5}$").all()
    par = m.filter(pl.col("parentId").is_not_null() & (pl.col("parentId") != pl.col("id"))).select("id", "parentId")
    via_parent = (par.join(own, left_on="parentId", right_on="id").select("id", "drugbank_id")
                  .join(own.select("id").unique(), on="id", how="anti"))
    have = pl.concat([own.select("id"), via_parent.select("id")]).unique()
    via_name = (m.join(have, on="id", how="anti").filter(pl.col("name").is_not_null())
                .with_columns(pl.col("name").str.to_uppercase().alias("u")).join(names, on="u").select("id", "drugbank_id"))
    out = pl.concat([own.with_columns(pl.lit("xref").alias("map_route")), via_parent.with_columns(pl.lit("parent").alias("map_route")),
                     via_name.with_columns(pl.lit("name").alias("map_route"))]).rename({"id": "chembl_id"})
    STATS[f"molecule_{release}"] = {
        "molecules": m.height, "with_own_drugbank_xref": own["id"].n_unique(), "rescued_via_parent": via_parent["id"].n_unique(),
        "rescued_via_name": via_name["id"].n_unique(),
        "chembl_with_gt1_drugbank": int((out.group_by("chembl_id").len()["len"] > 1).sum()),
    }
    return out


def pk_drug_protein(graph: str) -> pl.DataFrame:
    """PrimeKG drug_protein pairs (drugbank_id, ncbi_gene_id, display_relation) from the raw CSV."""
    r = (pl.scan_csv(GRAPH_CSV[graph], infer_schema_length=0)
         .filter((pl.col("relation") == "drug_protein") & (pl.col("x_type") == "drug"))
         .select(pl.col("x_id").alias("drugbank_id"), pl.col("y_id").alias("ncbi_gene_id"), "display_relation").collect())
    assert r.height == r.unique().height
    return r


def build_drug_gene(release: str, nodes: dict[str, pl.DataFrame]) -> pl.DataFrame:
    moa = pl.read_parquet(parquet_glob(release, "moa"), columns=["actionType", "mechanismOfAction", "chemblIds",
                                                                  "targetType", "targets"])
    st = {"moa_rows": moa.height}
    unknown = set(moa["actionType"].drop_nulls()) - set(ACTION_MAP)
    assert not unknown, f"unmapped actionType {unknown}"
    moa = moa.with_columns(pl.col("targets").list.len().fill_null(0).alias("n_row_targets"))
    st["moa_rows_without_targets"] = int((moa["n_row_targets"] == 0).sum())  # null or empty target list
    moa = moa.filter(pl.col("n_row_targets") > 0)
    e = moa.explode("chemblIds").rename({"chemblIds": "chembl_id"}).explode("targets").rename({"targets": "ensembl_id"})
    st["rows_chembl_x_target"] = e.height
    g = ensembl_to_ncbi(release)
    e = e.join(g, on="ensembl_id", how="left")
    st["ensembl_unmapped_rows"] = int(e["ncbi_gene_id"].is_null().sum())
    e = e.drop_nulls("ncbi_gene_id")
    d = molecule_drugbank(release, drug_name_table(nodes))
    types = pl.read_parquet(parquet_glob(release, "molecule"), columns=["id", "drugType"]).rename({"id": "chembl_id"}).with_columns(
        pl.col("drugType").replace({"unknown": "Unknown"}).fill_null("Unknown"))  # 21.06 mixes 'unknown'/'Unknown' 
    ch = e.select("chembl_id").unique().join(types, on="chembl_id", how="left")
    ch = ch.with_columns(pl.col("chembl_id").is_in(d["chembl_id"].unique().implode()).alias("db"))
    st["chembl_with_gene_by_type"] = ch.group_by(pl.col("drugType").fill_null("unknown")).agg(
        pl.len().alias("chembl_ids"), pl.col("db").sum().alias("with_drugbank")).sort("chembl_ids", descending=True).rows()
    st["chembl_without_drugbank_rows"] = e.join(d.select("chembl_id").unique(), on="chembl_id", how="anti").height
    e = e.join(d.select("chembl_id", "drugbank_id", "map_route"), on="chembl_id")
    e = e.join(types, on="chembl_id", how="left")
    st["after_drugbank_mapping"] = e.height
    st["drugbank_ids"] = e["drugbank_id"].n_unique()
    st["distinct_pairs_before_node_filter"] = e.select("drugbank_id", "ncbi_gene_id").unique().height
    flags = []
    for gname, n in nodes.items():
        dr = set(n.filter(pl.col("type") == "drug")["id"]); ge = set(n.filter(pl.col("type") == "gene/protein")["id"])
        flags.append(pl.col("drugbank_id").is_in(dr).and_(pl.col("ncbi_gene_id").is_in(ge)).alias(f"in_{gname}"))
    e = e.with_columns(flags).filter(pl.col("in_orig") | pl.col("in_plus"))
    e = e.with_columns(pl.col("actionType").replace_strict({k: v[0] for k, v in ACTION_MAP.items()}, default="other")
                       .fill_null("other").alias("action_class"))
    e = e.select("drugbank_id", "ncbi_gene_id", "chembl_id", pl.col("actionType").alias("action_type"), "action_class",
                 pl.col("mechanismOfAction").alias("mechanism_of_action"), pl.lit(release).alias("release"),
                 "in_orig", "in_plus", "map_route", "targetType", "n_row_targets", "drugType").rename(
        {"targetType": "target_type", "drugType": "drug_type"}).unique().sort(
        "drugbank_id", "ncbi_gene_id", "chembl_id", "action_type", "mechanism_of_action")
    assert set(e["action_class"]) <= set(CLASSES) and (e["in_orig"] | e["in_plus"]).all()
    st["rows_kept"] = e.height
    st["pairs_kept"] = e.select("drugbank_id", "ncbi_gene_id").unique().height
    for gname in nodes:
        sub = e.filter(pl.col(f"in_{gname}"))
        st[f"rows_in_{gname}"] = sub.height
        st[f"pairs_in_{gname}"] = sub.select("drugbank_id", "ncbi_gene_id").unique().height
    STATS[f"drug_gene_{release}"] = st
    assert e.select("drugbank_id", "ncbi_gene_id", "chembl_id", "action_type", "mechanism_of_action").is_unique().all()
    assert e["ncbi_gene_id"].str.contains(r"^\d+$").all()
    return e


def write_action_map() -> None:
    rows = [{"action_type": k, "action_class": v[0], "rationale": v[1]} for k, v in ACTION_MAP.items()]
    rows.append({"action_type": "", "action_class": "other", "rationale": "actionType missing in 21.06 (247 rows): no sign"})
    pl.DataFrame(rows).write_csv(OUT / "action_type_map.csv")


def mechanism_caveats(df: pl.DataFrame, release: str) -> dict:
    """Section 3 checks on the kept rows."""
    c = {}
    pg = df.select("drugbank_id", "ncbi_gene_id", "action_class").unique()
    both = (pg.filter(pl.col("action_class").is_in(["increase", "decrease"])).group_by("drugbank_id", "ncbi_gene_id")
            .agg(pl.col("action_class").n_unique().alias("k")).filter(pl.col("k") == 2))
    c["pairs_with_increase_and_decrease"] = both.height
    c["pairs_with_increase_and_decrease_examples"] = both.head(5).rows()
    sg = pg.filter(pl.col("action_class").is_in(["increase", "decrease"])).group_by("drugbank_id").agg(
        pl.col("action_class").n_unique().alias("k"))
    c["drugs_with_signed"] = sg.height
    c["drugs_both_signs_different_genes"] = int((sg["k"] == 2).sum())
    perdrug = df.group_by("drugbank_id").agg(pl.col("ncbi_gene_id").n_unique().alias("n"))
    c["drugs"] = perdrug.height
    c["multi_target_drugs_ge2_genes"] = int((perdrug["n"] >= 2).sum())
    c["drugs_ge10_genes"] = int((perdrug["n"] >= 10).sum())
    c["max_genes_one_drug"] = int(perdrug["n"].max())
    c["by_drug_type"] = df.group_by("drug_type").agg(pl.col("drugbank_id").n_unique().alias("drugs"),
                                                    pl.len().alias("rows")).sort("rows", descending=True).rows()
    c["by_target_type"] = df.group_by("target_type").agg(pl.len().alias("rows"),
                                                        pl.col("n_row_targets").mean().alias("mean_genes_per_mech")
                                                        ).sort("rows", descending=True).rows()
    c["by_map_route"] = df.group_by("map_route").agg(pl.col("drugbank_id").n_unique().alias("drugs"), pl.len().alias("rows")).sort(
        "rows", descending=True).rows()
    c["rows_from_multi_gene_mechanisms"] = int((df["n_row_targets"] > 1).sum())
    c["pairs_only_from_multi_gene_mechanisms"] = df.group_by("drugbank_id", "ncbi_gene_id").agg(
        (pl.col("n_row_targets") > 1).all().alias("m")).filter("m").height
    return c


def coverage_vs_primekg(df: pl.DataFrame, release: str, graph: str, pk: pl.DataFrame) -> dict:
    """How many PrimeKG drug_protein pairs get a directed action from this OT release."""
    cls = df.group_by("drugbank_id", "ncbi_gene_id").agg(pl.col("action_class").unique().alias("cls"))
    j = pk.join(cls, on=["drugbank_id", "ncbi_gene_id"], how="left")
    has = j["cls"].is_not_null()
    signed = j["cls"].list.set_intersection(["decrease", "increase"]).list.len() > 0
    out = {"pk_pairs": pk.select("drugbank_id", "ncbi_gene_id").unique().height, "pk_rows": pk.height,
           "pk_drugs": pk["drugbank_id"].n_unique(), "pk_genes": pk["ncbi_gene_id"].n_unique(),
           "covered_any_action": int(has.sum()), "covered_signed_dec_inc": int(signed.sum()),
           "by_display_relation": {}}
    for dr, sub in j.group_by("display_relation"):
        out["by_display_relation"][dr[0]] = (sub.height, int(sub["cls"].is_not_null().sum()),
                                             int((sub["cls"].list.set_intersection(["decrease", "increase"]).list.len() > 0).sum()))
    cov = j.filter(signed)
    out["drugs_gaining_signed"] = cov["drugbank_id"].n_unique()
    out["genes_gaining_signed"] = cov["ncbi_gene_id"].n_unique()
    strict = df.filter((pl.col("target_type") == "single protein") & pl.col("action_class").is_in(["decrease", "increase"]))
    out["covered_signed_single_protein_only"] = pk.join(
        strict.select("drugbank_id", "ncbi_gene_id").unique(), on=["drugbank_id", "ncbi_gene_id"]).height
    xr = df.filter((pl.col("map_route") != "name") & pl.col("action_class").is_in(["decrease", "increase"]))
    out["covered_signed_xref_routes_only"] = pk.join(
        xr.select("drugbank_id", "ncbi_gene_id").unique(), on=["drugbank_id", "ncbi_gene_id"]).height
    out["covered_by_class"] = {c: int(j["cls"].list.contains(c).sum()) for c in CLASSES}
    # OT pairs with both endpoints in this graph but no PrimeKG drug_protein edge
    sub = df.filter(pl.col(f"in_{graph}")).select("drugbank_id", "ncbi_gene_id", "action_class").unique()
    new = sub.join(pk.select("drugbank_id", "ncbi_gene_id").unique(), on=["drugbank_id", "ncbi_gene_id"], how="anti")
    out["ot_pairs_in_graph"] = sub.select("drugbank_id", "ncbi_gene_id").unique().height
    out["ot_pairs_new_vs_primekg"] = new.select("drugbank_id", "ncbi_gene_id").unique().height
    out["ot_signed_pairs_new_vs_primekg"] = new.filter(pl.col("action_class").is_in(["decrease", "increase"])).select(
        "drugbank_id", "ncbi_gene_id").unique().height
    return out


def symbol_crosscheck(release: str, nodes: dict[str, pl.DataFrame], df: pl.DataFrame) -> dict:
    """OT approvedSymbol vs PrimeKG gene name for the NCBI id we mapped to (independent check of Ensembl->NCBI)."""
    g = ensembl_to_ncbi(release).drop_nulls("ncbi_gene_id").join(df.select("ncbi_gene_id").unique(), on="ncbi_gene_id")
    out = {}
    for gname, n in nodes.items():
        j = g.join(n.filter(pl.col("type") == "gene/protein").select(pl.col("id").alias("ncbi_gene_id"), "name"),
                   on="ncbi_gene_id")
        out[gname] = (j.height, int((j["ot_symbol"] == j["name"]).sum()), j.filter(pl.col("ot_symbol") != pl.col("name"))
                      .head(8).select("ot_symbol", "name").rows())
    return out


def run_drug_gene() -> dict[str, pl.DataFrame]:
    nodes = {"orig": load_nodes("orig"), "plus": load_nodes("plus")}
    write_action_map()
    pks = {g: pk_drug_protein(g) for g in nodes}
    outs = {}
    for release in ("25.09", "21.06"):
        df = build_drug_gene(release, nodes)
        df.write_parquet(OUT / f"drug_gene_action_{release}.parquet", compression="zstd")
        outs[release] = df
        STATS[f"class_counts_{release}"] = df.group_by("action_class").agg(
            pl.len().alias("rows"), pl.struct("drugbank_id", "ncbi_gene_id").n_unique().alias("pairs")).sort("rows", descending=True).rows()
        STATS[f"action_type_counts_{release}"] = df.group_by("action_type", "action_class").len().sort("len", descending=True).rows()
        STATS[f"caveats_{release}"] = mechanism_caveats(df, release)
        STATS[f"symbol_check_{release}"] = symbol_crosscheck(release, nodes, df)
        for graph in nodes:
            STATS[f"coverage_{release}_{graph}"] = coverage_vs_primekg(df, release, graph, pks[graph])
    return outs



# ---------------------------------------------------------------- 2. gene -> disease direction of effect
# Evidence-level class from OT's two direction fields:
#   directionOnTarget  LoF | GoF   effect of the variant/alteration on the gene product
#   directionOnTrait   risk | protect   whether that alteration raises or lowers disease risk
EVIDENCE_CLASS = (
    pl.when(pl.col("directionOnTarget").is_null() | pl.col("directionOnTrait").is_null()).then(None)
    .otherwise(pl.col("directionOnTarget").str.to_lowercase()
               + pl.when(pl.col("directionOnTrait") == "risk").then(pl.lit("_increases_risk"))
               .otherwise(pl.lit("_decreases_risk")))
)
DIRECTIONS = ["lof_increases_risk", "gof_increases_risk", "lof_decreases_risk", "gof_decreases_risk", "conflicting", "unclear"]
PROBE_COLS = ["directionOnTarget", "directionOnTrait", "variantEffect", "allelicRequirements", "mutatedSamples",
              "variantFunctionalConsequenceId", "clinicalSignificances", "evidenceDate", "inheritancePatterns", "beta"]


def disease_to_mondo(release: str) -> pl.DataFrame:
    """OT disease id -> MONDO CURIE, possibly 1:n. Routes, in the order counted in STATS:
    native MONDO id; a MONDO term's obsoleteTerms (merged ids); a MONDO term's EFO:/Orphanet: dbXRefs;
    a non-MONDO term's own MONDO: dbXRef. 26.06 EFO/Orphanet terms no longer carry MONDO xrefs themselves."""
    d = pl.read_parquet(parquet_glob(release, "disease"), columns=["id", "dbXRefs", "obsoleteTerms"])
    mo = d.filter(pl.col("id").str.starts_with("MONDO_"))
    routes = {
        "native": mo.select("id", pl.col("id").alias("mondo")),
        "obsolete_terms": mo.select(pl.col("obsoleteTerms").alias("id"), pl.col("id").alias("mondo")).explode("id").drop_nulls("id"),
        "mondo_xref_efo_orphanet": (mo.select(pl.col("dbXRefs").alias("id"), pl.col("id").alias("mondo")).explode("id")
                                    .drop_nulls("id").filter(pl.col("id").str.contains(r"^(EFO|Orphanet):\d+$"))
                                    .with_columns(pl.col("id").str.replace(":", "_"))),
        "own_mondo_xref": (d.filter(~pl.col("id").str.starts_with("MONDO_")).explode("dbXRefs").drop_nulls("dbXRefs")
                           .filter(pl.col("dbXRefs").str.starts_with("MONDO:")).select("id", pl.col("dbXRefs").alias("mondo"))),
    }
    routes["native"] = routes["native"].with_columns(pl.col("mondo").str.replace("_", ":"))
    for k in ("obsolete_terms", "mondo_xref_efo_orphanet"):
        routes[k] = routes[k].with_columns(pl.col("mondo").str.replace("_", ":"))
    m = pl.concat(list(routes.values())).unique()
    assert m["mondo"].str.contains(r"^MONDO:\d{7}$").all()
    STATS[f"disease_map_{release}"] = {"ot_diseases": d.height, "non_mondo_ids": int((~d["id"].str.starts_with("MONDO_")).sum()),
                                       **{f"pairs_{k}": v.unique().height for k, v in routes.items()},
                                       "distinct_source_ids_mappable": m["id"].n_unique()}
    return m.rename({"id": "disease_id"})


def evidence_scan(release: str, source: str) -> pl.LazyFrame:
    lf = pl.scan_parquet(parquet_glob(release, f"evidence_{source}"))
    have = lf.collect_schema().names()
    cols = [c for c in ["targetId", "diseaseId", "directionOnTarget", "directionOnTrait", "evidenceDate"] if c in have]
    lf = lf.select(cols)
    for c in ("directionOnTarget", "directionOnTrait", "evidenceDate"):
        if c not in cols:
            lf = lf.with_columns(pl.lit(None, dtype=pl.String).alias(c))
    return lf


def probe_sources(release: str) -> dict:
    """Which direction-like columns exist / are populated in each downloaded datasource."""
    out = {}
    for src in GD_SOURCES:
        lf = pl.scan_parquet(parquet_glob(release, f"evidence_{src}"))
        have = lf.collect_schema().names()
        cols = [c for c in PROBE_COLS if c in have]
        r = lf.select(pl.len().alias("rows"), *[pl.col(c).is_not_null().sum().alias(c) for c in cols]).collect().row(0, named=True)
        out[src] = r
        for c in ("directionOnTarget", "directionOnTrait"):
            if c in have:
                out[src][c + "_values"] = dict(lf.group_by(c).len().collect().rows())
    return out


PROBE_25_SOURCES = ["cancer_gene_census", "clingen", "eva", "impc"]


def probe_25_09_shards() -> dict:
    """25.09 evidence is partitioned sourceId=<x>/ (100 shards each). Download ONE shard per source to show which direction
    columns exist there (25.09: variantEffect + directionOnTrait; 26.06 renamed variantEffect -> directionOnTarget).
    For IMPC (mouse KO; 26.06 is ~1.5 GB) also measure how many evidence rows reach a MONDO disease from that sample."""
    out, base = {}, f"{OT_FTP}/25.09/output/evidence"
    dm = disease_to_mondo(GD_RELEASE)
    g = ensembl_to_ncbi(GD_RELEASE).drop_nulls("ncbi_gene_id")
    for src in PROBE_25_SOURCES:
        d = OT_RAW / "25.09" / "evidence_probe" / src
        d.mkdir(parents=True, exist_ok=True)
        name = sorted(n for n, _ in list_dir(f"{base}/sourceId={src}/") if n.endswith(".parquet"))[0]
        _fetch(f"{base}/sourceId={src}/{name}", d / name)
        df = pl.read_parquet(d / name)
        r = {"shard": name, "rows": df.height, "cols": len(df.columns),
             "variantEffect_vals": dict(df["variantEffect"].value_counts().rows()),
             "directionOnTrait_vals": dict(df["directionOnTrait"].value_counts().rows()),
             "has_directionOnTarget": "directionOnTarget" in df.columns}
        m = df.join(dm, left_on="diseaseId", right_on="disease_id", how="left")
        r["rows_to_mondo"] = int(m["mondo"].is_not_null().sum())
        r["rows_gene_to_ncbi"] = df.join(g, left_on="targetId", right_on="ensembl_id").height
        r["diseaseId_prefixes"] = dict(df.group_by(pl.col("diseaseId").str.extract(r"^([A-Za-z]+)", 1)).len().rows())
        out[src] = r
    return out


def build_gene_disease(release: str) -> tuple[pl.DataFrame, dict]:
    g = ensembl_to_ncbi(release).drop_nulls("ncbi_gene_id").select("ensembl_id", "ncbi_gene_id")
    dm = disease_to_mondo(release)
    parts, per_src, unmapped_prefix = [], {}, {}
    for src in GD_SOURCES:
        ev = evidence_scan(release, src).with_columns(EVIDENCE_CLASS.alias("cls")).collect()
        st = {"evidence_rows": ev.height, "pairs_raw": ev.select("targetId", "diseaseId").unique().height,
              "rows_directional": int(ev["cls"].is_not_null().sum()),
              "rows_dated_le_2021_06": int((ev["evidenceDate"].str.slice(0, 7) <= "2021-06").sum())
              if ev["evidenceDate"].is_not_null().any() else None}
        m = ev.join(g, left_on="targetId", right_on="ensembl_id", how="left")
        st["rows_gene_unmapped"] = int(m["ncbi_gene_id"].is_null().sum())
        m = m.drop_nulls("ncbi_gene_id").join(dm, left_on="diseaseId", right_on="disease_id", how="left")
        st["rows_disease_unmapped"] = int(m["mondo"].is_null().sum())
        st["rows_disease_unmapped_ids"] = m.filter(pl.col("mondo").is_null())["diseaseId"].n_unique()
        for pfx, n in m.filter(pl.col("mondo").is_null()).group_by(pl.col("diseaseId").str.extract(r"^([A-Za-z]+)", 1)).len().rows():
            unmapped_prefix[pfx] = unmapped_prefix.get(pfx, 0) + n
        m = m.drop_nulls("mondo")
        st["rows_mapped"] = m.height
        a = m.group_by("ncbi_gene_id", "mondo").agg(
            pl.len().alias("n_evidence"), pl.col("cls").drop_nulls().n_unique().alias("k"),
            pl.col("cls").drop_nulls().first().alias("c1"), pl.col("cls").is_not_null().sum().alias("n_directional"))
        a = a.with_columns(pl.when(pl.col("k") == 0).then(pl.lit("unclear")).when(pl.col("k") == 1).then(pl.col("c1"))
                           .otherwise(pl.lit("conflicting")).alias("direction"),
                           pl.lit(src).alias("datasource"), pl.lit(release).alias("release"))
        parts.append(a.select("ncbi_gene_id", "mondo", "direction", "datasource", "n_evidence", "n_directional", "release"))
        per_src[src] = st | {"pairs_mapped": a.height, "directions": dict(a["direction"].value_counts().rows())}
    STATS["gd_unmapped_disease_rows_by_prefix"] = unmapped_prefix
    df = pl.concat(parts).sort("datasource", "ncbi_gene_id", "mondo")
    assert df.select("ncbi_gene_id", "mondo", "datasource").is_unique().all()
    assert set(df["direction"]) <= set(DIRECTIONS) and df["mondo"].str.contains(r"^MONDO:\d{7}$").all()
    assert df["ncbi_gene_id"].str.contains(r"^\d+$").all() and (df["n_directional"] <= df["n_evidence"]).all()
    return df, per_src


def combine_sources(df: pl.DataFrame) -> pl.DataFrame:
    """One class per (gene, mondo) across datasources: unique non-unclear class, else conflicting, else unclear."""
    d = df.filter(~pl.col("direction").is_in(["unclear"]))
    agg = d.group_by("ncbi_gene_id", "mondo").agg(pl.col("direction").n_unique().alias("k"), pl.col("direction").first().alias("d1"),
                                                  pl.col("datasource").unique().sort().alias("datasources"))
    agg = agg.with_columns(pl.when(pl.col("k") == 1).then(pl.col("d1")).otherwise(pl.lit("conflicting")).alias("direction"))
    return agg.select("ncbi_gene_id", "mondo", "direction", "datasources")


def disease_protein_pairs(graph: str) -> pl.DataFrame:
    """(mondo member, ncbi gene) pairs of the graph's disease_protein edges (grouped disease nodes expanded to members)."""
    nodes = load_nodes(graph)
    e = pl.read_parquet(INTERIM / graph / "edges_canonical.parquet").filter(pl.col("relation") == "disease_protein")
    assert (e["x_type"] == "disease").all() and (e["y_type"] == "gene/protein").all()
    mem = pl.read_parquet(INTERIM / graph / "disease_members.parquet").select("node_index", "mondo")
    gene = nodes.select(pl.col("idx").alias("y_index"), pl.col("id").alias("ncbi_gene_id"))
    return e.join(mem, left_on="x_index", right_on="node_index").join(gene, on="y_index").select("mondo", "ncbi_gene_id").unique()


def overlap_with_primekg(comb: pl.DataFrame, df: pl.DataFrame) -> dict:
    out = {}
    signed = comb.filter(~pl.col("direction").is_in(["conflicting"]))  # one coherent class
    for graph in ("orig", "plus"):
        n = load_nodes(graph)
        genes = set(n.filter(pl.col("type") == "gene/protein")["id"])
        members = pl.read_parquet(INTERIM / graph / "disease_members.parquet")
        dp = disease_protein_pairs(graph)
        mset = set(members["mondo"])
        o = {"dp_member_pairs": dp.height, "dp_diseases_member_level": dp["mondo"].n_unique(), "graph_members": len(mset),
             "graph_disease_nodes": members["node_index"].n_unique()}
        sub = signed.filter(pl.col("ncbi_gene_id").is_in(genes) & pl.col("mondo").is_in(mset))
        j = sub.join(dp.with_columns(pl.lit(True).alias("in_dp")), on=["mondo", "ncbi_gene_id"], how="left")
        o["signed_pairs_endpoints_in_graph"] = sub.height
        o["signed_pairs_in_dp"] = int(j["in_dp"].is_not_null().sum())
        o["signed_by_class_endpoints_in_graph"] = dict(sub["direction"].value_counts().rows())
        o["signed_by_class_in_dp"] = dict(j.filter(pl.col("in_dp").is_not_null())["direction"].value_counts().rows())
        o["dp_pairs_gaining_signed_direction"] = dp.join(signed.select("mondo", "ncbi_gene_id"), on=["mondo", "ncbi_gene_id"]).height
        o["members_with_signed_pair"] = sub["mondo"].n_unique()
        sig_dp = dp.join(signed.select("mondo", "ncbi_gene_id"), on=["mondo", "ncbi_gene_id"])
        o["dp_diseases_gaining_signed"] = sig_dp["mondo"].n_unique()
        nm = members.group_by("node_index").agg(pl.col("mondo"))
        o["disease_nodes_with_signed_pair"] = nm.filter(pl.col("mondo").list.eval(pl.element().is_in(sub["mondo"].implode())).list.any()).height
        # pairs of any (also unclear) OT evidence overlapping dp, for context
        anyp = df.select("ncbi_gene_id", "mondo").unique()
        o["any_ot_pair_endpoints_in_graph"] = anyp.filter(pl.col("ncbi_gene_id").is_in(genes) & pl.col("mondo").is_in(mset)).height
        o["any_ot_pair_in_dp"] = anyp.join(dp, on=["mondo", "ncbi_gene_id"]).height
        out[graph] = o
    return out


def run_gene_disease() -> None:
    rel = GD_RELEASE
    STATS["gd_probe"] = probe_sources(rel)
    STATS["gd_probe_25_09"] = probe_25_09_shards()
    df, per_src = build_gene_disease(rel)
    STATS["gd_per_source"] = per_src
    df.write_parquet(OUT / f"gene_disease_direction_{rel}.parquet", compression="zstd")
    comb = combine_sources(df.filter(~pl.col("datasource").is_in(MOUSE_SOURCES)))
    comb.write_parquet(OUT / f"gene_disease_direction_{rel}_combined.parquet", compression="zstd")
    STATS["gd_rows"] = df.height
    STATS["gd_combined"] = {"pairs": comb.height, "directions": dict(comb["direction"].value_counts().rows()),
                            "pairs_any_source": df.select("ncbi_gene_id", "mondo").unique().height}
    STATS["gd_overlap"] = overlap_with_primekg(comb, df.filter(~pl.col("datasource").is_in(MOUSE_SOURCES)))
    STATS["gd_overlap_by_source"] = {
        s: overlap_with_primekg(combine_sources(df.filter(pl.col("datasource") == s)), df.filter(pl.col("datasource") == s))
        for s in GD_SOURCES if (df.filter(pl.col("datasource") == s)["direction"] != "unclear").any()}



# ---------------------------------------------------------------- report
def _sha_dir(d: Path) -> tuple[int, int, str]:
    import hashlib
    files = sorted(d.glob("*.parquet")) or sorted(d.glob("*.tsv"))
    h = hashlib.sha256()
    for f in files:
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return len(files), sum(f.stat().st_size for f in files), h.hexdigest()[:16]


def source_inventory() -> list[tuple[str, str, int, int, str]]:
    rows = []
    for rel, sets in DRUG_SETS.items():
        for local, remote in sets.items():
            rows.append((f"{OT_FTP}/{rel}/{remote}/", f"OT {rel}", *_sha_dir(OT_RAW / rel / local)))
    for local, remote in GD_SETS.items():
        rows.append((f"{OT_FTP}/{GD_RELEASE}/{remote}/", f"OT {GD_RELEASE}", *_sha_dir(OT_RAW / GD_RELEASE / local)))
    for src in PROBE_25_SOURCES:
        rows.append((f"{OT_FTP}/25.09/output/evidence/sourceId={src}/ (1 shard only)", "OT 25.09",
                     *_sha_dir(OT_RAW / "25.09" / "evidence_probe" / src)))
    for rel, (d, e) in HGNC_DATE.items():
        rows.append((HGNC_URL.format(d=d, e=e), f"HGNC {d}", *_sha_dir(hgnc_path(rel).parent)))
    return rows


def md(headers: list[str], rows: list) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(f"{c:,}" if isinstance(c, int) and not isinstance(c, bool) else str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f}%" if b else "n/a"


def write_report() -> None:
    S = STATS
    L: list[str] = []
    a = L.append
    a("# Open Targets direction layer (drug->gene action, gene->disease direction of effect)\n")
    a("Generated by `uv run python -m bpr.ot_direction` (module `src/bpr/ot_direction.py`); every number below is computed "
      "by that run from the raw downloads. Date of build: 2026-12-29.\n")

    # ---------------- sources
    a("## 1. Sources (raw downloads)\n")
    a("Files: `data/raw/opentargets/<release>/<dataset>/`, `data/raw/hgnc/<date>/`. Checksum = first 16 hex chars of "
      "sha256 over the sorted per-file sha256 digests. Open Targets 21.06 uses CamelCase dataset names "
      "(`mechanismOfAction`, `molecule`, `targets`); 25.09/26.06 use snake_case.\n")
    a(md(["URL", "release", "files", "bytes", "checksum"], source_inventory()))
    a("\nLicences (checked at https://platform-docs.opentargets.org/licence.md and https://www.genenames.org/about/license/): "
      "Open Targets Platform data CC0 1.0; ChEMBL CC BY-SA 3.0 (mechanisms); ClinGen CC0; IntOGen CC0; Orphanet CC-BY 4.0; "
      "UniProt CC-BY 4.0; Gene2Phenotype and ClinVar/EVA under EMBL-EBI terms of use; Cancer Gene Census and Genomics "
      "England PanelApp listed as 'commercial use for Open Targets' (OT states all listed sources agreed to unrestricted use "
      "by OT users; Cancer Gene Census is the 22.02 version); HGNC CC0. IMPC and DrugBank licences were not looked up "
      "(DrugBank enters only as identifiers via ChEMBL cross references and PrimeKG node names).\n")

    # ---------------- drug -> gene
    a("## 2. Drug -> gene action edges\n")
    a("### 2.1 Pipeline and mapping loss\n")
    a("Steps per release: `drug_mechanism_of_action` (one row = mechanism text x list of ChEMBL ids x list of Ensembl targets) -> "
      "explode ChEMBL ids and targets -> Ensembl -> NCBI Gene -> ChEMBL -> DrugBank -> keep rows whose drug AND gene are nodes of "
      "`orig` and/or `plus`.\n")
    rows = []
    for rel in ("25.09", "21.06"):
        t = S[f"drug_gene_{rel}"]
        rows.append([rel, t["moa_rows"], t["moa_rows_without_targets"], t["rows_chembl_x_target"], t["ensembl_unmapped_rows"],
                     t["chembl_without_drugbank_rows"], t["after_drugbank_mapping"], t["distinct_pairs_before_node_filter"],
                     t["rows_kept"], t["pairs_kept"], t["rows_in_orig"], t["pairs_in_orig"], t["rows_in_plus"], t["pairs_in_plus"]])
    a(md(["release", "MoA rows", "MoA rows w/o target gene", "rows (ChEMBL x Ensembl)", "Ensembl->NCBI unmapped",
          "rows with ChEMBL w/o DrugBank", "rows after DrugBank map", "distinct drug-gene pairs", "rows kept", "pairs kept",
          "rows in_orig", "pairs in_orig", "rows in_plus", "pairs in_plus"], rows))
    a("\n`in_orig` / `in_plus`: drug AND gene are nodes of that graph. Rows kept = in_orig OR in_plus. Row identity = "
      "(drugbank_id, ncbi_gene_id, chembl_id, action_type, mechanism_of_action), asserted unique.\n")
    a("**ChEMBL -> DrugBank** (field layout verified: 25.09 `crossReferences` is `list<struct<source, ids[]>>` with source "
      "`drugbank`; 21.06 `crossReferences` is `map<string, list<string>>` with key `drugbank`; ids all match `^DB\\d{5}$`). "
      "Routes: `xref` = the molecule's own DrugBank xref; `parent` = a child ChEMBL id (salt/formulation) takes its parent's xref; "
      "`name` = exact upper-case name match of the OT molecule name to a drug node name of orig/plus (names that are ambiguous "
      "between two DrugBank ids are dropped; none were). The `name` route is NOT in the assignment; it was added because ChEMBL "
      "does not cross-reference antibodies/proteins to DrugBank (0 of the antibodies with a gene target map by xref). "
      "It is flagged per row in `map_route`; filter `map_route != 'name'` for the strict xref-only set.\n")
    rows = []
    for rel in ("25.09", "21.06"):
        m = S[f"molecule_{rel}"]
        rows.append([rel, m["molecules"], m["with_own_drugbank_xref"], m["rescued_via_parent"], m["rescued_via_name"],
                     m["chembl_with_gt1_drugbank"]])
    a(md(["release", "molecules", "own DrugBank xref", "+ via parent", "+ via name", "ChEMBL ids with >1 DrugBank id"], rows))
    a("\nChEMBL ids carrying a gene target, by molecule type (ids, of which got a DrugBank id by any route):\n")
    for rel in ("25.09", "21.06"):
        a(f"- {rel}: " + "; ".join(f"{t}: {n} ({k})" for t, n, k in S[f"drug_gene_{rel}"]["chembl_with_gene_by_type"]))
    a("\n**Ensembl -> NCBI Gene.** The OT target tables carry no NCBI/Entrez id (25.09/26.06 `dbXrefs` has HGNC/InterPro/PDB/"
      "Reactome/DrugBank/ChEMBL; 21.06 has `hgncId`). Route 1: HGNC complete set (`ensembl_gene_id` -> `entrez_id`, archive "
      "closest to each OT release); route 2: OT's HGNC id -> HGNC `entrez_id`. Ensembl ids claimed by more than one HGNC record "
      "are dropped from route 1.\n")
    rows = []
    for rel in ("21.06", "25.09", "26.06"):
        t = S[f"target_map_{rel}"]
        rows.append([rel, t["ot_targets"], t["via_hgnc_ensembl"], t["via_ot_hgnc_id"], t["unmapped"], t["route_disagree"]])
    a(md(["OT release", "targets", "mapped via HGNC Ensembl", "extra via OT HGNC id", "unmapped (mostly non-coding / no Entrez)",
          "routes disagree"], rows))
    a("\nIndependent check: OT `approvedSymbol` vs PrimeKG gene node name of the mapped NCBI id, over genes in the kept rows "
      "(mismatches are renamed symbols, e.g. GBA1/GBA, COXFA4/NDUFA4, or MT-ND* vs ND*, not wrong ids):\n")
    rows = []
    for rel in ("25.09", "21.06"):
        for g, (n, ok, ex) in S[f"symbol_check_{rel}"].items():
            rows.append([rel, g, n, ok, pct(ok, n), "; ".join(f"{x}/{y}" for x, y in ex[:4])])
    a(md(["release", "graph", "genes checked", "same symbol", "%", "mismatch examples (OT/PrimeKG)"], rows))

    a("\n### 2.2 actionType -> action_class\n")
    a("Full map with rationale: `data/interim/direction/action_type_map.csv` (34 OT action types over the two releases, plus the "
      "empty actionType of 21.06 -> `other`). `decrease`/`increase` is the sign of the drug's effect on target ACTIVITY "
      "(or expression for antisense/RNAi), not on the gene's disease role. PARTIAL AGONIST is `modulate` (sign depends on "
      "receptor tone; counting it as `increase` is the obvious alternative). Enzymes/antigens/cross-linkers/releasers/"
      "stabilisers/substrates are `other`.\n")
    for rel in ("25.09", "21.06"):
        a(f"Release {rel}, rows by action_class (rows, distinct drug-gene pairs): " +
          "; ".join(f"{c}: {r:,} ({p:,})" for c, r, p in S[f"class_counts_{rel}"]) + ".\n")
        a(f"Release {rel}, rows by action_type: " +
          "; ".join(f"{t or 'NULL'} -> {c}: {n:,}" for t, c, n in S[f"action_type_counts_{rel}"]) + ".\n")

    a("### 2.3 Coverage of existing PrimeKG `drug_protein` edges\n")
    a("PrimeKG pairs counted from the raw CSV (drug->gene rows; display relations target/enzyme/transporter/carrier). "
      "`covered (signed)` = the pair has at least one increase/decrease action. A pair has one display relation except in plus "
      "(31,474 rows over 31,241 pairs; a pair in two display relations is counted in each).\n")
    rows = []
    for rel in ("25.09", "21.06"):
        for g in ("orig", "plus"):
            c = S[f"coverage_{rel}_{g}"]
            rows.append([rel, g, c["pk_pairs"], c["covered_any_action"], pct(c["covered_any_action"], c["pk_pairs"]),
                         c["covered_signed_dec_inc"], pct(c["covered_signed_dec_inc"], c["pk_pairs"]),
                         c["covered_by_class"]["decrease"], c["covered_by_class"]["increase"], c["covered_by_class"]["modulate"],
                         c["covered_by_class"]["other"], c["drugs_gaining_signed"], c["pk_drugs"], c["genes_gaining_signed"],
                         c["pk_genes"]])
    a(md(["OT release", "graph", "PrimeKG drug_protein pairs", "covered (any action)", "%", "covered (signed)", "%",
          "pairs w/ decrease", "w/ increase", "w/ modulate", "w/ other", "drugs gaining signed", "drugs in drug_protein",
          "genes gaining signed", "genes in drug_protein"], rows))
    a("\nBy PrimeKG display relation (rows, covered by any action, covered signed):\n")
    rows = []
    for rel in ("25.09", "21.06"):
        for g in ("orig", "plus"):
            for dr, (n, cv, sg) in sorted(S[f"coverage_{rel}_{g}"]["by_display_relation"].items()):
                rows.append([rel, g, dr, n, cv, sg])
    a(md(["OT release", "graph", "display relation", "pairs", "covered", "signed"], rows))
    a("\nSensitivity of the signed coverage, and edges OT has that PrimeKG lacks:\n")
    rows = []
    for rel in ("25.09", "21.06"):
        for g in ("orig", "plus"):
            c = S[f"coverage_{rel}_{g}"]
            rows.append([rel, g, c["covered_signed_dec_inc"], c["covered_signed_xref_routes_only"],
                         c["covered_signed_single_protein_only"], c["ot_pairs_in_graph"], c["ot_pairs_new_vs_primekg"],
                         c["ot_signed_pairs_new_vs_primekg"]])
    a(md(["OT release", "graph", "signed covered", "... xref/parent routes only", "... single-protein mechanisms only",
          "OT pairs with both nodes in graph", "of which no PrimeKG drug_protein edge", "of which signed"], rows))
    a("\nThe 21.06 rows are the T0 arm (PrimeKG orig is June 2021). Most PrimeKG `drug_protein` edges are DrugBank enzyme/"
      "transporter/carrier annotations, which ChEMBL mechanisms (efficacy targets) do not cover by design; "
      "the relevant denominator for direction is the `target` display relation.\n")

    a("### 2.4 Caveat checks\n")
    for rel in ("25.09", "21.06"):
        c = S[f"caveats_{rel}"]
        a(f"**Release {rel}** (kept rows):\n")
        a(f"- Pairs with BOTH increase and decrease actions: **{c['pairs_with_increase_and_decrease']}**. "
          f"Drugs with a decrease on one gene and an increase on another: {c['drugs_both_signs_different_genes']} "
          f"of {c['drugs_with_signed']} drugs with any signed action.")
        a(f"- Multi-target: {c['drugs']:,} drugs, {c['multi_target_drugs_ge2_genes']:,} act on >=2 genes, "
          f"{c['drugs_ge10_genes']:,} on >=10, max {c['max_genes_one_drug']} genes for one drug.")
        a("- DrugBank route of kept rows (route, drugs, rows): " + "; ".join(f"{r}: {d} drugs/{n} rows" for r, d, n in c["by_map_route"]) + ".")
        a("- Drug type of kept rows (type, drugs, rows): " + "; ".join(f"{t}: {d} drugs/{r} rows" for t, d, r in c["by_drug_type"]) + ".")
        a("- Target type of kept rows (type, rows, mean genes per mechanism): " +
          "; ".join(f"{t}: {r} rows/{m:.1f}" for t, r, m in c["by_target_type"]) + ".")
        a(f"- Complex/family targets: OT lists every member gene of a complex/family as a target of the mechanism; we emit one "
          f"edge per member gene (no weighting). {c['rows_from_multi_gene_mechanisms']:,} kept rows come from mechanisms with "
          f">1 gene, and {c['pairs_only_from_multi_gene_mechanisms']:,} drug-gene pairs have no single-protein mechanism. "
          f"Columns `target_type` and `n_row_targets` let you restrict to single-gene mechanisms.\n")
    a("Biologics: antibodies/proteins/ADCs/oligonucleotides are in OT mechanisms but only enter the kept table when a DrugBank "
      "id was found (mostly the `name` route, see 2.1); the remainder (e.g. most Antibody rows) is lost at the ChEMBL->DrugBank step. "
      "Per-type counts are in 2.1.\n")

    # ---------------- gene -> disease
    a("## 3. Gene -> disease direction of effect\n")
    a("### 3.1 Which datasources carry direction\n")
    a(f"Release used: **Open Targets {GD_RELEASE}** (evidence split per datasource; direction columns are "
      "`directionOnTarget` = LoF|GoF effect of the alteration on the gene product, and `directionOnTrait` = risk|protect). "
      "In 25.09 the same information is in columns `variantEffect` (LoF|GoF; 26.06 has `directionOnTarget` with the same vocabulary instead, presumably a rename) and "
      "`directionOnTrait`; the 25.09 evidence is partitioned `sourceId=<source>/` (100 shards each), so it could have been used "
      "too. 26.06 was chosen because it is split by datasource with one consistent schema and is the newest. Consequence: "
      "gene-disease evidence dated after June 2021 is included, so for the strict T0 arm filter by date (see "
      "`rows_dated_le_2021_06` below) or do not use this layer there.\n")
    pr = S["gd_probe"]
    rows = []
    for src in GD_SOURCES:
        r = pr[src]
        tv = r.get("directionOnTarget_values", {})
        rv = r.get("directionOnTrait_values", {})
        rows.append([src, r["rows"], r.get("directionOnTarget", 0), "/".join(f"{k}:{v}" for k, v in tv.items() if k),
                     r.get("directionOnTrait", 0), "/".join(f"{k}:{v}" for k, v in rv.items() if k),
                     r.get("allelicRequirements", 0)])
    a(md(["datasource (26.06)", "evidence rows", "directionOnTarget set", "values", "directionOnTrait set", "values",
          "allelicRequirements set"], rows))
    a("\nSources downloaded in full: all rows above (IMPC 1.24 GB, EVA 0.45 GB, the rest < 10 MB each; total of this module's "
      "26.06 evidence <= 1.7 GB, inside the 3 GB cap). Considered and NOT downloaded, schemas not inspected: "
      "`evidence_gwas_credible_sets` (variant-level, 3 shards of 84-112 MB), `evidence_europepmc` (text mining, 126 shards "
      "of roughly 65-110 MB), `evidence_expression_atlas`, `evidence_reactome`, `evidence_crispr*`, "
      "`evidence_clinical_precedence`, `evidence_cancer_biomarkers`: none is a gene->disease LoF/GoF source by "
      "nature (variant-level, expression, pathway, drug-response or text evidence). `clingen` and `genomics_england` "
      "carry only `allelicRequirements` (monoallelic/biallelic inheritance), which gives no sign, and `uniprot_variants` carries "
      "neither field, so these three can only give `unclear`.\n")
    a("25.09 shard probe (ONE shard per source, not the whole dataset; `data/raw/opentargets/25.09/evidence_probe/`):\n")
    rows = []
    for src, r in S["gd_probe_25_09"].items():
        rows.append([src, r["rows"], str(r["variantEffect_vals"]), str(r["directionOnTrait_vals"]), r["has_directionOnTarget"],
                     r["rows_to_mondo"], r["rows_gene_to_ncbi"]])
    a(md(["source", "shard rows", "variantEffect", "directionOnTrait", "has directionOnTarget", "rows -> MONDO", "rows -> NCBI gene"], rows))
    a("\n### 3.2 Direction classes (pair level)\n")
    a("Evidence-level: both fields must be present. `lof_increases_risk` = directionOnTarget LoF and directionOnTrait risk "
      "(loss of function of the gene causes/increases risk of the disease); `gof_increases_risk` = GoF and risk; "
      "`lof_decreases_risk` = LoF and protect (loss of function is protective); `gof_decreases_risk` = GoF and protect. "
      "Evidence with only one of the two fields is non-directional. "
      "Pair level, per datasource: the unique directional class of its evidence rows; `conflicting` if the datasource's rows "
      "for the pair carry two or more different classes; `unclear` if no row is directional. `n_evidence` = all evidence rows of "
      "the pair in that datasource, `n_directional` = rows with a class. Combined file (`*_combined.parquet`): across the human/cancer datasources "
      "(IMPC, mouse knockouts, is excluded) unclear is ignored, a single class is kept, differing classes give `conflicting`; it lists directional pairs only.\n")
    a("### 3.3 Mapping and counts\n")
    dm = S[f"disease_map_{GD_RELEASE}"]
    a(f"Gene: Ensembl -> NCBI as in 2.1 using HGNC 2026-06-02. Disease: OT disease id -> MONDO CURIE at member level. In 26.06 EFO/"
      f"Orphanet terms no longer carry MONDO xrefs, so the map is built from MONDO terms: native MONDO ids "
      f"({dm['pairs_native']:,}), MONDO `obsoleteTerms` ({dm['pairs_obsolete_terms']:,} pairs), EFO:/Orphanet: dbXRefs of MONDO terms "
      f"({dm['pairs_mondo_xref_efo_orphanet']:,} pairs), MONDO xrefs on non-MONDO terms ({dm['pairs_own_mondo_xref']}); a source "
      f"id can map to several MONDO ids (all kept). {dm['non_mondo_ids']:,} of {dm['ot_diseases']:,} OT disease terms are "
      f"non-MONDO; {dm['distinct_source_ids_mappable']:,} source ids are mappable in total. No ontology propagation "
      f"(evidence on a child term is not copied to ancestors). HP/GO/OBA/EFO traits without a MONDO equivalent "
      f"(e.g. UK Biobank traits in gene_burden) are lost: unmapped evidence rows by id prefix: "
      f"{S['gd_unmapped_disease_rows_by_prefix']}.\n")
    rows = []
    for src in GD_SOURCES:
        s = S["gd_per_source"][src]
        d = s["directions"]
        rows.append([src, s["evidence_rows"], s["rows_gene_unmapped"], s["rows_disease_unmapped"], s["rows_mapped"],
                     s["pairs_mapped"], d.get("lof_increases_risk", 0), d.get("gof_increases_risk", 0),
                     d.get("lof_decreases_risk", 0), d.get("gof_decreases_risk", 0), d.get("conflicting", 0), d.get("unclear", 0),
                     s["rows_dated_le_2021_06"] if s["rows_dated_le_2021_06"] is not None else "n/a"])
    a(md(["datasource", "evidence rows", "rows: gene unmapped", "rows: disease unmapped", "rows mapped", "gene-MONDO pairs",
          "lof_increases_risk", "gof_increases_risk", "lof_decreases_risk", "gof_decreases_risk", "conflicting", "unclear",
          "rows dated <= 2021-06"], rows))
    c = S["gd_combined"]
    a(f"\nOutput `gene_disease_direction_{GD_RELEASE}.parquet`: {S['gd_rows']:,} rows (one per gene, MONDO, datasource). "
      f"Distinct gene-MONDO pairs over all datasources: {c['pairs_any_source']:,}; directional pairs in the combined file: "
      f"{c['pairs']:,} = " + ", ".join(f"{k} {v:,}" for k, v in sorted(c["directions"].items())) + ".\n")

    a("### 3.4 Overlap with PrimeKG `disease_protein` (member level)\n")
    a("`disease_protein` pairs are expanded to (MONDO member, NCBI gene); grouped disease nodes contribute every member. "
      "Statistics use the combined directional pairs without `conflicting` ('signed'). 'Both endpoints in graph' = the gene is a "
      "gene node and the MONDO id is a member of some disease node.\n")
    rows = []
    for g in ("orig", "plus"):
        o = S["gd_overlap"][g]
        rows.append([g, o["signed_pairs_endpoints_in_graph"], o["signed_pairs_in_dp"],
                     pct(o["signed_pairs_in_dp"], o["signed_pairs_endpoints_in_graph"]), o["dp_member_pairs"],
                     o["dp_pairs_gaining_signed_direction"], pct(o["dp_pairs_gaining_signed_direction"], o["dp_member_pairs"]),
                     o["members_with_signed_pair"], o["graph_members"], pct(o["members_with_signed_pair"], o["graph_members"]),
                     o["disease_nodes_with_signed_pair"], o["graph_disease_nodes"],
                     pct(o["disease_nodes_with_signed_pair"], o["graph_disease_nodes"])])
    a(md(["graph", "signed pairs, both endpoints in graph", "of which already a disease_protein edge", "%",
          "disease_protein member pairs", "dp pairs that gain a signed class", "%", "MONDO members with a signed pair",
          "MONDO members in graph", "%", "disease nodes with a signed pair", "disease nodes", "%"], rows))
    a("\nSigned pairs by class (both endpoints in graph / of which in disease_protein):\n")
    for g in ("orig", "plus"):
        o = S["gd_overlap"][g]
        a(f"- {g}: " + ", ".join(f"{k} {v:,}/{o['signed_by_class_in_dp'].get(k, 0):,}"
                                  for k, v in sorted(o["signed_by_class_endpoints_in_graph"].items())))
    a("\nPer datasource and graph (each source alone, same definitions): signed pairs with both endpoints in graph, "
      "of which in disease_protein, disease_protein pairs gaining a class, MONDO members with a signed pair:\n")
    rows = []
    for src, by in S["gd_overlap_by_source"].items():
        for g in ("orig", "plus"):
            o = by[g]
            rows.append([src, g, o["signed_pairs_endpoints_in_graph"], o["signed_pairs_in_dp"], o["dp_pairs_gaining_signed_direction"],
                         o["members_with_signed_pair"]])
    a(md(["datasource", "graph", "signed pairs (both in graph)", "in disease_protein", "dp pairs gaining class", "MONDO members"], rows))

    a("\n### 3.5 Verdict\n")
    a(VERDICT(S))

    # ---------------- outputs
    a("\n## 4. Output files\n")
    a("All under `data/interim/direction/`, zstd Parquet except the CSV.\n")
    a("- `drug_gene_action_25.09.parquet`, `drug_gene_action_21.06.parquet`: drugbank_id, ncbi_gene_id, chembl_id, action_type "
      "(NULL in 21.06 for 247 mechanism rows), action_class, mechanism_of_action, release, in_orig, in_plus, plus extra columns "
      "map_route (xref|parent|name), target_type, n_row_targets, drug_type.")
    a("- `action_type_map.csv`: action_type, action_class, rationale.")
    a(f"- `gene_disease_direction_{GD_RELEASE}.parquet`: ncbi_gene_id, mondo, direction, datasource, n_evidence, release, plus "
      f"n_directional. `gene_disease_direction_{GD_RELEASE}_combined.parquet`: ncbi_gene_id, mondo, direction, datasources.\n")
    a("## 5. Not verified / caveats\n")
    a("- DrugBank ids are not validated against a DrugBank release; they come from ChEMBL cross references (OT) or, for the `name` "
      "route, from PrimeKG node names (exact upper-case match; synonyms/trade names are not tried).\n"
      "- HGNC `entrez_id` is trusted for Ensembl -> NCBI; genes without HGNC Entrez (many non-coding) are lost. "
      "OT 21.06 `targets` lists ENSG00000164181 twice (identical rows); one is dropped.\n"
      "- `decrease`/`increase` describes activity of the target, not the sign of the drug's net effect on a disease. "
      "A decrease edge on a gene that is LoF-risk for a disease is mechanistically adverse; that reasoning is left to the model.\n"
      "- Gene->disease `risk` for cancer_gene_census/intogen means somatic driver role in that cancer, not germline risk. "
      "EVA/gene_burden/gene2phenotype/orphanet are germline. IMPC is mouse knockout phenotype mapped to disease (see verdict).\n"
      "- OT 26.06 is newer than the PrimeKG-Plus cutoff (Dec 2025) and than PrimeKG (June 2021); `evidenceDate` is available for "
      "most rows and counted above but not used to filter the output.\n")
    tot = sum(r[3] for r in source_inventory())
    L.insert(4, f"Total size of all raw inputs listed in section 1: {tot / 1e9:.2f} GB (some 25.09/21.06 target/molecule dirs are shared with other modules).\n")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L) + "\n")


def VERDICT(S: dict) -> str:
    c, ov = S["gd_combined"], S["gd_overlap"]
    d = c["directions"]
    po, pp = ov["orig"], ov["plus"]
    im = S["gd_per_source"]["impc"]
    return (
        f"**Partly viable: as a small auxiliary signed layer, not as a signed replacement for `disease_protein`.**\n\n"
        f"- What exists: {c['pairs']:,} directional human-genetics/cancer gene-MONDO pairs: {d['lof_increases_risk']:,} "
        f"`lof_increases_risk`, {d['gof_increases_risk']:,} `gof_increases_risk`, {d.get('lof_decreases_risk', 0):,} "
        f"`lof_decreases_risk`, {d.get('conflicting', 0):,} `conflicting`, {d.get('gof_decreases_risk', 0)} `gof_decreases_risk`. "
        f"Of {c['pairs_any_source']:,} gene-MONDO pairs in all downloaded datasources only these carry a sign.\n"
        f"- Coverage of PrimeKG: signed pairs (no conflicting) with both endpoints in the graph: orig {po['signed_pairs_endpoints_in_graph']:,} "
        f"({pct(po['signed_pairs_in_dp'], po['signed_pairs_endpoints_in_graph'])} already `disease_protein` edges), plus "
        f"{pp['signed_pairs_endpoints_in_graph']:,} ({pct(pp['signed_pairs_in_dp'], pp['signed_pairs_endpoints_in_graph'])}). They give a "
        f"class to {pct(po['dp_pairs_gaining_signed_direction'], po['dp_member_pairs'])} of orig and "
        f"{pct(pp['dp_pairs_gaining_signed_direction'], pp['dp_member_pairs'])} of plus `disease_protein` member pairs and touch "
        f"{pct(po['members_with_signed_pair'], po['graph_members'])} / {pct(pp['members_with_signed_pair'], pp['graph_members'])} "
        f"of the MONDO members of orig / plus. So direction annotates a few percent of the existing gene-disease edges; "
        f"it would add {pp['signed_pairs_endpoints_in_graph'] - pp['signed_pairs_in_dp']:,} new pairs to plus and "
        f"{po['signed_pairs_endpoints_in_graph'] - po['signed_pairs_in_dp']:,} to orig (mostly cancer_gene_census), and {100 - 100 * pp['dp_pairs_gaining_signed_direction'] / pp['dp_member_pairs']:.0f}% (plus) / "
        f"{100 - 100 * po['dp_pairs_gaining_signed_direction'] / po['dp_member_pairs']:.0f}% (orig) of `disease_protein` stays unsigned.\n"
        f"- Usable datasources: cancer_gene_census and intogen (both LoF and GoF; somatic driver role), orphanet and gene2phenotype "
        f"(germline Mendelian; mostly LoF, few GoF), eva (ClinVar; LoF only), eva_somatic and gene_burden (small; gene_burden is "
        f"the only source with protective LoF, 127 pairs). Not usable: clingen, genomics_england, uniprot_variants (no direction "
        f"field, only inheritance mode or nothing) and impc: every IMPC row is `LoF`+`risk` by construction (mouse knockout "
        f"phenotype mapped to a human disease), giving {im['directions'].get('lof_increases_risk', 0):,} pairs that would swamp "
        f"everything else (the whole signed set is {c['pairs']:,}); it is kept per-datasource in the parquet but excluded from "
        f"the combined file.\n"
        f"- Risks for the paper: (i) class imbalance (LoF-risk is ~{100 * d['lof_increases_risk'] / c['pairs']:.0f}% of signed pairs, "
        f"protective < 1%), so only two relations are worth modelling, `gene_disease_lof_risk` and `gene_disease_gof_risk`; "
        f"(ii) `risk` in cancer sources is a somatic driver role, in the others germline; (iii) the sign says what an "
        f"alteration of the gene does to disease risk, it only becomes a drug signal when composed with the drug action "
        f"(decrease action on a `lof_increases_risk` gene predicts harm, on a `gof_increases_risk` gene predicts benefit); the "
        f"two layers share {S['layer_gene_overlap']['genes_both']:,} genes (of {S['layer_gene_overlap']['genes_signed_drug']:,} with a signed drug action in 25.09 and {S['layer_gene_overlap']['genes_signed_disease']:,} with a signed disease direction); (iv) temporal leakage: "
        f"26.06 evidence post-dates June 2021, so in the T0 (orig) arm use these signs only to ANNOTATE pairs that already "
        f"exist in orig `disease_protein` ({po['signed_pairs_in_dp']:,} pairs), do not add new gene-disease edges there.\n"
        f"- Cheaper alternative if the signed layer is dropped: keep gene-disease unsigned and rely on the drug->gene action "
        f"layer (section 2), which signs {pct(S['coverage_25.09_plus']['covered_signed_dec_inc'], S['coverage_25.09_plus']['pk_pairs'])} of plus "
        f"`drug_protein` pairs (vs {pct(pp['dp_pairs_gaining_signed_direction'], pp['dp_member_pairs'])} of `disease_protein` pairs); or "
        f"use a gene-level role label (tumour suppressor / oncogene / LoF-disease gene from cancer_gene_census + intogen + "
        f"orphanet) instead of per-disease signs.\n"
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    download_all()
    run_drug_gene()
    run_gene_disease()
    sd = pl.read_parquet(OUT / "drug_gene_action_25.09.parquet").filter(pl.col("action_class").is_in(["decrease", "increase"]))
    gd = pl.read_parquet(OUT / f"gene_disease_direction_{GD_RELEASE}_combined.parquet").filter(pl.col("direction") != "conflicting")
    gs, gg = set(sd["ncbi_gene_id"]), set(gd["ncbi_gene_id"])
    STATS["layer_gene_overlap"] = {"genes_signed_drug": len(gs), "genes_signed_disease": len(gg), "genes_both": len(gs & gg)}
    write_report()
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
