"""Harmonized drug-disease LABEL layers: MeDIC, Every Cure list, RepurposeDrugs, and the two graphs.

Run: `uv run python -m bpr.labels` (downloads pinned raw files if missing, rebuilds everything).
Canonical IDs: drug = DrugBank 'DBxxxxx', disease = MONDO CURIE 'MONDO:0005044' at MEMBER level.
Outputs: data/interim/labels/*.parquet and the AUTO region of docs/reports/labels.md.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import zipfile
from collections import defaultdict
from datetime import date
from pathlib import Path

import polars as pl
import requests

from bpr.kg import INTERIM, RAW, ROOT

OUT = INTERIM / "labels"
REPORT = ROOT / "docs" / "reports" / "labels.md"
MEDIC = RAW / "medic"
RD_CSV = RAW / "primekg_plus/PrimeKG-Plus_release/source_prep/repurposed_drug/outputs/20260405-RepurposedDrug_Indication.csv"
AREA_DIR = RAW / "txgnn" / "disease_files"
AREAS = ["cell_proliferation", "mental_health", "cardiovascular", "anemia", "adrenal_gland",  # BioPathNet five
         "autoimmune", "diabetes", "metabolic_disorder", "neurodigenerative"]

EC_COMMIT = "ac939696773dfcf2d3dd9801981bff2ca3fc8fcd"
EC_URL = f"https://huggingface.co/datasets/everycure/indications-list/resolve/{EC_COMMIT}/data/train-00000-of-00001.parquet"
EC_FILE = RAW / "everycure_indications" / EC_COMMIT[:8] / "train-00000-of-00001.parquet"
EC_SHA256 = "0c2747a9b8badfeaf47526b1f40abd4a64f6803da21bfd0b611fd60e2668ade2"
MONDO_TAG = "v2026-12-01"
MONDO_URL = f"https://github.com/monarch-initiative/mondo/releases/download/{MONDO_TAG}/mondo.obo"
MONDO_FILE = RAW / "mondo" / MONDO_TAG / "mondo.obo"
MONDO_SHA256 = "925a531c463303ea2c00e00ba9c9b36a9651ffcea288134f0bc5c40ee50d65b9"
WD_DIR = RAW / "wikidata"  # snapshot dated by first fetch; later runs reuse the newest cached file
FDA_URL = "https://download.open.fda.gov/drug/drugsfda/drug-drugsfda-0001-of-0001.json.zip"
FDA_FILE = RAW / "openfda" / "drug-drugsfda-0001-of-0001.json.zip"  # live file, cached; checksum in report
UA = {"User-Agent": "bpr-research/0.1 (academic research)"}

REL_ALL = ["indication", "contraindication", "off-label use"]
SOURCES = ["orig", "plus", "medic", "ec", "repurposedrugs"]
CUTOFF = date(2021, 6, 30)
DB_RE, MONDO_RE = r"^DB\d{5}$", r"^MONDO:\d{7}$"


# ----------------------------------------------------------------------------- downloads
def _download(url: str, dest: Path, sha256: str | None = None, headers: dict | None = None) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with requests.get(url, stream=True, timeout=120, headers=headers or UA) as r:
        r.raise_for_status()
        with open(part, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    if sha256:
        assert hashlib.sha256(part.read_bytes()).hexdigest() == sha256, f"checksum mismatch {dest}"
    os.replace(part, dest)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_raw() -> Path:
    """Download pinned raw inputs if missing. Returns the Wikidata CAS->DrugBank snapshot path."""
    _download(EC_URL, EC_FILE, EC_SHA256)
    _download(MONDO_URL, MONDO_FILE, MONDO_SHA256)
    _download(FDA_URL, FDA_FILE)
    snaps = sorted(WD_DIR.glob("*/cas_drugbank.json")) if WD_DIR.exists() else []
    if not snaps:
        q = "SELECT ?cas ?db WHERE { ?i wdt:P231 ?cas ; wdt:P715 ?db . }"
        r = requests.get("https://query.wikidata.org/sparql", params={"query": q, "format": "json"}, headers=UA, timeout=170)
        r.raise_for_status()
        p = WD_DIR / date.today().isoformat() / "cas_drugbank.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(r.text)
        snaps = [p]
    return snaps[-1]


# ----------------------------------------------------------------------------- MONDO
class Mondo:
    """Parsed mondo.obo: term table, obsolete->replaced_by, and exact (MONDO:equivalentTo) xref -> MONDO ids."""

    def __init__(self, path: Path):
        self.name: dict[str, str] = {}
        self.obsolete: dict[str, list[str]] = {}  # obsolete id -> replaced_by MONDO ids
        self.consider: dict[str, list[str]] = {}
        self.equiv: dict[str, set[str]] = defaultdict(set)  # 'UMLS:C0018802' -> {MONDO CURIE}
        for block in path.read_text().split("\n\n"):
            if not block.startswith("[Term]") or "\nid: MONDO:" not in block:
                continue
            tid, obs, repl, cons, xr = None, False, [], [], []
            for ln in block.split("\n"):
                if ln.startswith("id: "):
                    tid = ln[4:]
                elif ln.startswith("name: "):
                    self.name[tid] = ln[6:]
                elif ln == "is_obsolete: true":
                    obs = True
                elif ln.startswith("replaced_by: MONDO:"):
                    repl.append(ln[13:])
                elif ln.startswith("consider: MONDO:"):
                    cons.append(ln[10:])
                elif ln.startswith("xref: ") and 'source="MONDO:equivalentTo"' in ln:
                    xr.append(ln[6:].split(" ")[0])
            if obs:
                self.obsolete[tid] = repl
                self.consider[tid] = cons
            else:
                for x in xr:
                    self.equiv[x].add(tid)

    def current(self, m: str) -> tuple[str | None, str]:
        """MONDO CURIE -> (current id or None, status)."""
        if m not in self.name:
            return None, "mondo_unknown"
        if m not in self.obsolete:
            return m, "mondo_native"
        seen = 0
        while m in self.obsolete and seen < 5:
            r = self.obsolete[m]
            if len(r) != 1:
                return None, "mondo_obsolete_no_single_replacement"
            m, seen = r[0], seen + 1
        return (m, "mondo_replaced") if m in self.name and m not in self.obsolete else (None, "mondo_obsolete_no_single_replacement")

    def map(self, cid) -> tuple[str | None, str]:
        """Any disease CURIE -> (MONDO CURIE | None, method). Only unique exact xrefs are accepted."""
        if not isinstance(cid, str) or ":" not in cid or not re.match(r"^[A-Za-z]+:\S+$", cid):
            return None, "bad_id"
        if cid.startswith("MONDO:"):
            return self.current(cid)
        c = self.equiv.get(cid, set())
        prefix = cid.split(":")[0].lower()
        if len(c) == 1:
            return next(iter(c)), f"xref_{prefix}"
        return None, f"xref_{prefix}_ambiguous" if c else f"xref_{prefix}_missing"


# ----------------------------------------------------------------------------- drug crosswalk
def _parse_ids(s) -> list[str]:
    return re.findall(r"'([A-Za-z\.]+:[^']+)'", s) if isinstance(s, str) else []


class DrugXwalk:
    """Raw MeDIC/EC drug id -> DrugBank ID. Documented sources only; exact (casefolded) name match as last resort."""

    def __init__(self, druglist: pl.DataFrame, ec: pl.DataFrame, graph_drugs: pl.DataFrame):
        self.dl = druglist.with_row_index("pos")
        rows = self.dl.to_dicts()
        self.row_dbs: list[set[str]] = []
        self.id2rows: dict[str, set[int]] = defaultdict(set)
        self.cas2dbs: dict[str, set[str]] = defaultdict(set)  # from rows with exactly one DrugBank id, non-combination
        for r in rows:
            ids = set(_parse_ids(r["alternate_ids"])) | {r["curie"]}
            dbs = {i[9:] for i in ids if re.match(r"^DRUGBANK:DB\d{5}$", i)}  # DBSALT* ids are salts, not drugs
            self.row_dbs.append(dbs)
            for i in ids:
                self.id2rows[i].add(r["pos"])
            if len(dbs) == 1 and r["combination_therapy"] != "TRUE":
                for i in ids:
                    if i.startswith("CAS:"):
                        self.cas2dbs[i[4:]] |= dbs
        e = ec.filter(pl.col("drugbank_id").str.contains(DB_RE)).group_by("translator_id").agg(pl.col("drugbank_id").unique())
        self.ec: dict[str, list[str]] = dict(zip(e["translator_id"], e["drugbank_id"]))
        g = graph_drugs.with_columns(pl.col("name").str.to_lowercase().str.strip_chars().alias("k"))
        g = g.group_by("k").agg(pl.col("id").unique())
        self.name2db = {k: ids[0] for k, ids in zip(g["k"], g["id"]) if len(ids) == 1}
        self.graph_name = dict(zip(graph_drugs["id"], graph_drugs["name"].str.to_lowercase().str.strip_chars()))

    def map(self, raw: str, label: str | None) -> tuple[str | None, str, int | None, dict]:
        """-> (drugbank, method, druglist_row_pos, candidates-by-method)."""
        lab = (label or "").lower().strip()
        cands: dict[str, str] = {}
        pos = None
        rows = self.id2rows.get(raw, set())
        if re.match(r"^DRUGBANK:DB\d{5}$", raw):
            cands["direct_drugbank"] = raw[9:]
        if len(self.ec.get(raw, [])) == 1:
            cands["ec_translator_id"] = self.ec[raw][0]
        combo = False
        if rows:
            pos = min(rows)
            combo = all(self.dl["combination_therapy"][p] == "TRUE" for p in rows)
            dbs = set().union(*(self.row_dbs[p] for p in rows))
            if not combo:
                if len(dbs) == 1:
                    cands["druglist_unique"] = next(iter(dbs))
                elif len(dbs) > 1:
                    hit = [d for d in dbs if self.graph_name.get(d) == lab]
                    if len(hit) == 1:
                        cands["druglist_multi_name"] = hit[0]
        if lab in self.name2db and not combo:
            cands["name_exact_graph"] = self.name2db[lab]
        if cands:  # majority vote over methods; ties and method label follow the priority order
            order = ["direct_drugbank", "ec_translator_id", "druglist_unique", "druglist_multi_name", "name_exact_graph"]
            votes = defaultdict(int)
            for v in cands.values():
                votes[v] += 1
            win = max(votes.values())
            m, db = next((m, cands[m]) for m in order if m in cands and votes[cands[m]] == win)
            return db, m + ("+conflict" if len(votes) > 1 else ""), pos, cands
        if combo:
            return None, "unmapped_combination_product", pos, cands
        if rows and any(self.row_dbs[p] for p in rows):
            return None, "unmapped_druglist_ambiguous", pos, cands
        return None, "unmapped_no_drugbank", pos, cands


# ----------------------------------------------------------------------------- MeDIC
def _bool(s) -> bool:
    return str(s).strip().upper().startswith("TRUE")


def build_medic(mondo: Mondo, xw: DrugXwalk, fda: dict[str, date], st: dict) -> pl.DataFrame:
    import pandas as pd

    ind = pd.read_excel(MEDIC / "indicationList.xlsx", dtype=str)
    con = pd.read_excel(MEDIC / "contraindicationList.xlsx", dtype=str)
    assert len(ind) == 10224 and len(con) == 3981, (len(ind), len(con))
    ind["relation"], con["relation"] = "indication", "contraindication"
    ind["xlsx_row"], con["xlsx_row"] = ind.index + 2, con.index + 2  # 1-based sheet row incl. header
    regs = {"FDA": "US", "EMA": "EU", "PMDA": "JP"}
    ind["regions"] = ind.apply(lambda r: [v for k, v in regs.items() if pd.notna(r[k])], axis=1)
    con["regions"] = [[] for _ in range(len(con))]  # contraindication sheet has no region columns
    keep = ["xlsx_row", "relation", "final normalized drug id", "final normalized drug label",
            "final normalized disease id", "final normalized disease label", "regions"]
    df = pd.concat([ind[keep], con[keep]], ignore_index=True)
    df.columns = ["xlsx_row", "relation", "raw_drug_id", "drug_label", "raw_disease_id", "disease_label", "regions"]
    assert df["raw_drug_id"].notna().all() and df["raw_disease_id"].notna().all()

    dl = xw.dl
    rows = []
    drug_cache: dict = {}
    for r in df.itertuples(index=False):
        key = (r.raw_drug_id, r.drug_label)
        if key not in drug_cache:
            drug_cache[key] = xw.map(r.raw_drug_id, r.drug_label)
        db, dm, pos, _ = drug_cache[key]
        mo, mm = mondo.map(r.raw_disease_id)
        fl = dl.row(pos, named=True) if pos is not None else {}
        rows.append({
            "xlsx_row": r.xlsx_row, "relation": r.relation, "raw_drug_id": r.raw_drug_id, "drug_label": r.drug_label,
            "raw_disease_id": r.raw_disease_id, "disease_label": r.disease_label, "regions": r.regions,
            "drugbank_id": db, "drug_map_method": dm, "mondo": mo, "disease_map_method": mm,
            "drug_list_curie": fl.get("curie"),
            "is_allergen": _bool(fl.get("is_allergen")), "is_diagnostic_or_radio": _bool(fl.get("is_radioisotope_or_diagnostic_agent")),
            "is_vaccine_or_antigen": _bool(fl.get("is_vaccine_or_antigen")),
            "_names": [n for n in {r.drug_label, fl.get("drug_name"), fl.get("curie_label")} if n],
        })
    raw = pl.DataFrame(rows, schema_overrides={"xlsx_row": pl.Int64})
    st["medic_raw_rows"] = raw.group_by("relation").len().sort("relation").to_dicts()
    st["medic_drug_map"] = raw.group_by("relation", "drug_map_method").len().sort("relation", "drug_map_method").to_dicts()
    st["medic_disease_map"] = raw.group_by("relation", "disease_map_method").len().sort("relation", "disease_map_method").to_dicts()
    # drug-method agreement: rows where two independent methods both gave a unique answer
    ag = defaultdict(lambda: [0, 0])
    for (raw_id, lab), (_, _, _, c) in drug_cache.items():
        ms = list(c)
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                ag[f"{ms[i]} vs {ms[j]}"][c[ms[i]] == c[ms[j]]] += 1
    st["medic_drug_method_agreement"] = [{"pair": k, "disagree": v[0], "agree": v[1]} for k, v in sorted(ag.items())]

    both = raw.filter(pl.col("drugbank_id").is_not_null() & pl.col("mondo").is_not_null())
    st["medic_rows_both_mapped"] = both.group_by("relation").len().sort("relation").to_dicts()
    both = both.with_columns(pl.col("_names").map_elements(lambda ns: min((fda[n.lower().strip()] for n in ns if n.lower().strip() in fda), default=None), return_dtype=pl.Date).alias("_us"))
    out = both.group_by("drugbank_id", "mondo", "relation").agg(
        pl.col("regions").explode().drop_nulls().unique().sort().alias("regions"),
        pl.col("xlsx_row").sort().alias("source_xlsx_rows"),
        pl.col("drug_label").unique().sort().alias("source_drug_names"),
        pl.col("disease_label").unique().sort().alias("source_disease_names"),
        pl.col("drug_map_method").unique().sort().alias("drug_map_method"),
        pl.col("disease_map_method").unique().sort().alias("disease_map_method"),
        pl.col("raw_drug_id").unique().sort().alias("raw_drug_id"),
        pl.col("raw_disease_id").unique().sort().alias("raw_disease_id"),
        pl.col("drug_list_curie").drop_nulls().unique().sort().alias("drug_list_curie"),
        pl.col("is_allergen").any(), pl.col("is_diagnostic_or_radio").any(), pl.col("is_vaccine_or_antigen").any(),
        pl.col("_us").min().alias("us_first_approval_drugsfda"),
    ).sort("relation", "drugbank_id", "mondo")
    # the drug list has no approval-date columns; US date is an external Drugs@FDA lookup (see report)
    out = out.with_columns(pl.struct(pl.col("us_first_approval_drugsfda").alias("US"), pl.lit(None, pl.Date).alias("EU"),
                                     pl.lit(None, pl.Date).alias("JP")).alias("drug_first_approval_date_by_region")).drop("us_first_approval_drugsfda")
    st["medic_pairs"] = out.group_by("relation").len().sort("relation").to_dicts()
    return out


# ----------------------------------------------------------------------------- Drugs@FDA (external, US dates only)
def load_fda_first_approval() -> tuple[dict[str, date], dict]:
    """casefolded single-ingredient name -> earliest ORIG approval date over NDA/ANDA/BLA records."""
    with zipfile.ZipFile(FDA_FILE) as z:
        data = json.loads(z.read(z.namelist()[0]))
    best: dict[str, date] = {}
    n_app = 0
    for app in data["results"]:
        ds = [s["submission_status_date"] for s in app.get("submissions", [])
              if s.get("submission_type") == "ORIG" and s.get("submission_status") == "AP" and s.get("submission_status_date")]
        if not ds:
            continue
        d = date.fromisoformat(f"{min(ds)[:4]}-{min(ds)[4:6]}-{min(ds)[6:8]}")
        n_app += 1
        for p in app.get("products", []):
            ai = p.get("active_ingredients", [])
            if len(ai) == 1:
                k = ai[0]["name"].lower().strip()
                best[k] = min(best.get(k, d), d)
    return best, {"applications_with_orig_ap_date": n_app, "single_ingredient_names": len(best), "sha256": _sha(FDA_FILE), "bytes": FDA_FILE.stat().st_size}


# ----------------------------------------------------------------------------- Every Cure list
def build_ec(mondo: Mondo, xw: DrugXwalk, ec: pl.DataFrame, st: dict) -> pl.DataFrame:
    st["ec_raw_rows"] = ec.height
    rows = []
    for r in ec.to_dicts():
        db, dm = r["drugbank_id"], "ec_given_drugbank"
        if db is None or not re.match(DB_RE, db):  # null, or a DBSALT* salt id (not a graph drug)
            tag = "ec_missing" if db is None else "ec_dbsalt"
            db, dm, _, _ = xw.map(r["translator_id"], r["drug_name"])
            dm = f"{tag}->{dm}"
        mo, mm = mondo.map(r["target"])
        rows.append({**r, "drugbank_id": db, "drug_map_method": dm, "mondo": mo, "disease_map_method": mm})
    raw = pl.DataFrame(rows)
    st["ec_drug_map"] = raw.group_by("drug_map_method").len().sort("drug_map_method").to_dicts()
    st["ec_disease_map"] = raw.group_by("disease_map_method").len().sort("disease_map_method").to_dicts()
    ok = raw.filter(pl.col("drugbank_id").is_not_null() & pl.col("mondo").is_not_null())
    st["ec_rows_both_mapped"] = ok.height
    out = ok.group_by("drugbank_id", "mondo").agg(
        pl.col("on_label").any(), pl.col("off_label").any(),
        pl.col("ec_id").unique().sort().alias("source_ec_ids"),
        pl.col("drug_name").unique().sort().alias("source_drug_names"),
        pl.col("disease_name").unique().sort().alias("source_disease_names"),
        pl.col("drug_map_method").unique().sort().alias("drug_map_method"),
        pl.col("disease_map_method").unique().sort().alias("disease_map_method"),
        pl.col("translator_id").unique().sort().alias("raw_drug_id"),
        pl.col("target").unique().sort().alias("raw_disease_id"),
    ).with_columns(pl.lit("indication").alias("relation")).sort("drugbank_id", "mondo")
    st["ec_pairs"] = out.height
    st["ec_pairs_both_flags"] = out.filter(pl.col("on_label") & pl.col("off_label")).height
    return out


# ----------------------------------------------------------------------------- RepurposeDrugs
def build_rd(mondo: Mondo, xw: DrugXwalk, wd_path: Path, st: dict) -> pl.DataFrame:
    rd = pl.read_csv(RD_CSV, infer_schema_length=0)
    assert rd.columns == ["cas_reg_no", "umls_cui", "relationship_name"] and rd.height == 448 and set(rd["relationship_name"]) == {"indication"}
    wd = defaultdict(set)
    for b in json.loads(wd_path.read_text())["results"]["bindings"]:
        wd[b["cas"]["value"]].add(b["db"]["value"])
    st["rd_raw_rows"] = rd.height
    st["rd_unique_cas"], st["rd_unique_cui"] = rd["cas_reg_no"].n_unique(), rd["umls_cui"].n_unique()
    rows = []
    for r in rd.to_dicts():
        w, m = wd.get(r["cas_reg_no"], set()), xw.cas2dbs.get(r["cas_reg_no"], set())
        if len(w) == 1:
            db, dm = next(iter(w)), "wikidata_cas" + ("" if not m or m == w else "_DISAGREES_medic")
        elif len(w) > 1 and len(w & m) == 1:
            db, dm = next(iter(w & m)), "wikidata_cas_multi+medic_disambig"
        elif not w and len(m) == 1:
            db, dm = next(iter(m)), "medic_druglist_cas"
        else:
            db, dm = None, "unmapped_cas_ambiguous" if (w or m) else "unmapped_cas_missing"
        mo, mm = mondo.map(f"UMLS:{r['umls_cui']}")
        rows.append({"drugbank_id": db, "drug_map_method": dm, "mondo": mo, "disease_map_method": mm,
                     "raw_drug_id": f"CAS:{r['cas_reg_no']}", "raw_disease_id": f"UMLS:{r['umls_cui']}"})
    raw = pl.DataFrame(rows)
    st["rd_drug_map"] = raw.group_by("drug_map_method").len().sort("drug_map_method").to_dicts()
    st["rd_disease_map"] = raw.group_by("disease_map_method").len().sort("disease_map_method").to_dicts()
    ok = raw.filter(pl.col("drugbank_id").is_not_null() & pl.col("mondo").is_not_null())
    st["rd_rows_both_mapped"] = ok.height
    out = ok.group_by("drugbank_id", "mondo").agg(
        pl.col("drug_map_method").unique().sort(), pl.col("disease_map_method").unique().sort(),
        pl.col("raw_drug_id").unique().sort(), pl.col("raw_disease_id").unique().sort(),
    ).with_columns(pl.lit("indication").alias("relation")).sort("drugbank_id", "mondo")
    st["rd_pairs"] = out.height
    return out


# ----------------------------------------------------------------------------- graph member tables
def build_graph_members(g: str, mondo: Mondo, st: dict) -> pl.DataFrame:
    d = INTERIM / g
    nodes = pl.read_parquet(d / "nodes.parquet")
    e = pl.read_parquet(d / "edges_canonical.parquet").filter(pl.col("relation").is_in(REL_ALL))
    assert (e["x_type"] == "drug").all() and (e["y_type"] == "disease").all()
    drugs = nodes.filter(pl.col("type") == "drug").select(pl.col("idx").alias("x_index"), pl.col("id").alias("drugbank_id"))
    mem = pl.read_parquet(d / "disease_members.parquet").select(
        pl.col("node_index").alias("y_index"), "mondo", (pl.col("node_source") == "MONDO_grouped").alias("from_group"))
    out = e.join(drugs, on="x_index").join(mem, on="y_index").select(
        "drugbank_id", "mondo", "relation", pl.col("y_index").alias("node_index_graph"), pl.col("x_index").alias("drug_node_index"), "from_group")
    cur = {m: mondo.current(m)[0] for m in out["mondo"].unique()}
    out = out.with_columns(pl.col("mondo").replace_strict(cur, default=None, return_dtype=pl.Utf8).alias("mondo_current"))
    out = out.unique(["drugbank_id", "mondo", "relation", "node_index_graph"]).sort("relation", "drugbank_id", "mondo")
    st[f"{g}_edges"] = e.group_by("relation").len().sort("relation").to_dicts()
    st[f"{g}_member_rows"] = out.group_by("relation").agg(pl.len(), pl.col("from_group").sum().alias("rows_from_group"),
                                                         pl.col("mondo_current").is_null().sum().alias("mondo_obsolete_unresolved")).sort("relation").to_dicts()
    st[f"{g}_members_obsolete"] = {"member_mondo_ids": out["mondo"].n_unique(), "obsolete_in_release": sum(1 for m in cur if m in mondo.obsolete),
                                   "unknown_in_release": sum(1 for m in cur if m not in mondo.name and m not in mondo.obsolete)}
    return out


# ----------------------------------------------------------------------------- analysis
def _pairs(df: pl.DataFrame, rel_expr: pl.Expr, mcol: str = "mondo") -> pl.DataFrame:
    return df.select("drugbank_id", pl.col(mcol).alias("mondo"), rel_expr.alias("relation")).drop_nulls().unique()


def md(df: pl.DataFrame) -> str:
    if df.height == 0:
        return "(empty)\n"
    cols = df.columns
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.iter_rows():
        lines.append("| " + " | ".join("" if v is None else (f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v)) for v in row) + " |")
    return "\n".join(lines) + "\n"


def analyse(tabs: dict[str, pl.DataFrame], gm: dict[str, pl.DataFrame], mondo: Mondo, st: dict):
    """tabs: source -> frame(drugbank_id, mondo, relation) at member level (current MONDO ids)."""
    nodes = {g: pl.read_parquet(INTERIM / g / "nodes.parquet") for g in ("orig", "plus")}
    dboth = set(nodes["orig"].filter(pl.col("type") == "drug")["id"]) & set(nodes["plus"].filter(pl.col("type") == "drug")["id"])
    mem = {g: set(tabs[g]["mondo"]) for g in ("orig", "plus")}
    dis_ids = {}
    for g in ("orig", "plus"):
        m = pl.read_parquet(INTERIM / g / "disease_members.parquet")["mondo"].unique().to_list()
        dis_ids[g] = {c for c in (mondo.current(x)[0] for x in m) if c}
    mboth = dis_ids["orig"] & dis_ids["plus"]
    st["scope"] = {"drugs_orig": nodes["orig"].filter(pl.col("type") == "drug").height, "drugs_plus": nodes["plus"].filter(pl.col("type") == "drug").height,
                   "drugs_both": len(dboth), "disease_members_orig": len(dis_ids["orig"]), "disease_members_plus": len(dis_ids["plus"]), "disease_members_both": len(mboth)}
    scopes = {"unrestricted": tabs, "restricted(drug&disease in both graphs)": {
        k: v.filter(pl.col("drugbank_id").is_in(list(dboth)) & pl.col("mondo").is_in(list(mboth))) for k, v in tabs.items()}}
    S = {sc: {s: {r: set(zip(t.filter(pl.col("relation") == r)["drugbank_id"], t.filter(pl.col("relation") == r)["mondo"])) for r in REL_ALL}
              for s, t in ts.items()} for sc, ts in scopes.items()}
    txt, long = [], []
    for sc in S:
        for r in REL_ALL:
            m = [{"source": a, **{b: len(S[sc][a][r] & S[sc][b][r]) for b in SOURCES}} for a in SOURCES]
            txt.append(f"**{r}, {sc}** (diagonal = set size; off-diagonal = intersection)\n\n{md(pl.DataFrame(m))}")
            for a in SOURCES:
                for b in SOURCES:
                    long.append({"scope": sc, "relation": r, "a": a, "b": b, "n_a": len(S[sc][a][r]), "n_b": len(S[sc][b][r]),
                                 "intersection": len(S[sc][a][r] & S[sc][b][r]), "a_only": len(S[sc][a][r] - S[sc][b][r]), "b_only": len(S[sc][b][r] - S[sc][a][r])})
    pl.DataFrame(long).write_parquet(OUT / "labels_overlap.parquet", compression="zstd")
    out = ["### 5.1 Pairwise overlap (unique drug-disease pairs, member level)\n", "\n".join(txt)]
    # new supervision
    rows = []
    for sc in S:
        for r in ("indication", "contraindication"):
            mset = S[sc]["medic"][r]
            any_orig = set().union(*S[sc]["orig"].values())
            any_plus = set().union(*S[sc]["plus"].values())
            others = set().union(*(S[sc][s][x] for s in ("ec", "repurposedrugs") for x in REL_ALL))
            direct = set(zip(*(gm["orig"].filter(~pl.col("from_group") & (pl.col("relation") == r) & pl.col("mondo_current").is_not_null())[c] for c in ("drugbank_id", "mondo_current"))))
            rows.append({"scope": sc, "relation": r, "medic_pairs": len(mset), "in_orig_same_relation": len(mset & S[sc]["orig"][r]),
                         "of_which_only_via_orig_group_node": len((mset & S[sc]["orig"][r]) - direct), "absent_from_orig_(any_relation)": len(mset - any_orig),
                         "absent_from_orig_and_plus": len(mset - any_orig - any_plus), "absent_from_all_other_4": len(mset - any_orig - any_plus - others),
                         "in_orig_other_relation": len((mset & any_orig) - S[sc]["orig"][r])})
    out += ["### 5.2 MeDIC pairs absent from other label sources (candidate new supervision)\n", md(pl.DataFrame(rows))]
    st["new_supervision"] = rows
    # conflicts
    rows = []
    ind_src = {"orig": "orig", "plus": "plus", "medic": "medic", "ec(on-label)": "ec", "repurposedrugs": "repurposedrugs"}
    for sc in S:
        for cs in ("orig", "plus", "medic"):
            c = S[sc][cs]["contraindication"]
            row = {"scope": sc, "contra_source": cs, "contra_pairs": len(c)}
            for lab, s in ind_src.items():
                row[f"also_indication_in_{lab}"] = len(c & S[sc][s]["indication"])
            row["also_indication_in_any"] = len(c & set().union(*(S[sc][s]["indication"] for s in SOURCES)))
            rows.append(row)
    out += ["### 5.3 Contraindication pairs contradicted by an indication for the same pair (conflicts)\n", md(pl.DataFrame(rows))]
    st["conflicts"] = rows
    # TxGNN areas
    area_rows = []
    for a in AREAS:
        ids = pl.read_csv(AREA_DIR / f"{a}.csv", infer_schema_length=0)["node_id"].to_list()
        raw = {f"MONDO:{int(float(x)):07d}" for i in ids for x in i.split("_")}
        cur = {c for c in (mondo.current(m)[0] for m in raw) if c}
        for s in SOURCES:
            for r in REL_ALL:
                p = {x for x in S["unrestricted"][s][r] if x[1] in cur}
                area_rows.append({"area": a + ("" if a in AREAS[:5] else " (not used by BioPathNet)"), "area_members_in_file": len(raw), "source": s, "relation": r, "pairs": len(p),
                                  "drugs": len({x[0] for x in p}), "disease_members": len({x[1] for x in p})})
    ar = pl.DataFrame(area_rows)
    ar.write_parquet(OUT / "labels_per_area.parquet", compression="zstd")
    piv = ar.filter(pl.col("relation") == "indication").pivot(on="source", index=["area", "area_members_in_file"], values="pairs", sort_columns=False)
    pivc = ar.filter(pl.col("relation") == "contraindication").pivot(on="source", index=["area"], values="pairs", sort_columns=False)
    out += ["### 5.4 Labels per TxGNN disease area (unrestricted scope; unique pairs; members = MONDO ids in area file mapped to current MONDO)\n",
            "Indication pairs:\n\n" + md(piv.select(["area", "area_members_in_file"] + SOURCES)),
            "Contraindication pairs:\n\n" + md(pivc.select(["area"] + SOURCES)),
            "Off-label use pairs and distinct drugs/diseases per cell are in `labels_per_area.parquet`.\n"]
    return "\n".join(out), S, dboth, mboth


def temporal_and_spotcheck(medic: pl.DataFrame, S, mondo: Mondo, st: dict) -> str:
    out = []
    r = medic.with_columns(pl.col("drug_first_approval_date_by_region").struct.field("US").alias("us"))
    n_all = r.group_by("relation").len().sort("relation")
    have = r.filter(pl.col("us").is_not_null())
    t = n_all.join(have.group_by("relation").agg(pl.len().alias("with_us_date"),
                   (pl.col("us") > CUTOFF).sum().alias("after_2021-06-30"), (pl.col("us") <= CUTOFF).sum().alias("on_or_before")), on="relation", how="left").fill_null(0)
    t = t.with_columns((pl.col("after_2021-06-30") / pl.col("with_us_date")).round(4).alias("frac_after_among_dated"))
    yrs = have.filter(pl.col("relation") == "indication").group_by(pl.col("us").dt.year().alias("year")).len().sort("year")
    dr = r.group_by("relation").agg(pl.col("drugbank_id").n_unique().alias("drugs"), pl.col("drugbank_id").filter(pl.col("us").is_not_null()).n_unique().alias("drugs_with_us_date"),
                                    pl.col("drugbank_id").filter(pl.col("us") > CUTOFF).n_unique().alias("drugs_first_approved_after")).sort("relation")
    rg = medic.filter(pl.col("relation") == "indication").group_by(pl.col("regions").list.join(",").alias("regions")).len().sort("len", descending=True)
    st["temporal"] = t.to_dicts()
    out += ["### 6.1 MeDIC pairs by first US approval date of the drug (external Drugs@FDA lookup, name match)\n", md(t),
            "Distinct drugs:\n\n" + md(dr), "MeDIC indication pairs by regulatory region of origin (FDA->US, EMA->EU, PMDA->JP):\n\n" + md(rg),
            "Indication pairs by first-approval year (dated pairs only), >=2015:\n\n" + md(yrs.filter(pl.col("year") >= 2015).with_columns(pl.col("year").cast(pl.Utf8)))]
    # spot-check sample: MeDIC-only pairs inside the restricted scope
    sc = "restricted(drug&disease in both graphs)"
    others = set().union(*(S[sc][s][x] for s in ("orig", "plus", "ec", "repurposedrugs") for x in REL_ALL))
    keys = sorted((S[sc]["medic"]["indication"] | S[sc]["medic"]["contraindication"]) - others)
    only = medic.join(pl.DataFrame(keys, schema=["drugbank_id", "mondo"], orient="row"), on=["drugbank_id", "mondo"]).sort("drugbank_id", "mondo", "relation")
    samp = only.sample(25, seed=20261229).select("drugbank_id", "mondo", "relation", "source_drug_names", "source_disease_names", "regions")
    samp = samp.with_columns(pl.col("mondo").map_elements(lambda m: mondo.name.get(m), return_dtype=pl.Utf8).alias("mondo_name"))
    samp.write_parquet(OUT / "medic_spotcheck_sample.parquet", compression="zstd")
    st["medic_only_restricted"] = only.height
    out += [f"### 6.2 Spot-check sample (25 random of {only.height:,} MeDIC-only pairs, restricted scope, seed 20261229)\n",
            md(samp.with_columns(pl.col("source_drug_names").list.join("; "), pl.col("source_disease_names").list.join("; "), pl.col("regions").list.join(",")))]
    return "\n".join(out)


# ----------------------------------------------------------------------------- validation + report
def validate(name: str, df: pl.DataFrame) -> None:
    bad = df.filter(~pl.col("drugbank_id").str.contains(DB_RE))
    assert bad.height == 0, (name, bad.head())
    assert df["mondo"].str.contains(MONDO_RE).all(), name
    assert df.select("drugbank_id", "mondo", "relation").is_unique().all(), f"{name}: duplicate (drug, mondo, relation)"
    assert df["relation"].is_in(REL_ALL).all(), name


def splice(auto: str) -> None:
    b, e = "<!-- AUTO:BEGIN -->", "<!-- AUTO:END -->"
    txt = REPORT.read_text() if REPORT.exists() else f"# labels\n\n{b}\n{e}\n"
    pre, rest = txt.split(b, 1)
    post = rest.split(e, 1)[1]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(f"{pre}{b}\n{auto}\n{e}{post}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wd_path = fetch_raw()
    st: dict = {"mondo_sha256": _sha(MONDO_FILE), "ec_sha256": _sha(EC_FILE), "wikidata_file": str(wd_path.relative_to(ROOT)), "wikidata_sha256": _sha(wd_path),
                "medic_sha256": {f: _sha(MEDIC / f) for f in ("indicationList.xlsx", "contraindicationList.xlsx", "drugList.tsv")}, "rd_sha256": _sha(RD_CSV)}
    mondo = Mondo(MONDO_FILE)
    st["mondo_terms"] = {"live": len(mondo.name) - len(mondo.obsolete), "obsolete": len(mondo.obsolete), "exact_xrefs": sum(len(v) for v in mondo.equiv.values()),
                         "unique_xref_ids": len(mondo.equiv), "ambiguous_xref_ids": sum(1 for v in mondo.equiv.values() if len(v) > 1)}
    pl.DataFrame({"mondo": list(mondo.name), "name": list(mondo.name.values()), "is_obsolete": [m in mondo.obsolete for m in mondo.name],
                  "replaced_by": [mondo.obsolete.get(m, []) for m in mondo.name]}).write_parquet(OUT / "mondo_terms.parquet", compression="zstd")
    pl.DataFrame([(m, x) for x, ms in mondo.equiv.items() for m in ms], schema=["mondo", "xref"], orient="row").write_parquet(OUT / "mondo_exact_xrefs.parquet", compression="zstd")

    druglist = pl.read_csv(MEDIC / "drugList.tsv", separator="\t", infer_schema_length=0)
    assert druglist.height == 3857 and druglist["curie"].is_unique().all()
    ec = pl.read_parquet(EC_FILE)
    assert ec.height == 2780
    gdrugs = pl.concat([pl.read_parquet(INTERIM / g / "nodes.parquet").filter(pl.col("type") == "drug").select("id", "name") for g in ("orig", "plus")]).unique()
    xw = DrugXwalk(druglist, ec, gdrugs)
    fda, st["fda"] = load_fda_first_approval()

    medic = build_medic(mondo, xw, fda, st)
    ec_out = build_ec(mondo, xw, ec, st)
    rd = build_rd(mondo, xw, wd_path, st)
    for n, df in (("medic", medic), ("ec", ec_out), ("rd", rd)):
        validate(n, df)
    medic.write_parquet(OUT / "labels_medic.parquet", compression="zstd")
    ec_out.write_parquet(OUT / "labels_ec.parquet", compression="zstd")
    rd.write_parquet(OUT / "labels_repurposedrugs.parquet", compression="zstd")

    gm = {g: build_graph_members(g, mondo, st) for g in ("orig", "plus")}
    for g, df in gm.items():
        assert df["drugbank_id"].str.contains(DB_RE).all() and df["mondo"].str.contains(MONDO_RE).all() and df["mondo_current"].drop_nulls().str.contains(MONDO_RE).all()
        assert df.select("drugbank_id", "mondo", "relation", "node_index_graph").is_unique().all()
        df.write_parquet(OUT / f"labels_{g}_member.parquet", compression="zstd")

    tabs = {g: df.filter(pl.col("mondo_current").is_not_null()).select("drugbank_id", pl.col("mondo_current").alias("mondo"), "relation").unique() for g, df in gm.items()}
    tabs["medic"] = medic.select("drugbank_id", "mondo", "relation")
    tabs["ec"] = pl.concat([ec_out.filter(pl.col("on_label")).select("drugbank_id", "mondo", pl.lit("indication").alias("relation")),
                            ec_out.filter(pl.col("off_label")).select("drugbank_id", "mondo", pl.lit("off-label use").alias("relation"))]).unique()
    tabs["repurposedrugs"] = rd.select("drugbank_id", "mondo", "relation")
    st["set_sizes"] = [{"source": s, **{r: t.filter(pl.col("relation") == r).height for r in REL_ALL}} for s, t in tabs.items()]
    # RD cross-check: how many RD pairs Plus carries as indication edges
    rdp = set(zip(rd["drugbank_id"], rd["mondo"]))
    pp = {s: set(zip(*(tabs[s].filter(pl.col("relation") == "indication")[c] for c in ("drugbank_id", "mondo")))) for s in ("orig", "plus")}
    st["rd_in_graphs"] = {"rd_pairs": len(rdp), "in_plus_indication": len(rdp & pp["plus"]), "in_orig_indication": len(rdp & pp["orig"])}

    body, S, dboth, mboth = analyse(tabs, gm, mondo, st)
    body += "\n" + temporal_and_spotcheck(medic, S, mondo, st)
    (OUT / "labels_stats.json").write_text(json.dumps(st, indent=1, default=str))
    head = ["### 4. Mapping coverage and set sizes (auto)\n"]
    for k in ("medic_raw_rows", "medic_drug_map", "medic_disease_map", "medic_drug_method_agreement", "medic_rows_both_mapped", "medic_pairs",
              "ec_drug_map", "ec_disease_map", "rd_drug_map", "rd_disease_map", "orig_member_rows", "plus_member_rows", "set_sizes", "scope"):
        v = st[k]
        head.append(f"`{k}`\n\n" + md(pl.DataFrame(v if isinstance(v, list) else [v])))
    head.append("```json\n" + json.dumps({k: st[k] for k in ("mondo_sha256", "ec_sha256", "wikidata_file", "wikidata_sha256", "medic_sha256", "rd_sha256", "mondo_terms", "fda",
                "ec_raw_rows", "ec_rows_both_mapped", "ec_pairs", "ec_pairs_both_flags", "rd_raw_rows", "rd_unique_cas", "rd_unique_cui", "rd_rows_both_mapped", "rd_pairs",
                "rd_in_graphs", "orig_members_obsolete", "plus_members_obsolete", "orig_edges", "plus_edges")}, indent=1, default=str) + "\n```\n")
    splice("\n".join(head) + "\n" + body)
    print("done", OUT)


if __name__ == "__main__":
    main()
