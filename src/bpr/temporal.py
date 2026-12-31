"""Time-sliced 'emerging drug-indication' labels for the temporal benchmark (graph frozen at T0 = OT 21.06).

Stages (all rebuilt by ``main()``): download OT indication/molecule/disease shards per release ->
per-release (drugbank_id, mondo) tables -> first-seen table -> T0 reference set + emerging positives ->
dating audit -> labels_emerging.parquet + docs/reports/temporal.md. See that report for definitions.
"""
from __future__ import annotations

import re
import time
from datetime import date
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from bpr.kg import INTERIM, RAW, ROOT

OT_FTP = "https://ftp.ebi.ac.uk/pub/databases/opentargets/platform"
OT_RAW = RAW / "opentargets"
OUT = INTERIM / "temporal"
REPORT = ROOT / "docs" / "reports" / "temporal.md"

# 21.09/21.11 are not requested but are needed to separate 'curation backfill right after T0'.
RELEASES = ["21.06", "21.09", "21.11", "22.02", "22.06", "22.11", "23.06", "23.12", "24.06", "24.09",
            "25.03", "25.06", "25.09", "25.12", "26.03", "26.06"]
T0_RELEASE = "21.06"
T0_DATE = "2021-06-30"

_ERA_OLD = {"indication": "output/etl/parquet/indication", "known_drug": "output/etl/parquet/knownDrugsAggregated",
            "molecule": "output/etl/parquet/molecule", "disease": "output/etl/parquet/diseases"}
_ERA_MID = {"indication": "output/drug_indication", "known_drug": "output/known_drug",
            "molecule": "output/drug_molecule", "disease": "output/disease"}
_ERA_NEW = {"indication": "output/clinical_indication", "molecule": "output/drug_molecule",
            "disease": "output/disease"}


def layout(release: str) -> dict[str, str]:
    return _ERA_OLD if release < "25" else _ERA_MID if release < "26" else _ERA_NEW


_LINK = re.compile(r'<a href="([^"?/][^"]*\.parquet)">[^<]*</a></td><td align="right">\s*([^<]*?)\s*</td>'
                   r'<td align="right">\s*([^<]*?)\s*</td>')


def _get(url: str, **kw) -> requests.Response:
    for attempt in range(8):
        try:
            r = requests.get(url, timeout=120, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 7:
                raise
            time.sleep(3 * 2 ** attempt)


def _fetch(args) -> None:
    url, dest = args
    if dest.exists():
        return
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(_get(url).content)
    part.replace(dest)


def list_dataset(release: str, key: str) -> list[tuple[str, str, str]]:
    """[(file name, mtime 'YYYY-MM-DD HH:MM', size string)] from the FTP directory listing."""
    base = f"{OT_FTP}/{release}/{layout(release)[key]}/"
    rows = [(n, d, s) for n, d, s in _LINK.findall(_get(base).text)]
    assert rows, f"no shards listed at {base}"
    return rows


def download(release: str, key: str) -> Path:
    """All parquet shards of one OT dataset -> data/raw/opentargets/<release>/<key>/ (key = local dir name)."""
    base = f"{OT_FTP}/{release}/{layout(release)[key]}/"
    names = [r[0] for r in list_dataset(release, key)]
    d = OT_RAW / release / layout(release)[key].rsplit("/", 1)[1]
    d.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(_fetch, [(base + n, d / n) for n in names]))
    assert len(list(d.glob("*.parquet"))) == len(names)
    return d


# ---------------------------------------------------------------------------------------------
# parameters (windows are release labels; both ends inclusive of the upper bound)
# ---------------------------------------------------------------------------------------------
VALID_END = "23.06"      # valid = (T0, VALID_END]
TEST_END = "26.06"       # test  = (VALID_END, TEST_END]
OLD_DRUG_YEARS = 5       # 'drug approved long before T0' = first approval <= 2021 - OLD_DRUG_YEARS
BACKFILL_RELEASES = ["21.09", "21.11", "22.02"]  # first appearance right after T0
SPIKE_X = 3.0            # release is a curation batch if directly-approved new pairs/month > SPIKE_X * median over releases
GENERIC_MIN_DESC = 500   # disease with >= this many MONDO descendants is too unspecific to be a useful target
MONDO_CUR = RAW / "mondo" / "v2026-12-01" / "mondo.obo"
MONDO_T0 = RAW / "mondo" / "v2021-06-01" / "mondo.obo"
MONDO_T0_URL = "https://github.com/monarch-initiative/mondo/releases/download/v2021-06-01/mondo.obo"
DATES_JSON = OT_RAW / "release_dates.json"
CLIN_REPORT = OT_RAW / "26.06" / "clinical_report" / "clinical_report.parquet"
STAGE = {"APPROVAL": 4.0, "PREAPPROVAL": 3.5, "PHASE_3": 3.0, "PHASE_2_3": 2.5, "PHASE_2": 2.0, "PHASE_1_2": 1.5,
         "PHASE_1": 1.0, "EARLY_PHASE_1": 0.5, "IND": 0.5, "PRECLINICAL": 0.0, "UNKNOWN": None}
TRIAL_SOURCES = {"ClinicalTrials", "AACT"}  # every other source (FDA, DailyMed, ATC, EMA, PMDA, TTD ...) is a label/regulator/curated list


def rel_idx(r: str) -> int:
    return RELEASES.index(r)


# ---------------------------------------------------------------------------------------------
# release dates (FTP listing)
# ---------------------------------------------------------------------------------------------
def release_dates() -> dict[str, dict]:
    """release -> {dir_mtime, file_mtime (max over indication shards), date}.

    date = release directory mtime from the FTP root listing, except when it is >60 days after the data files
    (25.03: directory touched 2025-06-16, files 2025-03-17), then the file mtime. Cached in release_dates.json.
    """
    import json

    if DATES_JSON.exists():
        return json.loads(DATES_JSON.read_text())
    root = _get(OT_FTP + "/").text
    dirs = {m[0]: m[1] for m in re.findall(r'<a href="(\d\d\.\d\d)/">[^<]*</a></td><td align="right">(\d{4}-\d\d-\d\d) ', root)}
    out = {}
    for r in RELEASES:
        fm = max(d[:10] for _, d, _ in list_dataset(r, "indication"))
        late = (date.fromisoformat(dirs[r]) - date.fromisoformat(fm)).days > 60
        out[r] = {"dir_mtime": dirs[r], "file_mtime": fm, "date": fm if late else dirs[r]}
    DATES_JSON.write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------------------------
# MONDO ontology
# ---------------------------------------------------------------------------------------------
def parse_obo(path: Path) -> dict:
    """is_a parents, replaced_by (single), alt_id -> primary, obsolete set, xrefs for MONDO terms."""
    parents: dict[str, set[str]] = {}
    replaced: dict[str, str] = {}
    multi: set[str] = set()
    alt: dict[str, str] = {}
    obsolete: set[str] = set()
    xref: dict[str, set[str]] = {}  # OT-style raw id (EFO_1, Orphanet_2, DOID_3) -> MONDO ids, equivalentTo only
    cur, in_term = None, False
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line == "[Term]":
            in_term, cur = True, None
        elif line.startswith("["):
            in_term = False
        elif not in_term:
            continue
        elif line.startswith("id: "):
            cur = line[4:]
            parents.setdefault(cur, set())
        elif cur is None:
            continue
        elif line.startswith("is_obsolete: true"):
            obsolete.add(cur)
        elif line.startswith("replaced_by: "):
            v = line[13:].strip()
            if cur in replaced and replaced[cur] != v:
                multi.add(cur)
            replaced.setdefault(cur, v)
        elif line.startswith("alt_id: "):
            alt[line[8:].strip()] = cur
        elif line.startswith("is_a: MONDO:"):
            parents[cur].add(line[6:].split()[0])
        elif line.startswith(("xref: EFO:", "xref: Orphanet:", "xref: DOID:")) and "MONDO:equivalentTo" in line:
            xref.setdefault(line[6:].split()[0].replace(":", "_"), set()).add(cur)
    for m in multi:  # split terms: no single successor
        replaced.pop(m, None)
    return {"parents": {k: v for k, v in parents.items() if k.startswith("MONDO:")}, "replaced": replaced,
            "alt": alt, "obsolete": obsolete, "xref": xref}


class Mondo:
    """Current-MONDO id space: every id is mapped through alt_id / replaced_by of the newest ontology."""

    def __init__(self, cur_obo: dict, t0_obo: dict):
        self.replaced, self.alt, self.obsolete = cur_obo["replaced"], cur_obo["alt"], cur_obo["obsolete"]
        self.xref = cur_obo["xref"]
        self.parents_cur = self._lift(cur_obo["parents"])
        self.parents_t0 = self._lift(t0_obo["parents"])
        self._anc: dict[int, dict[str, frozenset]] = {0: {}, 1: {}}

    def cur(self, m: str) -> str:
        for _ in range(10):
            m = self.alt.get(m, m)
            r = self.replaced.get(m)
            if r is None:
                return m
            m = r
        return m

    def _lift(self, parents: dict[str, set[str]]) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for c, ps in parents.items():
            c2 = self.cur(c)
            out.setdefault(c2, set()).update(p2 for p2 in map(self.cur, ps) if p2 != c2)
        return out

    def ancestors(self, m: str, t0: bool = False) -> frozenset:
        """Transitive is_a ancestors (excluding m itself and the root MONDO:0000001)."""
        par, memo = (self.parents_t0, self._anc[1]) if t0 else (self.parents_cur, self._anc[0])
        if m in memo:
            return memo[m]
        out: set[str] = set()
        stack = list(par.get(m, ()))
        while stack:
            x = stack.pop()
            if x in out or x == "MONDO:0000001":
                continue
            out.add(x)
            stack.extend(par.get(x, ()))
        memo[m] = frozenset(out)
        return memo[m]


def n_descendants(mondo: Mondo) -> dict[str, int]:
    cnt: dict[str, int] = {}
    for c in mondo.parents_cur:
        for a in mondo.ancestors(c):
            cnt[a] = cnt.get(a, 0) + 1
    return cnt


def load_mondo() -> Mondo:
    if not MONDO_T0.exists():
        MONDO_T0.parent.mkdir(parents=True, exist_ok=True)
        part = MONDO_T0.with_name("mondo.obo.part")
        part.write_bytes(_get(MONDO_T0_URL).content)
        part.replace(MONDO_T0)
    return Mondo(parse_obo(MONDO_CUR), parse_obo(MONDO_T0))


# ---------------------------------------------------------------------------------------------
# per-release snapshot
# ---------------------------------------------------------------------------------------------
import pyarrow.parquet as pq  # noqa: E402
import polars as pl  # noqa: E402


def _dir(release: str, key: str) -> Path:
    return OT_RAW / release / layout(release)[key].rsplit("/", 1)[1]


def _shards(release: str, key: str) -> list[str]:
    fs = sorted(str(p) for p in _dir(release, key).glob("*.parquet"))
    assert fs, f"{release}/{key} not downloaded"
    return fs


def read_indications(release: str) -> pl.DataFrame:
    """Raw OT indication rows: chembl_id, disease_id_raw, max_phase, n_refs, sources.

    <=25.12 `indication`/`drug_indication`: one row per drug with a list of {disease, maxPhaseForIndication,
    references[{source, ids}]}.  26.x `clinical_indication`: one row per (drugId, diseaseId) with
    maxClinicalStage and clinicalReportIds (sources come from the 26.06 clinical_report table for both 26.x releases).
    """
    df = pl.read_parquet(_shards(release, "indication"))
    if release >= "26":
        out = df.select(chembl_id="drugId", disease_id_raw="diseaseId",
                        max_phase=pl.col("maxClinicalStage").replace_strict(STAGE, return_dtype=pl.Float64),
                        n_refs=pl.col("clinicalReportIds").list.len().fill_null(0).cast(pl.Int64),
                        report_ids="clinicalReportIds")
        if CLIN_REPORT.exists():  # 26.03 report ids resolve in the 26.06 report table (checked: 228,607 of 228,632)
            rep = pl.read_parquet(CLIN_REPORT, columns=["id", "source"]).rename({"id": "rid"})
            src = (out.select("chembl_id", "disease_id_raw", rid="report_ids").explode("rid").join(rep, on="rid")
                   .group_by("chembl_id", "disease_id_raw").agg(sources=pl.col("source").drop_nulls().unique().sort().str.join(";")))
            out = out.join(src, on=["chembl_id", "disease_id_raw"], how="left")
        else:
            out = out.with_columns(sources=pl.lit(None, pl.String))
        return out.drop("report_ids")
    e = df.select(chembl_id="id", i="indications").explode("i").drop_nulls("i").unnest("i")
    return e.select(
        "chembl_id", disease_id_raw="disease", max_phase=pl.col("maxPhaseForIndication").cast(pl.Float64),
        n_refs=pl.col("references").list.eval(pl.element().struct.field("ids").list.len()).list.sum().fill_null(0).cast(pl.Int64),
        sources=pl.col("references").list.eval(pl.element().struct.field("source")).list.unique().list.sort().list.join(";"))


def drug_map(release: str) -> pl.DataFrame:
    """chembl_id -> DrugBank id from the release's molecule crossReferences (map or list-of-struct form)."""
    rows = []
    t = pq.read_table(_shards(release, "molecule"), columns=["id", "crossReferences"]).to_pydict()
    for cid, xr in zip(t["id"], t["crossReferences"]):
        for item in xr or []:
            src, ids = (item if isinstance(item, tuple) else (item["source"], item["ids"]))
            if src.lower() == "drugbank":
                rows += [(cid, i) for i in ids or []]
    return pl.DataFrame(rows, schema={"chembl_id": pl.String, "drugbank_id": pl.String}, orient="row").unique()


def disease_map(release: str, xref: dict[str, set[str]]) -> pl.DataFrame:
    """raw OT disease id -> MONDO CURIE(s) as given in this release, with the mapping level used.

    1 id is MONDO_*; 2 own dbXRefs 'MONDO:*'; 3 reverse: a MONDO row lists the raw id in its dbXRefs;
    4 raw id is an obsoleteTerm of a term that maps by 1/2; 5 MONDO.obo (v2026-12-01) `xref ... MONDO:equivalentTo`
    for EFO/Orphanet/DOID ids.  Lowest level wins per raw id (no mixing).
    """
    t = pl.read_parquet(_shards(release, "disease"), columns=["id", "dbXRefs", "obsoleteTerms"])
    own = pl.col("id").str.starts_with("MONDO_")
    l1 = t.filter(own).select(raw="id", mondo=pl.col("id").str.replace("_", ":"))
    xr = t.select(raw="id", x="dbXRefs").explode("x").drop_nulls()
    l2 = xr.filter(pl.col("x").str.to_uppercase().str.starts_with("MONDO:")).select("raw", mondo=pl.concat_str([pl.lit("MONDO:"), pl.col("x").str.slice(6)]))
    l3 = (t.filter(own).select(mondo=pl.col("id").str.replace("_", ":"), x="dbXRefs").explode("x").drop_nulls()
          .filter(~pl.col("x").str.to_uppercase().str.starts_with("MONDO:"))
          .select(raw=pl.col("x").str.replace(":", "_"), mondo="mondo"))
    base = pl.concat([l1, l2]).unique()
    l4 = (t.select(new="id", raw="obsoleteTerms").explode("raw").drop_nulls().join(base.rename({"raw": "new"}), on="new")
          .select("raw", "mondo"))
    l5 = pl.DataFrame([(k, m) for k, v in xref.items() for m in v], schema={"raw": pl.String, "mondo": pl.String}, orient="row")
    allm = pl.concat([l.with_columns(level=pl.lit(i, pl.Int8)) for i, l in enumerate([l1, l2, l3, l4, l5], 1)])
    best = allm.group_by("raw").agg(level=pl.col("level").min())
    return (allm.join(best, on=["raw", "level"]).unique().rename({"raw": "disease_id_raw", "mondo": "mondo_release"}))


def build_snapshot(release: str, mondo: Mondo, dates: dict) -> dict:
    """Write ot_indications_<release>.parquet; return mapping-loss statistics."""
    ind = read_indications(release)
    dm, xm = drug_map(release), disease_map(release, mondo.xref)
    j = ind.join(dm, on="chembl_id", how="left").join(xm, on="disease_id_raw", how="left")
    cmap = {m: mondo.cur(m) for m in j["mondo_release"].drop_nulls().unique().to_list()}
    j = j.with_columns(mondo=pl.col("mondo_release").replace(cmap),
                       is_approved=(pl.col("max_phase") >= 4).fill_null(False))
    ok = j.drop_nulls(["drugbank_id", "mondo"])
    out = ok.select("drugbank_id", "mondo", "chembl_id", "disease_id_raw", "max_phase", "is_approved", "n_refs", "sources",
                    "mondo_release").unique(maintain_order=False).sort("drugbank_id", "mondo", "chembl_id", "disease_id_raw")
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_parquet(OUT / f"ot_indications_{release}.parquet", compression="zstd")
    raw = ind.select("chembl_id", "disease_id_raw").unique()
    unm = (ind.join(xm.select("disease_id_raw").unique(), on="disease_id_raw", how="anti")
           .select("disease_id_raw").unique().with_columns(p=pl.col("disease_id_raw").str.extract(r"^([A-Za-z]+)_")))
    return {
        "release": release, "date": dates[release]["date"], "indication_rows": ind.height, "raw_pairs": raw.height,
        "chembl_ids": ind["chembl_id"].n_unique(), "raw_disease_ids": ind["disease_id_raw"].n_unique(),
        "rows_drug_mapped": j.filter(pl.col("drugbank_id").is_not_null()).select("chembl_id", "disease_id_raw").unique().height,
        "rows_disease_mapped": j.filter(pl.col("mondo").is_not_null()).select("chembl_id", "disease_id_raw").unique().height,
        "rows_both": ok.select("chembl_id", "disease_id_raw").unique().height,
        "unmapped_disease_prefix": dict(unm["p"].value_counts().iter_rows()) if unm.height else {},
        "pairs": out.select("drugbank_id", "mondo").unique().height,
        "pairs_approved": out.filter("is_approved").select("drugbank_id", "mondo").unique().height,
        "disease_level": dict(xm.group_by("level").agg(n=pl.col("disease_id_raw").n_unique()).iter_rows()),
    }


# ---------------------------------------------------------------------------------------------
# first-seen table over the release series
# ---------------------------------------------------------------------------------------------
def pair_first_seen(dates: dict) -> pl.DataFrame:
    frames = []
    for i, r in enumerate(RELEASES):
        frames.append(pl.read_parquet(OUT / f"ot_indications_{r}.parquet")
                      .group_by("drugbank_id", "mondo")
                      .agg(max_phase=pl.col("max_phase").max(), approved=pl.col("is_approved").any())
                      .with_columns(ridx=pl.lit(i, pl.Int8)))
    a = pl.concat(frames)
    fs = a.group_by("drugbank_id", "mondo").agg(
        first_any_idx=pl.col("ridx").min(),
        first_approved_idx=pl.col("ridx").filter(pl.col("approved")).min(),
        first_ge3_idx=pl.col("ridx").filter(pl.col("max_phase") >= 3).min(),
        phase_at_first_seen=pl.col("max_phase").sort_by("ridx").first(),
        max_phase_ever=pl.col("max_phase").max(),
        n_releases=pl.col("ridx").n_unique(),
    )
    for k in ("any", "approved", "ge3"):
        fs = fs.with_columns(pl.col(f"first_{k}_idx").map_elements(lambda i: None if i is None else RELEASES[i], return_dtype=pl.String).alias(f"first_{k}_release"),
                             pl.col(f"first_{k}_idx").map_elements(lambda i: None if i is None else dates[RELEASES[i]]["date"], return_dtype=pl.String).alias(f"first_{k}_date"))
    out = fs.drop("first_any_idx", "first_approved_idx", "first_ge3_idx").sort("drugbank_id", "mondo")
    out.write_parquet(OUT / "pair_first_seen.parquet", compression="zstd")
    return out


# ---------------------------------------------------------------------------------------------
# T0 reference set (original PrimeKG) and graph lookups
# ---------------------------------------------------------------------------------------------
AREAS = ["cell_proliferation", "mental_health", "cardiovascular", "anemia", "adrenal_gland"]


def graph_members(g: str, mondo: Mondo) -> pl.DataFrame:
    """node_index, node_id, node_source, mondo (current id space) for every disease member of graph g."""
    m = pl.read_parquet(INTERIM / g / "disease_members.parquet")
    cmap = {x: mondo.cur(x) for x in m["mondo"].unique().to_list()}
    n = pl.read_parquet(INTERIM / g / "nodes.parquet").select(node_index="idx", node_id="id", node_name="name")
    return (m.with_columns(mondo_orig=pl.col("mondo"), mondo=pl.col("mondo").replace(cmap))
            .join(n, on="node_index").select("node_index", "node_id", "node_name", "node_source", "mondo", "mondo_orig"))


def t0_labels(mondo: Mondo, members: pl.DataFrame) -> pl.DataFrame:
    """Original-PrimeKG indication / off-label use / contraindication pairs at member level (drugbank_id, mondo, relation)."""
    nodes = pl.read_parquet(INTERIM / "orig" / "nodes.parquet")
    e = pl.read_parquet(INTERIM / "orig" / "edges_canonical.parquet").filter(
        pl.col("relation").is_in(["indication", "off-label use", "contraindication"]))
    assert e.filter((pl.col("x_type") != "drug") | (pl.col("y_type") != "disease")).is_empty()
    drug = nodes.filter(pl.col("type") == "drug").select(x_index="idx", drugbank_id="id")
    return (e.join(drug, on="x_index").join(members.select("node_index", "mondo"), left_on="y_index", right_on="node_index")
            .select("drugbank_id", "mondo", "relation").unique())


def t0_drugs() -> pl.DataFrame:
    """Drugs present at T0: DrugBank id in OT 21.06 molecule xrefs (with first-approval year / approved flag)."""
    mol = pl.read_parquet(_shards(T0_RELEASE, "molecule"), columns=["id", "yearOfFirstApproval", "isApproved"])
    dm = drug_map(T0_RELEASE).join(mol, left_on="chembl_id", right_on="id")
    return dm.group_by("drugbank_id").agg(year_first_approval=pl.col("yearOfFirstApproval").min(),
                                          approved_t0=pl.col("isApproved").any())


def area_nodes() -> dict[str, set[str]]:
    """TxGNN disease_files/<area>.csv node ids, '16242.0' -> '16242' ('_'-joined group ids unchanged)."""
    out = {}
    for a in AREAS:
        ids = pl.read_csv(RAW / "txgnn" / "disease_files" / f"{a}.csv", schema_overrides={"node_id": pl.String})["node_id"]
        out[a] = {x[:-2] if x.endswith(".0") and "_" not in x else x for x in ids}
    return out


# ---------------------------------------------------------------------------------------------
# emerging labels
# ---------------------------------------------------------------------------------------------
_FLAG_NAME = {"t0_contra": "t0_contraindicated"}
# dating-validity flags: a pair carrying any of them is probably old knowledge or not an approval -> not primary.
# generic_disease / drug_unapproved_t0 are scope choices, only used for `primary_repurposing`.
HARD_COLS = ["raw_pair_at_t0", "t0_contra", "suspicious_backfill_wide", "batch_spike", "ontology_redundant", "trial_only_phase4"]
HARD_FLAGS = [_FLAG_NAME.get(c, c) for c in HARD_COLS]


def _ontology_flags(df: pl.DataFrame, known: dict[str, set[str]], mondo: Mondo, t0: bool) -> pl.DataFrame:
    """(descendant_of_known, ancestor_of_known) for each (drugbank_id, mondo) row, against that drug's known diseases."""
    res = []
    for d, x in zip(df["drugbank_id"], df["mondo"]):
        ks = known.get(d, ())
        desc = bool(mondo.ancestors(x, t0) & ks) if ks else False
        anc = any(x in mondo.ancestors(y, t0) for y in ks)
        res.append((desc, anc))
    return pl.DataFrame(res, schema={"desc": pl.Boolean, "anc": pl.Boolean}, orient="row")


def build_labels(fs: pl.DataFrame, dates: dict, mondo: Mondo) -> tuple[pl.DataFrame, dict]:
    st: dict = {"steps": []}

    st["frames"] = {}

    def step(name: str, df: pl.DataFrame) -> pl.DataFrame:
        st["steps"].append((name, df.height))
        st["frames"][name] = df.select("drugbank_id", "mondo", "tier", "event_i")
        return df

    ie, iv, it = rel_idx(TEST_END), rel_idx(VALID_END), rel_idx(T0_RELEASE)
    fsi = fs.with_columns(*(pl.col(f"first_{k}_release").replace_strict({r: i for i, r in enumerate(RELEASES)}, return_dtype=pl.Int64).alias(f"{k}_i")
                            for k in ("any", "approved", "ge3")))
    # tier A: first approved in (T0, TEST_END]; tier B: never approved by TEST_END, first phase>=3 in (T0, TEST_END]
    a = fsi.filter(pl.col("approved_i").is_between(it + 1, ie)).with_columns(tier=pl.lit("A"), event_i=pl.col("approved_i"))
    b = fsi.filter(pl.col("approved_i").is_null() & pl.col("ge3_i").is_between(it + 1, ie)).with_columns(tier=pl.lit("B"), event_i=pl.col("ge3_i"))
    st["all_pairs_t0_ref_any_phase"] = fsi.filter(pl.col("any_i") == it).height
    st["progressed_after_t0"] = fsi.filter((pl.col("any_i") == it) & pl.col("approved_i").is_between(it + 1, ie)).height
    cand = pl.concat([a, b])
    # curation-batch releases: unusually many pairs first appear directly at phase 4 (per month since previous release)
    dr = (fsi.filter(pl.col("any_i") == pl.col("approved_i")).filter(pl.col("any_i").is_between(it + 1, ie)).group_by("any_i").agg(n=pl.len()).sort("any_i"))
    rate = {i: n / max((date.fromisoformat(dates[RELEASES[i]]["date"]) - date.fromisoformat(dates[RELEASES[i - 1]]["date"])).days / 30.4, 0.1) for i, n in dr.iter_rows()}
    med = sorted(rate.values())[len(rate) // 2]
    spikes = sorted(RELEASES[i] for i, r_ in rate.items() if r_ > SPIKE_X * med)
    st["spike_releases"], st["spike_median_rate"], st["spike_rates"] = spikes, med, {RELEASES[i]: r_ for i, r_ in rate.items()}
    for t in ("A", "B"):
        st["steps"].append((f"tier {t}: OT pairs (any drug/disease mapped to MONDO) with event in ({T0_RELEASE}, {TEST_END}]", cand.filter(pl.col("tier") == t).height))
    cand = step("step 1 absent from OT 21.06 at any phase (both tiers)", cand.filter(pl.col("any_i") > it))

    members = graph_members("orig", mondo)
    lab = t0_labels(mondo, members)
    pos = lab.filter(pl.col("relation") != "contraindication").select("drugbank_id", "mondo").unique()
    contra = lab.filter(pl.col("relation") == "contraindication").select("drugbank_id", "mondo").unique().with_columns(t0_contra=pl.lit(True))
    st["t0_labels"] = lab.group_by("relation").agg(n=pl.len(), drugs=pl.col("drugbank_id").n_unique(), diseases=pl.col("mondo").n_unique()).sort("relation")
    cand = step("step 2 not an original-PrimeKG indication/off-label pair (member level)", cand.join(pos, on=["drugbank_id", "mondo"], how="anti"))
    drugs = t0_drugs()
    orig_drugs = pl.read_parquet(INTERIM / "orig" / "nodes.parquet").filter(pl.col("type") == "drug")["id"]
    st["t0_drug_counts"] = {"orig_drug_nodes": orig_drugs.len(), "ot2106_drugbank": drugs.height,
                            "intersection": drugs.filter(pl.col("drugbank_id").is_in(orig_drugs.to_list())).height}
    td = drugs.filter(pl.col("drugbank_id").is_in(orig_drugs.to_list()))
    cand = step("step 3 drug present at T0 (orig PrimeKG drug node AND OT 21.06 molecule)", cand.join(td, on="drugbank_id"))
    pick = lambda m, c: (m.sort(pl.col("mondo_orig") != pl.col("mondo"), "node_index")  # noqa: E731  exact-id node first, then lowest index
                         .unique("mondo", keep="first", maintain_order=True).select("mondo", **{c: "node_index"}))
    dmem = pick(members, "node_index_orig")
    st["orig_member_dups"] = members.group_by("mondo").agg(n=pl.col("node_index").n_unique()).filter(pl.col("n") > 1).height
    cand = step("step 4 disease present in orig PrimeKG (member level)", cand.join(dmem, on="mondo"))
    pmem = pick(graph_members("plus", mondo), "node_index_plus")
    cand = cand.join(pmem, on="mondo", how="left")

    # ---- flags
    cand = cand.join(contra, on=["drugbank_id", "mondo"], how="left").with_columns(t0_contra=pl.col("t0_contra").fill_null(False))
    # raw (chembl, OT disease id) pair already in OT 21.06 under a different DrugBank/MONDO mapping
    t0raw = read_indications(T0_RELEASE).select("chembl_id", "disease_id_raw").unique().with_columns(raw_t0=pl.lit(True))
    ev = []
    for r in RELEASES[1:]:
        s = pl.read_parquet(OUT / f"ot_indications_{r}.parquet")
        s = s.join(t0raw, on=["chembl_id", "disease_id_raw"], how="left").with_columns(raw_t0=pl.col("raw_t0").fill_null(False))
        ev.append(s.select("drugbank_id", "mondo", release=pl.lit(r), approved="is_approved", max_phase="max_phase", raw_t0="raw_t0",
                           n_refs="n_refs", sources="sources"))
    ev = pl.concat(ev)
    cand = cand.with_columns(event_release=pl.col("event_i").map_elements(lambda i: RELEASES[i], return_dtype=pl.String))
    # evidence rows of the event release (approved rows for tier A, phase>=3 rows for tier B)
    evrows = (cand.select("drugbank_id", "mondo", "tier", "event_release").join(ev, on=["drugbank_id", "mondo"])
              .filter(pl.col("release") == pl.col("event_release"))
              .filter(pl.when(pl.col("tier") == "A").then(pl.col("approved")).otherwise(pl.col("max_phase") >= 3)))
    evagg = evrows.group_by("drugbank_id", "mondo", "tier").agg(
        raw_pair_at_t0=pl.col("raw_t0").any(), n_refs=pl.col("n_refs").sum(),
        sources=pl.col("sources").drop_nulls().str.split(";").explode().unique().sort().str.join(";"),
        src_known=pl.col("sources").is_not_null().any())
    cand = cand.join(evagg, on=["drugbank_id", "mondo", "tier"], how="left").with_columns(
        trial_only_phase4=pl.col("src_known") & ~pl.col("sources").fill_null("").str.split(";").list.eval(~pl.element().is_in(list(TRIAL_SOURCES))).list.any())
    old = pl.col("year_first_approval") <= (2021 - OLD_DRUG_YEARS)
    direct = (pl.col("tier") == "A") & (pl.col("any_i") == pl.col("approved_i"))
    ndesc = n_descendants(mondo)
    cand = cand.with_columns(
        batch_spike=direct & pl.col("first_any_release").is_in(spikes),
        generic_disease=pl.col("mondo").map_elements(lambda m: ndesc.get(m, 0) >= GENERIC_MIN_DESC, return_dtype=pl.Boolean),
        drug_unapproved_t0=~pl.col("approved_t0").fill_null(False),
        drug_old=old.fill_null(False),
        direct_approved=direct,
        suspicious_backfill=direct & (pl.col("first_any_release") == BACKFILL_RELEASES[0]) & old.fill_null(False),
        suspicious_backfill_wide=direct & pl.col("first_any_release").is_in(BACKFILL_RELEASES) & old.fill_null(False))

    # ontology redundancy vs T0-known indications of the same drug
    ot0 = pl.read_parquet(OUT / f"ot_indications_{T0_RELEASE}.parquet")
    known_appr = pl.concat([pos, ot0.filter(pl.col("is_approved")).select("drugbank_id", "mondo")]).unique()
    known_any = pl.concat([pos, ot0.select("drugbank_id", "mondo")]).unique()
    kd = lambda df: {d: set(g["mondo"]) for (d,), g in df.group_by("drugbank_id")}  # noqa: E731
    ka, ky = kd(known_appr), kd(known_any)
    base = cand.select("drugbank_id", "mondo")
    f_cur, f_any, f_t0 = _ontology_flags(base, ka, mondo, False), _ontology_flags(base, ky, mondo, False), _ontology_flags(base, ka, mondo, True)
    cand = cand.with_columns(
        red_desc=f_cur["desc"], red_anc=f_cur["anc"], ontology_redundant=f_cur["desc"] | f_cur["anc"],
        ontology_redundant_anyphase=f_any["desc"] | f_any["anc"], ontology_redundant_t0onto=f_t0["desc"] | f_t0["anc"])

    # TxGNN areas
    an = area_nodes()
    nodes = pl.read_parquet(INTERIM / "orig" / "nodes.parquet").select(node_index_orig="idx", nid="id")
    cand = cand.join(nodes, on="node_index_orig")
    cand = cand.with_columns(txgnn_areas=pl.struct("nid").map_elements(
        lambda r: sorted(a for a, s in an.items() if r["nid"] in s), return_dtype=pl.List(pl.String)))

    # window / flags / primary
    cand = cand.with_columns(
        window=pl.when(pl.col("raw_pair_at_t0").fill_null(False) | pl.col("t0_contra")).then(pl.lit("excluded"))
        .when(pl.col("event_i") <= iv).then(pl.lit("valid")).when(pl.col("event_i") <= ie).then(pl.lit("test")).otherwise(pl.lit("excluded")))
    flag_cols = ["raw_pair_at_t0", "t0_contra", "suspicious_backfill", "suspicious_backfill_wide", "batch_spike", "ontology_redundant",
                 "ontology_redundant_anyphase", "ontology_redundant_t0onto", "trial_only_phase4", "generic_disease", "drug_unapproved_t0", "direct_approved"]
    names = _FLAG_NAME
    cand = cand.with_columns(pl.col("raw_pair_at_t0").fill_null(False), pl.col("trial_only_phase4").fill_null(False))
    cand = cand.with_columns(flags=pl.concat_list([pl.when(pl.col(c)).then(pl.lit(names.get(c, c))) for c in flag_cols]).list.drop_nulls())
    hard = pl.any_horizontal([pl.col(c) for c in HARD_COLS])
    cand = cand.with_columns(primary=(pl.col("tier") == "A") & ~hard & pl.col("window").is_in(["valid", "test"]))
    cand = cand.with_columns(primary_repurposing=pl.col("primary") & ~pl.col("generic_disease") & ~pl.col("drug_unapproved_t0"))
    out = cand.select(
        "drugbank_id", "mondo", "tier", first_seen_release="event_release",
        first_seen_date=pl.col("event_release").replace({r: dates[r]["date"] for r in RELEASES}),
        window="window", flags="flags", primary="primary", primary_repurposing="primary_repurposing",
        first_any_release="first_any_release", phase_at_first_seen="phase_at_first_seen", max_phase_ever="max_phase_ever",
        drug_first_approval_year_t0="year_first_approval", drug_approved_t0="approved_t0", n_refs="n_refs", sources="sources",
        txgnn_areas="txgnn_areas", node_index_orig="node_index_orig", node_index_plus="node_index_plus").sort("tier", "first_seen_release", "drugbank_id", "mondo")
    out.write_parquet(OUT / "labels_emerging.parquet", compression="zstd")
    st.update(cand=cand, pos=pos, td=td, dmem=dmem, ot0=ot0)
    return out, st


# ---------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------
def dates_map(dates: dict) -> dict[str, str]:
    return {r: dates[r]["date"] for r in RELEASES}


def win(r: str) -> str:
    i = rel_idx(r)
    return "T0" if i == 0 else "valid" if i <= rel_idx(VALID_END) else "test" if i <= rel_idx(TEST_END) else "after"


def md(df: pl.DataFrame) -> str:
    def f(v):
        if v is None:
            return ""
        if isinstance(v, bool):
            return str(v)
        if isinstance(v, int):
            return f"{v:,}"
        if isinstance(v, float):
            return f"{v:.3f}"
        if isinstance(v, list):
            return ";".join(map(str, v))
        return str(v)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(f(v) for v in r) + " |" for r in df.iter_rows()]
    return "\n".join(lines)


def _size(release: str, key: str) -> str:
    b = sum(p.stat().st_size for p in _dir(release, key).glob("*.parquet"))
    return f"{b / 1e6:.1f}"


def _conc(df: pl.DataFrame, col: str) -> dict:
    c = df.group_by(col).agg(n=pl.len()).sort("n", descending=True)
    n = c["n"].to_numpy()
    tot = n.sum()
    cum = n.cumsum() / tot
    return {"n_groups": len(n), "top1": n[:1].sum() / tot, "top5": n[:5].sum() / tot, "top10": n[:10].sum() / tot,
            "groups_for_50pct": int((cum < 0.5).sum() + 1), "hhi": float(((n / tot) ** 2).sum()), "max": int(n[0])}


def write_report(snaps: list[dict], fs: pl.DataFrame, labels: pl.DataFrame, st: dict, dates: dict) -> None:
    cand: pl.DataFrame = st["cand"]
    A = cand.filter(pl.col("tier") == "A")
    L: list[str] = []
    w = L.append
    w("# Temporal benchmark labels: emerging drug-indication pairs after T0 = OT 21.06 (2021-06-30)\n")
    w(f"Rebuild: `uv run python -m bpr.temporal` (module `src/bpr/temporal.py`). Outputs in `data/interim/temporal/`: "
      "`ot_indications_<release>.parquet` (one per release), `pair_first_seen.parquet`, `labels_emerging.parquet`, `releases.parquet`.\n")
    w(f"Parameters: valid = ({T0_RELEASE}, {VALID_END}], test = ({VALID_END}, {TEST_END}] (release labels; `VALID_END`/`TEST_END` in the module); "
      f"'old drug' = first approval year <= {2021 - OLD_DRUG_YEARS}; backfill releases = {BACKFILL_RELEASES}.\n")

    w("## 1. Sources, datasets and fields\n")
    w("All data: Open Targets Platform FTP `https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/<release>/output/` (CC0 1.0). "
      "Only the `indication` lineage is used (it carries every ChEMBL drug-disease indication at phase 0.5-4 with references); "
      "`knownDrugsAggregated`/`known_drug` (target x drug x disease rows) were inspected (same ChEMBL source, adds only target granularity) and NOT used.\n")
    w("| era | releases | indication dataset | drug id / disease id | phase | references | drug map | disease map |\n|---|---|---|---|---|---|---|---|")
    w("| 1 | 21.06-24.09 | `etl/parquet/indication` | `id` (CHEMBL) / `indications[].disease` | `indications[].maxPhaseForIndication` (int 0-4; 4 = approved/label) | `indications[].references[]{source,ids}` (ClinicalTrials, FDA, DailyMed, ATC) | `etl/parquet/molecule.crossReferences` (map; key `drugbank`) | `etl/parquet/diseases` |")
    w("| 2 | 25.03-25.12 | `drug_indication` | same | same (float) | same | `drug_molecule.crossReferences` (list of {source, ids}) | `disease` |")
    w("| 3 | 26.03, 26.06 | `clinical_indication` | `drugId` / `diseaseId` (one row per pair) | `maxClinicalStage` -> APPROVAL 4, PREAPPROVAL 3.5, PHASE_3 3, PHASE_2_3 2.5, PHASE_2 2, PHASE_1_2 1.5, PHASE_1 1, EARLY_PHASE_1/IND 0.5, PRECLINICAL 0, UNKNOWN null; approved = APPROVAL | `clinicalReportIds` (n_refs = count); `sources` from `clinical_report.source` (26.06 report table, also resolves 26.03 report ids) | `drug_molecule` | `disease` |\n")
    w("Release dates: root FTP directory listing mtime (data-file mtime where the directory was touched >60 days later: only 25.03). Series = the 14 requested releases plus 21.09 and 21.11 (extra, needed to separate post-T0 curation backfill). "
      "Releases 21.02-21.04 not used (T0 is 21.06; OT <= 21.06 therefore reduces to 21.06 alone; pairs that existed earlier and were dropped before 21.06 are invisible).\n")
    rows = []
    for s in snaps:
        r = s["release"]
        rows.append({"release": r, "date": dates[r]["date"], "dir_mtime": dates[r]["dir_mtime"], "file_mtime": dates[r]["file_mtime"],
                     "indication_MB": _size(r, "indication"), "molecule_MB": _size(r, "molecule"), "disease_MB": _size(r, "disease")})
    w(md(pl.DataFrame(rows)) + "\n")
    w("No release was skipped: every requested indication dataset was present and small (<5 MB).\n")

    w("## 2. Snapshot tables and mapping losses\n")
    w("Per-release row = (chembl_id, disease_id_raw) mapped to (drugbank_id, mondo). `mondo` is in the current-MONDO id space "
      "(alt_id/replaced_by of MONDO v2026-12-01 applied; `mondo_release` keeps the id as OT gave it). Disease map levels: "
      "1 id already MONDO, 2 own dbXRefs MONDO:*, 3 reverse xref from a MONDO row, 4 obsoleteTerms, 5 MONDO.obo `xref ... MONDO:equivalentTo` (EFO/Orphanet/DOID). One raw id may map to several MONDO ids (all kept).\n")
    tab = pl.DataFrame([{k: v for k, v in s.items() if k not in ("unmapped_disease_prefix", "disease_level", "date")} for s in snaps])
    tab = tab.with_columns(pct_drug_mapped=pl.col("rows_drug_mapped") / pl.col("raw_pairs"), pct_disease_mapped=pl.col("rows_disease_mapped") / pl.col("raw_pairs"),
                           pct_both=pl.col("rows_both") / pl.col("raw_pairs"))
    w(md(tab) + "\n")
    w("`raw_pairs` = distinct (chembl_id, disease_id_raw); `rows_*` = of those, how many had a DrugBank id / MONDO id / both; `pairs` = distinct (drugbank_id, mondo) in the output table; `pairs_approved` = those with max phase 4 / APPROVAL.\n")
    w("Loss reasons: drug side - ChEMBL molecule without a DrugBank cross-reference (mostly biologics, peptides, vaccines, investigational compounds); "
      "disease side - raw ids with no MONDO equivalent at levels 1-5 (unmapped prefixes per release below, counted in distinct raw disease ids):\n")
    w(md(pl.DataFrame([{"release": s["release"], **{f"unmapped_{k}": v for k, v in sorted(s["unmapped_disease_prefix"].items())}} for s in snaps])) + "\n")

    w("## 3. First-seen table\n")
    w(f"`pair_first_seen.parquet`: {fs.height:,} distinct (drugbank_id, mondo) pairs over the series. Columns: first_any_{{release,date}}, first_approved_{{release,date}}, first_ge3_{{release,date}}, "
      "phase_at_first_seen, max_phase_ever, n_releases (presence is not required to be contiguous). 'first approved' = first release with max phase 4.\n")
    byrel = (fs.group_by(pl.col("first_any_release").alias("release")).agg(new_pairs_any_phase=pl.len())
             .join(fs.group_by(pl.col("first_approved_release").alias("release")).agg(first_approved=pl.len()), on="release", how="left")
             .join(fs.filter(pl.col("first_any_release") == pl.col("first_approved_release")).group_by(pl.col("first_any_release").alias("release")).agg(first_seen_directly_approved=pl.len()), on="release", how="left")
             .with_columns(pl.col("release").replace_strict({r: i for i, r in enumerate(RELEASES)}, return_dtype=pl.Int64).alias("_i")).sort("_i").drop("_i"))
    mo = {r: date.fromisoformat(dates[r]["date"]) for r in RELEASES}
    byrel = byrel.with_columns(months_since_prev=pl.col("release").map_elements(
        lambda r: None if rel_idx(r) == 0 else round((mo[r] - mo[RELEASES[rel_idx(r) - 1]]).days / 30.4, 1), return_dtype=pl.Float64))
    byrel = byrel.with_columns(directly_approved_per_month=pl.col("first_seen_directly_approved") / pl.col("months_since_prev"))
    w("Pairs by release of first appearance (21.06 row = whole T0 content; later rows = new pairs only):\n")
    w(md(byrel) + "\n")

    w("## 4. T0 reference set and emerging-positive filter\n")
    w("T0 reference positives = original-PrimeKG indication + off-label use at member level (`disease_members`, MONDO ids lifted to current space) "
      "+ all OT 21.06 pairs at any phase. Original contraindication pairs are used only for exclusion. MeDIC approval dates are NOT used to define T0 pairs.\n")
    w(md(st["t0_labels"]) + "\n")
    dc = st["t0_drug_counts"]
    w(f"T0 drugs: orig PrimeKG drug nodes {dc['orig_drug_nodes']:,}; DrugBank ids in OT 21.06 molecule {dc['ot2106_drugbank']:,}; intersection (eligible drugs) {dc['intersection']:,}. "
      f"{st['orig_member_dups']} current MONDO ids occur in more than one orig node (ids merged by MONDO after 2021): the node whose own id equals the MONDO id is used, else the lowest node index; T0-label matching is by id, so both nodes count as known.\n")
    w(f"Pairs at OT 21.06 (any phase, mapped): {st['all_pairs_t0_ref_any_phase']:,}; of them {st['progressed_after_t0']:,} become approved later (T0-known pairs that progressed; deliberately NOT emerging).\n")
    w("Filter cascade (counts are distinct (drugbank_id, mondo) pairs; tier A = first approved in the window, tier B = never approved by "
      f"{TEST_END} but first phase >= 3 in the window):\n")
    w("| step | pairs |\n|---|---|")
    for n, c in st["steps"]:
        w(f"| {n} | {c:,} |")
    w("")
    fr = st["frames"]
    names = [n for n, _ in st["steps"] if n in fr]
    tabs = []
    for n in names:
        t = fr[n].filter(pl.col("tier") == "A").group_by("event_i").agg(n=pl.len()).with_columns(release=pl.col("event_i").map_elements(lambda i: RELEASES[i], return_dtype=pl.String))
        tabs.append(t.select("release", pl.col("n").alias(n.split(" ")[0] + n.split(" ")[1])))
    per = tabs[0]
    for t in tabs[1:]:
        per = per.join(t, on="release", how="full", coalesce=True)
    fin = cand.filter(pl.col("tier") == "A").group_by(pl.col("event_release").alias("release")).agg(final_tierA=pl.len(), primary=pl.col("primary").sum(),
                                                                                                   excluded=(pl.col("window") == "excluded").sum())
    per = per.join(fin, on="release", how="full", coalesce=True)
    per = per.with_columns(date=pl.col("release").replace(dates_map(dates)), window=pl.col("release").map_elements(win, return_dtype=pl.String),
                           _i=pl.col("release").replace_strict({r: i for i, r in enumerate(RELEASES)}, return_dtype=pl.Int64)).sort("_i").drop("_i")
    w("Tier A per release step of first approval (columns = cumulative filter steps 1-4; `final_tierA` = rows in labels_emerging; `primary` = recommended definition; `excluded` = window excluded):\n")
    w(md(per) + "\n")
    wt = cand.group_by("tier", "window").agg(n=pl.len(), primary=pl.col("primary").sum(), drugs=pl.col("drugbank_id").n_unique(), diseases=pl.col("mondo").n_unique()).sort("tier", "window")
    w("Rows of `labels_emerging.parquet` by tier and window:\n")
    w(md(wt) + "\n")
    _write_audit(L, cand, A, labels, st, fs, dates)
    _write_tail(L, cand, st)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")


def _write_audit(L: list[str], cand: pl.DataFrame, A: pl.DataFrame, labels: pl.DataFrame, st: dict, fs: pl.DataFrame, dates: dict) -> None:
    w = L.append
    nodes = pl.read_parquet(INTERIM / "orig" / "nodes.parquet")
    dname = dict(zip(nodes.filter(pl.col("type") == "drug")["id"], nodes.filter(pl.col("type") == "drug")["name"]))
    dis_name = dict(zip(nodes["idx"], nodes["name"]))
    in_win = A.filter(pl.col("window").is_in(["valid", "test"]))
    w("## 5. Dating audit (are 'emerging' pairs really new knowledge?)\n")
    w("All numbers are tier A (first approved in (T0, 26.06]) after steps 1-4, i.e. the rows of `labels_emerging.parquet` with tier A. Flags are not mutually exclusive.\n")

    w("### 5a. Curation backfill right after T0\n")
    w(f"`direct_approved` = the pair first appears in OT already at phase 4 (no earlier phase-1..3 record: typical of a label/curation add rather than a clinical advance). "
      f"`suspicious_backfill` = direct_approved AND first appearance in {BACKFILL_RELEASES[0]} AND drug first approved <= {2021 - OLD_DRUG_YEARS}; "
      f"`suspicious_backfill_wide` = same with first appearance in {BACKFILL_RELEASES}. 'Old drug' uses `yearOfFirstApproval` of OT 21.06 molecule (missing year = not old).\n")
    ba = (A.with_columns(grp=pl.when(pl.col("first_any_release").is_in(BACKFILL_RELEASES)).then(pl.col("first_any_release")).otherwise(pl.lit("22.06+")))
          .group_by("grp").agg(tierA=pl.len(), direct_approved=pl.col("direct_approved").sum(), direct_old_drug=(pl.col("direct_approved") & pl.col("drug_old")).sum(),
                               suspicious_backfill=pl.col("suspicious_backfill").sum(), suspicious_backfill_wide=pl.col("suspicious_backfill_wide").sum(),
                               old_drug_any=pl.col("drug_old").sum()).sort("grp"))
    w(md(ba) + "\n")
    tot_w = A.filter(pl.col("window").is_in(["valid", "test"]))
    w(f"Tier A in valid+test windows: {tot_w.height:,}; suspicious_backfill {int(tot_w['suspicious_backfill'].sum()):,}; "
      f"suspicious_backfill_wide {int(tot_w['suspicious_backfill_wide'].sum()):,}. In the **test** window backfill-flagged pairs: "
      f"{int(A.filter(pl.col('window') == 'test')['suspicious_backfill_wide'].sum()):,} (they cannot occur there by construction: all backfill releases are <= {VALID_END}).\n")
    w("Directly-approved first appearances per release (rate per month in section 3 table) show whether 21.09/21.11/22.02 are anomalous compared with later steps; "
      "the same pattern of 'directly approved + old drug' in later releases is documented here by release:\n")
    dr = (A.group_by(pl.col("event_release").alias("release")).agg(tierA=pl.len(), direct_approved=pl.col("direct_approved").sum(),
                                                                 direct_old_drug=(pl.col("direct_approved") & pl.col("drug_old")).sum(), old_drug=pl.col("drug_old").sum())
          .with_columns(pl.col("release").replace_strict({r: i for i, r in enumerate(RELEASES)}, return_dtype=pl.Int64).alias("_i")).sort("_i").drop("_i")
          .with_columns(share_direct=pl.col("direct_approved") / pl.col("tierA"), share_old_drug=pl.col("old_drug") / pl.col("tierA")))
    w(md(dr) + "\n")

    w(f"**Curation-batch releases.** Rate of pairs first appearing directly at phase 4, per month since the previous release (all pairs, before any filter): "
      + ", ".join(f"{r} {v:.1f}" for r, v in st["spike_rates"].items())
      + f". Median {st['spike_median_rate']:.1f}/month; releases above {SPIKE_X:g}x median = {st['spike_releases']}. "
      "Directly-approved pairs first seen in those releases get `batch_spike` (a bulk ChEMBL/DailyMed label import, not new approvals within that interval).\n")
    w("### 5b. Ontology redundancy (descendant / ancestor of a T0-known indication of the same drug)\n")
    w("`ontology_redundant` = the pair's disease is an is_a-descendant (more specific) or ancestor (more general) of a disease the SAME drug already had at T0 as "
      "orig-PrimeKG indication/off-label or OT 21.06 phase 4 (MONDO v2026-12-01 is_a closure, root excluded). `ontology_redundant_anyphase` extends the known set to OT 21.06 any phase; "
      "`ontology_redundant_t0onto` uses the MONDO v2021-06-01 hierarchy (what existed at T0) instead of the current one.\n")
    ob = A.group_by("window").agg(tierA=pl.len(), descendant_of_known=pl.col("red_desc").sum(), ancestor_of_known=pl.col("red_anc").sum(),
                                  ontology_redundant=pl.col("ontology_redundant").sum(), anyphase=pl.col("ontology_redundant_anyphase").sum(),
                                  t0_ontology=pl.col("ontology_redundant_t0onto").sum()).sort("window")
    ob = pl.concat([ob, ob.select(window=pl.lit("all"), **{c: pl.col(c).sum() for c in ob.columns if c != "window"})])
    w(md(ob) + "\n")

    w("### 5c. Drug status at T0\n")
    w("DrugBank group status ('approved') is not available offline (DrugBank download needs a licence); proxies from OT 21.06 molecule: `isApproved` (ChEMBL max phase 4) and `yearOfFirstApproval`. "
      "MeDIC drugList approval flags (`approved_usa` etc.) are current, undated booleans and therefore NOT usable as T0 status.\n")
    ds = A.with_columns(yb=pl.when(pl.col("year_first_approval").is_null()).then(pl.lit("no year"))
                        .when(pl.col("year_first_approval") <= 2011).then(pl.lit("<=2011")).when(pl.col("year_first_approval") <= 2016).then(pl.lit("2012-2016"))
                        .otherwise(pl.lit("2017-2021"))).group_by("window", "yb").agg(n=pl.len()).sort("window", "yb")
    w(md(ds) + "\n")
    ap = A.group_by("window").agg(tierA=pl.len(), drug_approved_at_t0=pl.col("approved_t0").sum(), share=pl.col("approved_t0").mean(), distinct_drugs=pl.col("drugbank_id").n_unique()).sort("window")
    w(md(ap) + "\n")

    w("### 5d. Evidence behind the first approved appearance\n")
    w("`sources` at the event release (OT reference sources; 26.x from the 26.06 clinical_report table, which includes regulators EMA/PMDA/FDA, DailyMed labels, TTD/ATC curated lists). "
      "`trial_only_phase4` = sources known and all of them ClinicalTrials/AACT (phase 4 inferred from trial registrations only, not a label or regulator). In 26.x 'APPROVAL' is regulator/label/curated based, "
      "so the old 'phase IV trial counts as 4' pathway disappears: first-approved counts are not comparable across the 25.12 -> 26.03 boundary.\n")
    so = A.group_by(pl.col("event_release").alias("release")).agg(
        tierA=pl.len(), sources_known=pl.col("sources").is_not_null().sum(), trial_only_phase4=pl.col("trial_only_phase4").sum(),
        **{f"has_{k}": pl.col("sources").str.contains(k).sum() for k in ("FDA", "DailyMed", "ATC", "EMA", "PMDA", "TTD")}, median_refs=pl.col("n_refs").median())
    so = so.with_columns(pl.col("release").replace_strict({r: i for i, r in enumerate(RELEASES)}, return_dtype=pl.Int64).alias("_i")).sort("_i").drop("_i")
    w(md(so) + "\n")

    w("### 5e. T0 coverage baseline (how often did PrimeKG lack an already-approved pair at T0?)\n")
    ot0a = st["ot0"].filter(pl.col("is_approved")).select("drugbank_id", "mondo").unique()
    elig = ot0a.join(st["td"].select("drugbank_id"), on="drugbank_id").join(st["dmem"].select("mondo"), on="mondo")
    inlab = elig.join(st["pos"], on=["drugbank_id", "mondo"], how="semi")
    w(f"OT 21.06 approved pairs: {ot0a.height:,}; with T0 drug and disease in orig PrimeKG: {elig.height:,}; of those present as orig indication/off-label: {inlab.height:,} "
      f"({inlab.height / max(elig.height, 1):.1%}). The remaining {elig.height - inlab.height:,} approved-at-T0 pairs are 'old knowledge PrimeKG lacked' by construction and are "
      "excluded from the emerging set via OT 21.06 (step 1). A late label add of the same kind after T0 is what the backfill flags try to catch.\n")

    w("### 5f. Concentration, diversity\n")
    def conc(df: pl.DataFrame, title: str):
        if df.is_empty():
            return
        cd, cg = _conc(df, "mondo"), _conc(df, "drugbank_id")
        w(f"**{title}**: {df.height:,} pairs, {cg['n_groups']:,} drugs, {cd['n_groups']:,} diseases. Disease concentration: top-1 {cd['top1']:.1%}, top-5 {cd['top5']:.1%}, top-10 {cd['top10']:.1%}, "
          f"diseases covering 50% of pairs {cd['groups_for_50pct']}, HHI {cd['hhi']:.4f}, max pairs per disease {cd['max']}. Drug concentration: top-1 {cg['top1']:.1%}, top-10 {cg['top10']:.1%}, HHI {cg['hhi']:.4f}, max per drug {cg['max']}.\n")
        td_ = df.group_by("mondo", "node_index_orig").agg(n=pl.len(), drugs=pl.col("drugbank_id").n_unique()).sort("n", descending=True).head(10)
        w(md(td_.with_columns(disease=pl.col("node_index_orig").replace_strict(dis_name, return_dtype=pl.String)).select("mondo", "disease", "n", "drugs")) + "\n")
        tdr = df.group_by("drugbank_id").agg(n=pl.len()).sort("n", descending=True).head(5)
        w("Top drugs: " + ", ".join(f"{dname.get(d, d)} ({n})" for d, n in tdr.iter_rows()) + "\n")
    conc(A.filter(pl.col("window") == "test"), "Tier A, test window, no flag filtering")
    conc(A.filter((pl.col("window") == "test") & pl.col("primary")), "Tier A, test window, primary definition")
    conc(A.filter((pl.col("window") == "valid") & pl.col("primary")), "Tier A, valid window, primary definition")

    w("### 5g. TxGNN disease areas (orig PrimeKG nodes listed in `data/raw/txgnn/disease_files/<area>.csv`)\n")
    rows = []
    for tier_name, df in [("A all rows", A), ("A primary", A.filter(pl.col("primary"))), ("B all rows", cand.filter(pl.col("tier") == "B"))]:
        for win_ in ("valid", "test"):
            d = df.filter(pl.col("window") == win_)
            row = {"set": tier_name, "window": win_, "pairs": d.height}
            ex = d.explode("txgnn_areas").drop_nulls("txgnn_areas")
            for a_ in AREAS:
                row[a_] = ex.filter(pl.col("txgnn_areas") == a_).height
            row["any_area"] = d.filter(pl.col("txgnn_areas").list.len() > 0).height
            rows.append(row)
    w(md(pl.DataFrame(rows)) + "\n")

    w("### 5h. Flag summary (tier A, windows valid+test)\n")
    fl = (in_win.select("window", "flags").explode("flags").drop_nulls("flags").group_by("window", "flags").agg(n=pl.len()).sort("window", "flags"))
    w(md(fl) + "\n")
    prim = in_win.filter(pl.col("primary"))
    w(f"Hard flags removed by `primary` (any of {HARD_FLAGS}): valid+test tier A {in_win.height:,} -> primary {prim.height:,} "
      f"(valid {prim.filter(pl.col('window') == 'valid').height:,}, test {prim.filter(pl.col('window') == 'test').height:,}).\n")


def _write_tail(L: list[str], cand: pl.DataFrame, st: dict) -> None:
    w = L.append
    A = cand.filter(pl.col("tier") == "A")
    test = A.filter(pl.col("window") == "test")
    prim = test.filter(pl.col("primary"))
    w("## 6. Recommended primary definition\n")
    it, ie = rel_idx(T0_RELEASE), rel_idx(TEST_END)
    rows = []
    for ve in RELEASES[1:-1]:
        iv = rel_idx(ve)
        v = cand.filter(pl.col("primary") & (pl.col("event_i") <= iv))
        t = cand.filter(pl.col("primary") & (pl.col("event_i") > iv))
        vr, tr = v.filter(pl.col("primary_repurposing")), t.filter(pl.col("primary_repurposing"))
        rows.append({"valid_end": ve, "valid_pairs": v.height, "test_pairs": t.height, "test_drugs": t["drugbank_id"].n_unique(), "test_diseases": t["mondo"].n_unique(),
                     "valid_repurposing": vr.height, "test_repurposing": tr.height})
    alt = pl.DataFrame(rows)
    best = alt.with_columns(m=pl.min_horizontal("valid_pairs", "test_pairs")).sort("m", descending=True)["valid_end"][0]
    prim, test, valid = cand.filter(pl.col("primary")), cand.filter(pl.col("primary") & (pl.col("window") == "test")), cand.filter(pl.col("primary") & (pl.col("window") == "valid"))
    rep = cand.filter(pl.col("primary_repurposing") & (pl.col("window") == "test"))
    w(f"**Primary definition = `primary == True` in `labels_emerging.parquet`**: tier A (first appearance at phase 4 / APPROVAL in a release after {T0_RELEASE}), absent from the T0 reference set "
      f"(orig PrimeKG indication/off-label, OT 21.06 any phase), drug present at T0, disease present in orig PrimeKG, and none of the dating-validity flags {HARD_FLAGS}. "
      f"Default split (valid <= {VALID_END} < test <= {TEST_END}): test {test.height:,} pairs / {test['drugbank_id'].n_unique():,} drugs / {test['mondo'].n_unique():,} diseases; "
      f"valid {valid.height:,} pairs. Subset `primary_repurposing` (also drug approved at T0 per OT 21.06 and disease with < {GENERIC_MIN_DESC} MONDO descendants): "
      f"test {rep.height:,} pairs / {rep['drugbank_id'].n_unique():,} drugs / {rep['mondo'].n_unique():,} diseases.\n")
    w("Why these filters (numbers in section 5): ontology-redundant pairs are inferable from T0 knowledge; trial-only 'phase 4' is not an approval; "
      f"the bulk imports at {st['spike_releases']} (ChEMBL/DailyMed or schema changes, directly-approved first appearances far above the median rate) carry no usable date; "
      "post-T0 backfill of old drugs (21.09-22.02) is old knowledge. `generic_disease` and `drug_unapproved_t0` are scope choices (very unspecific targets; first-ever approvals of drugs that were investigational at T0 are not repurposing).\n")
    reg = test.filter(pl.col("sources").str.contains("FDA|EMA|PMDA|DailyMed"))
    w(f"Residual risk inside the primary test set: {test.filter(pl.col('year_first_approval') <= 2011).height} of {test.height} pairs belong to drugs first approved <= 2011 "
      f"(old drug, new-to-OT label: cannot be separated from genuinely new indications without approval dates); {reg.height} of {test.height} have an FDA/EMA/PMDA/DailyMed source "
      "(the rest rely on curated lists such as ATC/USAN/TTD or trial registries: filter on `sources` for a stricter variant).\n")
    w("Because the flags remove the bulk-import releases, primary pairs concentrate in few releases (section 4 `primary` column), so the default valid/test boundary is lopsided. "
      "Primary counts under alternative boundaries (the label file carries `first_seen_release`, so any boundary can be applied without rebuilding):\n")
    w(md(alt) + "\n")
    w(f"Boundary balancing valid and test sizes: valid_end = {best}. Recommendation: headline benchmark = primary pairs with test strictly after the chosen valid_end (valid used only for model selection, "
      "never the sealed test); report results also on `primary_repurposing`, per TxGNN area (section 5g, areas are small: aggregate carefully), and with a disease-macro average because of the per-disease concentration in 5f. "
      "Tier B (phase >= 3, never approved) is a weaker positive set: secondary only. Sensitivity: tier A without flag filtering (unfiltered counts in section 4).\n")
    w("## 7. Outputs and sources\n")
    outs = []
    for f in sorted(OUT.glob("*.parquet")):
        outs.append({"file": f"data/interim/temporal/{f.name}", "rows": pq.ParquetFile(f).metadata.num_rows, "MB": round(f.stat().st_size / 1e6, 2)})
    w(md(pl.DataFrame(outs)) + "\n")
    w("Inputs: Open Targets FTP (URL pattern in section 1; raw shards in `data/raw/opentargets/<release>/<dataset>/`, plus `26.06/clinical_report/clinical_report.parquet` 74 MB); "
      f"MONDO v2021-06-01 `{MONDO_T0_URL}` (30 MB, downloaded here); MONDO v2026-12-01 `data/raw/mondo/v2026-12-01/mondo.obo` (53 MB, placed by another build step, origin not re-verified here); "
      "PrimeKG graphs `data/interim/{orig,plus}` ; TxGNN `data/raw/txgnn/disease_files/*.csv`.\n")
    w("## 8. Caveats and unverified items\n")
    for c in [
        "First-seen dates are Open Targets ingestion dates (FTP release listing), not regulatory approval dates; resolution is one release (3-12 months). OT 22.04, 22.09, 23.02, 23.09, 24.03 are not in the series, so a pair first seen at 22.06 may have existed in 22.04.",
        "Phase 4 in the pre-26 `indication` lineage is ChEMBL `max_phase_for_ind = 4`, built from FDA/DailyMed labels, ATC and phase-IV trials; it is not an approval date and can be a label for an old use. ChEMBL curation timing is the main uncontrolled confounder; the backfill / trial-only / ontology flags address it only partially.",
        "26.03/26.06 use a different dataset (`clinical_indication`, ChEMBL clinical report model) with new stages (APPROVAL, PREAPPROVAL, UNKNOWN ...); this is a methodology change, so first-approved counts at 26.03 may contain re-curation effects. Compare per-release counts in section 4.",
        "DrugBank mapping uses OT `crossReferences` only; ChEMBL molecules without a DrugBank cross-reference (many biologics) are lost (section 2). Drug old/approved status is the OT 21.06 (ChEMBL) proxy; DrugBank group status was not checked.",
        "Disease mapping can be one-to-many (one OT term -> several MONDO ids); every MONDO id becomes a pair, so pair counts are not independent. The `raw_pair_at_t0` flag removes pairs whose (ChEMBL id, OT disease id) already existed in OT 21.06 under a different mapping.",
        "MONDO ids are compared in the current id space (v2026-12-01, alt_id/replaced_by); `mondo` in the label file is the current id. Original-graph members use the same lift. Terms obsolete without a single replacement stay unchanged.",
        "`node_index_plus` is null when the disease member is absent from PrimeKG-Plus (build 20260529).",
        "Pairs in OT <= 21.06 that vanished before 21.06 are not visible (earlier releases 21.02/21.04 not used).",
        "26.x 'APPROVAL' includes curated lists (TTD, ATC, USAN) and non-US regulators (EMA, PMDA): an approval anywhere, at an unknown date. Treat `sources` as evidence quality, and 26.03 first-approval counts as a re-curation, not as approvals in that quarter.",
        "Licences: Open Targets Platform data CC0 1.0; MONDO CC BY 4.0; underlying ChEMBL CC BY-SA 3.0; TxGNN disease files and PrimeKG per their own repositories (not re-distributed here).",
    ]:
        w(f"- {c}")


def snapshot_all(dates: dict, mondo: Mondo) -> list[dict]:
    snaps = [build_snapshot(r, mondo, dates) for r in RELEASES]
    pl.DataFrame([{"release": r, **{k: dates[r][k] for k in ("date", "dir_mtime", "file_mtime")}} for r in RELEASES]).write_parquet(OUT / "releases.parquet", compression="zstd")
    return snaps


def download_all() -> None:
    for rel in RELEASES:
        for k in ("indication", "molecule", "disease"):
            download(rel, k)
    CLIN_REPORT.parent.mkdir(parents=True, exist_ok=True)
    _fetch((f"{OT_FTP}/26.06/output/clinical_report/clinical_report.parquet", CLIN_REPORT))


def main() -> None:
    download_all()
    dates = release_dates()
    mondo = load_mondo()
    snaps = snapshot_all(dates, mondo)
    fs = pair_first_seen(dates)
    labels, st = build_labels(fs, dates, mondo)
    write_report(snaps, fs, labels, st, dates)
    print(f"labels_emerging: {labels.height:,} rows; report {REPORT}")


if __name__ == "__main__":
    main()
