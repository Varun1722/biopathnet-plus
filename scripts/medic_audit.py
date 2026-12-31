"""Audit of the MeDIC-only supervision pairs of arm A2 (pairs that no other label source has).

  build   500 random pairs (seed 20261229) with the regulator label text MeDIC extracted them from
          -> data/interim/labels/medic_audit_sample.parquet
  show A B   print sample rows A..B-1 for reading (long texts cut to windows around the extracted mention)
  report  docs/reports/medic_audit_verdicts.csv (id, verdict, note, reviewer) -> docs/reports/medic_audit.md + review sheet CSV

Reviewer (see docs/PAPER_NOTES.md): an AI model, not a clinician. ids 0-99: every row read. ids 100-499: a model screen
(explicit yes/no questions per row) picked the rows to read; rows it did not flag are recorded as ok, reviewer=screen_ok.

A pair is one (drug node, disease node, relation) triple exactly as it enters train2 of A2/A3. Verdicts:
  ok         the label text supports the pair
  qualifier  supported only loosely: disease broader/narrower than the label, or the disease is the patient
             population / setting / a diagnostic use rather than the condition treated
  error      the text does not support the pair (negated mention, use belongs to another drug, wrong disease or drug)
"""
from __future__ import annotations

import re
import sys

import pandas as pd
import polars as pl

from bpr.arms import Graph
from bpr.kg import INTERIM, ROOT
from bpr.labels import MEDIC

SAMPLE = INTERIM / "labels" / "medic_audit_sample.parquet"
VERDICTS = ROOT / "docs/reports/medic_audit_verdicts.csv"
N, SEED = 500, 20261229


def build() -> None:
    # the verdict file is keyed by the row ids of this sample, drawn before the wrongly merged Plus nodes were left out
    assert not SAMPLE.exists(), f"{SAMPLE} exists; a new sample would not match docs/reports/medic_audit_verdicts.csv"
    plus = Graph("plus", prune=False)
    prov = pl.read_parquet(ROOT / "data/release/v0.1/tables/labels_plus_union_provenance.parquet")
    only = prov.filter((pl.col("sources") == "medic") & ~pl.col("conflict")).sort("x_index", "y_index")
    samp = only.sample(N, seed=SEED, shuffle=True).with_row_index("id")
    medic = pl.read_parquet(INTERIM / "labels" / "labels_medic.parquet").filter(
        ~pl.col("drug_map_method").list.eval(pl.element().str.contains("conflict")).list.any())
    rows = (medic.join(plus.drug_id, on="drugbank_id")
            .join(plus.members.select("mondo", pl.col("node_index").alias("y_index")), on="mondo")
            .rename({"drug_idx": "x_index"})
            .select("x_index", "y_index", "relation", "drugbank_id", "mondo", "regions", pl.col("source_xlsx_rows").alias("xlsx_row"))
            .explode("xlsx_row"))
    ind = pd.read_excel(MEDIC / "indicationList.xlsx", dtype=str)
    con = pd.read_excel(MEDIC / "contraindicationList.xlsx", dtype=str)
    text = pl.concat([
        pl.DataFrame({"relation": "indication", "xlsx_row": ind.index + 2, "medic_drug": ind["final normalized drug label"],
                      "medic_disease": ind["final normalized disease label"], "mention": ind["disease name"], "text": ind["indications text"]}),
        pl.DataFrame({"relation": "contraindication", "xlsx_row": con.index + 2, "medic_drug": con["final normalized drug label"],
                      "medic_disease": con["final normalized disease label"], "mention": con["disease contraindicated"], "text": con["contraindications"]}),
    ])
    name = dict(zip(plus.nodes["idx"], plus.nodes["name"]))
    j = (samp.join(rows, on=["x_index", "y_index", "relation"]).join(text, on=["relation", "xlsx_row"])
         .group_by("id", "x_index", "y_index", "relation", maintain_order=True)
         .agg(pl.col("drugbank_id").first(), pl.col("mondo").unique().sort(), pl.col("regions").list.join(",").unique().sort(),
              pl.col("xlsx_row").sort(), pl.col("medic_drug").first(), pl.col("medic_disease").unique().sort(),
              pl.col("mention").unique().sort(), pl.col("text").unique().sort())
         .with_columns(pl.col("x_index").replace_strict(name, return_dtype=pl.Utf8).alias("drug"),
                       pl.col("y_index").replace_strict(name, return_dtype=pl.Utf8).alias("disease"))
         .sort("id"))
    assert j.height == N, j.height  # every sampled pair traces back to a MeDIC sheet row
    j.write_parquet(SAMPLE, compression="zstd")
    print(SAMPLE, j.height, j.group_by("relation").len().to_dicts(), "population", only.height)


def _cut(text: str, mentions: list[str], width: int = 260, limit: int = 900) -> str:
    if len(text) <= limit:
        return text
    words = {w for m in mentions for w in re.findall(r"[a-z]{5,}", (m or "").lower())}
    hits = sorted({m.start() for w in words for m in re.finditer(re.escape(w), text.lower())})
    if not hits:
        return text[:limit] + f" …[{len(text)} chars, mention not found literally]"
    out, end = [], -1
    for h in hits:
        if h > end:
            out.append(text[max(0, h - width):h + width])
            end = h + width
    return " … ".join(out)[: 3 * limit]


def show(a: int, b: int) -> None:
    for r in pl.read_parquet(SAMPLE).filter(pl.col("id").is_between(a, b - 1)).iter_rows(named=True):
        print(f"#{r['id']} [{r['relation']}] DRUG {r['drug']} | DISEASE {r['disease']} | medic: {r['medic_drug']} / {'; '.join(r['medic_disease'])}"
              f" | mention: {'; '.join(m or '' for m in r['mention'])} | {','.join(r['regions'])}")
        for t in r["text"][:3]:
            t = _cut(t or "", r["mention"]).replace("\n", " ")
            print("\n".join("   TEXT: " + t[i:i + 600] for i in range(0, len(t), 600)))


def _wilson(k: int, n: int) -> tuple[float, float]:
    z, p = 1.96, k / n
    c, h = (p + z * z / (2 * n)) / (1 + z * z / n), z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return c - h, c + h


def report() -> None:
    v = pl.read_csv(VERDICTS)
    s = pl.read_parquet(SAMPLE).join(v, on="id", how="left")
    assert set(v["verdict"]) <= {"ok", "qualifier", "error"}, set(v["verdict"])
    L = ["# MeDIC-only supervision pairs: audit against the regulator label text\n",
         "Generated by `scripts/medic_audit.py report`; verdict definitions are in that file. The reviewer is an AI model, not a clinician: "
         "see `docs/PAPER_NOTES.md`. Each pair is judged against the disease MeDIC named, not against the name of the PrimeKG-Plus node it lands on.\n",
         "| sample | relation | pairs | ok | qualifier | error | error rate (95% CI) | error or qualifier (95% CI) |", "|---|---|---|---|---|---|---|---|"]
    sets = {"ids 0-99, every row read": s.filter(pl.col("id") < 100), "ids 100-499, model screen then flagged rows read": s.filter(pl.col("id") >= 100), "all 500": s}
    for who, d in sets.items():
        for rel in ("all", "indication", "contraindication"):
            x = d if rel == "all" else d.filter(pl.col("relation") == rel)
            n, e, q = x.height, x.filter(pl.col("verdict") == "error").height, x.filter(pl.col("verdict") == "qualifier").height
            (el, eh), (ql, qh) = _wilson(e, n), _wilson(e + q, n)
            L.append(f"| {who} | {rel} | {n} | {n - e - q} | {q} | {e} | {e / n:.1%} ({el:.1%}-{eh:.1%}) | {(e + q) / n:.1%} ({ql:.1%}-{qh:.1%}) |")
    kinds = (s.filter(pl.col("verdict") != "ok").with_columns(pl.col("note").str.split(":").list.first().str.split(" (").list.first().alias("kind"))
             .group_by("verdict", "kind").len().sort("verdict", "len", descending=[False, True]))
    prov = pl.read_parquet(ROOT / "data/release/v0.1/tables/labels_plus_union_provenance.parquet").filter((pl.col("sources") == "medic") & ~pl.col("conflict"))
    live = s.join(prov, on=["x_index", "y_index"], how="semi")
    e, q = live.filter(pl.col("verdict") == "error").height, live.filter(pl.col("verdict") == "qualifier").height
    L += ["", f"Rows read: {s.filter(pl.col('reviewer') == 'read').height} of {s.height}. The sample is {N} of the 4,827 MeDIC-only pairs that existed before the wrongly "
          f"merged PrimeKG-Plus nodes were left out (`docs/reports/plus_grouping.md`); {live.height} sampled pairs are among the {prov.height:,} MeDIC-only pairs "
          f"of the current release: error {e / live.height:.1%}, error or qualifier {(e + q) / live.height:.1%}.",
          "", "## Kinds of problem\n", "| verdict | kind | pairs |", "|---|---|---|"]
    L += [f"| {r['verdict']} | {r['kind']} | {r['len']} |" for r in kinds.iter_rows(named=True)]
    bad = s.filter(pl.col("verdict").is_in(["error", "qualifier"])).sort("verdict", "id")
    L += ["", "## Pairs judged error or qualifier\n", "| id | verdict | relation | drug | disease | note |", "|---|---|---|---|---|---|"]
    L += [f"| {r['id']} | {r['verdict']} | {r['relation']} | {r['drug']} | {r['disease']} | {r['note'] or ''} |" for r in bad.iter_rows(named=True)]
    (ROOT / "docs/reports/medic_audit.md").write_text("\n".join(L) + "\n")
    sheet = s.select("id", "relation", "drug", "disease", "verdict", "note", "reviewer", pl.lit("").alias("human_verdict"),
                     pl.col("mention").list.join("; "), pl.col("xlsx_row").cast(pl.List(pl.Utf8)).list.join(";"), pl.col("text").list.join(" || "))
    sheet.write_csv(ROOT / "docs/reports/medic_audit_sheet.csv")
    print("\n".join(L[:34]))


if __name__ == "__main__":
    cmd = sys.argv[1]
    build() if cmd == "build" else show(int(sys.argv[2]), int(sys.argv[3])) if cmd == "show" else report()
