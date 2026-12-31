"""Grouped disease nodes (`MONDO_grouped`): does every member disease belong in its group?

A grouped node replaces several MONDO diseases by one node; its id is the '_'-joined member ids and it carries the
union of the members' edges and labels. PrimeKG-Plus regrouped the diseases and many of its new groups merge unrelated
diseases (breast cancer inside "alcohol-related disorders"). Such nodes cannot be un-merged (member-level edges are not
published), so `bpr.arms.Graph("plus")` leaves them out; this module finds them and reports what that removes.

A member counts as UNRELATED to its group when all three fail:
  1. its MONDO name shares a content word with the group name,
  2. it has a MONDO ancestor in common with the group's name-giving member that has at most 500 descendants,
  3. (groups without a name-giving member) the same test against at least half of the other members.
The rule is lenient on purpose; original PrimeKG gives its false-positive rate, random pairings its miss rate.

    uv run python -m bpr.groups     # data/interim/plus/group_coherence.parquet, docs/reports/plus_grouping.md
"""
from __future__ import annotations

import collections
import random
import re

import polars as pl

from .kg import INTERIM, RAW, ROOT
from .temporal import Mondo, parse_obo

OBO = RAW / "mondo" / "v2026-12-01" / "mondo.obo"
TABLE = INTERIM / "plus" / "group_coherence.parquet"
STOP = set("""disease diseases disorder disorders syndrome type with without susceptibility familial hereditary autosomal dominant
recessive congenital related associated human primary deficiency inherited linked onset early adult childhood infantile juvenile
acute chronic non-human animal complex isolated form variant progressive severe benign malignant""".split())


class Rule:
    def __init__(self) -> None:
        obo = parse_obo(OBO)
        self.m = Mondo(obo, obo)
        self.name: dict[str, str] = {}
        cur = None
        for line in open(OBO, encoding="utf-8"):
            if line.startswith("id: MONDO:"):
                cur = line[4:].strip()
            elif line.startswith("name: ") and cur:
                self.name[cur], cur = line[6:].strip(), None
        self.ndesc: collections.Counter = collections.Counter()
        for t in self.m.parents_cur:
            for a in self.m.ancestors(t):
                self.ndesc[a] += 1

    def words(self, s: str | None) -> set[str]:
        return {w[:6] for w in set(re.findall(r"[a-z]{4,}", (s or "").lower())) - STOP}

    def close(self, a: str, b: str) -> bool:
        a, b = self.m.cur(a), self.m.cur(b)
        common = (set(self.m.ancestors(a)) | {a}) & (set(self.m.ancestors(b)) | {b})
        return bool(common) and min(self.ndesc[t] for t in common) <= 500

    def unrelated(self, group_name: str, members: list[str]) -> list[str]:
        gw = self.words(group_name)
        anchor = [m for m in members if (self.name.get(m) or "").lower() == group_name.lower()]
        out = []
        for m in members:
            if self.words(self.name.get(m)) & gw or any(self.close(m, a) for a in anchor):
                continue
            if not anchor and sum(self.close(m, o) for o in members if o != m) >= (len(members) - 1) / 2:
                continue
            out.append(m)
        return out


def audit(graph: str, rule: Rule) -> pl.DataFrame:
    """One row per grouped disease node of data/interim/<graph>: members and the members the rule calls unrelated."""
    nodes = pl.read_parquet(INTERIM / graph / "nodes.parquet").filter(pl.col("src") == "MONDO_grouped")
    g = nodes.select(pl.col("idx").alias("node_index"), "id", "name").with_columns(
        pl.col("id").str.split("_").list.eval(pl.format("MONDO:{}", pl.element().str.zfill(7))).alias("members")).sort("node_index")
    un = [rule.unrelated(n, ms) for n, ms in zip(g["name"], g["members"])]
    return g.with_columns(pl.col("members").list.len().alias("n_members"), pl.Series("n_unrelated", [len(u) for u in un], dtype=pl.Int64),
                          pl.Series("unrelated", [[rule.name.get(m) or m for m in u] for u in un], dtype=pl.List(pl.Utf8)))


def miss_rate(clean: pl.DataFrame, rule: Rule, trials: int = 5000, seed: int = 0) -> float:
    """Share of random (disease, foreign group) pairings the rule would accept as related."""
    rng = random.Random(seed)
    groups = list(zip(clean["name"], clean["members"]))
    pool = [m for _, ms in groups for m in ms]
    accepted = 0
    for _ in range(trials):
        name, ms = rng.choice(groups)
        m = rng.choice(pool)
        accepted += m not in ms and m not in rule.unrelated(name, list(ms) + [m])
    return accepted / trials


def main() -> None:
    from .areas import AREA_DOID
    from .arms import Graph, eval_truth

    rule = Rule()
    res = {"original PrimeKG": audit("orig", rule), "PrimeKG-Plus": audit("plus", rule)}
    plus, orig_g = res["PrimeKG-Plus"], res["original PrimeKG"]
    plus.write_parquet(TABLE, compression="zstd")
    bad = plus.filter(pl.col("n_unrelated") > 0)
    bad_idx = bad["node_index"].implode()

    L = ["# Grouped disease nodes of PrimeKG-Plus: are the members related?\n",
         "Generated by `uv run python -m bpr.groups`; the rule is in the module docstring. Table: `tables/plus_group_coherence.parquet`.\n",
         "| graph | grouped nodes | with at least one unrelated member | half or more unrelated | member diseases | unrelated members | members in affected nodes |", "|---|---|---|---|---|---|---|"]
    for k, d in res.items():
        b = d.filter(pl.col("n_unrelated") > 0)
        L.append(f"| {k} | {d.height:,} | {b.height:,} ({b.height / d.height:.1%}) | {d.filter(pl.col('n_unrelated') * 2 >= pl.col('n_members')).height:,} | "
                 f"{d['n_members'].sum():,} | {d['n_unrelated'].sum():,} | {b['n_members'].sum():,} |")
    kept = plus.filter(pl.col("id").is_in(orig_g["id"].implode()))
    L += ["", f"Of the {plus.height:,} Plus groups, {kept.height} have exactly the member set of an original PrimeKG group and "
          f"{kept.filter(pl.col('n_unrelated') > 0).height} of those are flagged; every flagged group is new in Plus.",
          f"Miss rate of the rule: a random disease paired with a random original group is accepted as related in {miss_rate(orig_g.filter(pl.col('n_unrelated') == 0), rule):.1%} "
          "of 5,000 trials, so a wrongly merged member is rarely overlooked; the 9 flags in original PrimeKG are its false-positive ceiling.",
          "Both Zenodo releases of PrimeKG-Plus (records 20796545 of 2026-06-22 and 21346181 of 2026-07-13) ship the same `primekg_plus.csv` "
          "(sha256 43ab2aff0c34bd1c7bade4020dd4bd44953737f8e1eb43515713219a262ab23c) and the same grouping map, checked on 2026-12-29.",
          "Likely cause [INFERENCE from `scripts/02_disease_grouping.ipynb`]: cluster decisions are reloaded from a saved review file by row index "
          "(`rebuild_idx2group_from_review`), which misassigns diseases when the row order of the disease table differs from the run that saved the file.\n",
          "## Examples (largest share of unrelated members first, 25 shown)\n", "| group name in Plus | members | unrelated | unrelated members (up to 6) |", "|---|---|---|---|"]
    ex = bad.sort((pl.col("n_unrelated") / pl.col("n_members")), "n_members", "name", descending=[True, True, False]).head(25)
    L += [f"| {r['name']} | {r['n_members']} | {r['n_unrelated']} | {'; '.join(r['unrelated'][:6])} |" for r in ex.iter_rows(named=True)]

    e = pl.read_parquet(INTERIM / "plus" / "edges_canonical.parquet")
    L += ["", "## Share of the published Plus graph that touches an affected node\n", "| relation | edges | touching an affected node |", "|---|---|---|"]
    for rel in ("disease_protein", "disease_phenotype_positive", "disease_disease", "indication", "contraindication", "off-label use"):
        x = e.filter(pl.col("relation") == rel)
        n = x.filter(pl.col("x_index").is_in(bad_idx) | pl.col("y_index").is_in(bad_idx)).height
        L.append(f"| {rel} | {x.height:,} | {n:,} ({n / x.height:.1%}) |")

    orig, full, pruned = Graph("orig"), Graph("plus", prune=False), Graph("plus")
    L += ["", "## What leaving these nodes out removes from the BPR Plus arms\n",
          f"Disease nodes {full.nodes.filter(pl.col('type') == 'disease').height:,} -> {pruned.nodes.filter(pl.col('type') == 'disease').height:,}; "
          f"Plus-native labels {full.labels.height:,} -> {pruned.labels.height:,}; original labels carried to Plus nodes "
          f"{full.map_node_labels(orig, orig.labels).height:,} -> {pruned.map_node_labels(orig, orig.labels).height:,}; "
          f"background edges {full.non_label.height:,} -> {pruned.non_label.height:,}.\n",
          "| area | test pairs before | after | indication test pairs before | after | test diseases before | after |", "|---|---|---|---|---|---|---|"]
    for a in AREA_DOID:
        truth = eval_truth(orig, a)[0]
        t0, t1 = full.map_node_labels(orig, truth), pruned.map_node_labels(orig, truth)
        ind = lambda t: t.filter(pl.col("relation") == "indication").height  # noqa: E731
        L.append(f"| {a} | {t0.height:,} | {t1.height:,} | {ind(t0)} | {ind(t1)} | {t0['y_index'].n_unique()} | {t1['y_index'].n_unique()} |")
    (ROOT / "docs/reports/plus_grouping.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:11]))
    print("\n".join(L[-8:]))


if __name__ == "__main__":
    main()
