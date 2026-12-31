# Temporal benchmark labels: emerging drug-indication pairs after T0 = OT 21.06 (2021-06-30)

Rebuild: `uv run python -m bpr.temporal` (module `src/bpr/temporal.py`). Outputs in `data/interim/temporal/`: `ot_indications_<release>.parquet` (one per release), `pair_first_seen.parquet`, `labels_emerging.parquet`, `releases.parquet`.

Parameters: valid = (21.06, 23.06], test = (23.06, 26.06] (release labels; `VALID_END`/`TEST_END` in the module); 'old drug' = first approval year <= 2016; backfill releases = ['21.09', '21.11', '22.02'].

## 1. Sources, datasets and fields

All data: Open Targets Platform FTP `https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/<release>/output/` (CC0 1.0). Only the `indication` lineage is used (it carries every ChEMBL drug-disease indication at phase 0.5-4 with references); `knownDrugsAggregated`/`known_drug` (target x drug x disease rows) were inspected (same ChEMBL source, adds only target granularity) and NOT used.

| era | releases | indication dataset | drug id / disease id | phase | references | drug map | disease map |
|---|---|---|---|---|---|---|---|
| 1 | 21.06-24.09 | `etl/parquet/indication` | `id` (CHEMBL) / `indications[].disease` | `indications[].maxPhaseForIndication` (int 0-4; 4 = approved/label) | `indications[].references[]{source,ids}` (ClinicalTrials, FDA, DailyMed, ATC) | `etl/parquet/molecule.crossReferences` (map; key `drugbank`) | `etl/parquet/diseases` |
| 2 | 25.03-25.12 | `drug_indication` | same | same (float) | same | `drug_molecule.crossReferences` (list of {source, ids}) | `disease` |
| 3 | 26.03, 26.06 | `clinical_indication` | `drugId` / `diseaseId` (one row per pair) | `maxClinicalStage` -> APPROVAL 4, PREAPPROVAL 3.5, PHASE_3 3, PHASE_2_3 2.5, PHASE_2 2, PHASE_1_2 1.5, PHASE_1 1, EARLY_PHASE_1/IND 0.5, PRECLINICAL 0, UNKNOWN null; approved = APPROVAL | `clinicalReportIds` (n_refs = count); `sources` from `clinical_report.source` (26.06 report table, also resolves 26.03 report ids) | `drug_molecule` | `disease` |

Release dates: root FTP directory listing mtime (data-file mtime where the directory was touched >60 days later: only 25.03). Series = the 14 requested releases plus 21.09 and 21.11 (extra, needed to separate post-T0 curation backfill). Releases 21.02-21.04 not used (T0 is 21.06; OT <= 21.06 therefore reduces to 21.06 alone; pairs that existed earlier and were dropped before 21.06 are invisible).

| release | date | dir_mtime | file_mtime | indication_MB | molecule_MB | disease_MB |
|---|---|---|---|---|---|---|
| 21.06 | 2021-06-30 | 2021-06-30 | 2021-06-27 | 3.4 | 3.2 | 7.2 |
| 21.09 | 2021-09-29 | 2021-09-29 | 2021-09-29 | 3.5 | 3.2 | 7.2 |
| 21.11 | 2021-11-24 | 2021-11-24 | 2021-12-05 | 3.5 | 3.2 | 7.2 |
| 22.02 | 2022-03-02 | 2022-03-02 | 2022-03-02 | 3.5 | 3.2 | 6.9 |
| 22.06 | 2022-06-28 | 2022-06-28 | 2022-06-20 | 3.4 | 2.6 | 7.7 |
| 22.11 | 2022-11-24 | 2022-11-24 | 2022-11-23 | 4.3 | 4.5 | 10.2 |
| 23.06 | 2023-06-23 | 2023-06-23 | 2023-06-22 | 4.4 | 4.3 | 10.4 |
| 23.12 | 2023-11-29 | 2023-11-29 | 2023-10-31 | 4.4 | 4.6 | 10.5 |
| 24.06 | 2024-06-19 | 2024-06-19 | 2024-05-29 | 4.6 | 4.8 | 11.5 |
| 24.09 | 2024-09-18 | 2024-09-18 | 2024-08-30 | 4.6 | 4.8 | 11.7 |
| 25.03 | 2025-03-17 | 2025-06-16 | 2025-03-17 | 4.6 | 4.7 | 4.8 |
| 25.06 | 2025-07-10 | 2025-07-10 | 2025-05-28 | 2.8 | 2.3 | 5.3 |
| 25.09 | 2025-09-17 | 2025-09-17 | 2025-08-19 | 2.8 | 2.3 | 5.5 |
| 25.12 | 2026-01-06 | 2026-01-06 | 2025-12-10 | 2.9 | 2.3 | 6.4 |
| 26.03 | 2026-03-23 | 2026-03-23 | 2026-03-23 | 3.5 | 2.7 | 7.3 |
| 26.06 | 2026-06-25 | 2026-06-25 | 2026-06-22 | 5.0 | 14.6 | 7.2 |

No release was skipped: every requested indication dataset was present and small (<5 MB).

## 2. Snapshot tables and mapping losses

Per-release row = (chembl_id, disease_id_raw) mapped to (drugbank_id, mondo). `mondo` is in the current-MONDO id space (alt_id/replaced_by of MONDO v2026-12-01 applied; `mondo_release` keeps the id as OT gave it). Disease map levels: 1 id already MONDO, 2 own dbXRefs MONDO:*, 3 reverse xref from a MONDO row, 4 obsoleteTerms, 5 MONDO.obo `xref ... MONDO:equivalentTo` (EFO/Orphanet/DOID). One raw id may map to several MONDO ids (all kept).

| release | indication_rows | raw_pairs | chembl_ids | raw_disease_ids | rows_drug_mapped | rows_disease_mapped | rows_both | pairs | pairs_approved | pct_drug_mapped | pct_disease_mapped | pct_both |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 21.06 | 47,480 | 45,792 | 7,672 | 1,986 | 28,225 | 39,967 | 24,259 | 24,145 | 2,874 | 0.616 | 0.873 | 0.530 |
| 21.09 | 50,740 | 48,980 | 8,034 | 2,077 | 29,846 | 42,763 | 25,644 | 25,568 | 2,958 | 0.609 | 0.873 | 0.524 |
| 21.11 | 50,740 | 48,980 | 8,034 | 2,077 | 29,846 | 42,763 | 25,644 | 25,568 | 2,958 | 0.609 | 0.873 | 0.524 |
| 22.02 | 50,738 | 48,978 | 8,034 | 2,076 | 29,845 | 42,771 | 25,654 | 25,584 | 2,958 | 0.609 | 0.873 | 0.524 |
| 22.06 | 54,301 | 52,302 | 8,334 | 2,189 | 31,461 | 45,358 | 26,867 | 26,765 | 4,055 | 0.602 | 0.867 | 0.514 |
| 22.11 | 54,298 | 52,298 | 8,334 | 2,185 | 31,459 | 45,247 | 26,812 | 26,738 | 4,064 | 0.602 | 0.865 | 0.513 |
| 23.06 | 57,360 | 55,265 | 8,731 | 2,250 | 32,756 | 47,820 | 27,904 | 27,830 | 4,124 | 0.593 | 0.865 | 0.505 |
| 23.12 | 57,203 | 55,114 | 8,727 | 2,245 | 32,628 | 47,739 | 27,852 | 27,778 | 4,122 | 0.592 | 0.866 | 0.505 |
| 24.06 | 61,647 | 59,143 | 9,683 | 2,392 | 33,820 | 51,462 | 29,006 | 28,923 | 4,321 | 0.572 | 0.870 | 0.490 |
| 24.09 | 61,647 | 59,143 | 9,683 | 2,392 | 33,820 | 50,870 | 28,659 | 28,598 | 4,257 | 0.572 | 0.860 | 0.485 |
| 25.03 | 61,629 | 59,055 | 9,678 | 2,391 | 33,737 | 50,783 | 28,575 | 28,554 | 4,254 | 0.571 | 0.860 | 0.484 |
| 25.06 | 61,629 | 59,055 | 9,678 | 2,391 | 33,737 | 50,790 | 28,578 | 28,557 | 4,254 | 0.571 | 0.860 | 0.484 |
| 25.09 | 61,629 | 59,055 | 9,678 | 2,391 | 33,737 | 50,790 | 28,578 | 28,557 | 4,254 | 0.571 | 0.860 | 0.484 |
| 25.12 | 66,498 | 63,581 | 10,341 | 2,529 | 33,390 | 54,975 | 28,412 | 28,391 | 4,280 | 0.525 | 0.865 | 0.447 |
| 26.03 | 53,950 | 53,950 | 11,418 | 3,083 | 31,260 | 45,400 | 26,030 | 26,017 | 4,850 | 0.579 | 0.842 | 0.482 |
| 26.06 | 86,468 | 86,468 | 11,364 | 3,749 | 50,008 | 72,122 | 40,980 | 40,722 | 4,846 | 0.578 | 0.834 | 0.474 |

`raw_pairs` = distinct (chembl_id, disease_id_raw); `rows_*` = of those, how many had a DrugBank id / MONDO id / both; `pairs` = distinct (drugbank_id, mondo) in the output table; `pairs_approved` = those with max phase 4 / APPROVAL.

Loss reasons: drug side - ChEMBL molecule without a DrugBank cross-reference (mostly biologics, peptides, vaccines, investigational compounds); disease side - raw ids with no MONDO equivalent at levels 1-5 (unmapped prefixes per release below, counted in distinct raw disease ids):

| release | unmapped_EFO | unmapped_GO | unmapped_HP | unmapped_MP | unmapped_Orphanet | unmapped_OBA | unmapped_OBI | unmapped_OTAR | unmapped_NCIT |
|---|---|---|---|---|---|---|---|---|---|
| 21.06 | 191 | 1 | 185 | 2 | 7 |  |  |  |  |
| 21.09 | 198 | 1 | 193 | 2 | 10 |  |  |  |  |
| 21.11 | 198 | 1 | 193 | 2 | 10 |  |  |  |  |
| 22.02 | 196 | 1 | 195 | 2 | 10 |  |  |  |  |
| 22.06 | 210 | 1 | 211 | 2 | 9 |  |  |  |  |
| 22.11 | 214 | 1 | 210 | 2 | 6 |  |  |  |  |
| 23.06 | 219 | 1 | 219 | 2 | 5 |  |  |  |  |
| 23.12 | 226 | 1 | 216 | 2 | 6 |  |  |  |  |
| 24.06 | 252 | 3 | 239 | 2 | 5 |  |  |  |  |
| 24.09 | 284 | 3 | 239 | 2 | 7 |  |  |  |  |
| 25.03 | 284 | 3 | 239 | 2 | 7 |  |  |  |  |
| 25.06 | 284 | 3 | 238 | 2 | 7 |  |  |  |  |
| 25.09 | 284 | 3 | 238 | 2 | 7 |  |  |  |  |
| 25.12 | 275 | 6 | 258 | 2 | 7 |  |  |  |  |
| 26.03 | 364 | 18 | 349 | 2 | 8 | 3 | 1 | 1 |  |
| 26.06 | 454 | 27 | 486 | 2 | 13 | 6 |  | 1 | 1 |

## 3. First-seen table

`pair_first_seen.parquet`: 56,475 distinct (drugbank_id, mondo) pairs over the series. Columns: first_any_{release,date}, first_approved_{release,date}, first_ge3_{release,date}, phase_at_first_seen, max_phase_ever, n_releases (presence is not required to be contiguous). 'first approved' = first release with max phase 4.

Pairs by release of first appearance (21.06 row = whole T0 content; later rows = new pairs only):

| release | new_pairs_any_phase | first_approved | first_seen_directly_approved | months_since_prev | directly_approved_per_month |
|---|---|---|---|---|---|
| 21.06 | 24,145 | 2,874 | 2,874 |  |  |
| 21.09 | 1,645 | 90 | 56 | 3.000 | 18.667 |
| 22.02 | 38 | 1 | 1 | 3.200 | 0.312 |
| 22.06 | 1,309 | 1,106 | 669 | 3.900 | 171.538 |
| 22.11 | 322 | 79 | 79 | 4.900 | 16.122 |
| 23.06 | 1,232 | 60 | 30 | 6.900 | 4.348 |
| 23.12 | 19 |  |  | 5.200 |  |
| 24.06 | 1,418 | 378 | 189 | 6.700 | 28.209 |
| 25.03 | 11 |  |  | 5.900 |  |
| 25.06 | 3 |  |  | 3.800 |  |
| 25.12 | 2,523 | 234 | 128 | 3.700 | 34.595 |
| 26.03 | 6,165 | 1,621 | 896 | 2.500 | 358.400 |
| 26.06 | 17,645 | 76 | 40 | 3.100 | 12.903 |

## 4. T0 reference set and emerging-positive filter

T0 reference positives = original-PrimeKG indication + off-label use at member level (`disease_members`, MONDO ids lifted to current space) + all OT 21.06 pairs at any phase. Original contraindication pairs are used only for exclusion. MeDIC approval dates are NOT used to define T0 pairs.

| relation | n | drugs | diseases |
|---|---|---|---|
| contraindication | 60,899 | 1,263 | 2,074 |
| indication | 16,761 | 1,801 | 2,236 |
| off-label use | 4,723 | 483 | 1,228 |

T0 drugs: orig PrimeKG drug nodes 7,957; DrugBank ids in OT 21.06 molecule 7,618; intersection (eligible drugs) 5,318. 315 current MONDO ids occur in more than one orig node (ids merged by MONDO after 2021): the node whose own id equals the MONDO id is used, else the lowest node index; T0-label matching is by id, so both nodes count as known.

Pairs at OT 21.06 (any phase, mapped): 24,145; of them 1,373 become approved later (T0-known pairs that progressed; deliberately NOT emerging).

Filter cascade (counts are distinct (drugbank_id, mondo) pairs; tier A = first approved in the window, tier B = never approved by 26.06 but first phase >= 3 in the window):

| step | pairs |
|---|---|
| tier A: OT pairs (any drug/disease mapped to MONDO) with event in (21.06, 26.06] | 3,645 |
| tier B: OT pairs (any drug/disease mapped to MONDO) with event in (21.06, 26.06] | 6,510 |
| step 1 absent from OT 21.06 at any phase (both tiers) | 7,806 |
| step 2 not an original-PrimeKG indication/off-label pair (member level) | 7,024 |
| step 3 drug present at T0 (orig PrimeKG drug node AND OT 21.06 molecule) | 5,872 |
| step 4 disease present in orig PrimeKG (member level) | 5,700 |

Tier A per release step of first approval (columns = cumulative filter steps 1-4; `final_tierA` = rows in labels_emerging; `primary` = recommended definition; `excluded` = window excluded):

| release | step1 | step2 | step3 | step4 | final_tierA | primary | excluded | date | window |
|---|---|---|---|---|---|---|---|---|---|
| 21.09 | 56 | 37 | 35 | 35 | 35 | 3 | 1 | 2021-09-29 | valid |
| 22.02 | 1 |  |  |  |  |  |  | 2022-03-02 | valid |
| 22.06 | 687 | 505 | 496 | 496 | 496 | 4 | 31 | 2022-06-28 | valid |
| 22.11 | 79 | 57 | 56 | 20 | 20 | 2 | 15 | 2022-11-24 | valid |
| 23.06 | 33 | 31 | 29 | 29 | 29 | 9 | 0 | 2023-06-23 | valid |
| 24.06 | 210 | 156 | 143 | 143 | 143 | 52 | 16 | 2024-06-19 | test |
| 25.12 | 142 | 113 | 101 | 96 | 96 | 40 | 4 | 2026-01-06 | test |
| 26.03 | 1,004 | 852 | 580 | 562 | 562 | 32 | 33 | 2026-03-23 | test |
| 26.06 | 60 | 53 | 42 | 37 | 37 | 21 | 1 | 2026-06-25 | test |

Rows of `labels_emerging.parquet` by tier and window:

| tier | window | n | primary | drugs | diseases |
|---|---|---|---|---|---|
| A | excluded | 101 | 0 | 90 | 48 |
| A | test | 784 | 145 | 597 | 354 |
| A | valid | 533 | 18 | 338 | 234 |
| B | excluded | 274 | 0 | 204 | 77 |
| B | test | 3,193 | 0 | 970 | 962 |
| B | valid | 815 | 0 | 450 | 336 |

## 5. Dating audit (are 'emerging' pairs really new knowledge?)

All numbers are tier A (first approved in (T0, 26.06]) after steps 1-4, i.e. the rows of `labels_emerging.parquet` with tier A. Flags are not mutually exclusive.

### 5a. Curation backfill right after T0

`direct_approved` = the pair first appears in OT already at phase 4 (no earlier phase-1..3 record: typical of a label/curation add rather than a clinical advance). `suspicious_backfill` = direct_approved AND first appearance in 21.09 AND drug first approved <= 2016; `suspicious_backfill_wide` = same with first appearance in ['21.09', '21.11', '22.02']. 'Old drug' uses `yearOfFirstApproval` of OT 21.06 molecule (missing year = not old).

| grp | tierA | direct_approved | direct_old_drug | suspicious_backfill | suspicious_backfill_wide | old_drug_any |
|---|---|---|---|---|---|---|
| 21.09 | 63 | 35 | 18 | 18 | 18 | 41 |
| 22.02 | 2 | 0 | 0 | 0 | 0 | 1 |
| 22.06+ | 1,353 | 1,267 | 907 | 0 | 0 | 942 |

Tier A in valid+test windows: 1,317; suspicious_backfill 17; suspicious_backfill_wide 17. In the **test** window backfill-flagged pairs: 0 (they cannot occur there by construction: all backfill releases are <= 23.06).

Directly-approved first appearances per release (rate per month in section 3 table) show whether 21.09/21.11/22.02 are anomalous compared with later steps; the same pattern of 'directly approved + old drug' in later releases is documented here by release:

| release | tierA | direct_approved | direct_old_drug | old_drug | share_direct | share_old_drug |
|---|---|---|---|---|---|---|
| 21.09 | 35 | 35 | 18 | 18 | 1.000 | 0.514 |
| 22.06 | 496 | 483 | 450 | 462 | 0.974 | 0.931 |
| 22.11 | 20 | 20 | 15 | 15 | 1.000 | 0.750 |
| 23.06 | 29 | 27 | 7 | 8 | 0.931 | 0.276 |
| 24.06 | 143 | 127 | 98 | 107 | 0.888 | 0.748 |
| 25.12 | 96 | 85 | 56 | 63 | 0.885 | 0.656 |
| 26.03 | 562 | 501 | 266 | 291 | 0.891 | 0.518 |
| 26.06 | 37 | 24 | 15 | 20 | 0.649 | 0.541 |

**Curation-batch releases.** Rate of pairs first appearing directly at phase 4, per month since the previous release (all pairs, before any filter): 21.09 18.7, 22.02 0.3, 22.06 172.4, 22.11 16.1, 23.06 4.3, 24.06 28.3, 25.12 35.1, 26.03 358.4, 26.06 12.9. Median 18.7/month; releases above 3x median = ['22.06', '26.03']. Directly-approved pairs first seen in those releases get `batch_spike` (a bulk ChEMBL/DailyMed label import, not new approvals within that interval).

### 5b. Ontology redundancy (descendant / ancestor of a T0-known indication of the same drug)

`ontology_redundant` = the pair's disease is an is_a-descendant (more specific) or ancestor (more general) of a disease the SAME drug already had at T0 as orig-PrimeKG indication/off-label or OT 21.06 phase 4 (MONDO v2026-12-01 is_a closure, root excluded). `ontology_redundant_anyphase` extends the known set to OT 21.06 any phase; `ontology_redundant_t0onto` uses the MONDO v2021-06-01 hierarchy (what existed at T0) instead of the current one.

| window | tierA | descendant_of_known | ancestor_of_known | ontology_redundant | anyphase | t0_ontology |
|---|---|---|---|---|---|---|
| excluded | 101 | 21 | 37 | 47 | 68 | 49 |
| test | 784 | 183 | 149 | 288 | 399 | 292 |
| valid | 533 | 141 | 163 | 249 | 300 | 253 |
| all | 1,418 | 345 | 349 | 584 | 767 | 594 |

### 5c. Drug status at T0

DrugBank group status ('approved') is not available offline (DrugBank download needs a licence); proxies from OT 21.06 molecule: `isApproved` (ChEMBL max phase 4) and `yearOfFirstApproval`. MeDIC drugList approval flags (`approved_usa` etc.) are current, undated booleans and therefore NOT usable as T0 status.

| window | yb | n |
|---|---|---|
| excluded | 2012-2016 | 2 |
| excluded | 2017-2021 | 2 |
| excluded | <=2011 | 73 |
| excluded | no year | 24 |
| test | 2012-2016 | 46 |
| test | 2017-2021 | 60 |
| test | <=2011 | 401 |
| test | no year | 277 |
| valid | 2012-2016 | 26 |
| valid | 2017-2021 | 34 |
| valid | <=2011 | 436 |
| valid | no year | 37 |

| window | tierA | drug_approved_at_t0 | share | distinct_drugs |
|---|---|---|---|---|
| excluded | 101 | 84 | 0.832 | 90 |
| test | 784 | 596 | 0.760 | 597 |
| valid | 533 | 521 | 0.977 | 338 |

### 5d. Evidence behind the first approved appearance

`sources` at the event release (OT reference sources; 26.x from the 26.06 clinical_report table, which includes regulators EMA/PMDA/FDA, DailyMed labels, TTD/ATC curated lists). `trial_only_phase4` = sources known and all of them ClinicalTrials/AACT (phase 4 inferred from trial registrations only, not a label or regulator). In 26.x 'APPROVAL' is regulator/label/curated based, so the old 'phase IV trial counts as 4' pathway disappears: first-approved counts are not comparable across the 25.12 -> 26.03 boundary.

| release | tierA | sources_known | trial_only_phase4 | has_FDA | has_DailyMed | has_ATC | has_EMA | has_PMDA | has_TTD | median_refs |
|---|---|---|---|---|---|---|---|---|---|---|
| 21.09 | 35 | 35 | 20 | 1 | 2 | 12 | 0 | 0 | 0 | 1.000 |
| 22.06 | 496 | 496 | 14 | 5 | 477 | 0 | 0 | 0 | 0 | 1.000 |
| 22.11 | 20 | 20 | 0 | 1 | 12 | 7 | 0 | 0 | 0 | 1.500 |
| 23.06 | 29 | 29 | 6 | 2 | 2 | 19 | 0 | 0 | 0 | 1.000 |
| 24.06 | 143 | 143 | 23 | 9 | 48 | 14 | 54 | 0 | 0 | 1.000 |
| 25.12 | 96 | 96 | 27 | 2 | 7 | 6 | 52 | 0 | 0 | 1.000 |
| 26.03 | 562 | 562 | 6 | 0 | 30 | 35 | 33 | 70 | 392 | 1.000 |
| 26.06 | 37 | 37 | 10 | 2 | 5 | 0 | 15 | 1 | 6 | 2.000 |

### 5e. T0 coverage baseline (how often did PrimeKG lack an already-approved pair at T0?)

OT 21.06 approved pairs: 2,874; with T0 drug and disease in orig PrimeKG: 2,844; of those present as orig indication/off-label: 1,046 (36.8%). The remaining 1,798 approved-at-T0 pairs are 'old knowledge PrimeKG lacked' by construction and are excluded from the emerging set via OT 21.06 (step 1). A late label add of the same kind after T0 is what the backfill flags try to catch.

### 5f. Concentration, diversity

**Tier A, test window, no flag filtering**: 784 pairs, 597 drugs, 354 diseases. Disease concentration: top-1 2.6%, top-5 10.5%, top-10 17.1%, diseases covering 50% of pairs 65, HHI 0.0063, max pairs per disease 20. Drug concentration: top-1 1.7%, top-10 8.5%, HHI 0.0026, max per drug 13.

| mondo | disease | n | drugs |
|---|---|---|---|
| MONDO:0005113 | infectious disease | 20 | 20 |
| MONDO:0005618 | anxiety disorder | 17 | 17 |
| MONDO:0005044 | hypertensive disorder | 16 | 16 |
| MONDO:0005070 | neoplasm (disease) | 15 | 15 |
| MONDO:0004995 | cardiovascular disease | 14 | 14 |
| MONDO:0007254 | breast cancer | 11 | 11 |
| MONDO:0005644 | amebiasis | 11 | 11 |
| MONDO:0002041 | fungal infectious disease | 11 | 11 |
| MONDO:0005578 | arthritic joint disease | 10 | 10 |
| MONDO:0009831 | malignant pancreatic neoplasm | 9 | 9 |

Top drugs: Amifampridine (13), Sirolimus (11), Fluciclovine (18F) (6), Prednisone (6), Hydrocortisone (6)

**Tier A, test window, primary definition**: 145 pairs, 117 drugs, 101 diseases. Disease concentration: top-1 7.6%, top-5 22.1%, top-10 29.0%, diseases covering 50% of pairs 29, HHI 0.0186, max pairs per disease 11. Drug concentration: top-1 4.8%, top-10 22.1%, HHI 0.0118, max per drug 7.

| mondo | disease | n | drugs |
|---|---|---|---|
| MONDO:0005644 | amebiasis | 11 | 11 |
| MONDO:0005070 | neoplasm (disease) | 7 | 7 |
| MONDO:0004995 | cardiovascular disease | 7 | 7 |
| MONDO:0002268 | dyspepsia | 4 | 4 |
| MONDO:0043653 | herpes labialis | 3 | 3 |
| MONDO:0002258 | pharyngitis | 2 | 2 |
| MONDO:0043797 | spinal cord injury | 2 | 2 |
| MONDO:0008315 | prostate cancer | 2 | 2 |
| MONDO:0021678 | gram-negative bacterial infections | 2 | 2 |
| MONDO:0005961 | sinusitis | 2 | 2 |

Top drugs: Amifampridine (7), Synthetic camphor (4), Ibandronate (4), Ioflupane I-123 (3), Telithromycin (3)

**Tier A, valid window, primary definition**: 18 pairs, 17 drugs, 14 diseases. Disease concentration: top-1 22.2%, top-5 50.0%, top-10 77.8%, diseases covering 50% of pairs 5, HHI 0.0988, max pairs per disease 4. Drug concentration: top-1 11.1%, top-10 61.1%, HHI 0.0617, max per drug 2.

| mondo | disease | n | drugs |
|---|---|---|---|
| MONDO:0004995 | cardiovascular disease | 4 | 4 |
| MONDO:0005070 | neoplasm (disease) | 2 | 2 |
| MONDO:0015486 | keratoconus | 1 | 1 |
| MONDO:0021042 | glioma | 1 | 1 |
| MONDO:0044970 | mitochondrial disease | 1 | 1 |
| MONDO:0002203 | constipation disorder | 1 | 1 |
| MONDO:0006640 | adrenal gland hyperfunction | 1 | 1 |
| MONDO:0009891 | acquired polycythemia vera | 1 | 1 |
| MONDO:0005271 | allergic disease | 1 | 1 |
| MONDO:0005108 | infectious disease | 1 | 1 |

Top drugs: Pacritinib (2), Irbesartan (1), Tenapanor (1), Acipimox (1), Dimenhydrinate (1)

### 5g. TxGNN disease areas (orig PrimeKG nodes listed in `data/raw/txgnn/disease_files/<area>.csv`)

| set | window | pairs | cell_proliferation | mental_health | cardiovascular | anemia | adrenal_gland | any_area |
|---|---|---|---|---|---|---|---|---|
| A all rows | valid | 533 | 62 | 7 | 36 | 8 | 1 | 114 |
| A all rows | test | 784 | 85 | 18 | 64 | 8 | 0 | 175 |
| A primary | valid | 18 | 4 | 0 | 4 | 0 | 1 | 9 |
| A primary | test | 145 | 13 | 6 | 13 | 2 | 0 | 34 |
| B all rows | valid | 815 | 86 | 10 | 27 | 0 | 1 | 124 |
| B all rows | test | 3,193 | 602 | 72 | 210 | 10 | 0 | 894 |

### 5h. Flag summary (tier A, windows valid+test)

| window | flags | n |
|---|---|---|
| test | batch_spike | 482 |
| test | direct_approved | 698 |
| test | drug_unapproved_t0 | 188 |
| test | generic_disease | 69 |
| test | ontology_redundant | 288 |
| test | ontology_redundant_anyphase | 399 |
| test | ontology_redundant_t0onto | 292 |
| test | trial_only_phase4 | 63 |
| valid | batch_spike | 456 |
| valid | direct_approved | 522 |
| valid | drug_unapproved_t0 | 12 |
| valid | generic_disease | 66 |
| valid | ontology_redundant | 249 |
| valid | ontology_redundant_anyphase | 300 |
| valid | ontology_redundant_t0onto | 253 |
| valid | suspicious_backfill | 17 |
| valid | suspicious_backfill_wide | 17 |
| valid | trial_only_phase4 | 38 |

Hard flags removed by `primary` (any of ['raw_pair_at_t0', 't0_contraindicated', 'suspicious_backfill_wide', 'batch_spike', 'ontology_redundant', 'trial_only_phase4']): valid+test tier A 1,317 -> primary 163 (valid 18, test 145).

## 6. Recommended primary definition

**Primary definition = `primary == True` in `labels_emerging.parquet`**: tier A (first appearance at phase 4 / APPROVAL in a release after 21.06), absent from the T0 reference set (orig PrimeKG indication/off-label, OT 21.06 any phase), drug present at T0, disease present in orig PrimeKG, and none of the dating-validity flags ['raw_pair_at_t0', 't0_contraindicated', 'suspicious_backfill_wide', 'batch_spike', 'ontology_redundant', 'trial_only_phase4']. Default split (valid <= 23.06 < test <= 26.06): test 145 pairs / 117 drugs / 101 diseases; valid 18 pairs. Subset `primary_repurposing` (also drug approved at T0 per OT 21.06 and disease with < 500 MONDO descendants): test 93 pairs / 78 drugs / 72 diseases.

Why these filters (numbers in section 5): ontology-redundant pairs are inferable from T0 knowledge; trial-only 'phase 4' is not an approval; the bulk imports at ['22.06', '26.03'] (ChEMBL/DailyMed or schema changes, directly-approved first appearances far above the median rate) carry no usable date; post-T0 backfill of old drugs (21.09-22.02) is old knowledge. `generic_disease` and `drug_unapproved_t0` are scope choices (very unspecific targets; first-ever approvals of drugs that were investigational at T0 are not repurposing).

Residual risk inside the primary test set: 66 of 145 pairs belong to drugs first approved <= 2011 (old drug, new-to-OT label: cannot be separated from genuinely new indications without approval dates); 101 of 145 have an FDA/EMA/PMDA/DailyMed source (the rest rely on curated lists such as ATC/USAN/TTD or trial registries: filter on `sources` for a stricter variant).

Because the flags remove the bulk-import releases, primary pairs concentrate in few releases (section 4 `primary` column), so the default valid/test boundary is lopsided. Primary counts under alternative boundaries (the label file carries `first_seen_release`, so any boundary can be applied without rebuilding):

| valid_end | valid_pairs | test_pairs | test_drugs | test_diseases | valid_repurposing | test_repurposing |
|---|---|---|---|---|---|---|
| 21.09 | 3 | 160 | 130 | 108 | 1 | 99 |
| 21.11 | 3 | 160 | 130 | 108 | 1 | 99 |
| 22.02 | 3 | 160 | 130 | 108 | 1 | 99 |
| 22.06 | 7 | 156 | 126 | 104 | 4 | 96 |
| 22.11 | 9 | 154 | 124 | 104 | 6 | 94 |
| 23.06 | 18 | 145 | 117 | 101 | 7 | 93 |
| 23.12 | 18 | 145 | 117 | 101 | 7 | 93 |
| 24.06 | 70 | 93 | 77 | 69 | 50 | 50 |
| 24.09 | 70 | 93 | 77 | 69 | 50 | 50 |
| 25.03 | 70 | 93 | 77 | 69 | 50 | 50 |
| 25.06 | 70 | 93 | 77 | 69 | 50 | 50 |
| 25.09 | 70 | 93 | 77 | 69 | 50 | 50 |
| 25.12 | 110 | 53 | 51 | 37 | 75 | 25 |
| 26.03 | 142 | 21 | 20 | 16 | 86 | 14 |

Boundary balancing valid and test sizes: valid_end = 24.06. Recommendation: headline benchmark = primary pairs with test strictly after the chosen valid_end (valid used only for model selection, never the sealed test); report results also on `primary_repurposing`, per TxGNN area (section 5g, areas are small: aggregate carefully), and with a disease-macro average because of the per-disease concentration in 5f. Tier B (phase >= 3, never approved) is a weaker positive set: secondary only. Sensitivity: tier A without flag filtering (unfiltered counts in section 4).

## 7. Outputs and sources

| file | rows | MB |
|---|---|---|
| data/interim/temporal/labels_emerging.parquet | 5,700 | 0.080 |
| data/interim/temporal/ot_indications_21.06.parquet | 25,506 | 0.190 |
| data/interim/temporal/ot_indications_21.09.parquet | 26,950 | 0.200 |
| data/interim/temporal/ot_indications_21.11.parquet | 26,950 | 0.200 |
| data/interim/temporal/ot_indications_22.02.parquet | 26,965 | 0.200 |
| data/interim/temporal/ot_indications_22.06.parquet | 28,355 | 0.210 |
| data/interim/temporal/ot_indications_22.11.parquet | 28,298 | 0.210 |
| data/interim/temporal/ot_indications_23.06.parquet | 29,451 | 0.220 |
| data/interim/temporal/ot_indications_23.12.parquet | 29,398 | 0.220 |
| data/interim/temporal/ot_indications_24.06.parquet | 30,705 | 0.230 |
| data/interim/temporal/ot_indications_24.09.parquet | 30,343 | 0.230 |
| data/interim/temporal/ot_indications_25.03.parquet | 30,309 | 0.230 |
| data/interim/temporal/ot_indications_25.06.parquet | 30,312 | 0.230 |
| data/interim/temporal/ot_indications_25.09.parquet | 30,312 | 0.230 |
| data/interim/temporal/ot_indications_25.12.parquet | 30,211 | 0.220 |
| data/interim/temporal/ot_indications_26.03.parquet | 26,070 | 0.240 |
| data/interim/temporal/ot_indications_26.06.parquet | 41,082 | 0.320 |
| data/interim/temporal/pair_first_seen.parquet | 56,475 | 0.300 |
| data/interim/temporal/releases.parquet | 16 | 0.000 |

Inputs: Open Targets FTP (URL pattern in section 1; raw shards in `data/raw/opentargets/<release>/<dataset>/`, plus `26.06/clinical_report/clinical_report.parquet` 74 MB); MONDO v2021-06-01 `https://github.com/monarch-initiative/mondo/releases/download/v2021-06-01/mondo.obo` (30 MB, downloaded here); MONDO v2026-12-01 `data/raw/mondo/v2026-12-01/mondo.obo` (53 MB, placed by another build step, origin not re-verified here); PrimeKG graphs `data/interim/{orig,plus}` ; TxGNN `data/raw/txgnn/disease_files/*.csv`.

## 8. Caveats and unverified items

- First-seen dates are Open Targets ingestion dates (FTP release listing), not regulatory approval dates; resolution is one release (3-12 months). OT 22.04, 22.09, 23.02, 23.09, 24.03 are not in the series, so a pair first seen at 22.06 may have existed in 22.04.
- Phase 4 in the pre-26 `indication` lineage is ChEMBL `max_phase_for_ind = 4`, built from FDA/DailyMed labels, ATC and phase-IV trials; it is not an approval date and can be a label for an old use. ChEMBL curation timing is the main uncontrolled confounder; the backfill / trial-only / ontology flags address it only partially.
- 26.03/26.06 use a different dataset (`clinical_indication`, ChEMBL clinical report model) with new stages (APPROVAL, PREAPPROVAL, UNKNOWN ...); this is a methodology change, so first-approved counts at 26.03 may contain re-curation effects. Compare per-release counts in section 4.
- DrugBank mapping uses OT `crossReferences` only; ChEMBL molecules without a DrugBank cross-reference (many biologics) are lost (section 2). Drug old/approved status is the OT 21.06 (ChEMBL) proxy; DrugBank group status was not checked.
- Disease mapping can be one-to-many (one OT term -> several MONDO ids); every MONDO id becomes a pair, so pair counts are not independent. The `raw_pair_at_t0` flag removes pairs whose (ChEMBL id, OT disease id) already existed in OT 21.06 under a different mapping.
- MONDO ids are compared in the current id space (v2026-12-01, alt_id/replaced_by); `mondo` in the label file is the current id. Original-graph members use the same lift. Terms obsolete without a single replacement stay unchanged.
- `node_index_plus` is null when the disease member is absent from PrimeKG-Plus (build 20260529).
- Pairs in OT <= 21.06 that vanished before 21.06 are not visible (earlier releases 21.02/21.04 not used).
- 26.x 'APPROVAL' includes curated lists (TTD, ATC, USAN) and non-US regulators (EMA, PMDA): an approval anywhere, at an unknown date. Treat `sources` as evidence quality, and 26.03 first-approval counts as a re-curation, not as approvals in that quarter.
- Licences: Open Targets Platform data CC0 1.0; MONDO CC BY 4.0; underlying ChEMBL CC BY-SA 3.0; TxGNN disease files and PrimeKG per their own repositories (not re-distributed here).
