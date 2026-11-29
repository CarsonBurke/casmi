---
date: 2026-11-28
line: ideate-prior
arm: occurrence-lineage
status: completed
result: "DOI replication within matched registry/popularity slots gives W1 −.00247 [−.00494,−.00050], H1 +.00014 and native NP500 −.01812 [−.03081,−.00727]. Perfect W1 coverage +.00548 [.00180,.01105], +.00680 without popularity bins."
topics: catalogue-prior, popularity, dev-panels
---

## 2026-11-28 · Independent reporting after matching the shelf's catalogue footprint

The broad registry correction [failed transfer](2026-11-28_ideate-prior_registry-transfer.md). The project already [uses DOI metadata to approximate historical availability](2026-11-09_legacy_lead-takeover-temporal-reach-of-new-natural-products.md), and the documented [prior2 census](../data.md) separates eligible occurrence and measurement records. The record search found no within-formula held-rank contrast isolating distinct DOI reporting within one registry footprint.

Consider four mechanisms following the registry result.

1. Multiple isolated samples provide evidence beyond copied curations. Exact source works can bound the coverage of this mechanism now.
2. Primary reports that name just one formula peer support a narrower choice than a report that lists a whole isobaric series. Cross-record citation breadth can be read without a fit, but formula-peer counts are incomplete on a native shelf.
3. Curated occurrence taxa spread across unrelated biological lineages could support general sample prevalence. Test matched primary-report counts and reject taxon replication that traces to one work.
4. Biochemical regimes can change the ratio of endogenous to synthetic isobars. A source- or protocol-conditional tilt needs membership-free chemistry evidence and a matched foreign-scan control. A model using classification evidence absent from the frozen readers requires a separate specification.

**Before scoring.** I put 70% on a +.02 oracle miss for mechanism 1 in the measured matched W1 regime. Require two or more registered sources with parseable DOIs per key in the main lineage contrast. Within a fixed formula and exact source-coverage bitmask, and within two coarse capped composite bins on W1/H1 (below 4, 4 or more), give a fourfold odds bonus to candidates reported by at least two works. Only compare source-coverage strata with options on both sides. Treat W1 C3 unchanged to avoid pricing simulated absence as real occurrence evidence. For NP500 composite popularity is unavailable, so match only source bits and keep the native approximation. Use the incumbent-best drawing per key. Freeze all positions outside the matching stratum. Separately give the ideal policy knowledge of the truth and promote it to the first slot it could reach within that stratum. This is a ceiling for the exact source-and-popularity-matched family, not for all possible uses of occurrence evidence. Under a wider scope without popularity bins, report coverage only as a diagnostic without promoting it.

Read shared DOI, union DOI and support masks from LOTUS's signed plant census, COCONUT's raw DOI field, and original NPAtlas DOI. Use only valid normalized DOI strings, never count donor spectra, and retain missingness. Lots of repeated DOIs can correspond to one work citing others. Distinct works can describe the same isolation or an assay standard. No claim of independent isolation rests on DOI strings alone. Expect the positive raw registry effect to attenuate and the net matched boost to stay below +.005 on W1 and NP500. A positive lower interval and perfect-order headroom ≥.02 advance the route. W1 oracle below .02 parks this branch of the idea, regardless of point MRR. Conditional W1 evidence needs an independent panel fence.

Expected 12–50 scoped CPU-s, floor about 6 s for reading and digest-binding the 668 MB COCONUT structure CSV and the projected shelves. Peak expected anon .8–1.4 GiB, floor .4 GiB. Run priority 2 with two CPUs and a 2.5 GiB cap. No fit or GPU.

### 2026-11-28 · Source-lineage result

| Panel | Fixed DOI replication tilt [95%] | Truth-aware slot oracle [95%] |
| --- | ---: | ---: |
| W1 class mix, C1/C2 tested | −.00247 [−.00494, −.00050] | +.00548 [+.00180, +.01105] |
| H1 exact native | +.00014 [.00000, +.00042] | +.00649 [.00000, +.02027] |
| NP500 native key projection | −.01812 [−.03081, −.00727] | +.02829 [+.01749, +.03993] |

On W1, 219 C1/C2 truths have DOI coverage from at least two sources. The single-work versus multi-work contrast exists in the same formula, support pattern and popularity bin on 59 owners. The policy helps three and hurts 13. Pool composition accounts for the sparse actionable controls. e180 contributes zero DOI-covered truths. H1 has only two matched owners and improves once. NP500 has 106 matched owners, five gains and 20 losses. NP500 lacks raw count bins and is a weaker control of popularity confounding. The observed W1 oracle without the popularity bins is +.00680 [+.00291,+.01246]. It still requires exact registry flags and multiple DOI sources, and treats C3 as untested. The practical forecast and the resource floor held. A W1 upper interval below .02 rejects this narrow lineage route.

Failure locus: data. Repeated DOI reporting can nominate the wrong isomer, and duplicate versus independent evidence is only partially identifiable from DOI strings. COCONUT and LOTUS can share reporting, LOTUS's source slice is land-plant, and current citations can describe observations closely related to a held label. Reading public candidate metadata in this diagnostic makes no new training exposure. Raw discovery and occurrence data by sample remain open mechanisms.

CPU job 29859 used 7.39 scoped CPU-s and ~1.62 GB anon across the three panels, no fit or GPU.

[Code](../../data/tmp/ideate_prior_20261128/lineage.py) · [Bound outputs](../../data/tmp/ideate_prior_20261128/lineage.json)
