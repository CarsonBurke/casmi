---
date: 2026-12-12
line: discovery
arm: isolation-resolution
status: completed
result: "41364–66, 41368 strict isolation cue W1 −.00130 [−.00418,.00157], H1 −.00037, NP500 −.00110, prospective Duplex +.00008 [−.00133,.00149]. Enveda-180 zero. No promotion."
topics: catalogue-prior, popularity, prior-shift, dev-panels
code: scripts/discovery/isolation_resolution*.py
scratch: data/tmp/discovery_isolation_resolution_20261212/
---

## 2026-12-12 · Specificity of the published sample

Search COCONUT DOI, manual_validation, stereocenters unspecified, annotation_level. [Occurrence lineage](2026-11-28_ideate-prior_occurrence-lineage.md) found cross-source DOI repetition lost W1 −.00247 and native NP500 −.01812. [Organism co-occurrence](2026-11-18_legacy_organism-and-collection-co-occurrence-among-truths-as-a.md) found limited taxon concentration. Neither measures whether the underlying source specifically assigned the whole structure among a small number of isolated samples. [41339–42](2026-12-12_discovery_source-selection.md) found supplier contrasts help H1 standards but weak transfer to other sources. Test [isolation resolution](../ideas/isolation-resolution.md) without fitting to any answers. Read local permitted COCONUT October and LOTUS April only, no network or spectral database. Measure chemical breadth as distinct IK14 reported in LOTUS per normalized DOI. This cannot prove isolation, since occurrence databases may incompletely index the original article.

Within signable 41333 positions, restrict further to IK14s in COCONUT or LOTUS. Fix all other positions and preserve formula and source slots in the three v13 replays. For Duplex restore probability within each (formula × eligible database slot) subgroup while other keys are fixed. Grade on 845 W1, H1 154, NP500 500, prospective 1,438 with contact screen as before. Truth and masks only in the existing post-issue judges. Original labels never train this perturbation. Keep these roles as development and compare entire panels and retained strata. COCONUT and LOTUS are not independent and any exact match may reflect shared curation.

Directional log 2 odds per witness. Primary strict requires at least one stereochemically complete LOTUS assignment (total centers known, zero unspecified) at a DOI with 1–8 recorded IK14s and that precise InChIKey also in COCONUT. Control broad repeats this at ≥32 distinct IK14s, unqualified uses any DOI cross-listed at IK14. Also test a manually validated occurrence (Y), COCONUT quality (annotation 5 with structured CAS and non-IUPAC short word name), and union of strict and manual. Secondary combine strict or manual with a separate ×2 three-supplier effect, vs supplier alone on the same eligible positions. No extra parameter search. Family simultaneous intervals over contrasts to the original, primary vs broad and unqualified, combination vs supplier. Predict strict +.002 W1 C2 NP, +.001 NP500, H1 absolute <.005. Expect strict to outperform broad on NP500 but no overall band supporting +.01. A loss can indicate a preference for known standards over narrowly reported isolates.

Cost public projection and pricing 3 CPUs 4G 62s .010 CPU-h, ~2.6 GiB RSS / 1.6 anonymous vs 41333 .79 anonymous, .7 GB projected COCONUT scan and .09 GB compressed LOTUS (~1.2M rows), <.8 GiB for 3-column key/DOI hash groups. Prior occurrence-lineage measured the same sources. Before full pass estimate profile on 60k per archive with 2 CPUs 3G 27s .003 CPU-h 1.2 GiB RSS vs import .6. Fixture same. Grade 2 CPUs 4G 41s per panel .005 CPU-h RSS ≤3 GiB / 1.6 anonymous, minimum the 41339–42 archive verification and sorts ~4–9 CPU-s, .85–1.35 anonymous plus four further contrasts. No GPU or protected panels.

### 2026-12-12 · Memory profile

41357 on the first 60k rows matched 66,251 distinct structures with 586 strict and ten broad. 1.80 scope CPU-s, 2.57 GiB RSS / 1.79 anonymous, above projection because eager compressed CSV reads materialized the LOTUS stream despite the prefix. Replace with bounded 4 MiB Arrow batches and compare the same 60k prefix at the same resource declaration before full pricing.

41360 reproduced every prefix metric in 1.29 scope CPU-s, 1.23 GiB RSS / .76 anonymous. Proceed with original full budget. The full pass counts all LOTUS DOI records before projecting candidates, so publication breadth includes structures outside the offers.

41367 reached the prospective summarizer but did not publish. Its top-change diagnostic requires the literal control name db. Reissue with that alias for the unchanged 41019 external control and its paired comparisons, otherwise identical at the recorded grade budget. W1/H1/NP500 grades used the preceding harness with v13 alias.

### 2026-12-12 · Narrow articles do not improve the natural product replay

41361 issue 9a92a18446289d97bc8489e922c7f16005c5df028e76c335d6bfc984b45ac466. 738,794 COCONUT rows and 709,740 LOTUS occurrences, union 479,944 IK14. LOTUS 91,377 distinct normalized DOI, 78,025 narrow and 928 broad, 547,100 eligible stereo rows. Distinct keys strict 83,442, broad 13,904, unqualified 151,599, manual 169, quality 5,186, union 83,466. Eligible positions and strict / broad witnesses W1 39,380 (9,017 / 1,568), H1 8,312 (2,438 / 432), NP500 16,083 (3,670 / 498), prospective 5,808 (1,456 / 304).

41364–66, 41368 whole-panel RR@25 change. Simultaneous family 95% within panel over eleven contrasts. W1 uses original mixed weights. The prospective reference called db in the judge is Duplex **external**, verified against the signed per-owner credits. Every panel has prior development exposure.

| Panel | Control | Strict (band) | Broad | Unqualified | Quality | Supplier | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 845 | .780506 | −.001303 [−.00418,.00157] | −.000262 | −.001145 | +.000428 | +.001127 | −.001095 |
| H1 154 | .554422 | −.000371 [−.00116,.00042] | −.000371 | −.000371 | +.000054 | +.000460 | +.000460 |
| NP500 | .834846 | −.001099 [−.00448,.00228] | +.000004 | −.001798 | +.000067 | −.000842 | −.001945 |
| Prospective 1438 | .778364 | +.000080 [−.00133,.00149] | +.000408 | +.000278 | +.000468 | +.000578 | +.000706 |

Manual alone zero and union identical to strict throughout. W1 C2_np 70 and C2_e180 159 unchanged across arms. C2_truth_in_np_db 381 strict −.002406, supplier +.002003. Strict among listed hits W1 −.001629, H1 −.000394, NP500 −.001149. NP500 strict minus broad −.001102 [−.00448,.00228]. Prospective contact-clear 1367 strict +.000404, combined +.000360, supplier +.000438. All measures zero change on Enveda-180 700 and natural_enveda 22. Original three-supplier H1 +.01160 falls to +.00046 under the stricter competitor mask. The difference changes both eligible exchanges and odds, so it cannot identify how many samples were purchased. No deployment. True physical isolation remains unresolved given incomplete publication indexing and shared curation.

41361 6.01 scope CPU-s (10.54 inclusive), 1.88 GiB RSS / 1.36 anonymous. 41363 one fixture passed, .57 GiB anonymous. Grading scope CPU-s 3.70/4.52/9.09/4.01 (8.71/9.38/13.83/8.60 inclusive). RSS GiB 1.35/2.44/2.68/1.71 and anonymous .85/.91/1.35/.89. Failed 41367 peak anonymous .91. Retain signed receipts, positions and credit arrays in scratch, 10,054,126 bytes.
