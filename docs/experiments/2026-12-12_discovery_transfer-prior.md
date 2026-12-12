---
date: 2026-12-12
line: discovery
arm: transfer-prior
status: completed
result: "38689–91 and 38726. Held 18,038 synonym AUC .75635 [.74865,.76405], .49720 exchanged. Direction gains .00862 [.00627,.01098] on close first pairs, −.00288 otherwise unrestricted. All 229 historical masked-key appearances have zero evidence."
topics: inverse, training-recipe, eval-protocol, shortcut-leakage, dev-panels
code: scripts/discovery/transfer_prior.py, scripts/discovery/transfer_prior_lookup.py, scripts/discovery/transfer_prior_issue.py
scratch: data/tmp/discovery_transfer_prior_20261212/
---

## 2026-12-12 · Does public catalogue evidence mark realistic competition?

Search for literature, pc_lit, synonym, pc_sids, public catalogue and prior shift found [W1/H1 count counterfactuals](2026-11-28_ideate-prior_count-channels.md), [A1 schema corrections](2026-12-11_v33_a1-context.md), [failed blind catalogue shift](2026-11-29_ideate-chem_blind-cohort-empirical-bayes.md) and [38570](2026-12-12_discovery_rel-reader-grade.md). The tree-specific synonym and citation effects do not identify an optimal public prior on the one-model menus. The graph-only reader severely overfit, so separate the effect of public evidence from m/z and source information and check transfer before relying on it.

Project the signed public A1 counts for each physical representative at the issued positions. The converter keeps the six original quantized log1p columns (literature, synonyms, patents, CIDs and separate COCONUT and LOTUS organism counts), plus COCONUT, LOTUS, ChEBI, HMDB, LIPID MAPS and NPAtlas source membership from the public catalogue flags and explicitly allowed curated columns. No pc_sids, identifiers, reference availability, candidate path, query labels, experiment membership, fitting exposures, ranks or scores as evidence. No membership inferred from organism count. No access to blocked or proprietary libraries. Require the original data digests and exact menus. Historical 845 needs the signed global catalogue exclusions applied to all exposures before use.

Forecast at least 90% of reached development answers with nonzero synonym counts against <50% of competing keys. Candidate-only synonym AUC on the returned support >.80, within-query exchange of measured same-formula truths gives .50, assignment permutation ≤.52. These are shortcut diagnostics. A high candidate-only score can reflect the selected development population or correlated prior evidence rather than spectrum conditioning. Never use answer status to compute inputs or fit a leaderboard mixture. Do not open the reserve.

Under cpujob, 2 CPUs. Fixtures 3 GiB cap, 29s, predicted 2–5 CPU-s (.0014 CPU-h), .9 GiB process peak vs import floor .4 GiB/.9s. Profile a representative block per role before the complete projection. Profile and full jobs 5 GiB cap and 47s, zero GPU, forecast 4–8 and 8–22 CPU-s (.0062 CPU-h maximum), 3.5 GiB process RSS including ~1.9 GiB memory maps. Minimum authenticated source read 1.9 GB plus projected ~80 MB for the 11.1M selected positions using packed flags, ~3 CPU-s and .6 GiB anonymous for imports, index and output block. The decoded tensors only materialize on consumer load.

### 2026-12-12 · Measured gather

38609 authenticated all public sources in 1.88s, then packed a systematic 1/24 set of both menus with copy and reversal checks in .261s. Process 3.28 CPU-s and 1.56 GiB peak, .63 GiB sampled anonymous. Full projection now forecast 5–9 CPU-s and 2.8 GiB peak with 3 GiB cpujob memory and 27s limit. The masks and six source flags share one byte, giving a ~79.7 MB packed release.

### 2026-12-12 · Historical transport

38612 signed the fit and receiver releases on all 8,848,807 and 2,249,921 live positions. 5.678 CPU-s, 2.364 GiB process peak, .612 GiB anonymous. All live candidates have nonzero evidence. This is an important limitation for any generated structures without database support.

Use the signed historical observation release 094fc5bb and its selected positions. Require an exact match to a physical drawing or the catalogue's stored reduced metric key. Check raw IK14 joins separately against available normalized keys. Never grant credit for a near match. Collapse duplicate identities across occurrences and censor *all* blocked physical rows and public annotations using the signed v33 global mask, including both sides of the four documented duplicate aliases. Unknown, ambiguous and censored entries have the same all-zero vector. Check equality after reversing and duplicating positions. Audit the masked population only after release. Estimated CPU 6–14s (.0039 CPU-h), two CPUs, peak 3.5 GiB mapped, 1 GiB anonymous, 5 GiB cap, 43s including cold reads, zero GPU. Authenticate inputs and read approximately 2.4 GB plus signed history, ~3 CPU-s and .6 GiB anonymous minimum.

### 2026-12-12 · Historical release and audit protocol

38646 issued 14,918 nonzero of 34,615 live positions by literal and metric witnesses, zero ambiguities, 43 censored distinct keys, 19,636 distinct unresolved. Cost 8.015 CPU-s, 3.21 GiB peak process, .95 GiB anonymous. The releases are fixed by [these pins](../../scripts/discovery/transfer_prior_release.py). Test the resulting historical unknowns for alternative raw IK14 matches, which do not on their own establish a normalized metric-key match. Measure source membership association only downstream of the release, including the complete set of occurrences of any masked key, without unmasking any data as model inputs. Any discrepancy is a release audit and must be reported as such.

For each channel audit owner-mean all-rival concordance, retained answer and competitor prevalence, RR@25, and stability under a wrong allocation of every feature vector to a random valid candidate of the same composition. Sources never enter these scores. Use literal ties with exchangeable fractional credit on count scores as a measure of information. This diagnostic is distinct from the historical grade's lexical tie rule. Use exhaustive reciprocal pairs where both measured answers are in both realized menus. Report both origins, including cases where no metadata are present. Static evidence must be invariant to the acquisition for both identities. No optimizing coefficients, public or reserve. Compare the number of times a count beats rivals on the full menu, among same-formula rivals, and on the reciprocal subset. Use 4,096 family bootstrap draws, max standardized intervals over the channels per native outcome. Forecast 7–19 CPU-s (.0053 CPU-h), 3.5 GiB RSS, 1.7 GiB anonymous, 5 GiB cap and 52s per complete audit job with a 2 CPU grant. Imports, signed data, ~0.5 GB public vectors per full pass, and mandatory identity checks cost ~4 CPU-s and 1.1 GiB.

### 2026-12-12 · Measured selection and transport

38668 verified every one of 229 positions equal to *any* masked answer key had no public evidence. This includes all 221 reached C3 answers. Among 571 reached member answers, 563 have public evidence. Of 19,679 zero-vector distinct keys, 161 have possible unblocked raw IK14 matches, none a measured answer. These are a lower-quality witness than the literal or stored normalized matches fixed at issue. They remain unresolved. For the same reason an unsupported candidate should never be interpreted as having zero external interest. 38662 passed 16 fixtures, 38688 passed all 18 including tie accounting and reciprocal matching.

[38689, 38690 and 38691](../../scripts/discovery/transfer_prior_audit.py) compared the 12 released columns, total curated membership, and whether any public attribute is positive. Each reported RR treats a tie as exchangeable, includes misses, and uses just one attribute for all candidates. The simultaneous 95% intervals resample entire families over all 14 diagnostics, separately for each endpoint. AUC averages over rivals within each reached menu then across owners with at least one rival. Public evidence is the same after changing acquisition for every measured candidate in both directions.

| Population | n | Reached | Synonym RR | AUC | AUC after exchange | Positive answer / rival |
|---|---:|---:|---:|---:|---:|---:|
| FIT | 70,902 | 64,325 | .10364 [.10048,.10680] | .75339 | .49687 | .9871 / .6674 |
| Receiver | 18,038 | 16,850 | .10657 [.10032,.11282] | .75635 | .49720 | .9850 / .6707 |
| Historical member | 607 | 571 | .45043 | .84700 | .50495 | .9335 / .3584 |
| Historical C3 | 238 | 221 | .02660 | .34282 | .53411 | .0000 / .3144 |

AUC is conditional on 64,302 FIT and 16,843 receiver comparisons. The receiver simultaneous interval [.74865, .76405] refutes the .80 forecast. Synonyms are much more common among rivals than expected. Historical C3's .53411 exchange keeps unknown formulas and known singleton compositions fixed. Restricting to declared same-formula rivals gives .30633, .49808 exchanged on C3 and .84998, .49070 on members. Conditioning historical members further on support for both keys removes a large part of that difference. On 539 such owners, synonym AUC .73393 compares to .75635 on receivers. The historical filter changes menu composition and uses labels to *report* a stratum. It cannot be an inference policy.

| Attribute | Receiver AUC | Positive answer / rival | Historical covered member same formula AUC | Positive answer / rival |
|---|---:|---:|---:|---:|
| Literature | .52681 | .0926 / .0420 | .67764 | .5863 / .3762 |
| Synonyms | .75635 | .9850 / .6707 | .73393 | .9462 / .7975 |
| Patents | .47224 | .0537 / .1261 | .64886 | .4564 / .3096 |
| PubChem CIDs | .57116 | 1.0000 / 1.0000 | .67291 | .9907 / .9949 |
| Curated source count | .51866 | .0403 / .0030 | .73081 | .7143 / .3871 |

The patent association changes sign on historical members. Public membership differs by more than an order of magnitude. Dropping the same-formula and both-supported requirement, even the knowledge that *any* public feature exists gives .23275 RR on members versus .02102 on C3. Every FIT and receiver candidate has this indicator. Training therefore cannot identify its coefficient for a generated structure. These shifts preclude any simple inference to the board.

On 1,738 unordered receiver pairs with both measured answers present on both menus, directional accuracy was exactly .500 for every public attribute vs .84177 for Structure. On 23,427 reciprocal FIT pairs Structure obtained .82445. The six historical reciprocal same-formula pairs provide little precision. Exact cancellation for every static score is a consistency property of the two directions, independent of how strong the prior is on unmeasured rivals.

Outputs below `data/tmp/discovery_transfer_prior_20261212/` bind inputs and code. SHA prefixes historical_check.json 0eb1aef4e294, receiver_audit.json 3e0d46af40ca, historical_audit.json 183a9822e1e9, fit_audit.json 2e80e9247b7a. Process CPU-s / peak GiB / sampled anonymous GiB respectively 7.49 / 2.77 / 1.01, 7.05 / 1.32 / .82, 4.81 / 1.43 / .95, 9.42 / 1.78 / 1.17. The packed projections occupy 79,937,692 bytes including receipts.

### 2026-12-12 · Does metadata choose the better plausible challenger?

The [naming vs reporting](2026-11-28_ideate-prior_naming-vs-reporting.md) audit found no transferable advantage in penalizing papers relative to synonyms. The above result identifies large changes in prior support. To isolate competition where spectral evidence is close, form disjoint pairs of adjacent original Structure ranks, (1,2), (3,4), … within the first 24, before grading. Keep pairs with two known catalogue entries and identical known formula. This test never changes the menu or scores. On contests containing the answer, count how often larger prior values point at the better direction versus displacing correct answers. Value each disputed direction by the exact difference of reciprocal rank between the two slots and report summed difference over all owners, with a family bootstrap for receiver. A tie preserves the original order. This is a constrained diagnostic of evidence at local competitions, never a learned fusion or submission policy. Also report first-pair-only and close first-pair results, where close means the gap between the top two is at most one tenth the span from first to the last live score in the top 25. A gap criterion fixed before labels avoids selecting a favorable level after the read. Forecast the synonym direction marginally harmful overall on receivers, potentially helpful at the close top two, and favorable on historical covered members. Patents may reverse.

Two CPUs with 3 GiB cap, 35s, no GPU. Predict 5–12 CPU-s (.0034 CPU-h), 1.8 GiB process peak, .95 GiB anonymous vs ~3s and .6 GiB floor for imports, two signed input loads, and 18,883 × 12 disjoint pairs. Use one family interval computation across channels on each supported cohort.

### 2026-12-12 · Local direction evidence

[38726](../../scripts/discovery/transfer_prior_frontier.py) measured 215,253 covered adjacent contests with 15,590 answers on 18,038 receivers. Larger synonym counts favored the answer in 2,427 challenge wins and displaced it in 1,669 losses. The rank weights reverse the net gain to −.00126 [−.00571,+.00318]. For just (1,2), 1,131 wins and 1,235 losses give −.00288 [−.00728,+.00152]. For the predeclared close first pair 5,525 owners qualify, 2,677 have an answer in the pair, and 525 wins vs 214 losses give **+.00862 [+.00627,+.01098]** over all 18,038. Outside that margin, 606 wins and 1,021 losses imply −.01150. Over all adjacent contests, the patent direction costs .00953 [.00758,.01149], literature costs .00162 [−.00022,+.00346], and total curated support gains .00191 [.00062,.00320]. The 4,096 family draws control the maximum standardized deviation across all 14 channels and all three strata together.

Historical members had 1,557 covered adjacent contests, only 168 containing an answer. Synonyms win 61, lose 22, +.00500 [−.00274,+.01273] over all 607 members. Just 15 close first contests contained an answer, +.00165 [−.00378,+.00708]. None of 591 covered C3 contests had an answer. Thus only the supplied-formula test has clear resolution here. Replacing confident choices by a metadata direction regardless of the energy gap is risky. No coefficients, raw ranks or learned decisions were changed.

38725 passed four additional fixtures. 38726 used 4.96 CPU-s and 1.53 GiB peak RSS, 1.04 GiB sampled anonymous. No retained files for this calculation. Measured 80,011,463 bytes for the three projections and audits. Reproduce with `python -m scripts.discovery.transfer_prior_frontier` through cpujob using the allocation above.
