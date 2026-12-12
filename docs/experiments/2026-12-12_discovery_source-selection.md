---
date: 2026-12-12
line: discovery
arm: source-selection
status: completed
result: "41339–42 v13 + registration W1 −.00073/H1 +.00046/NP500 −.00088. Full supplier model −.00991/+.03381/−.01531, all 3 simultaneous bands exclude zero. Three-supplier binary cue +.00118/+.01160/−.00082 and prospective Duplex +.00316 [.00007,.00626], zero on Enveda-180."
topics: catalogue-prior, popularity, prior-shift, dev-panels
code: scripts/discovery/source_selection*.py
scratch: data/tmp/discovery_source_selection_20261212/
---

## 2026-12-12 · A raw count does not distinguish registry entries from repeated names

Search synonym, supplier, depositor, vendor, CAS registry, UNII. [38689–91](2026-12-12_discovery_transfer-prior.md) held synonym AUC .756 and [count channels](2026-11-28_ideate-prior_count-channels.md) H1 knockout costs .119. [Naming versus reporting](2026-11-28_ideate-prior_naming-vs-reporting.md) synonym tilt +.01148 H1 but negative W1 and NP500. [Rethink](2026-11-20_legacy_rethink-frame-label-audit-dedupe-salts-depositors-rank-shape.md) found broad NP supplier effects entangled with popularity, [F1](2026-11-23_ideate_selection-and-ionisation-falsifiers.md) correctly withdrew on vendor plates. No direct registration-number age or word-shape experiment found. Test [registration evidence](../ideas/registration-evidence.md) alongside the [physical sample prior](../ideas/physical-sample-prior.md).

Use only local, public October PubChem CID-InChI-Key, CID-Synonym-filtered, SID-Map and Source-Names. No spectra or supplier library, no query text or overlap with a spectral database as evidence. Aggregate across exact first-block InChIKey matches. An IK14 can contain multiple stereo forms and some drawings excluded from db/structures. Count only numeric aliases passing a CAS-format checksum and distinguish coarse number ranges, a registration sequence proxy without asserting date or uniqueness. Identify short and ordinary word forms by shape, never fit tokens, hand-select individual names or use spectrum source codes. Whitelist chemical registries and suppliers from Source-Names excluding known plates (MCE, Selleck, Prestwick, NIH and Enamine), all spectral sources and database labels. A catalogue deposit does not establish availability or that a lab measured a compound. Use suppliers as a secondary arm. Plate overlaps may remain.

Acquire candidates without answer lookup. [41148](2026-12-12_discovery_physical-list-calibration.md) signed FIT top 16 nominees, plus [41244–46](2026-12-12_discovery_retrieval-free.md) exact v13 member positions W1 raw 845, H1 154 and NP500 500, plus full 41019 prospective database competition 1,438. W1 keep blocklist and metadata off all generated or written hypotheses lacking catalogue membership. Enforce physical and metric mask before applying the prior. No reserve or protected panel. No held labels used for fitting. Fit a conditional logit on FIT to estimate incremental log odds beyond incumbent counts, flags and spectral retrieval, keep a count-only control and isolate source indicators. Evaluate the frozen increment within same-formula member positions only, verified control RR and family-paired simultaneous bands. All historical v13 replays have development exposure. No promotion. Forecast prospective held NLL improvement over counts .005–.03, +.008 H1, +.002 NP500, +.001 W1, all RR lower intervals ≤0. Lock final features and scales before fitting.

Projection cost. Same source compression and membership joins as 11/20 rethink run 2 (153 CPU-s on 11 GB, .47 GiB anon for 51k matched CIDs). ~2M physical names, allowlisted SIDs and max ~5M matched CIDs. Sequential streaming SQL with small hash lookups on the right, extract integer evidence before the group reduction. Estimate .07–.12 CPU-h, 3.2 GiB RSS / 2.1 anonymous, floor ~140 CPU-s compressed scans and ~.8 GiB for hashes, joins and imports. Use 4 CPU 5G 248s; all spill under own scratch. Before full pass profile first 2M rows per gzip, actual proposal axes and output shape 3 CPUs 4G 49s .008 CPU-h 2.7 GiB RSS vs menu verification ~6s and 1.2 GiB. Fixtures 1 CPU 2G 24s .002 CPU-h, 1.0 GiB RSS vs imports .5. No GPU.

### 2026-12-12 · 41310 partial archive throughput

1,333,060 unique candidate IK14s. 3.38s roster, 2M records from each public table produced 134,521 CID matches, 4,974 keys with names and no matching whitelisted source in that partial join. Profile 5.25 scoped CPU-s, ~10s incl imports, 2.43 GiB RSS / .85 anonymous. Proceed with the registered full budget, floor ~145 CPU-s plus 12.0 GB hashing and aggregation. An empty supplier join in the full release would trigger an extraction audit.

### 2026-12-12 · Lock conditional comparison before supervised learning

Use lookup of 1,333,060 candidate IK14s, with existing A1 six quantized counts and six flags ([38609](2026-12-12_discovery_transfer-prior.md)). Exclude unmatched A1 keys from application. W1 independently block every physical and curated alias in 701d07a6 and verify at grade that no masked truth receives evidence. Reproduce the full source and formula position operator of 41244. Fix tie order at original rank. No unlisted, written, unaddressable or censored row moves. H1/NP500 use corrected v13, .554422/.834846, W1 .780506 historical weighted. Report paired intervals for each full panel, member-hit subset, W1 C2 with NP database support and v13 sparse. No v13 replay identified as a fresh test. Use fixed 41019 external and DB on 1,438, including the separate 1,367 train_and_v13_clear contact screen. No reserve. Confirm 40469 control credits, C/W and group mass unchanged for each prospective adjustment. This tests out-of-FIT transfer conditional on original coverage and the recorded screen.

Fit three nested listwise logistic models with the same log-score offset (39785 public-inclusive OOF prices), target-formula top-16 competition on reached FIT only. Use linear A1 controls with presence indicators and capped count slopes. Registration adds numbers by validity and magnitude, word-shape, standards labels and explicit registry markers plus regulatory source. Expanded adds supplier categories. Fit ridge penalty 16 per squared coefficient / 2 on summed losses. No training from v13 or any evaluation roster. Use the difference of fitted candidate-only log odds versus the matched count model, clipped to ±2, with coefficient .5 primary, 1 full strength. Independent sensitivity using valid registration indicator alone at +log 2. Report expanded vs registration. Treat rankings as operating-point tests. Within-formula NLL on prospective and counts of moved cases diagnose why any ordering improves. No comparison of plate-selected sources can establish stock on the test chemistry.

Fixture and profile. Validate CAS check digit and stationarity on synthetic examples and check the gradient and slot preservation. CPUjob one CPU 2G 24s .002 CPU-h 1.2 GiB RSS vs .6 imports. Profile authenticated addresses and a systematic 1/16 FIT subset with all models. CPUjob 3 CPUs 5G 69s, .012 CPU-h, 3.7 GiB RSS / 2.1 anonymous vs ~1.8 GiB of mapped isomer keys and counts, ~100 MB of compressed candidate features and 8 CPU-s digest and projection floor. Full budget after measured profile.

### 2026-12-12 · 41312 extraction and 41321 conditional profile

[41312](../../data/tmp/discovery_source_selection_20261212/evidence.json) a3f177ef. 2,506,962 CIDs mapped to 1,333,060 physical IK14 candidates. 1,180,064 with aliases, 196,461 with CAS-format numeric strings passing checksum, 10,618 ordinary single words, 59,748 with whitelisted deposits (including 48,969 regulatory). 107.85s, 156.62 scoped CPU-s, 2.70 GiB RSS / 1.12 anonymous. Red-team note: all 15 selected Source-Names aliases were independently checked against the pinned file and each maps to one provider. SID labels restricted to the whitelisted set. Filtered names have no depositor and the registry regex includes NSC among other registration markers. No causal or plate independence claim. Reapply W1 censorship at pricing after the joint lookup, including sparse recorded metric aliases and curated rows. Verify the 229 masked-answer appearances after locking orders.

41321 real profile A1 indexed 1,333,044 keys (16 absent). 3,658 reached labels over 56,192 eligible positions, last NLL 1.53233 counts, 1.49670 registration, 1.48851 expanded on the same training rows. 10.62s projection + 1.94s authentication and .075s solver. 12.27 scope CPU-s, 3.89 GiB RSS / 1.44 anonymous. Full job ~24–34s, .010 CPU-h 4.1 GiB RSS / 2.2 anonymous, versus projection 12.56s and linear 1.2s optimizer if iteration count is constant. 3 CPUs 5G 49s. Issue candidate-only odds tapes under all four exposures 2 CPUs 4G 39s, .005 CPU-h / 2.8 GiB RSS / 1.2 anonymous vs .9 anon and 5–9 CPU-s index reads. Grade 2 CPUs 4G 54s each .007 CPU-h, <3.2 GiB RSS / 1.9 anonymous, vs [41244–46](2026-12-12_discovery_retrieval-free.md) 10–17 CPU-s and 2.7 GiB peak RSS. Seal exact orders before truth joins.

### 2026-12-12 · 41327 FIT model lock

[41327](../../data/tmp/discovery_source_selection_20261212/fit.json) d7cd61ad. Training scope 58,220 answers in first sixteen of 70,902 sorted owners (selection on reached positions), 58,006 with siblings, 894,355 same-formula slots. Training NLL 1.530406→1.499389→1.492251. Systematic name indicator −.88, lower serial groups below 10k/100k −.51/−.56 conditionally, natural-products catalogue group +1.98 in expanded. These are training associations conditional on counts and retrieval in a selected cohort. 18.63 scope CPU-s, 4.29 GiB mapped RSS / 1.47 anonymous. Before grading add an explicitly secondary +log 2 indicator of ChemFaces, BioCrick or TargetMol evidence alone to isolate that contrast and test the direction above. Six arms in all including valid registration alone, and one expanded vs registration pair. Lock raw adjustments and literal proposal order before opening grades. As in 41244–46, the canonical corrected H1 and NP500 scores are reconstructed in the judge from the frozen readers, with no influence on the candidate evidence.

### 2026-12-12 · Supplier evidence separates one panel, with losses on two others

[41333](../../data/tmp/discovery_source_selection_20261212/issue.json) 3961c53f sealed the raw score vectors and candidate tapes. 2.45 scope CPU-s, 1.45 GiB RSS / .79 anonymous. 41337 passed three fixtures for checksums, loss derivatives and row preservation. Within the eligible member set, 162,925 of 162,940 W1, 21,145 of 21,145 H1 and 74,027 of 74,028 NP500 positions had A1 support, plus all 180,580 occupied prospective DB slots. 4,159/988/1,721/1,686 have a ChemFaces, BioCrick or TargetMol deposit. W1 checks **233** occurrences of any masked key on all 421,417 candidates, compared with 229 previously on a smaller offer subset. All inactive. No unlisted or masked position moved. H1 and NP500 score tape and literal order locked first, then correct v13 scores reconstructed from signed archive inputs inside the original judge. All controls passed. W1 is the historical fitted archive, not a new holdout.

| RR@25 | [W1 845](../../data/tmp/discovery_source_selection_20261212/w1_grade.json) | [H1 154](../../data/tmp/discovery_source_selection_20261212/h1_grade.json) | [NP500 500](../../data/tmp/discovery_source_selection_20261212/np500_grade.json) | [Prospective external 1,438](../../data/tmp/discovery_source_selection_20261212/prospective_grade.json) |
|---|---:|---:|---:|---:|
| v13 or Duplex | .780506 | .554422 | .834846 | .778364 |
| Registration × .5 | .779771 | .554877 | .833963 | .779471 |
| Expanded × .5 | .776221 | .575354 | .830317 | .780324 |
| Registration × 1 | .778316 | .555641 | .833257 | .779761 |
| Expanded × 1 | .770599 | .588233 | .819536 | .777228 |
| Numeric registration × log 2 | .780324 | .553653 | .832990 | .779866 |
| Three suppliers × log 2 | .781685 | .566019 | .834022 | .781528 |

Family simultaneous95 over seven contrasts on each v13 panel and fourteen on prospective. Registration × .5 vs v13 −.00073 [−.00277,.00130] / +.00046 [−.00060,.00151] / −.00088 [−.00241,.00064]. Expanded × 1 −.00991 [−.01954,−.00028] / +.03381 [.00024,.06739] / −.01531 [−.03058,−.00004]. Expanded × .5 H1 +.02093 [.00190,.03996]. Three-supplier single cue +.00118 [−.00238,.00474] / +.01160 [−.00111,.02430] / −.00082 [−.00362,.00197]. Owner RR wins/losses against v13 for this cue 9/7, 19/0, 6/3. No basis for robust v13 promotion.

| Cell, full-panel RR over the indicated owners | Original | Registration .5 | Expanded .5 | Expanded 1 | Three suppliers |
|---|---:|---:|---:|---:|---:|
| W1 listed hit 571 | .84619 | .84527 | .84083 | .83380 | .84766 |
| H1 listed hit 145 | .58883 | .58932 | .61107 | .62474 | .60115 |
| NP500 listed hit 478 | .86909 | .86816 | .86435 | .85307 | .86822 |
| W1 C2 NP database 381 | .76426 | .76274 | .75798 | .74888 | .76636 |
| W1 sparse 232 | .69261 | .69251 | .68429 | .67770 | .69356 |
| H1 sparse 25 | .52741 | .52726 | .53001 | .53728 | .54996 |
| NP500 sparse 108 | .72276 | .72299 | .72621 | .72360 | .72291 |
| Prospective contact-clear 1,367 | .77901 | .77961 | .77974 | .77692 | .78205 |
| Enveda-180 700 | .86486 | .86651 | .86651 | .86860 | .86486 |
| Natural Enveda 22 | .36672 | .36899 | .36899 | .36899 | .36672 |

Prospective raw external registration +.00111 [−.00215,.00437], three suppliers +.00316 [.00007,.00626]. DB .770387→.771435 and .773583 respectively. Structure NLL on 1,249 retained DB hits .59061→.58149 (registration −.00912 [−.01613,−.00211]), .58671 (expanded −.00390 [−.01495,.00714]), .57364 (three suppliers −.01698 [−.02439,−.00956]). The 1,367 subset is a contact screen of exposed owners, not a new split. The 70,902 FIT training source remains family-isolated under its published protocol. The acquisition and chemical selection behind H1 and the mixed public QTOF sources can induce supplier enrichment. The additive cue has no effect in either prospective Enveda cell, W1's 70 NP-example C2 or 159 e180 C2. The losses of expanded × 1 on W1 concentrate on NP database C2 and literature-positive C2. The measured incremental supplier effect cannot establish who actually measured a hidden compound. Raw names and source counts have no independent timestamps for procurement, availability or isolation.

The 1.33M-key lookup covers only these archived surfaces. Serving the same cue on arbitrary spectra would require scanning all approved provider rows and binding matching CIDs across the whole catalogue, then projecting a small flag onto the identity index before offline packaging. No per-query network lookup or private library is required. No delivery package built given the transfer result.

41339/40/41/42 scope CPU-s 3.16/4.43/8.74/4.34, process RSS 1.33/2.43/2.83/1.77 GiB, anonymous .85/.92/1.35/.91 GiB. Signed source projection, model, tapes and grades 113,628,250 bytes.
