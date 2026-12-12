---
date: 2026-12-12
line: discovery
arm: intermediate-unmixing
status: completed
result: "41734 33,985 held-fold FIT lower residual .61386 vs upper .58788. 41751 exclusion of matching non-C/H counts .61119 vs .58406. Same-parent active-minus-weak 25,409 .54857 vs .56340. Strict exposure ceiling W1 +.0232 H1 +.00584 NP500 +.004."
topics: library-matching, forward-model, inverse
code: scripts/discovery/intermediate_*.py
scratch: data/tmp/discovery_intermediate_unmixing_20261212/
---

## 2026-12-12 · Does a physical dictionary of charged intermediates cover difficult isomers?

Records searches for MS3, sub-spectrum, fragment library, daughter, product ion library and secondary fragmentation found [standalone exact neutral standards](2026-11-26_codex-subspec-np_product-ion.md) on 9/49 heavy H1, 13/166 heavy NP500, [40556/57](2026-12-12_discovery_observed-fragment-lineage.md) weak ancestry gains and [41672](2026-12-12_discovery_reaction-memory.md) strong local K1 activation discrimination. [41538–40](2026-12-12_discovery_head-contest.md) shows that a head and challenger can disagree over the chemistry of a shared measured product. Now use the entire retained component as the latent emitter and other parents as repeated interventions on its surroundings. First price observable intermediates. Unobserved intermediates, rearrangements and chemical transformations outside K1 and K2 remain open.

Use 41658 authorized 61,952 FIT train targets and their strongest same-formula other candidate, four whole-family folds. Use all unambiguous source opportunities and also count an optimistic all-assignments ceiling. Cut a bridge, a pair of bridges or a cyclic pair and fingerprint the retained component by six WL steps over atom and bond marks including the cut ports, with hydrogen shift and signed protonation. A fingerprint is a graph proxy. Require measured intact fragment ≥90 Da on ±H precursor within max(.003,10 ppm of parent) at ≥1% base peak with lower emissions in the bag. Keep entire measurement addresses for subtraction controls. Deduplicate aliases. For 41525 W1/H1/NP500 exposed prefixes audit optimistic physical reach only, no fitting and no accuracy claim. These 3 archives have upstream exposures. Keep absent truths and unaddressed offers fixed. Report RR gain possible by magically promoting every visible head loss with a discriminating dictionary hit, split by catalogue route. A strict test requires competing same-mass intermediate signatures each observed on independent FIT parents. Measure the gap to more permissive support.

Prediction ≥10k FIT shared observed anchor owners with different signatures, 500–4k supported by multiple other families for both sides. ≥.010 W1, ≥.020 H1 and ≥.007 NP500 one-sided gain ceilings, below .02 for bilateral support on two independent donors. If ≥200 independent FIT owners have bilateral support, test same-anchor discrimination of their lower peaks using the independently estimated residual spectrum vs isomer-swapped assignments with exposure and isobaric background removed.

CPU fixtures one thread 3 GiB 64s .004 CPU-h, .95 GiB RSS/.8 anonymous vs imports and compiler .7 GiB. Profile actual first 2048 owners after retained compilation example and append remaining training cases. Four threads 7G 115s .013 CPU-h, ≤5.4 GiB RSS/2.3 GiB anonymous. Minimum authenticated graph/scan reads of 41658 (3.61 GiB RSS/.69 GiB anon, 9.84 CPU-s), additional .72 GiB K2 mapped, one pass over compositions and one fingerprint per matched partition. Retain lean address records and hashes. External exposure projections two CPU 5G 85s per panel .008 CPU-h, 3.3 GiB RSS/1.8 anon vs 41538–40 plus the new matching work. No GPU.

### 2026-12-12 · Activation tape and support lock

41713 two fixtures passed (.69 GiB anonymous). 41717 FIT 7,208,924 measured (offer, signature, peak) triples in 25.05 CPU-s, 4.89 GiB RSS/1.20 GiB observed anonymous. First 2,047 after retained compile owner .263s, rest 2.92s. [FIT](../../data/tmp/discovery_intermediate_unmixing_20261212/fit.json) 07283bca. 41720/21/22 [W1](../../data/tmp/discovery_intermediate_unmixing_20261212/w1.json) 950891bb, [H1](../../data/tmp/discovery_intermediate_unmixing_20261212/h1.json) 19b81873 and [NP500](../../data/tmp/discovery_intermediate_unmixing_20261212/np500.json) 9732c3bb required 11.1/5.6/6.4 CPU-s, ≤1.55 GiB RSS/1.03 anonymous. FIT vs external builder changed only import ordering and explicit binding of map stride and end. All four tapes require a lower peak at least 5 Da away in the very same scan and a parent at least 5 Da above.

Compute donor family frequency by polarity, shift and complete port signature excluding every family in the FIT recipient's fold. External exposures are optimistic, with all train families. Maximum over the same measured peak of the minimum exclusive donor support on both candidates defines bilateral support. Strict requires a single signature on each offer and a single signature on the donor peak. Exposure only, no predictive fit. CPUjob 2 threads 4G 73s .006 CPU-h vs 41717 ~5s for compiler, sort ~7M signature incidences and aggregate by fold. 1.8 GiB RSS/1.55 anonymous expected vs .65 imports, .30 inputs, .3–.5 active sorted arrays.

### 2026-12-12 · Independent-family exposure

41725 [support](../../data/tmp/discovery_intermediate_unmixing_20261212/support.json) 0adeb3fb, 8.77 CPU-s 1.69 GiB RSS/1.15 anon. Among the 61,952 FIT train owners 59,371 have a common measured peak with exclusive signatures on each side, 46,751 have a witness for each outside their fold, 34,123 with two strict families per side, 25,438 with five. This large surplus over prediction warrants an independent measured-mass test and parent similarity controls.

| Same-formula head losses at 2–15 | W1 | H1 | NP500 |
|---|---:|---:|---:|
| Either side supported | 84 / +.0473 | 10 / +.0500 | 15 / +.0191 |
| Both exclusive assignments supported at same observed peak | 59 / +.0316 | 5 / +.0272 | 9 / +.0113 |
| Both unique, two independent donor families each | 43 / +.0232 | 1 / +.00584 | 3 / +.00400 |

Weights follow 41525. Oracle promotes every answer where the incumbent or challenger carries the indicated evidence asymmetry. These are retrospective budgets on three specific menus assuming flawless decisions. Families on the external panels need not be disjoint from FIT. No role outside established development used.

### 2026-12-12 · Lock residual assay

Use the strongest observed qualifying peak per FIT owner among the 34,123, ranking ties by peak address. Exactly one signature per side. A donor family contributes at most its single strongest observation of a given signature and polarity. Exclude recipient fold, parent masses within 5 Da of query, and any anchor m/z mismatch >.025 Da. Audit that mismatch before filtering. Balance donor counts across alternatives, up to 16 independent families per side in a deterministic family order. Normalize each donor and query ion vector by the square root of TIC in the tested band, compare mean square-root cosines within .005 Da with monotone one-to-one matching. This compares an empirical spectrum averaged over independent parents to its equal-mass isomer control. Take paired margins for the same query. The distributional difference between the two normalized predictions subtracts common spectrum background.

Primary measure on measured products at least 5 Da below the anchor after removing all ≥1% directly assigned K1/K2 peaks from either candidate in the query. Also measure intact lower band, upper band ≥5 Da above the anchor excluding the precursor region (a placebo for direct descendants), support-only control from donor counts. Require nonempty lower residual for primary conditional discrimination. Include ties with half credit. Report family uncertainty and separate exact reciprocal, same-fold, reversed signature contests if supported. Evaluate lower vs upper on their common support. Parent-specific chemistry, precursor-selection bias and spectral source can survive this subtraction, so even large margins are evidence only if reciprocal and upper controls agree.

Forecast 22k–33k supported after mass controls, <.1% anchor tolerance violations. Lower .55–.65 accuracy, residual .52–.57, upper .50–.54. Seek ≥.03 residual minus upper and ≥.56 reciprocal with meaningful support. CPU only. Fixtures one thread 3 GiB 52s .003 CPU-h, .85 GiB anonymous vs 41713. Main 2 threads 5G 95s .010 CPU-h and 2.8 GiB RSS/1.7 anon vs .65 runtime, .24 inputs, 1 GiB mapped physical data and .4 GiB transient lookups. Sort once on 7.2M projected addresses, traverse ≤1.1M balanced donor emissions with linear merged peak scans. Profile first 2048 queries then retain and finish. No GPU.

### 2026-12-12 · Descendant contrast and same-parent falsifier lock

41731 both fixtures pass (.66 GiB anonymous). 41734 [assay](../../data/tmp/discovery_intermediate_unmixing_20261212/assay.json) 33a56b1d used 14.17 CPU-s, 2.30 GiB RSS/1.10 anonymous. Retained compiled sample .112s, remainder 1.52s. All 2,622,185 signature comparisons pass m/z. Of 34,123 candidates 33,985 supported after parent exclusions. Accuracy (ties half, family SE) .63799 (±.00270) lower, .61386 (±.00272) residual, .58788 (±.00274) upper, .48995 counts. On 33,857 with both bands, residual minus upper +.02574 (±.00350) misses the .03 threshold. Among 19,154 with ≥5 witnesses per candidate the difference contracts to .01136 (±.00463). On 2,421 greedy disjoint reciprocal pairs from different families with exactly reversed alternatives within fold, assignment accuracy .60182 lower, .58736 residual, .57105 upper and .50372 counts. Pairs here test reversal of emitter alternatives. The parent masses need not match. The two sides can have distinct donor masks after parent exclusion.

Upper discrimination, where a daughter cannot occur, is substantial. To measure how much follows the actual intermediate, keep the same alternative, donor owner, adduct and precursor. For each donor's strong witness pick a scan with the same adduct and precursor within .025 Da where its anchor falls below 1% (±.01 Da) and with at least one lower peak. Select the nearest mean CE, missing on both sides treated as a separate matched category, then nearest log peak count. Count exact complete CE-vector matches as a stricter subset. Compare intact signal, these alternate observations, and their difference. Check lower and residual vs upper, with exact CE support and both-signature coverage. Lower signal can increase as the intermediate disappears with CE, making observational contrast ambiguous.

Search same-parent, out-of-series, 41735. Apply the [41735 definitions](../../scripts/discovery/reaction_memory_breadth.py) to the existing FIT group-formula table only. Reproduce all 41734 owner margins before edits. Exclude every donor in the same CH2 series (same H−2C and hetero composition), then exclude all equal non-C/H compositions regardless of hydrogenation. Also evaluate >75 Da parent difference with different hetero counts. These exclusions change donor density. Price baseline on the exact same recipient subsets. Matched-parent difference predicted .50–.53 residual with no more than .02 advantage versus upper. Expect >10k witnesses with different hetero composition and residual .56–.60. Smaller turnover of upper than lower argues for stronger general analogue alignment. Seek matched same-parent residual >.55 with positive ≥.03 residual minus upper, corroborated on exact CE if supported.

Two CPU 4G 95s .011 CPU-h, 2.5 GiB RSS/1.45 anonymous vs 41734 2.30/1.10. Reuse signed pairs, hash donor order and batch one computation per distinct active donor, reuse matched cosine evaluations across exclusion masks. Additional cost of CE and peak traversal for at most 2.62M cross-fold witnesses, roughly 1.5s per additional balanced read. Fixture one CPU 3G 55s .003 CPU-h ~.8 anonymous vs .66 in 41731. No GPU.

### 2026-12-12 · 41751 same-parent activation contrast

41749 two fixtures passed, .65 GiB anonymous. 41751 [control](../../data/tmp/discovery_intermediate_unmixing_20261212/control.json) f5ab5a98 reproduced the full donor counts and three scoring margins of every 41734 recipient bit-for-bit. CE matching excludes donor pairs with missing energies on only one side. The exact rows require a known complete matching CE vector. Energy matching does not ensure identical instruments, noise, acquisition windows or simultaneous activation of other pathways. Cost 14.15 CPU-s, 2.33 GiB RSS/1.06 anonymous.

| FIT common support | Owners | Original residual on same owners | Lower | Residual | Upper | Residual − upper ± family SE |
|---|---:|---:|---:|---:|---:|---:|
| All | 33,857 | .61395 | .63820 | .61395 | .58821 | +.02574 ±.00350 |
| Exclude CH2 homologs | 33,810 | .61375 | .63693 | .61263 | .58737 | +.02526 ±.00350 |
| Different non-C/H counts | 33,677 | .61353 | .63549 | .61119 | .58406 | +.02713 ±.00350 |
| Also >75 Da apart | 15,122 | .58514 | .57182 | .56305 | .54980 | +.01326 ±.00519 |
| Same-parent strong minus weak | 25,409 | .60055 | .55740 | .54857 | .56340 | −.01484 ±.00397 |
| Also different non-C/H counts | 24,958 | .60023 | .55605 | .54820 | .56218 | −.01398 ±.00403 |
| Same-parent exact CE contrast | 620 | .52419 | .45242 | .46048 | .46290 | −.00242 ±.02592 |

Accuracy on an observational active-minus-weak donor margin is distinct from the difference of two accuracies. On the 25,409 matched cases active-only residual .57139 and upper .57623, weak-only .52639 and .54731. The active subset itself loses the original difference. The measurement and donor counterfactual therefore changes the population. Family standard errors condition on the shared donor dictionary. Each comparison uses a supplied shared peak with a unique assumed retained ion on each candidate. Lower residual still includes unassigned direct products, sub-90 Da products and all peaks below 1%. The representation includes original ring and conjugation fields. Finite-order WL can merge structures. None of these tests recovers individual fragmentation lineages.

The out-of-series test supports analog information between parents with the same proposed fragment. The upper control and same-parent activation comparison fail to isolate a daughter-specific mechanism. A ranker requiring symmetric, activated, repeated complete intermediate matches has too little exposed H1/NP500 coverage for broad displacement. No proposed release change. A broader analog estimator can test whether conditioning on fragments improves transfer over direct measured donor similarity.

Reproduction order with cpujob as above. Run scripts.discovery.intermediate_build on fit, w1, h1 and np500, then intermediate_support, intermediate_assay and intermediate_control. Readers bind exact recorded receipts that contain run-specific usage totals. A new generation requires a fresh scratch root and corresponding receipt hashes.
