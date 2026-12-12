---
date: 2026-12-12
line: discovery
arm: inventory-inference
status: completed
result: "41770 synthetic mixed-source 400 cross-fit +.04493 vs equal. 41783–86 W1 −.000063 H1 +.000297 NP500 −.000027. Per-owner simplex ceilings +.00215, +.01314, +.00276 for this half-log conditional price."
topics: catalogue-prior, prior-shift, eval-protocol
code: scripts/discovery/inventory_*.py
scratch: data/tmp/discovery_inventory_inference_20261212/
---

## 2026-12-12 · Can a composition census identify the inventory behind other queries?

Searches for cohort, transductive, collection co-occurrence, procurement, source-selection, formula census, precursor composition and standard formulas found [blind posterior](2026-11-29_ideate-chem_blind-cohort-empirical-bayes.md) fails the absent-molecule control, [41339–42](2026-12-12_discovery_source-selection.md) opposite effects by panel and [organism mixture](2026-11-18_legacy_organism-and-collection-co-occurrence-among-truths-as-a.md) tiny or negative. The new [hypothesis](../ideas/inventory-from-precursors.md) uses the variation of entire precursor formula frequencies among complete open inventories to estimate a cohort's sampling process independent of individual spectrum scores. Distinguish selection evidence from popularity, omitted collection effects, measurement domain and genuine missing compounds. No scored cohort observations available.

Start from the same public October non-spectral PubChem registry tables used in 41312. Extract distinct deposited compound CIDs per source, map all to IK14, collapse multiple stereo drawings and join the existing neutral data/db/structures.parquet. Complete inventory means all represented public depositions under source aliases, including unoffered structures. Do not infer actual stock or include spectral sources, known plate vendors (MCE, Selleck, NIH, Prestwick, Enamine) or supplier libraries. Exclude catalogue misses from inventory projections and count them. No protected or reserve reads, no downloads or submissions. Suppress global masked compound keys before any historical use. No feedback from recipient peak data, rank, text or labels to the measured precursor likelihood. Use synthetic campaigns first with known and wholly omitted sources and altered sample chemistry. Exposed read conditional on measurable advantage over existing popularity and fixed-source controls in simulations.

Prediction total eligible keys 50k–300k, ≥8 independent sources of >500 structures, strong overlap among standard suppliers. Profile two million rows per compressed source and first 2M dictionary rows, plus a matched synthetic join fixture. 3 threads 3G 36s .004 CPU-h, 1.1 GiB RSS .85 anon vs imports and decompression. Full 3 threads 4G 225s .055 CPU-h 2.5 GiB RSS/1.5 anonymous. Minimum two streamed gzip reads (10.96 GB) and projected registry join against 91M neutral structures, about 130 CPU-s from 41312. Extract source and IK14 only, no synonym gzip pass. Scratch under dedicated experiment directory. No GPU.

### 2026-12-12 · Early source order

41762 5.27 CPU-s 1.14 GiB RSS/.66 anonymous. Fixture collapsed two CIDs and both suppliers into one physical key, leaving out a third unlisted source. Actual first 2M SID rows have zero selected depositors. Ordered early SIDs precede some sources' registration, so the profile only prices initial decompression, source alias approval and join layout. Preserve the 41312 full-stream calibration.

### 2026-12-12 · 41763 inventories and analytical bound

[Inventory](../../data/tmp/discovery_inventory_inference_20261212/inventory.json) f0aa0362 used 124.96 CPU-s 1.25 GiB RSS/.78 anonymous, 3.80 GiB page-inclusive peak. 543,456 selected CIDs map to 446,917 IK14. Of those, 384,294 represented in the local neutral structures table. In the 120–800 Da range there are 361,174 unique rows. Use the twelve channels with >500 keys, keeping each alias union intact. Cayman has 4 resolved identities, Alfa Aesar and RIKEN zero. This is source alias matching in one public snapshot. It does not establish actual inventory coverage. Chemical and regulatory reference lists are also counted as channels.

For source s with n(s,b) keys in synonym stratum b, let D(k,s) = membership(k,s)/(2 n(s,b)). Two equal-probability strata below 20 and at least 20 names keep source frequencies comparable, despite sparse low counts at some suppliers. Let L(m,s) sum D over candidate masses near the measurement, with a flat ±10 ppm error window. Normalize by measurement window width for density comparisons. Include fixed broad backgrounds from the open, nonradical natural product and other annotated strata (identity-weighted precursor distributions) and uniform mass clutter. A source mixture pi implies L pi on measurements and D pi on identities.

The measurement carries information about source only along directions where L columns differ. If L u = 0 but alternative identities have different odds under pi and pi+u, even infinitely many precursor measurements cannot resolve that part of selection. Report singular values of the weighted source contrast, rank and condition on coarse 0.01 Da bins, plus the minimum pair Hellinger distance. For a pure source pair the optimal equal-prior source error on n independent samples is at most 0.5 × (sum of square roots of corresponding bin probabilities)^n. It is an idealized source discrimination bound on that binned experiment. The distinct question of how often source identity changes an isomer choice is answered by a full-information source oracle and by a no-measurement control.

### 2026-12-12 · Simulation lock before any campaign reads

For each primary source, draw from D independently with replacement. Use 132 and 400 owners, with uniform ±8 ppm perturbation, and five-way cross-fitting by hashed rounded nominal mass so no target formula contributes to its own mixture. Conditions are pure, 60/40 with another source, all-primary omitted from the inference matrix, 60/40 with the primary omitted, chemistry-shifted pure (4× natural product and 3× above 350 Da within each popularity stratum), and popularity shift (90% highest stratum). Add independent 10% unrelated exact masses from the natural product and annotated background in noisy mixed campaigns. Preserve target identities for isomer diagnostics only when measured from a known generative table. Penalized EM on the remaining mass distribution with fixed positive pseudocounts. Report source probability, mass on unknown channels, predictive log improvement over identical fixed equal weights, and spurious attribution under full source omission.

Among the synthetic population's same-formula rivals matched by the two synonym strata, measure expected RR@25 with anonymous tie credit. Restrict the test to contested queries. Compare inferred ordering with fixed equal-source mixture, popularity-only counts (log synonyms, deposits and literature), each single known source fixed across all campaigns, the true source weights and a randomly reassigned whole source-membership row within popularity and 100-Da cells. For omitted-source diagnostic retain the candidate universe, delete all features of that supplier, and count the exposed truths with no remaining known channel. This simulation grants the menu, including any missing-source keys. It cannot estimate live catalogue coverage. The swapped-source control must preserve the recipient menu, same popularity and source sizes. Use equally weighted campaigns. Report known-mixed signal and missing-source regret separately. Require ≥.03 over the best static comparator and ≥.80 correct dominant sources on known 400-owner mixed campaigns and positive chemistry-shift advantage before exposed reads. A low sink posterior under omitted-source simulation disallows interpreting that posterior as evidence of source presence or catalogue completeness.

Forecast mixed 400 primary recovery >.90, active RR gain over equal +.10–.25, unknown assignment <.70 on fully omitted due to collection overlap. Simulate 8 campaign replicates per primary/condition/size with fixed draws for paired Monte Carlo error, 2 CPU 3G 75s .008 CPU-h, 1.5 GiB RSS/.95 anonymous vs imports .6, ≤.35 GiB density, keyed candidate and background columns. Profile first campaign, process probes in vectors via prefix differences and small in-memory matrix updates. Unit cases including identical-mass posteriors, missing channels and ties one CPU 2G 28s .002 CPU-h and .8 GiB RSS vs .6 imports. No GPU.

### 2026-12-12 · Two-fold fixture

41767 tied ranks passed. The two-fold posterior fixture caught a hardwired five-fold training mask. Size the mask from the supplied training probabilities. Real nominal-mass cross-fit stays at five folds. Fixed pseudocounts 0.5 per available inventory, 1 each natural and annotated background, .25 uniform clutter. Score predictive ratios conditional on the held nominal fold. Use actual nominal mass before adding ppm jitter for synthetic splits.

### 2026-12-12 · Cross-fitted synthetic result and exposed-read lock

41769 fixtures passed. 41770 [campaigns](../../data/tmp/discovery_inventory_inference_20261212/simulation.json) a085edda 8.30 CPU-s including imports, 1.49 GiB RSS/.98 anonymous. The twelve-source binned design has contrast rank 11, condition ratio 4.37. Closest TargetMol and ChEBI Hellinger distance .3533, equal-prior error bound 1.14e−8 at 132 under exactly simulated pure inventories and exact binned readout. In real spectra corruption, carrier uncertainty, other inventories and unknown sampling can dominate the pair bound.

| 400 owners | Dominant recovery | Broad weight | Null popularity | Equal available | Fitted | Shuffled | Original source weights |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pure | 1 | .018 | .5094 | .6627 | .7163 | .3693 | .7170 |
| 60/40 | .990 | .028 | .5009 | .6550 | .7000 | .3634 | .7010 |
| Noisy | .979 | .088 | .4993 | .6524 | .6962 | .3645 | .6973 |
| Altered chemistry | 1 | .037 | .5581 | .6816 | .7307 | .4021 | .7246 |
| Altered popularity | 1 | .015 | .5462 | .6470 | .7013 | .3963 | .7029 |
| Primary omitted | 0 | .231 | .5098 | .4883 | .5166 | .3687 | .7208 |
| 60% omitted | 0 | .139 | .4973 | .5521 | .5815 | .3609 | .6957 |

Last five columns are conditional tie-averaged RR@25 of the contested roster only (70–73% of owners except noisy ~66%), averaged over campaigns. The reference mixing weights omit the within-source chemical tilt, so they are not an optimum under the altered process. The mixed advantage +.04493 (Monte Carlo SE .00138) clears .03 and recovery clears .80. With 132 samples, mixed +.04119 (.00156), recovery .8854. Positive log mass lift +.3915 nats even when the entire true source is absent and 28.67% of contested truths have no remaining source. Estimated broad mass .231 cannot diagnose unseen chemistry. Use this as a misspecification test, never as evidence of supplier provenance.

Exposed test on 41333 member flags, censored global W1 and existing signed physical acquisitions only. Restate neutral precursor from every recognized adduct and use the owner median. Discard nominal splits within .02 Da of a half-integer and masses outside 120–800, abstaining on that owner's update. No labels or ranks enter the issuer. Remove globally blocked W1 keys from source and background tables before calculating densities. Keep scored candidate positions of each formula and availability class. Diagnostics include average conditional log predictive change over equal on held mass bins, assigned background mass, exact eligible positions with source support and an independently shuffled source assignment within mass/popularity. Coarsened synonym matching is the simulation control. Use the prior v13 plus old three-vendor tilt (natural) as a popularity-rich existing comparator.

Define a common uniform floor of one unit across the matched 120–800 Da inventory union, assigning source factor log(1 + N × D pi). Zero evidence for unrepresented active competitors. Primary displacement 0.5 × difference in this factor between held-fold inferred and equal static source weights. Compare unchanged v13, double primary, 0.5 × absolute inferred, 0.5 × absolute static, permuted-primary and 41333 natural alone. Freeze vectors before reading grades. Forecast mass predictive improvement >.05 nats on at least two panels. Prior-only effects will dominate the conditional difference. Expect |primary| <.008 W1 and NP500, H1 +.005 to +.025. Require primary ≥.01, positive family evidence and consistent control advantage for a transfer case. Resampling conditions on the full unlabeled cohort and reuses exposed panels. No submissions.

Issuer 2 threads 4G 64s .007 CPU-h and 2.5 GiB RSS/1.5 anonymous vs 41333 1.45/.79 plus .35 for density matrices and background. One read of the exposure masks, signed precursor measurements, 91M IK14 column identity, secondary background strata and source tape. Grade panel individually with two threads 4G 68s .005 CPU-h each, ≤3 GiB RSS/1.6 anonymous vs 41339–42 measured 1.33–2.83/.85–1.35 GiB and 3–9 CPU-s plus imports. No GPU.

### 2026-12-12 · Simulation payload authentication

41780 stopped before issuance because the archived raw simulation cells are 1,082,050 bytes, larger than the generic 1 MiB receipt reader. Read the immutable JSON after checking its SHA-256 with the same transfer helper used by 41333. Same census and prediction.

### 2026-12-12 · Reached prefix despite held mass gain

41781 [prices](../../data/tmp/discovery_inventory_inference_20261212/issue.json) 573fcddd, 8.09 CPU-s 1.56 GiB RSS/1.05 anonymous. Held precursor log predictive gains over equal weights +.1490 W1, +.2268 H1, +.2475 NP500, used 763/845, 122/154, 436/500. These are approximate conditional density changes within the nominal holdouts. Model normalizers include the narrow half-integer region suppressed during measured scoring, unlike the simulation. Estimated background shares .664/.343/.741. Nominal groups and the open chemistry tables alone support density adaptation. The omitted simulation precludes attributing these estimates to actual procurement.

| Frozen grade | Conditional change [simultaneous family 95%] | Wins/losses | Double | Absolute | Static | Prior three-supplier |
|---|---:|---:|---:|---:|---:|---:|
| [41783 W1](../../data/tmp/discovery_inventory_inference_20261212/w1_grade.json) | −.000063 [−.000169,+.000044] | 0/2 | −.004156 | +.000652 | +.000643 | +.001179 |
| [41785 H1](../../data/tmp/discovery_inventory_inference_20261212/h1_grade.json) | +.000297 [−.000174,+.000767] | 6/0 | +.000832 | +.000099 | −.000240 | +.011597 |
| [41786 NP500](../../data/tmp/discovery_inventory_inference_20261212/np500_grade.json) | −.000027 [−.000405,+.000352] | 2/1 | −.002525 | +.000201 | −.003181 | −.000824 |

Grade process 7.24, 8.22, 11.87 CPU-s and 1.43, 2.52, 2.95 GiB RSS, .90, .98, 1.44 anonymous. 34,913/5,746/12,776 literal slots changed position but very few payments changed. Test the scale explanation before closing.

### 2026-12-12 · Analytical intervention limit

For any source mixture including the all-background choice, the ratio of two candidate factors is a ratio of affine forms with positive denominator. Its extrema occur at the pure-channel vertices. A competitor that beats a nominated truth at every vertex cannot be displaced under any mixture. Grant every other contest to the truth simultaneously, allowing different choices per owner and rival. Map to earliest possible position in the fixed eligible formula schedule. For literal alias-deduplicated H1 and NP500, optimistically subtract all duplicate slack across the whole owner's roster regardless of position. Also report the corresponding result without slack on the raw order. Keep all other schedules fixed. Test .5 and 1 × log ratio as registered, .5 absolute and arbitrary nonnegative slope, including no change. All activated owners even if outside the mass band are admitted for this upper bound. No claim on a learned inventory model outside this pricing mechanism.

Forecast primary ceiling W1 and NP500 <.025, H1 <.075. Per panel two threads 4G 62s .005 CPU-h 3 GiB RSS/1.6 anonymous vs 41783–86. One immutable projection and twelve source comparisons per same-group offer. Test extremal sign and group schedule on a tiny synthetic fixture alongside each bound. No GPU.

### 2026-12-12 · Schedule axis guard

41789 stopped on the unadjusted W1 replay invariant. Formula positions count in qid sort order while the historical grade uses opaque owner order. Obtain each owner's schedule offset from the minimum of its literal global positions. Also require exact nonnegativity of every floating vertex gap on the unbounded-slope check. No estimate published.

### 2026-12-12 · Source identity rarely changes the available order

41790–92 all three exact base replays held. Duplicate slack was zero in both canonicalized grades. These upper bounds grant every contest favorable price choices independently and even include out-of-band owners.

| Maximum improvement | Half-log conditional | Double | Half-log absolute | Any nonnegative conditional slope |
|---|---:|---:|---:|---:|
| [41790 W1](../../data/tmp/discovery_inventory_inference_20261212/w1_bound.json) | .00215 | .01226 | .00339 | .03202 |
| [41791 H1](../../data/tmp/discovery_inventory_inference_20261212/h1_bound.json) | .01314 | .02759 | .01533 | .15743 |
| [41792 NP500](../../data/tmp/discovery_inventory_inference_20261212/np500_bound.json) | .00276 | .01108 | .00646 | .03640 |

6.43/9.31/17.09 process CPU-s, 1.51/2.75/2.87 GiB RSS, .94/1.09/1.63 GiB anonymous. The largest simulated gain required both a represented campaign source and a popularity-controlled contest without a strong incumbent. Mass log likelihood can rise solely by learning an imperfect background. The fixed v13 menus and tested source odds allow almost no gain at the chosen half-log scale. Even unbounded shifts within these source directions leave most of the error in W1 and NP500. H1 has more supplier-sensitive exposed competition but little evidence of correct source assignment. Do not promote. These ceilings do not address different inventories, generated-path pricing, direct identification from spectra or unknown scored cohort response.

Reproduction under cpujob as above. scripts.discovery.inventory_sources --profile then inventory_sources, inventory_sim and inventory_issue. Run inventory_grade PANEL 573fcddd3ec174df0c69bed4ed71a96558872d44275d868a1075372251bf11bf and inventory_bound PANEL for w1, h1 and np500. Signed receipts contain usage. For regeneration keep the frozen directory and receipts intact, explicitly bind dependent scripts to the new hashes.
