---
date: 2026-12-11
line: discovery
arm: pricing-sensitivity
status: completed
result: "3 of 410 training vs 28 of 300 receiving writer-only positives. Nominal +.000056 flips at 15.222% masked or 13.710% writer-only among masked. Making exclusive effects neutral still leaves masked −.01022 and five first losses elsewhere."
topics: eval-protocol, writer, metric-key
code: scripts/discovery/pricing_sensitivity.py
---

## 2026-12-11 · Break-even deployment mixtures for the published writer pricing comparison

**Question.** [37708 and 37722](2026-12-11_discovery_free-pricing.md) report both-writer minus Direct +.000056 on the nominal .85 member / .15 masked refit 839 leave-library split with masked −.02118, 31 writer-only −.08310, and three such positives among 410 Enveda-held training owners. [Anchored writer](2026-12-11_discovery_anchored-writer.md) also found this source imbalance. [The loss ledger](2026-12-11_discovery_c3-survival.md) counted 32 exclusive answers on all 845, and [term attribution](2026-12-11_discovery_c3-margins.md) distinguished missing physical evidence from relative-maximum zeros. Which deployment library or answer-route distributions change the sign if conditional prices transfer exactly?

Records find located [slate controls](2026-12-11_v34_slate-controls.md) for observed library × mask counts, [transport bounds](2026-12-11_discovery_transport-bounds.md) for acquisition-cell linear constraints, [rank transport](2026-12-11_board_rank-transport.md) for unsupported mass, [system composition](2026-12-11_discovery_system-composition.md) for independent margins with unobserved association and [prior limits](2026-12-11_v34_prior-limits.md) for price sweeps. The latter sweeps choose prices in hindsight. Here fix every comparison to Both minus Direct from 37708. Reuse transport_bounds.solve for small constrained linear programs and rank_transport.contamination for unsupported mass. No new prediction, fitting, repricing, label, key, private evaluation, proposal or per-owner access.

### Registration

Use only SHA-authenticated aggregates 37708 e1f117d5 and slate controls c564e246. 37722 recorded counts in its document only. Pin the current 37722 section and check the stated denominators against 37708's signed train, held and purge counts and the writer-only counts against its named scopes. Do not claim an independent remeasurement. Replicate conditional comparisons on both 839 and 845 for family and library splits. Keep refit 839 leave-library as primary. Keep absent slots at zero under either arm. Aggregate transitions at top one, top 25, RR and gross gains and losses including unchanged owners. Derive disjoint NP and Enveda masked pools by writer-only, shared, remaining retained and missing. Split members by shared, other retained and missing. Keep acquisition-library totals as a separate view to avoid inferring a joint cell identity from marginal matches.

Compute exact affine break-even member/masked and writer-only fractions, conditional changes required on writer-only answers alone to offset the remaining masked loss, and the observed Enveda fraction of positives and effective number of supplying libraries. Show both NP/Enveda conditional mechanisms. At fixed masked, Enveda and writer-only marginals derive the sharp two-by-two Fréchet interval over latent association, keeping within-cell RR effects fixed. These are scenario weights over development response cells. They are not estimates of test composition. Separately vary the eight library shares retaining the source's measured role mix and vary the route shares keeping member/masked mass fixed. Give extrema over observed support unbounded and within factors 1.1 and 2 of starting shares, minimum total variation to erase the sign and fully adverse unsupported mass. Preserve uncertainty when a response cell is unknown. No optimization over policies. Do not infer that scarcity caused regression or that future role rates are visible. Exact arithmetic refers to affine or linear-program extrema over frozen measured means, without new sampling error estimates.

Predict the primary masked break-even fraction within .01 of .15, less than .01 total mass reallocation needed to erase the nominal sign, an ambiguous mixture at fixed Enveda and writer-only marginals, and persistent masked harm after making exclusive answers neutral. Expect fixing only those 31 needs at least +.05 versus Direct on them, and nonzero damage elsewhere including among already shared answers. Only the margin calculation and solver verification are new.

CPU only, two CPUs via cpujob. Unit fixtures cap 3G 29s, .45 CPU-s and .15 GiB import floor, 1–5 CPU-s (.0014 CPU-h) and .45 GiB RSS expected. Read cap 3G 28s. Floor .55 CPU-s and .18 GiB RSS to load NumPy/SciPy, check two signed aggregate JSON inputs and verify the two-by-two and bounded linear programs. Estimate 1–4 CPU-s (.0012 CPU-h), .46 GiB RSS, .35 GiB anonymous. Preserve a single aggregate report in data/tmp/discovery_pricing_sensitivity_20261211/ plus reproducible code. No shared indices.

### 2026-12-11 · Results

37760 [aggregate report](../../data/tmp/discovery_pricing_sensitivity_20261211/report.json), SHA256 `2094222111c1470e90267613e6edcd0729aaa29048530f251b5a5f05302fbab4`. [Reader](../../scripts/discovery/pricing_sensitivity_read.py) .718 CPU-s, .269 GiB RSS and .122 GiB sampled anonymous. [37758 tests](../../tests/test_discovery_pricing_sensitivity.py) passed 10/10 in .66 pytest seconds. The one-second fixture queue sample was .01 GB, too short for a reliable peak. No owner row, fit or new grading entered these calculations.

**The positive supply is concentrated in one library.** The pinned 37722 record places 3/410 writer-only positives (0.732%) in training versus 28/300 (9.333%) in the Enveda-180 receiving library. The receiving rate is 12.76 times the training rate and the odds ratio is 13.97. The 129 relatives excluded from that fit have no positives. Enveda supplies 28/31 (90.32%) of the refit's writer-only answers. The inverse concentration of positive shares is 1.212 effective libraries. Neither the count change nor its effect can be isolated from library and chemistry changes.

| 839 owners, held-library Both minus Direct | Owners | RR wins / harms | First saved / lost | 25 saved / lost | Mean RR change |
|---|---:|---:|---:|---:|---:|
| Members, search-only | 259 | 19 / 13 | 3 / 0 | 0 / 0 | +.00837 |
| Members, shared | 310 | 9 / 3 | 0 / 2 | 0 / 0 | +.00042 |
| Members, absent | 35 | 0 / 0 | 0 / 0 | 0 / 0 | .00000 |
| Masked NP, search-only | 13 | 2 / 1 | 0 / 0 | 0 / 0 | +.00252 |
| Masked NP, shared | 69 | 9 / 8 | 0 / 2 | 1 / 0 | −.01233 |
| Masked NP, V5-only | 3 | 0 / 3 | 0 / 0 | 0 / 0 | −.15516 |
| Masked NP, absent | 9 | 0 / 0 | 0 / 0 | 0 / 0 | .00000 |
| Masked Enveda, search-only | 4 | 0 / 1 | 0 / 1 | 0 / 0 | −.12500 |
| Masked Enveda, shared | 101 | 0 / 3 | 0 / 2 | 0 / 0 | −.01073 |
| Masked Enveda, V5-only | 28 | 0 / 16 | 0 / 0 | 0 / 4 | −.07538 |
| Masked Enveda, absent | 8 | 0 / 0 | 0 / 0 | 0 / 0 | .00000 |

**What would have to improve.** V5-only accounts for 51.75% of the net masked loss and all four exits from paid positions. All five lost firsts occur elsewhere. Making V5-only neutral leaves −.01022 masked. If every other response stays fixed, those 31 need .20634 MRR to break even on masked, or +.07746 over Direct .12887. Both currently scores .04577 there. Within the masked NP pool alone the three exclusives require .52269 MRR. Within masked Enveda the 28 require .17244. These are accounting targets. The same model prices all keys, so a change to one group need not leave the others intact.

| Frozen split | Member change | Masked change | .85/.15 | Masked share for positive RR |
|---|---:|---:|---:|---|
| 839 library | +.00380 | −.02118 | +.000056 | below 15.222% |
| 839 family | +.00124 | +.01330 | +.003049 | all shares |
| 845 library | +.00367 | −.01836 | +.000361 | below 16.638% |
| 845 family | −.00221 | +.01350 | +.000151 | above 14.040% |

**Sensitivity.** These lines vary only the masked share, freezing within-role outcomes and composition. The primary aggregate gross gain .005751 almost exactly cancels gross harm .005695. Its paired estimate in 37708 includes zero. Holding 15% masked and mixing only the two masked source pools at their observed role frequencies, the sign turns negative above 62.951% Enveda, compared with 60% here. Varying only V5-exclusive share inside masked, with the mixture within exclusive and remaining answers fixed, it turns negative above 13.710%, compared with 13.191%.

Holding both masked Enveda and writer-only fractions fixed still permits a total change of [−.001460,+.000218] over all associations. Masked alone remains [−.03128,−.02010]. The primary sign is positive only if more than 87.01% of the exclusive answers come from Enveda. Independence gives −.000453. These scenarios hold measured means fixed even for the three NP exclusives. They are not confidence intervals.

Keeping 15% masked and letting each of the eleven answer-route shares vary by factors [1/1.1,1.1] around its starting mass allows [−.000410,+.000533]. Without this density cap only .0352 percentage points of total mass need move to erase the nominal sign. Even .0056 percentage points of fully adverse unsupported mass suffice at the nominal point. Separately, preserving within-library composition and perturbing the eight empirical acquisition-library shares within the same factors gives [−.003876,−.002482] around the unweighted −.003195. This second analysis lets total masked prevalence change with library mixture. No source-to-role mapping beyond the registered aggregates was imputed.

### 2026-12-11 · Reuse

The [calculator](../../scripts/discovery/pricing_sensitivity.py) takes a fixed member effect and four masked effects in the order NP other, NP V5-only, Enveda other, Enveda V5-only. Other includes misses. Supply Enveda and V5-only shares conditional on masking. The optional joint parameter gives the fraction of masked answers satisfying both. Omission returns the complete interaction range. To reproduce the nominal contrast with rounded inputs, run

```sh
python -m scripts.discovery.pricing_sensitivity --member 0.0038030963 --masked .15 --enveda .6 --writer .131914894 --rates -.0089896215 -.15515873 -.014011799 -.075378629 --joint .119148935
```

### 2026-12-11 · Display verification

Provide a self-contained local explorer of the two separate mixture models using the sealed report only. Check displayed values against all four recorded scenarios and test marginal extremes and library weight normalization in a clean offline headless browser. No new ranking, grade or source reads. CPUjob two CPUs, 3G and 28s. Estimate 1–5 CPU-s (.0014 CPU-h), .55 GiB peak anonymous. Floor .7 CPU-s and .22 GiB for browser startup and one local page, no GPU. Temporary browser state under the experiment directory is removed at exit.

### 2026-12-11 · Browser environment

37780 stopped before local rendering because Chromium tried to open an unavailable host crash-report directory. Redirect the headless process's home, config and cache into the existing disposable experiment profile. Repeat the identical display verification under the same cap and estimate.

### 2026-12-11 · Display read

37781 rendered and exercised the [self-contained explorer](../../data/tmp/discovery_pricing_sensitivity_20261211/explorer.html), 29,938 bytes, SHA256 `c4809058901048269f12a9db469532bd70cc6aeda8031f93798e3710ed6c7c95`. [Rebuild and check](../../scripts/discovery/pricing_sensitivity_render.py) from the pinned report and [template](../../scripts/discovery/pricing_sensitivity_view.html) using `python -m scripts.discovery.pricing_sensitivity_render`. Offline Chromium matched all four nominal points, four empirical-library mixtures and four sharp ranges. It exercised 216 combinations of masked, Enveda, writer-only and overlap sliders, reset, zero-weight rejection and single-library weights. Scoped CPU .795 s, .492 GiB peak including page cache, .082 GiB sampled anonymous over three samples. Sampling is too coarse for short-lived renderer peaks.

Visual verification uses the same disposable profile, offline Chromium and 3G cap at one desktop and one phone width, CPU floor .8s and .20 GiB, estimate 1–4 CPU-s (.0012 CPU-h) and .5 GiB anonymous. Delete both screenshots after inspection.

### 2026-12-11 · Visual inspection

37784 checked local rendering at widths 1,130 and 411 pixels. Chart, signed rates and slider groups fit both. Narrow screens use horizontal scrolling for the breakdown table and may truncate the last character in the longest split name. The CLI accepts exact decimal shares where slider resolution is insufficient. Completed in one scoped second. Queue sampling was too coarse for meaningful peak memory. Removed both local screenshots and temporary profiles.
