---
date: 2026-12-11
line: board
arm: panel-power
status: completed
result: "118 paired contrasts, 581 development families. At 3.440 SE median 80% detectable gain .03056. Only 10/118 powered for .010 and 0/40 vs v32 for .030. Zero simultaneous wins."
topics: eval-protocol, dev-panels, board-probes
code: scripts/discovery/panel_power.py
---

## 2026-12-11: panel-power (board)

### 2026-12-11 · Prespecified design

The [cumulative journal](2026-12-11_board_cumulative-screen.md) originally removed all six nominal wins across 118 contrasts at 3.440 paired SE. The [posterior grades](2026-12-11_posterior_leaderboard.md) include 40 distinct of 41 fits, simultaneous class and prior sensitivity, and three earlier incompatible fits. [Publication coverage](2026-12-11_board_replay-coverage.md) now includes failed diagnostics. [The public paired MDE](2026-11-20_kaggle_the-public-board-as-an-instrument-cpu-only.md) and [transfer errors](2026-12-11_board_paired-deltas.md) concern a separate population. Search found no prospective sizing of the full cumulative search. Test [family allocation](../ideas/proxy-panel-power.md) on aggregates alone.

Use every current register entry, with signed initialization, latest history digest and simultaneous limits. No release selection, per-owner outcomes, new grades, protected panel, public fitting or intervention based on results. Primary measure is the exact .85 member and .15 masked mean paired expected RR@25 change on 845 owners in 581 families, misses zero. Prospective effect sizes .005, .010, .030 and .060. For a fixed positive change d and historical paired bootstrap SE s, approximate probability of a positive lower 95% bound by Φ(d/s − c). Compare a fresh single test (1.960), live cumulative max-t cutoff c and a planning stress with 30 additional publications × (8 issuance + 6 paired endpoints) using a two-sided normal Bonferroni cutoff across the enlarged menu. For 80% power compute MDE = (c + .842)s and families = ceiling(F × (MDE/d)²). Report median, upper tail and coverage across all contrasts and each reference. No guaranteed power on a future fit. Count constant contrasts separately. Resampling more often buys no new families.

Keep all posterior class results under the posterior joint cutoff, with full and matched cleared views, and bound power to pass both when their correlation is unknown. Derive the member/masked covariance from the three paired variances. Stress absent weight .39 as well as .15. For a new panel with disjoint family strata, plan equal-cost allocation under the maximum historical variance in each stratum and explicit family-count assumptions. Show the effect of an adverse residual shift .0025, .005, .01 or .03 before extrapolating. As a separate scale check include all 231 historical contrasts of 22 releases using the widths of their reported paired intervals on a different 611-family closure. Never pool their widths into the journal. Predict median current 80% MDE between .018 and .040, under 20% of contrasts adequately powered for .01 and materially higher C3 than exact MDE. An observed loss in a low-power design does not measure the attainable ceiling.

One read each of the signed seed, journal and two aggregate reports (<2 MiB), a few thousand scalar CDFs and quantiles. Floor ~.15 CPU-s and ~90 MiB RSS for shared imports. Predict .3–1.5 CPU-s (<.0005 CPU-h), <.30 GiB peak per metadata or calculation read, cpujob 1 CPU, 1G cap, 14s including cold startup. Fixtures with pytest imports ~1–5 CPU-s (<.0015 CPU-h), floor .5 CPU-s/150 MiB, peak <.7 GiB, cpujob 1 CPU 2G 24s. Zero GPU-s. Return aggregate JSON on stdout only.

### 2026-12-11 · Exact development read

Job 36858 verified aggregate schema (.340 CPU-s, .172 GiB RSS), 36897 passed eight fixtures and 36899 measured .282 CPU-s / .182 GiB RSS. At journal head `a53bf294887e9a25d3423dba816b63a4640891ad4e893e58187b5649c1d79e69` there are 118 contrasts and no subsequent issued grades. The simultaneous limits yield 0 positive and 12 negative. [All intervals and design calculations](../../scripts/discovery/panel_power.py) reproduce with `scripts/host/cpujob --threads 1 --mem 1G --time-limit 14s --name board-panel-power -- .venv/bin/python -m scripts.discovery.panel_power`. Rereads include later registrations and report their digest. Posterior and historical aggregates are pinned separately.

| Positive effect | Median power, single fresh comparison | Median power, current journal | At ≥80%, journal | Families needed at median / p90 journal noise | At ≥80%, 538 contrasts | Families needed at median / p90 enlarged search |
|---|---:|---:|---:|---:|---:|---:|
| .005 | 10.39% | .31% | 5/118 | 21,709 / 45,067 | 4/118 | 26,718 / 55,466 |
| .010 | 28.81% | 2.07% | 10/118 | 5,428 / 11,267 | 8/118 | 6,680 / 13,867 |
| .030 | 98.75% | 77.72% | 57/118 | 604 / 1,252 | 54/118 | 743 / 1,541 |
| .060 | >99.99% | >99.99% | 113/118 | 151 / 313 | 112/118 | 186 / 386 |

Median 80% detectable effect .02000 for one independently prespecified comparison, .03056 with the current menu (p90 .04404), .03391 in the enlarged stress (p90 .04885, c=3.908). The 538 contrasts assume each of 30 further comparisons adds eight issued and six paired tests. Sharing a control, different publication modes and nonnormal tails can change the cost. A direct bootstrap sensitivity avoids the normal CDF. If the true change simply translates the archived noise by d > 2cs, every draw inside the central max-t region leaves a positive lower bound. At .005/.010/.030/.060 this sufficient condition covers only 3/7/38/83 contrasts respectively.

Controls matter. Against source_open, median detectable gains are .02519 full and .01555 cleared. Against v32 the median is .03818, with 0 of 40 powered at .030, 38 of 40 at .060. A .005 adverse residual makes the median detectable gain .03556 and raises the .01 family requirement from 5,428 to 21,709. A systematic discrepancy as large as the target can cancel the signal at any panel size. The historical 22-release development widths give rough medians .05235 over 231 pairs and .04143 within lineage (40 pairs), using their own 3.699 normal Bonferroni threshold. No historical public outcome enters the calculation.

The joint 2,912-test posterior sensitivity (c=4.539) gives median detectable changes .03829 exact, .19350 C1, .04169 C2, .05432 masked C3, .10850 NP250 and .10454 low-literature NP. Exclude one constant contrast on C1 and one on low-literature NP from these power summaries. These changes are in each endpoint's own RR units. At .15 masked weight a .030 exact gain from that stratum alone needs +.200 masked. Reconstructing member/masked covariance from their SEs and the SE of their weighted sum gives a similar .03659 sensitivity at .39 masked, but 12 of 118 point signs reverse. The alternative weight was outside the archived simultaneous menu. Under equal effects in full and cleared views, Fréchet bounds on joint success put 15 of 39 at ≥80% power for .03 exact under the joint cutoff, 17/39 for C2 and 8/39 for C3. At .01 these counts fall to 3/39, 3/39 and 2/39.

### 2026-12-11 · Draw alignment before verification

The initial supplementary joint-success calculation at the live cutoff borrowed exact SEs from the 16,384-draw posterior diagnostic. Use the journal's own 8,192-draw SEs there. The table above already used them. The class diagnostics retain the wider posterior cutoff and its own draws. Recheck under the original budget with the script digest included.

### 2026-12-11 · Family design and stronger joint criterion

36923, .286 CPU-s / .182 GiB RSS, SHA-256 of the script 140d8241…00e3ac. Every other numeric result agrees with 36899. Both Fréchet bounds using the journal's own draws give 1/4/25/36 of 39 at ≥80% power to pass both prior conditions at .005/.010/.030/.060. The 581 current families include 439 with members, 185 with masked owners and 43 shared. Concentrating repeated acquisitions within those families cannot supply a larger independent sample.

For disjoint prospective strata let A and B be the maximum paired bootstrap SE times √families in each stratum among the posterior contrasts (.42939 and .26221). At n member and m masked families the variance model is (1−w)² A²/n + w² B²/m. It assumes similar within-family dependence and size distributions, stable source and class profiles, no shared families, equal costs per family and that new mechanisms lie within this historical noise range. At a fixed sample size the worst w in [.15,.39] occurs at an endpoint. Minimizing the larger endpoint variance gives 87.88% member families. Relative to 85/15 allocation this saves only 1.6%. At the enlarged-search threshold, 80% power at either endpoint considered separately requires 3,621 members plus 500 masked families for .030, or 906 plus 125 at .060. These are planning equivalents, with no claim that so much eligible data exists.

Requiring all endpoints to pass is stronger. Before calculating, set the maximum per-endpoint miss probability to .20 divided by the number of required endpoints. For a .030 improvement across both mixtures expect about 4,900 families under the 538-test stress, more than 5,000 after requiring both prior conditions too. Also calculate a single prospectively frozen comparison on independent data. Require a strictly positive lower bound at every endpoint as one composite claim. A false composite claim implies rejection at some fixed true null among its endpoints, so no extra multiplicity penalty on the test level for requiring all to pass. Reporting separate endpoint claims would require their own adjustment. The union bound on misses still affects power. Same compute and fixture budgets. No altered grading or searches.

### 2026-12-11 · Joint power and choice of panel

36936 passed nine [fixtures](../../tests/test_discovery_panel_power.py). Final job 36940, .305 CPU-s, .171 GiB RSS, script digest 4134f205be3a9c7a541d13734f100f203ef9fc4e074ced9c95a66a8abb387624. Same journal digest. Under the historical maximum stratum SEs, these are total independent families, rounding member and masked quotas up separately. They assume the target effect at each required endpoint.

| Criterion for ≥80% joint power | .005 | .010 | .030 | .060 |
|---|---:|---:|---:|---:|
| Enlarged search, both class mixtures | 177,069 | 44,268 | 4,920 | 1,231 |
| Enlarged search, both mixtures and both prior views | 202,727 | 50,682 | 5,632 | 1,409 |
| Fresh pair, both mixtures and both prior views | 85,427 | 21,358 | 2,374 | 594 |

Use the full development journal to explore mechanisms. Freeze one candidate, its incumbent, dependencies, endpoints and direction before a new independent comparison. For .030 under this conservative four-endpoint design, target 2,086 catalogue-member and 288 independently masked families. For .060, 522 plus 72. Exclude chemistry and acquisition-copy relatives before training and selection, preserve source and instrument strata, withhold a common catalogue globally across both systems, keep all misses and resample paired whole families. Preserve the nominal member/absent weights in grading regardless of sampling proportions. A fresh endpoint requires a genuine separation from previous model choices and inspected families. Splitting or relabeling the existing roster cannot do that.

The generalization gap is a separate question. The [transfer replay](2026-12-11_board_blind-replay.md) measured .05286 public-score RMSE across held release lineages. Reweighting existing development owners cannot create unseen instruments, unknown chemistry, independent acquisition conditions or genuine absences. Correlated model development, incomplete legacy records and sparse discrete rank changes can invalidate these planning approximations. No leaderboard resolution or promotion follows. No reserved inputs or grades were accessed.
