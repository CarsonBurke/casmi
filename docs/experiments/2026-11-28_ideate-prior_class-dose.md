---
date: 2026-11-28
line: ideate-prior
arm: class-dose
status: completed
result: "Donor-class-gated registry/popularity Δ W1 −.00147 [−.00458,.00156], H1 −.00440 [−.01283,.00149], native NP500 +.00389 [.00084,.00760]. W1 versus shuffled gate +.00113 [−.00221,.00460]."
topics: catalogue-prior, popularity, dev-panels
---

## 2026-11-28 · Let independent broad chemistry set the prior dose

The [coarse classes](2026-11-28_ideate-prior_donor-class.md) cannot resolve individual same-formula races. They can still identify an acquisition's broad chemical regime and tell which provenance cue should apply to all candidates. The [broad registry boost](2026-11-28_ideate-prior_registry-transfer.md) improves legacy W1 and NP500 while harming H1. The strongest simple interaction would favor registry evidence on confident biochemical classes, use formula-local popularity on confident other classes, and abstain on ambiguous observations.

Reuse the same signed external donor scores on the same three native evaluation owner rosters with source identity and copy closure. Verify physical scan bags, remove any donor whose metric key is already present on the native shelf, and require two distinct eligible external donor keys with mean similarity at least .35. Use only membership-free labels for independent donor graphs. When both donors agree on glycoside, peptide, lipid, flavonoid-like or steroid, apply the six-registry candidate tilt. When both agree on any other class, apply the original formula-local popularity tilt where available. NP500 lacks raw popularity and tests only the natural-regime registry arm. Preserve formula positions and exact reached truth metric key. Compare to each fixed cue, to abstention and to the same natural-regime fraction under a deterministic within-pool cyclic shuffle of donor predictions over owners. The shuffle retains broad source proportions and removes local class alignment. Report exact per-gate rescue and harm. No chemical class is a direct candidate ranking cue here.

**Before test.** I expect better W1 apparent safety than blanket unpopular upweighting, yet <+.01 W1 class mix and uncertain or negative H1/NP500 transfer (P=.75). I put .70 on natural gating failing to improve W1 plus external-panel outcomes jointly over the fixed registry arm. To advance, require positive lower W1 paired intervals with visible-proxy sensitivity, H1 noninferiority within .005 and a natural branch that preserves NP500 gains. For a board case over +.01, require positive direction relative to the shuffled gate and evidence it applies to the hidden mix. The policy could be W1-assay-specific, so no train/serve priors are introduced.

Expected 8–30 scoped CPU-s, floor ~5 s through the reopened signed projections and donor reads, .8–1.6 GB peak anon, floor .4 GB. Queue priority 2 two CPUs and 2.5 GiB. No new exposure, fitting, or GPU.

### 2026-11-28 · Read

| Frozen prior gate | W1 class mix [95%] | H1 exact [95%] | NP500 native [95%] |
| --- | ---: | ---: | ---: |
| Registry for natural classes, popularity when other and available | −.00147 [−.00458,+.00156] | −.00440 [−.01283,+.00149] | +.00389 [+.00084,+.00760] |
| Natural branch only | +.00134 [−.00052,+.00351] | −.00608 [−.01444,−.00031] | +.00389 [+.00084,+.00760] |
| Frozen class gate minus shuffled gate | +.00113 [−.00221,+.00460] | −.00621 [−.01625,+.00174] | +.00309 [−.00166,+.00776] |

Natural cue applies to 161/1,713 W1, 14/154 H1 and 53/500 NP500 owners. The NP500 gate has a positive lower interval but forfeits most of the fixed six-registry gain, leaving −.01233 [−.02167,−.00379] versus that correction. W1 loses .01441 relative to fixed six registries, and H1's natural branch still hurts. The cautious W1 and mixed external predictions held. Motion against a shuffle does not reach positive precision on any panel.

Failure locus: inputs. The spectrum-selected broad class is a candidate-independent signal. It does not reliably distinguish the assay mechanisms responsible for the different panel prior effects. A common motif can occur in both purchased standards and direct extract samples. The low gate coverage can limit damage while leaving measured upside behind.

CPU job 29907 used 5.63 scoped CPU-s and 1.65 GB anon. Only existing signed copy-closed donor scores and archived shelf outcomes enter selection. No fits or GPU.

[Code](../../data/tmp/ideate_prior_20261128/class_dose.py) · [Signed replay](../../data/tmp/ideate_prior_20261128/class-dose.json)
