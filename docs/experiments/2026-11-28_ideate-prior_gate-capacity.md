---
date: 2026-11-28
line: ideate-prior
arm: gate-capacity
status: completed
result: "Best one-threshold prior selector on W1 class mixture reaches +.01523 truth-aware, +.01254–.01323 with zero absent transfer. Unrestricted action oracle +.03326–.03640 under the same absence sensitivity."
topics: catalogue-prior, popularity, dev-panels
---

## 2026-11-28 · What could a simple serving-visible gate extract?

The [full-shelf input replay](2026-11-28_ideate-prior_full-shelf-counts.md) recovers additional hindsight capacity using four count knockouts and one cap. Fixed policies remain weak. Candidate hypotheses are low ranker margin, registry concentration in the leading formula lane, excessive extreme publications in that lane, and the number of independent acquisitions affecting prior reliability. The [earlier context gate](2026-11-28_ideate-prior_class-dose.md) failed in scope. This ceiling prices the complete one-threshold family on simple observable axes, without choosing a threshold for deployment.

Bind exact W1 full-shelf outcome differences for unchanged, 4/3 count clip, one-at-a-time zeroing of four public count types, and the six-registry residual from its native shelf. All actions share the native W1 score baseline. Derive four serving-visible axes: Stage-2 score gap between the two leading distinct keys in the first formula; curated registry share of its first ten formula keys; largest capped PubChem composite among those ten; and the archived count of physical scans. Missing observations abstain. Allow two actions of that catalogue and any monotone threshold on one axis. Compute the exact truth-aware maximum of mean RR by sorting the axis and using cumulative prefix deltas at distinct values. Report capacity at the class mix and with zero gain on .20/.27 absolute hidden-absence mass. Compute a strict minimum of 25 observed owners on each side in the main envelope and empty-sided fixed arms separately. Do not save the chosen direction or threshold. The curve charges all harms. It is an exact upper budget on this finite family, with no fitted serving policy.

**Before test.** W1 class-weighted one-axis oracle should fall below +.02 in both absence sensitivities (P=.75), including the registry arm. I expect it to recover less than half the unconstrained hindsight oracle of those same actions (P=.65). Tight negative headroom closes simple gates over these already measured cues. A larger budget leaves a portability requirement and a separate blind rule that never uses the same labels to choose it.

Estimated 3–12 scoped CPU-s and .6–1.3 GB anon, floor ~3 s for native rank/metadata projection and small sorted tables. Priority 2, two CPUs and 2.5 GiB cap. No model fitting, GPU or H2 access.

### 2026-11-28 · Read

| Observable scalar used to choose between two fixed actions | W1 truth-aware threshold envelope | Zero transfer at .20 / .27 hidden absence |
| --- | ---: | ---: |
| Same-formula margin | +.01523 | +.01323 / +.01254 |
| First-ten registry concentration | +.01367 | +.01244 / +.01207 |
| Leading capped popularity | +.01294 | +.01191 / +.01162 |
| Acquisition count | +.01338 | +.01234 / +.01197 |
| Unrestricted truth-aware action choice | +.04537 | +.03640 / +.03326 |
| Best unchanged fixed action comparison | +.01294 | +.01191 / +.01155 |

Only the same-formula margin buys appreciable extra value above a fixed arm. Its upper bound improves +.00132 and +.00098 over the best fixed action across the two absence sensitivities. The earlier registry transfer still reverses on H1. At best, these simple axes access about 37–38% of the unrestricted oracle, as predicted. This is a deterministic empirical envelope that uses each truth label to price maximum attainable gain on its own W1 tape. There is no trainable or selectable threshold in the result and no external generalization claim.

Failure locus: inputs. Some cue treatments complement one another, but strong candidates for the observable gate do not separate most useful interventions. That mechanism needs new independent evidence to justify a board attempt.

CPU job 29956 spent 1.00 scoped CPU-s and 1.23 GB anon. No fit or GPU.

[Code](../../data/tmp/ideate_prior_20261128/gate_capacity.py) · [Exact envelope](../../data/tmp/ideate_prior_20261128/gate-capacity.json)
