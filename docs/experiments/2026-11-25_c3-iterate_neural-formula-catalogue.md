---
date: 2026-11-25
line: c3-iterate
arm: neural-formula-catalogue
status: completed
result: "One blind K5 policy reaches 173/204 and 456/534 formulas. Capped 10 ppm MSG lifts exact slate support 3→22 z_np and 1→3 z_other, with zero drops."
topics: formula-adduct, shortlist, writer, c3-absent-truth, eval-protocol
code: scripts/editsearch/c3_neural_portfolio.py
scratch: data/tmp/c3_neural_portfolio_20261125
---

## 2026-11-25 · Blind formula portfolio and structure-only retrieval

The [one common fitted ranker](2026-11-25_c3-iterate_formula-posterior.md)
hits 173/204 and 456/534 at five. The separate [full-window reserve
arm](2026-11-25_c3-iterate_formula-full-window-competition.md) hits 178/204
and 446/534. Both are fixed policies. Use the common fit-selected model
for both panels. The [open-catalogue audit](2026-11-25_c3-iterate_open-catalogue.md)
recovers 20 z_np and two z_other keys from structure-only MassSpecGym at
10 ppm. The [matched-round decode](2026-11-25_c3-iterate_matched-rounds.md)
takes the corpus formula. Its output can bound raw decode conditional on
a correct formula.

Freeze a 738-query physical acquisition roster and three ordered bags at
a common K128 capacity. Compare the blind precursor formula and five
fit-ranked formulas with the same 96 guarded NP catalogue slots and
eight alternate-drawing slots. Add MSG to unused alternate-drawing
capacity using the same measured 10 ppm windows. Preserve independent MSG
rows even if their formula falls outside the fitted five. Deduplicate
issued competition keys. Retain actual candidate formulas and stable
drawing IDs so the comparative scorer can consume a complete mixed-formula
bag. Reserve 24 slots for subsequent writer candidates. Compare nomination
reach before fitting or running any judge.

Predict 173 and 456 formula hits and at least 18 incremental z_np and
one z_other MSG truths after the cap. A later scorer read uses the full
denominator, expected tie MRR@25 and pre-injection ABSENT by slate
width and raw truth support. Keep measured donors out of the first
comparative read. Require the exact end-to-end checkpoint to clear its
true NP500 permutation gate before claiming clean-z scorer conversion.

The CPU floor is one bound catalogue projection and hash pass plus one
join per qualifying candidate, about 3 CPU-s and .35 GiB anon. Expect
6–35 CPU-s and <1.3 GiB anon including the fit and mass-window tape
digests. Queue four CPU slots with 2.8 GiB cap and zero GPU for the
label-free stage and separate late read. Their only new data are compact
slates and summaries. Run no new discrete edit search.

The initial job 26296 exited before candidate nomination. The C3 roster
receipt carries an absolute locator beside its content digest. Compare
the content digest to the roster and leave the signed input intact.
The retry uses the same scope, candidate policy and resource limit.


### 2026-11-25 · Frozen clean-z nomination

Jobs 26297 and 26298 sealed all 738 bags and joined labels in a separate
read. The fitted slate has 19,143 guarded catalogue and 78 variant rows.
The MSG lane appends 1,627 exact drawing rows. It adds 19 z_np and two
z_other exact truths, with zero loss. Both formula policies have the same
nomination support before MSG on these guarded candidate sets. The fitting
tape reaches 173/204 and 456/534 at five. The two CPU leases took six and
five wall-s, with maximum reported anon .80 and .59 GB, respectively.
[Nomination](../../data/tmp/c3_neural_portfolio_20261125/portfolio/portfolio.json)
· [Late support](../../data/tmp/c3_neural_portfolio_20261125/support/read.json).
