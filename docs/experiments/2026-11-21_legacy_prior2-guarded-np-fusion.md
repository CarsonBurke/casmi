---
date: 2026-11-21
line: legacy
arm: prior2-guarded-np-fusion
status: completed
result: guarded plant/measurement prior fusion fails: v3 NP C2 plant minus E+old +.00013 [.000,.00038] (known), NP-series dev -.04988 [-.0618,-.0380], obscure unannotated -.166; zero gated positives; keep both heads out of serving, E+old retained
topics: catalogue-prior, np-chemistry, ranker-gbdt
parent: 2026-11-21 · prior2 M1 · Selection and complementarity on the series panels
moved_from: ABLATIONS.md line 30341 at b2b89c7b
---
### Prior2 · guarded NP fusion

**Registration before fit or outcome read.** Freeze five folds over all
strict v3 NP C2 queries and reserved NP-series development queries. Link
raw and normalized truth IK14 aliases, plus the W1 kgroup when present.
Group membership is queried by measured owner. The metadata census
found no kgroup assignments for the 113 v3 NP bags or the signed donor
archive, so v3 uses the IK14 fallback. Assign each linked component by
SHA-256 of its lexicographically first family token modulo five. Only
the 61 NP C2 bags admitted by the signed W1 donor freeze can supervise.
Use their exact matched eval_v2g truth-formula spectra and denominator
from the same strict inverse release as the 113 evaluation bags. Remove
held-fold families from donor targets and their raw/metric truth aliases
from donor rival rows before choosing negatives. Keep held scoring
rosters intact. Pub fusion remains pending independent pub spectra.

Read a W1-style LambdaRank surrogate with the six common guarded inverse
channels, then add the old NP annotation and PubChem popularity, then
add either plant or public-measurement utility to that same baseline.
Gate either new utility on max PubChem popularity below 1.5 across
drawings of the metric key. Enable the gate without a candidate's truth
label. Use seed 0, 100 rounds, W1 histogram/regularization defaults and
hard negatives up to 500 metric keys per query, fixed by joint mean
before new utilities enter. Canonicalize training alias labels by key
and represent each training key with the drawing with strongest inverse
joint mean. At scoring, apply the difference from E+old only on gated
keys with available utility, so refitting cannot reorder two untouched
keys. Fit one temperature per arm and outer fold from pooled inner
held predictions on full known-only donor denominators after alias
pooling, refit the ranker on all four outer training folds, and apply
that temperature to its scores. A positive scalar changes the reported
choice probabilities and cannot change ordering. Read all eligible
physical drawings as issued. Freeze the best wrong key under E+old
before testing new heads and retain the separate librival frozen pairs.
No library feature is used in the ranker.

Prediction: plant minus old +.005 to +.025 on obscure-unannotated NP-series
dev, between -.010 and +.010 on v3 NP C2. Expect at most 2 of the 31
frozen rivals to activate and less than .01 MRR difference on referenced
queries overall, with wide paired intervals. Measurement has no
registered gain. The NP-series annotation-share stress at .40/.60/.78/.90
is a sensitivity analysis on the easier public panel. Strict v3 NP
has no unannotated truth support, so its weighted comparison is
unavailable at all four shares. Known-only and all v3 scopes use
matching physical rows, with breakdowns by annotation, truth multiplicity
and alias multiplicity. Report family-cluster paired intervals.

The CPU estimate is 150–1,500 CPU-s, minimum one projection of 1.17M
matched NP rows and up to 2.25M NP-series rows, one fit for each distinct
two-fold exclusion plus one outer refit per arm (60 total, up to 24,500
shortlisted training representatives per fit, 100 rounds), and
donor-only held prediction. Aim for 2.3 GiB peak anon, minimum about
0.7 GiB for the resident projected feature columns, join keys, and
prediction arrays, plus LightGBM bins and join workspaces. One process,
up to four native threads, nice 10, idle agents.slice scope, no GPU.

Fold map SHA-256 7d078e1aab316d81dc7ebdba02fb3fdff3fadfe2d40254ca10e3fb2c260ba275.
Frozen donor counts for folds 0–4 are 13/16/11/7/14. The matched v3
counts are 21/27/21/18/26 and the NP-series counts 319/292/282/315/280.

Before reading outcomes, the gated increment is defined as the augmented
boosters' per-candidate margin with the head present minus the margin
from the same booster with that head masked. Add this difference to E+old
only on eligible keys. This uses a common margin scale within the
increment and avoids stitching scores from independently fitted trees.
The activated coefficients can only learn from gated negatives in the
61 v3 donors. This read tests extrapolation into obscure-positive NP-series
support. Count gated labelled and unlabelled candidates in each fit.

The final freeze, made before the fit, includes all measured owners
in the reserved series kgroups and links their standard and metric
keys. No v3 allocation changed. Final series counts are
299/298/285/307/299. Fold map SHA-256
b7d7c56d7983fd49fb467c96e7c48d5492094141616c7e5160acdc0a0040f93c.
The separate negative-veto map SHA-256 is
c1c47d7b487045fb1d2918b645e460171d4df35040108821536f31358035103c.

**Result.** Train 60 rankers across the five outer fits and ten
distinct two-fold exclusions. Outer training uses 45–54 matched
donor bags and 22,025–26,541 shortlisted keys. Every fold has zero
plant-gated and zero measurement-gated positives, against
20,215–24,035 gated negatives per outer fit. The matched inverse
anchor recovers .25919/.08902 on known/all v3 and .50795 on series
dev. All 113 v3 truths are annotated, above the obscurity edge,
and represented by one metric key. There are 46 singleton-drawing
and 67 multi-drawing bags, with no missing or unscored truth.

| Scope | n | E | E+old | +plant | +measurement | Plant minus old, 95% paired CI |
|---|---:|---:|---:|---:|---:|---:|
| v3 NP C2 known | 113 | .18222 | .88951 | .88964 | .88964 | +.00013 [.00000, .00038] |
| v3 NP C2 all | 113 | .03370 | .88931 | .88964 | .88964 | +.00033 [.00000, .00093] |
| v3 NP C2 known, one drawing | 46 | .13876 | .84741 | .84773 | .84773 | +.00031 [.00000, .00094] |
| v3 NP C2 known, many drawings | 67 | .21206 | .91841 | .91841 | .91841 | .00000 [.00000, .00000] |
| v3 NP C2 all, one drawing | 46 | .01560 | .84692 | .84773 | .84773 | +.00080 [.00000, .00229] |
| v3 NP C2 all, many drawings | 67 | .04614 | .91841 | .91841 | .91841 | .00000 [.00000, .00000] |
| NP-series dev, known | 1,488 | .35283 | .54336 | .49348 | .49353 | −.04988 [−.06184, −.03803] |
| NP-series, annotated | 1,002 | .30096 | .65186 | .62673 | .62673 | −.02513 [−.03727, −.01372] |
| NP-series, unannotated | 486 | .45976 | .31966 | .21875 | .21892 | −.10091 [−.12538, −.07668] |
| NP-series, obscure annotated | 180 | .41809 | .58556 | .34115 | .34113 | −.24441 [−.28990, −.19666] |
| NP-series, obscure unannotated | 325 | .51759 | .23614 | .07030 | .07055 | −.16585 [−.20057, −.13235] |

On the 61 family-held overlap bags both increments are +.00024
known and +.00061 all. On the 52 non-donor v3 bags both increments
are exactly zero in both scopes. They change RR on one known and
two all-row v3 bags. The large old-prior increment comes from the
matched v3 panel's 100% annotated support. Old loses .14010
against E on unannotated series and .28145 on obscure unannotated
series. The bare joint inverse beats the E surrogate on each
aggregate panel. These measurements use the shared inverse
channels of matched rosters, which have no aligned held forward
scores for a full W1 stage-2 replay.

NP-series-only annotation stress, conditional on C2 under the
registered annotation mixture. The board probes motivate the
scenario range and give no direct estimate for these arms.

| Assumed board annotation | E | E+old | +plant | +measurement | Plant delta | Measurement delta |
|---:|---:|---:|---:|---:|---:|---:|
| .40 | .39624 | .45254 | .38194 | .38204 | −.07060 | −.07050 |
| .60 | .36448 | .51898 | .46354 | .46360 | −.05544 | −.05538 |
| .78 | .33590 | .57878 | .53697 | .53701 | −.04180 | −.04177 |
| .90 | .31684 | .61864 | .58593 | .58595 | −.03271 | −.03270 |

The weighted v3 NP figures are unidentified at all four shares
because the unannotated cell is empty. Pub fusion remains pending
bench's independent spectral release. The prior-only pub result
above remains available.

**Reference interaction.** Keep the top wrong key under E+old.
Both heads are exactly neutral in RR on the 30 referenced-rival
v3 queries in both scopes, and all 30 rivals are outside the
gate. Among librival's independently fixed 31 C2 pairs, one
rival and zero truth keys activate. Strict preferences for the
truth are 15/31 with E and 24/31 with each of E+old and the
two additions. In the 19 pairs with both LR variants these
counts are 6/19 and 15/19. On 216 series queries with a
referenced top rival, both additions change RR by −.01700
[−.03369, −.00174]. On 1,246 with an unreferenced top rival,
plant is −.05662 and measurement −.05656. Twenty-six series
bags have no eligible wrong key.

**Interpretation.** The predicted positive transfer to obscure
unannotated truths fails. The present-versus-masked increment
lowers the margin of obscure series truths by about 3.37 on
average for each head, before the temperature scale. The new
heads yield different RR on only four of 1,488 series bags.
Together with the zero gated positives, this points to suppression
associated with activation as the major effect of this fit.
A feature-availability placebo was not run, so the measurements
do not identify a causal effect of the numerical utilities apart
from availability. The near-zero v3 reference effect has no power
to adjudicate ascertainment as a library shortcut on obscure
positives. Retain E+old as the measured comparison arm and keep
both additions out of serving. The old arm's stronger v3 score
does not resolve whether its NP bias transfers to the board.

Temperatures fitted inside each outer fold used 45–54 inner
held donor lists. The old logits' five scales were 1.97–2.03
and the two new arms' 1.88–1.93. Sharpening lowered the fitted
inner list NLL. These are fit diagnostics and give no outer
calibration claim on obscure truths.

The complete run took 126.69 CPU-s against a 150–1,500 CPU-s
allowance, 2.22 GiB peak anonymous and 3.00 GiB including file
pages. Reads 3.67 GB, writes 0.20 MB, zero GPU. The final
freeze took 1.48 CPU-s. Two early launches were stopped before
outcome reads for the gated increment and veto revisions; one
freeze launch corrected the query-table signature source.
All published tables passed signature verification. The prior2
unit suite passed 10 tests.
[Builder](scripts/prior2/fuse.py) ·
[Fit and per-stratum receipt](data/tmp/prior2_20261121/fusion-v2/result.json).

