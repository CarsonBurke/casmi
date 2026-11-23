---
date: 2026-11-22
line: bench
arm: np-gap-decomposition-results
status: unknown
result: unknown
parent: 2026-11-21: NP-series to bench-v3 NP gap decomposition
---
### NP gap decomposition results

Expected-tie score reconstruction yielded .50795 on 1,488
NP-series dev bags and .25919 on the 113 matched bench-v3 NP C2
bags. The observed gap is .24876 [.17758, .31607] with independent
family bootstraps. The 1,439 in-window series bags read .51116.

Every one of the 269,145 IsomerStore representatives for the
bench query-formula pairs matches a scored catalogue drawing
exactly by standard IK14 and literal SMILES. Reusing those scores
changes bench to .21382, producing the same-physical-convention
gap .29412 [.22279, .35864]. The paired bench change is -.04536
[-.07746, -.01836]. Choosing one truth by PubChem support and
physical order, while retaining ordinary best-key rivals, gives
.21576, a paired loss of .04343 [.01399, .07718]. The 67/113
multi-drawing bags carry one truth metric identity. Series scores
one representative; 101/1,488 of its truth identities have
another stored spelling. Generated rivals reduce bench to .08902.
That change describes the broader W1 scope and is outside the
catalogue-to-catalogue gap.

Bench and series median catalogue widths are 767 and 205
metric identities. An exact uniform-thinning sensitivity draws
rival keys from each bench catalogue using the empirical series
width distribution, capped at the bag's original width. The
expected RR rises to .54788, a paired lift .28870 [.24864, .33047].
This intervention randomly deletes measured hard rivals from
bench. It is distinct from comparing naturally occurring width
strata, where width also marks differences in formula and chemistry.

| NP-series transport to bench covariates | Bench bags covered | Series Kish ESS | Series RR | Bench same-representative RR |
|---|---:|---:|---:|---:|
| Width | 113 | 1,170 | .47393 | .21382 |
| Width, truth NP membership | 113 | 638 | .33935 | .21382 |
| Width, truth NP membership, measured-fit formula | 113 | 557 | .31847 | .21382 |
| Also heavy-atom and NP-likeness strata, min. four series bags per cell | 76 | 371 | .28985 | .19919 |

The core transport leaves .10464 [.03964, .16882]. The last
row leaves .09066 [.01727, .16452] and loses 37 bench bags.
Intervals resample signed series clusters and bench exact-scaffold
families over fixed coarsened cells. The adjustments describe
composition and have no causal ordering. Every bench truth is a
COCONUT/LOTUS member versus 1,002/1,488 series truths. Membership
alone restricts series to .42709. The chemistry mix dominates the
measured reweighting, while width alone moves series by -.03402.

The sealed native fit eligibility rebuild returned 1,645,248
scans and 246,228 owners. Their formulas overlap 93/113 bench
bags and 744/1,488 series bags. The series exact-fit overlap
stratum reads .45920 at median width 1,040; unseen formulas
read .55669 at width 40. Standardizing unseen to shared widths
gives .43315 at ESS 118. Standardizing shared to unseen widths
gives .45926 at ESS 95. Width and overlap intertwine, and the
contrast is sensitive to the standardization direction.
In the cross-panel transport, adding actual measured-fit formula
overlap after width and truth membership moves series .33935
to .31847.

Bench has 111 distinct formulas and 94 exact scaffolds with
31 same-scaffold pairs. Series has 1,488 distinct formulas and
scaffolds by construction, zero exact formula intersection,
and a median scaffold size of one in the corpus versus nine
on bench. The bench as-issued mean is .23889 under equal
scaffold weights and .25259 under equal formula weights.
These changes quantify multiplicity weighting among existing
bench families. They cannot recover series families omitted by
its selection rule. Series fitted-exclusion families are still
broader than exact scaffolds (1,364 clusters for 1,488 bags).

All bench bags are enveda-np-examples timsTOF. Series comprises
225 Enveda-180 timsTOF bags at .80318 (one NP-database member)
and 1,263 QTOF bags at .45535. The timsTOF comparison lacks both
same-deposit support and useful instrument-by-membership support.
The source mixture shifts together with chemistry. The raw
series-versus-bench gap cannot itself estimate an acquisition effect.
[Decomposition](data/tmp/np_gap_20261121/decomposition.json) ·
[Transport precision](data/tmp/np_gap_20261121/precision.json)

The reverse-roster pilot used 128 NP-series dev bags, all
measured in the Enveda-180 collection. Across overlapping
exact catalogue representatives, native and serving-store
scores both read .81587, with median bagwise maximum score
drift .049. The W1 base catalogue slice reads .81197 and
all base same-formula rows .81066, a paired drop .00130
[.00000, .00391]. All 128 have a reached truth. This is
the base-generated scope without guided additions, on the
acquisition-aligned but chemistry-unrepresentative pilot.
It shows the W1 base candidate policy alone does not reproduce
bench hardness on these bags.

The initial bench metadata join used mixed string dtypes.
Its slow search was stopped after 91.16 CPU-s and the
fixed-width key join reproduced the exact cohort in 11.18
CPU-s, 1.12 GiB anon. The pilot key read then encountered a
forkserver re-import taking its inherited cache lock. Stop
it and resolve the batched missing keys serially. The
recovery scores the same persisted rows; none of the
decomposition, training-overlap or pilot reads used GPU.
[Pilot reverse crossover](data/tmp/np_gap_20261121/pilot.json)

Before reading rival geometry, predict that bench has more near
isomers per formula at a fixed width and that the excess contributes to
the remaining gap. Count exact radius-2 2048-bit fingerprint similarities
to each frozen truth representative over its existing one-representative
formula roster. Use one fingerprint-store pass per query/formula and
store only the counts. Expect .01–.04 CPU-h, below .8 GiB peak anon and
zero GPU. Add at most one coarse near-rival count variable to the
existing common-support transport; report support loss.

The exact stored fingerprint read confirms a difference in rival
geometry within width bins. Median nearest-rival Tanimoto is .733
on bench, .656 on NP-member series and .613 on all series. Bench
has a closer median nearest rival in each of the six width bins
against NP-member series. For 100–400 identities the medians are
.776 versus .660, and median counts at Tanimoto at least .65 are
five versus one. The reference membership flag agrees exactly
with the one-representative IsomerStore flag on both cohorts.

Adding the number of rivals at Tanimoto at least .65 to the core
transport moves series .32273 to .27289 on the same supported 102
bench bags (bench .20646, source ESS 322). Cells require at least
four series bags. The residual is .06643. Rival difficulty moves
substantially within comparable width strata. This association
cannot assign a unique causal fraction to query chemistry and
rival geometry. The final fingerprint check used 5.33 CPU-s and
zero GPU. [Rival geometry](data/tmp/np_gap_20261121/rival-geometry.json)

