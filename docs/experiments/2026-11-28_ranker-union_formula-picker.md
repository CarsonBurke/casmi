---
date: 2026-11-28
line: ranker-union
arm: formula-picker
status: completed
result: "H1 menu covers 154/154. Fitted MS2 top one .6948 and top three .9221 vs archived legacy first .9740, paired top-three delta −.05195 [−.11613,.00000]. Top five .9805, delta +.00649 [−.01935,+.03378]. Raw top-five W1 disj .9282 and NP500 .8620. Four fresh complements reached internal plateau."
topics: formula-adduct, retrieval-recall, eval-protocol, training-recipe
parent: 2026-11-28_ranker-union_producer-crossfit.md
scratch: data/tmp/ranker_union_20261128/formula-picker/
---

## 2026-11-28 · Before the reads

The lead approved a separate formula-posterior arm after the legacy Stage-1 ancestry audit.
It preserves exact legacy-first formula in the original union diagnostic. The experimental
arm issues up to three formulas from measured precursor/adduct hypotheses and raw peaks,
with normalized lattice density, complement losses, and isotope evidence where observed.
Reopen the trained C3 formula machinery before deriving anything. The existing 20 ppm
[formula posterior](2026-11-25_c3-iterate_formula-posterior.md) reached 173/204 z_np at five
and [exact raw-scan parity](2026-11-25_c3-iterate_formula-live-parity.md). The
[isotope read](2026-11-25_c3-iterate_formula-isotopes.md) changed z_np top-five by +2
and z_other by −3. A new held comparison requires source exposure qualification and
the same acquisition context used by the serving-signature control.

Predict that a label-free native formula menu covers at least .96 on W1 disjoint and
.97 on H1 where one or more observed usable precursors are available. Predict top one
below the legacy first formula (.9393 W1 disjoint and .9740 H1), with top three closing
at least half the gap. Model these as hypotheses. Show measured-denominator coverage,
first and top three against precursor-only and the frozen legacy nomination. Use paired
family intervals and a physical shuffled-spectrum control. Show the attribution from
unavailable menu, mass ranking, and fragment or isotope evidence. An archive already
read during old C3 development remains a transfer check. H2 stays sealed.

## 2026-11-28 · Input projection and coefficient admission

The archived stock posterior used all four V4 folds in gradient fitting and early selection:
6,000 fit owners, 1,500 selection owners, and 19,858 physical scans join exactly to
the signed V4 role data. Reuse the deterministic formula feature tape and train new
coefficients after filtering both roles by signed complement. The ranker reserve stays
outside all formula coefficient ancestry. Start with the previously deployed 47-column
raw-peak likelihood head. The isotope variant needs a live feature parity extension
before its independently matched arm.

Project signed W1 disjoint, H1, NP500 and z_np rosters and observed precursor/adduct
metadata. Predict 2–10 CPU-s (floor .8) and .3–.75 GiB anon (floor .15), two CPUs,
1.5 GiB cap, no GPU. The W1 raw metadata includes public-source theoretical precursors,
while the legacy replay has a perturbed evaluation mass policy. Treat that arm as
nonmatched raw transport evidence. H1 is the primary comparator with its raw observed
acquisitions and bound first Stage-1 formula list.

Per coefficient refit project the signed roles and physics rows, then use the original
Recall@5 plateau monitor. Predict 13–33 CPU-s (fit floor based on original 3-arm 52.98 CPU-s
read), 1–1.5 GiB peak anon, four CPUs and 2.5 GiB cap. Each fold excludes the indicated
family/copy roles from both fit and source selection. Zero GPU. A capped fit cannot
qualify for the plateau gate.

## 2026-11-28 · First H1 transfer diagnostic budget

Score the deployable stock 47-column C3 head on the 154 signed H1 bags and 1,997 raw
acquisitions. Its historical 7,500 fitting and early-selection keys have zero exact
overlap with H1. Treat this as a transfer diagnostic for the old coefficients.
Measure formula coverage, top one and top three against exact nearest precursor
on the same menu and the archived legacy-first formula. Leave W1's raw-vs-perturbed
context unmatched. The later V4 ranker must use fresh complement teachers.

The formula-scoring kernel previously resolved 71,477 hypotheses on 2,282 scans
for 24.39 CPU-s. The H1 formula menu could be wider in its heavy molecules and
uses more scans per query. Predict 12–90 CPU-s (floor 7 CPU-s for one projection
and all native mass-window partitions), .75–1.6 GiB peak anon (floor .5), four
CPUs, 2.8 GiB cap, 150 s per attempt, zero GPU. Late read needs only the sealed
ranks and signed labels, 2–8 CPU-s and .5–.9 GiB anon.

## 2026-11-28 · Coefficient complements and H1 result

The four coefficient fits from jobs 28577/28578/28580/28579 reached their registered
30-round Recall@5 patience at selected rounds 162/98/159/92. Internal selection R@5
was .99317/.99269/.99283/.98569 on 1,171/1,095/1,116/1,118 recipients. Numeric fit
features, fit/selection roles and reserve exclusion are bound in each manifest.
The jobs used 8.44–12.11 CPU-s scoped and 1.11–1.15 GiB scoped peak anon.
These are source model selection reads for the archived formula population.

The first independent stock-head diagnostic on H1 covers all 154 true formulas in
the 20 ppm menu, with 16,297 total hypotheses over 143 families. Formula coverage
is available before ranking, so the top-three loss lies entirely within the menu.

| Formula policy | Top one | Top three | Top five |
| --- | ---: | ---: | ---: |
| Nearest precursor | 27/154 (.1753) | 67/154 (.4351) | 93/154 (.6039) |
| Fitted MS2 posterior | 107/154 (.6948) | 142/154 (.9221) | 151/154 (.9805) |
| Archived legacy first | 150/154 (.9740) | 150/154 (.9740) | 150/154 (.9740) |

The fitted spectrum score gains .51948 [.42949,.60814] at one and .48701
[.40251,.57616] at three against nearest precursor. Against archived legacy first,
the deltas are −.27922 [−.36026,−.20270] at one, −.05195 [−.11613,.00000] at three,
and +.00649 [−.01935,+.03378] at five. The top-three point gate missed. Top five
warrants a fixed-total-candidate comparison if pursued. Its formula recall alone
does not determine the retained structures or scoring cost. The fitted stock
model has no exact fitting-key intersection on this H1 cohort. Cross-store
processed-copy ancestry is unresolved. This diagnostic does not measure the
fresh complement tickets, shuffled formula scoring, or union ranker MRR.

CPU 28584 prepared signed raw inputs for W1 disjoint 1,713/4,282 acquisitions,
H1 154/1,997, NP500 500/3,569 and z_np 204/355 with one no-scan query retained.
It used .294 scoped CPU-s and .317 GiB peak anon. H1 scoring CPU 28585 used
18.203 scoped CPU-s and .794 GiB anon. The H1 late join used CPU 28588.
H2 stayed sealed.

[Held roles](../../data/tmp/ranker_union_20261128/formula-picker-panels/score/manifest.json) ·
[H1 predictions](../../data/tmp/ranker_union_20261128/formula-picker/h1-stock/prediction.json) ·
[H1 paired read](../../data/tmp/ranker_union_20261128/formula-picker/h1-stock/read.json).

## 2026-11-28 · Raw W1 and NP500 transfer admission

Reuse the same stock coefficients and same-menu mass control. W1 uses 1,713 donor-disjoint
queries and 4,282 physical scans. NP500 uses 500 and 3,569. The stock fit keys are disjoint
from both. Registered W1 corpus copy roots are disjoint from stock fitting and selection.
NP500's separate processed-copy closure is unresolved. Read raw-metadata transport on
both. W1's historical perturbed-mass formula and NP500's archived oracle formula menu
do not supply matched baselines for this comparison. Predict top five higher than top
three on both, with H1's large right-versus-mass gain smaller where recorded precursors
are more precise. Report full denominators and paired family intervals.

For W1 expect 25–200 CPU-s and .8–1.7 GiB anon, floor 14 CPU-s for the physical and
native window projection plus lattices. For NP500 expect 15–150 CPU-s and .8–1.6 GiB
anon, floor 10 CPU-s. The H1 stock result cost 18.2 CPU-s and .794 GiB for reference.
Use four CPUs and 2.8 GiB per job, 210 s per attempt. The late reads reuse the existing
score table and registered label join budget.

## 2026-11-28 · Raw-panel transfer result

| Panel | Native coverage | Fitted top one | Fitted top three | Fitted top five | Top-three gain vs nearest mass |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 donor-disjoint | 1662/1713 (.9702) | 1405/1713 (.8202) | 1552/1713 (.9060) | 1590/1713 (.9282) | +.45067 [.42085,.48135] |
| NP500 | 500/500 | 335/500 (.6700) | 404/500 (.8080) | 431/500 (.8620) | +.43600 [.39000,.48304] |

W1 uses the raw recorded per-scan precursor context. The exact legacy .9393 denominator
comes from the released simulated-mass evaluation and is a different comparator. NP500's
legacy shortlist was built on its oracle formula. The tentative H1 replacement result
does not transfer to NP500 formula coverage at five. The spectral head still improves
over nearest mass on both same-menu reads. W1 and NP500 jobs 28590/28591 used 32.68/32.46
scoped CPU-s and .770/.736 GiB peak anon across 158,212/67,976 scored hypotheses.
Late reads ran as 28594/28593. H2 remained sealed.

[W1 raw read](../../data/tmp/ranker_union_20261128/formula-picker/w1-stock/read.json) ·
[NP500 raw read](../../data/tmp/ranker_union_20261128/formula-picker/np500-stock/read.json).
