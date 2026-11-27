---
date: 2026-11-26
line: codex-diffspec-align
arm: soft-difference
status: completed
result: "Learned partial-map DiffSpec scores 334/500 NP500, 742/1713 W1 and 107/154 H1 truths. NP500 swap .05739/rho .04343 and stack +.00244, W1 analog +.01053 but full .00000 and noprov −.00097. Strong W1 gate missed."
topics: analogs, library-matching, np-chemistry, shortcut-leakage, metric-key, training-recipe, eval-protocol
code: scripts/diffspec_align/prepare.py
scratch: data/tmp/codex_diffspec_align_20261126
---

## 2026-11-26 · Conditional differential evidence from partial graph maps

The [single-cut comparison](2026-11-26_codex-modifinder-align_site-diff.md)
won 12 of 18 W1 Morgan-near positional pairs and added +.00412
over the analog control. Its exact edit mapped only 8/500 NP500
and 1/154 H1 truths. The winning W1 subset alone cannot identify
what caused the null strong-ranker result. The earlier
[confirmed-owner comparison](2026-11-25_iso-rag_diffspecnet-w1-ab.md)
also improved a weaker analog baseline and missed the v4 overlay
gate. Test whether partial graph alignment and continuous local
mass changes provide a larger, transferable candidate-level signal.

Use the signed V4 measured fit positives, corrected metric-key and
series embargo for 3,406 outer keys, and copy closure for all
roles. Intersect exact physical coordinates from the archived
Stage 3 R25 measured analog retrieval with that embargo. Maintain
within-query reference choices independent of the candidate.
Count signed archive pairs, guarded survivors, same-carrier
cross-mass survivors, same-formula rival lists, matched measured
swaps and the final staged contexts. Supply same-formula DB
rivals and registered switch-1 hard edits when cached and
admitted. A fitted query and its swap use measured scans of
different exact owners at the same formula and carrier, with
the same reference and candidate rows. Remove blocked negative
keys, exact reference duplicates and processed copies. Report
the dose after each check.

For each reference retain up to 24 measured peaks above 45 Da
for which a proper native two-cut fragment has a plausible
neutral mass under the observed or corresponding proton
carrier. Keep up to eight distinct fragment masks, ordered
by ion mass error and a small H-shift penalty. Verify donor
atom coordinates against the cached drawn graph before
projecting. Map atoms with cached radius hashes and bonded
growth, use uncertainty on unresolved areas, and estimate
fragment-level signed mass changes from attached/unmapped
residues and mapped H changes. Work with exact ion and neutral
masses on both lanes. Smooth observations with 16 mDa Gaussian
width truncated at 45 mDa, marking absent peaks with exact zero.
Permit same-polarity carrier offsets with a .75 weight.
Combine direct, whole-formula and local signed shift channels
with change and stable-region excess mass and map coverage.
Every feature is a product of measured reference/query peak
evidence and candidate–reference topology. When measured
query support is empty every feature vanishes. Fit no
standalone candidate, catalogue, popularity or donor-only score.
Use two eligible references per held query and equal-weight
finite predictions on each row. Keep the raw observed
mass mismatch out of the candidate eligibility gate, so the
historical swap can measure more than formula abstention.

The CPU read reports support from already observed peaks and
usable structural differences for all frozen NP500 K64 right
and swap, H1 K128, and W1 disjoint_1713 candidate rows. Count
queries with evidence on any candidate, queries with scored
truths, and the same rates on reachable truths. Compare
against the exact-cut denominators. Goal >=.50 truthful
coverage on right panels, with different-precursor swap
support kept visible. Expect W1 admission itself to cap
coverage around .70. Predict right truthful coverage .35–.65
and a real way to attribute a miss to measured donors, fragment
geometry, or a lack of query alignment. Use actual observed
candidate support as the primary coverage number.

The learned head is compact and biasless. Contrast right
truth and same-formula rivals, right-minus-swapped truth
and rival logits, and candidate-centered right vs swapped
truth. Keep the signed same-formula negative and swap slots
paired. Input features and a finite held score do not
establish immunity to a correlated candidate–donor prior.
Require NP500 raw table_perm <=.100, median conditional
Spearman <=.25 with a defined median, and positive 5-fold
family-OOF increment over E2E v7 + Kin2 + S1P-XE on NP500
and W1 full and noprov on the entire signed disjoint shelf.
Compare ModCos × Morgan and retained support controls on
identical lanes. Read W1 NP and PubChem C2 cells separately,
with H1 stage2 as out-of-domain comparison. Do not use eval
panels to select trainer settings.

### CPU staging budget

Run the signed held coverage and N-squared retrieved-fit census
first. Minimal work is the four old input bindings and V4
admission, projecting a fixed subset of physical references,
caching draw records once, one bounded partial map per staged
candidate–reference pair, and streaming compact float16
feature arrays. Estimated 130–430 CPU-s, minimum 75, 1.5–
3.4 GiB peak anon, minimum .95 GiB. Allow 6.0 GiB cgroup,
four threads and 750 wall-s accounting for cold archive mmap
I/O plus Numba. No GPU until coverage and fit useful dose
are measured. A short targeted fixture batch expects passes
on missing-spectrum invariance, signed geometry, and fit loss
masking. Budget 6–24 CPU-s and 1.2 GiB cap on one slot.

### 2026-11-26 · Compiled geometry fixture budget

Include the new compiled partial-map, fit-roster and peak-channel
fixtures with the biasless model and digest guards. Cold Numba
can add 15–40 CPU-s over the first test budget. Keep one thread,
give 90 wall-s and 1.5 GiB, and expect zero evidence for a silent
query and nonzero local shift under a zero net formula difference.

### 2026-11-26 · Batched mapping and exact loss gauge

Stop CPU 27215 before a panel result. Batch distinct donor
drawings once per lane, as individual cache lookups reopen the
sorted index and scan its newly appended parts. Project 128
physical reference contexts per chunk to bound live packed graph
and geometry bytes. The same panel and contrast roster apply.
Keep the 750 s limit and 6 GiB initial cap for the corrected run;
expect the anonymous peak at or below 3.4 GiB and the original
prediction on truth coverage.

Optimize only the right-minus-swapped listwise term and the
centered swap truth margin. Keep the right-only candidate loss
as a diagnostic. This ensures the entire optimized objective
cancels an additive candidate or spectrum score. The head still
accepts only peak × topology interactions.

Recheck the full-loss additive-gauge fixture after the optimized
objective changes. This uses the same four model and input
binding fixtures, estimated 4–10 CPU-s, one thread, 1.2 GiB and
35 wall-s.

### 2026-11-26 · Held support and the measured fit carrier check

CPU 27220 sealed all four held feature packs before stopping on
R25's archived adduct label check. It used 78.7 CPU-s in 219
wall-s, 1.36 GiB peak anonymous and 5.71 GiB inclusive. Job
27217 passed 11 compiled fixtures. Job 27221 checked the final
loss gauge with four passing fixtures.

| Lane | All truths | Native reachable | Any candidate with evidence | Truth with evidence |
| --- | ---: | ---: | ---: | ---: |
| NP500 right | 500 | 475 | 401 | 334 |
| NP500 swap | 500 | 250 | 369 | 155 |
| W1 disjoint | 1713 | 1183 | 1110 | 742 |
| H1 | 154 | 126 | 146 | 107 |

Truth coverage is 66.8%, 43.3%, and 69.5% on the NP500, W1,
and H1 right panels. The W1 denominator reaches 62.7% on listed
truths. Support measures nonzero observed interactions, without
any training or inference quality claim.

The source label for at least one R25 fit bag disagrees with
its signed physical carrier string. Treat chemically equivalent
formula/charge spellings as the same ion. Drop genuinely
discordant bags and use signed raw ion IDs for swap matching.
All physical owner and copy checks still apply. Keep the
completed held packs. Rebind only the fit cohort and calculate
its interaction tape, estimating 50–200 CPU-s, minimum 28,
2.2–3.9 GiB anonymous high-water, 6.0 GiB cap, four threads and
440 wall-s. Expect at least several hundred clean contrasted
contexts after screening.

Retest the fit-roster fixtures with an exact adduct equivalence
case. Expect three passing tests with the matched ion, rejected
different carrier and rejected multimer. Budget 5–16 CPU-s, one
thread, 1.2 GiB and 45 wall-s.

### 2026-11-26 · Fit dose and recorded GPU profile

The corrected fit roster admitted 366,278 of the 516,350
archived physical pairs under the V4 measured scan veto.
364,466 also had different truth/reference keys and copy
components. R25's own additional held copy witness closure
removed 34 metric keys and 2,073 measured scans before any
fit access. Excluding 2,606 fit bags with incompatible
archived/raw carriers left 305,181 directed query–donor
pairs, including 265,977 same-carrier nonzero-shift pairs.
12,313 bags had a distinct same-formula same-carrier measured
swap. The deterministic 8,192-bag cap retained 15,929 cached
switch-1 and 74,019 same-formula DB rival records before the
compact list trim. Median swap Morgan Tanimoto was .256.
After fragment and all observed-spectrum checks, use 5,973
contexts of width nine with right and swap feature decks.
The adduct fixture run 27224 passed its three cases.

Profile 16 measured updates on that full tape with batch 512,
width 32, learning rate .001, BF16 math and a one-time CUDA
graph capture. Each update reads 512 measured query/swap plus
candidate interactions through a 416-parameter shared head.
The minimum resident float16 tape is about 30 MiB plus
sub-.3 GiB activations, temporary buffers and optimizer.
Predict 1–5 ms per replay and under 2.0 GiB device resident
including context. Allocate 2.5 GiB VRAM and 4 GiB host from
that small-payload range. Give 240 wall-s for cold compile,
load and capture. This is a profile on the full fit tape.
Its stopped replay supplies no model quality decision.

CPU 27223 completed fit staging in 193 wall-s, 42.5 CPU-s,
with 1.44 GiB peak anon under the 6 GiB cap. GPU 27225 verified
the actual 5,973-context pack. It used 25 wall-s, 1.32 GiB
peak anon and 1.0 GiB device peak. Compile and capture took
13.3 s, while 16 warm updates ran in 2.09 CUDA-ms total.
Short profile work lies below the GPU lease utilization
sampling granularity.

### 2026-11-26 · Fixed fit and held score

Fit 1,024 updates at batch 512 and width 32 on the registered
5,973 contexts, using .001 AdamW and no panel-based checkpoint
selection. Score all four prepared lanes from the fixed terminal
weights in one process and lease. That shares imports and the
CUDA context. Reuse the compile cache from the profile. Minimum
training compute is about .134 GPU-s of measured update work
plus one batched pass over the supported held features. Expect
under 1.5 GPU-s total kernel time, 12–45 wall-s inclusive
of startup and scoring compile, 1.4–1.8 GiB anonymous peak and
under 1.7 GiB VRAM. Declare 3 GiB host and 2 GiB device with
a 160 wall-s limit. Extract paired OOF rank results on CPU
with the existing baseline/scalar reader. Budget 30–70 CPU-s,
1.3–2.8 GiB anon, 4.0 GiB cap, four threads and 165 wall-s.

Predict improved conditional training margins and more weak
analog discrimination. The W1 shortlist covers 62.7% of listed
truths, but a positive strong-ranker lift and both NP500 swap
gates remain uncertain. Expect median right/swap rank
correlation between .05 and .40 and raw swap MRR in
.045–.115. Use the registered thresholds without rounding.

### 2026-11-26 · Fixed terminal result

GPU 27226 completed the fixed update path and every held score in
27 wall-s with 1.2 GiB peak VRAM and 1.2 GiB peak anonymous memory.
The 1,021 replayed updates took .176 CUDA-s and .198 wall-s.
The archived metric averages improved from .00007 to .93785
for the centered truth-versus-swap margin, and from −.00417
to +.22526 for the right-spectrum truth-versus-strongest-rival
margin. These metrics are fit diagnostics. Setup and signed
I/O dominated the lease, and sampled GPU busy was 1%. All
feature staging and ranking replay ran on the CPU, and held
scores shared the training process. CPU 27227 sealed the
family-OOF result in 32 wall-s with 1.29 GiB peak anonymous.
[Fit](../../data/tmp/codex_diffspec_align_20261126/fit/fit.json) ·
[Held score receipt](../../data/tmp/codex_diffspec_align_20261126/scored/score.json) ·
[Full read](../../data/tmp/codex_diffspec_align_20261126/read/report.json).

The soft path made a much larger set of exact truth rows
scoreable. The 50% coverage goal on all queries passed NP500
and H1 and missed W1 (43.3%). Each reaches at least 62.7%
among native reachable truths. H1 ≥550 Da has 35/49 scored
truths, and NP500 ≥550 Da has 123/166. W1 disjoint NP C2 and
PubChem C2 have 31/39 and 317/435 scored truths. This coverage
exists before weight training. On the earlier 18 exact-cut
W1 positional pairs the new reader wins 11, ties one and
loses six (seven families). The same 18 pairs gave the
hand-coded reader 12 wins, four ties and two losses. The
larger useful support did not improve that fixed near-isomer
diagnostic.

| Score or comparator | Baseline MRR@25 | With learned alignment | OOF change, 95% family CI |
| --- | ---: | ---: | --- |
| NP500 ModCos × Morgan | .26847 | .27333 | +.00486 [−.00824,+.01759] |
| NP500 E2E v7 + Kin2 + S1P-XE | .65950 | .66194 | +.00244 [−.00553,+.01076] |
| W1 disjoint ModCos × Morgan | .08241 | .09294 | +.01053 [+.00503,+.01613] |
| W1 NP C2 disjoint ModCos × Morgan | .14967 | .16747 | +.01780 [−.02943,+.07646] |
| W1 PubChem C2 disjoint ModCos × Morgan | .17577 | .18985 | +.01408 [−.00355,+.03190] |
| W1 full, 853,685 rows | .59447 | .59447 | .00000 [.00000,.00000] |
| W1 noprov, same shelf | .47875 | .47778 | −.00097 [−.00271,+.00047] |
| W1 full +2q | .61066 | .60908 | −.00158 [−.00316,−.00042] |
| W1 noprov +2q | .54686 | .54686 | .00000 [.00000,.00000] |
| H1 stage2 | .50158 | .49663 | −.00495 [−.01572,+.00051] |

W1 full selected zero alignment weight in every family fold.
The W1 noprov NP C2 interval is wide (−.03312 [−.09019,.00000]
over 39 queries); PubChem C2 changes −.00086 [−.00563,+.00311].
W1 NP C2 and PubChem C2 both reproduce the full head's zero
aggregate effect. H1 analog-only fusion fell .02709
[−.05108,−.00728]. Heavy NP500 stacked fusion fell .00410
[−.01243,+.00271].

Standalone learned MRR@25 is .19400 NP500, .05088 W1, .04909 H1.
Uniform ordering of the same mapped supports yields .10458,
.01476, and .02464. NP500 table_perm raw MRR is .05739 with
155 scored truths. Neutral fill is .09918 against the
historical uniform .10099. Median raw Spearman is .04343
over 208 queries with defined variation on both lanes
from 4,656 jointly supported common drawings. Neutral fill
gives .05381 over 234 queries. The raw MRR and correlation
pass. The archived NP500 stack on the same swapped spectra
moves .12450 → .12641 when replaying the right-fit weights
(+.00191 [−.00023,+.00521]). That increase is comparable to
the small right-spectrum lift. The standalone gate therefore
does not establish meaningful NP500 stack improvement.

This recipe misses both strong W1 lift gates despite scoring
742 W1 truths. The learned evidence transfers to the weaker
analog comparator. Broader partial topology and measured
peak coverage alone do not provide the additional isomer
discrimination needed against the full rankers. Seven W1
families are enough to show that the old positional sample
did not improve, with limited precision about general
positional transfer. Retain this bounded result with no
promotion.
