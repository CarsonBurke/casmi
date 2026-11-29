---
date: 2026-11-28
line: ideate-chem
arm: ester-chain-allocation
status: completed
result: "Long-chain ester allocation is discordant on five W1 and two H1 native losses, with zero eligible negative native scans or rescues. W1 physical: two qualified pairs and one rival-only joint vote. NP500 physical: two qualified pairs, zero right and signed-wrong votes. W1 coverage oracle zero."
topics: forward-model, np-chemistry, eval-protocol, c3-absent-truth
---

## 2026-11-28: ester-chain-allocation (ideate-chem)

### Predictions before reading ester chains

1. **Two ion channels constrain a long-chain cut.** An exact
   RCOO− ion and the corresponding neutral acid or ketene
   loss should support allocation of carbons and unsaturation
   between acyl chains at fixed total formula. This differs
   from the earlier strict joint acid/ketene loss without
   a charged fatty-acid product. Select this read.
2. **Chain composition and linkage positions have different
   observability.** When two candidates have the same unordered
   acyl chains, the carboxylate pair cannot distinguish the
   attachment. A matched PE or PG relative-ion ratio might,
   with specific energy and instrument control.
3. **Predicted ester partner has to stay visible.** A known
   free fatty-acid signal can be a contaminant. Demanding the
   matching retained parent fragment checks its allocation to
   the measured precursor. A wrong spectrum that hits both
   components would imply a nonspecific mass relation.
4. **Generate ordered branch hypotheses only where charged and
   neutral observations agree.** A detected fatty acyl block
   can constrain an open graph with a lipid-like residue,
   while double-bond location and ester site stay uncertain.
   Independent observations such as MS3 or specialized activation
   would be needed to guarantee those sites.

Read graph-addressed CHO acyl regions of at least eight carbons
beyond an ester bond, no aromatic or ring atom on the leaving
region. Correct mass of RCOO− is the acyl radical composition
plus one O and an electron. Neutral acid adds OH, neutral ketene
requires a removable alpha H and removes it. Require genuine
deprotonated high-resolution spectra. Compare unique RCOO−
alone, RCOO− with one retained acid/ketene daughter, and
two linked chains. Keep fixed pair endpoints and matched
foreign acquisitions. Use signed NP500 swap as a separate view
and carry exact V4/prior margins from the pair assay.

Predict W1 paired-rule headroom at perfect promotion <+.01
with P=.8, and a higher W1 detection count for acid ion
alone than for the joint rule with P=.7. Predict no adverse
V4-plus-synonym truth-directed joint hits with P=.75. A null
paired effect or upper branch coverage below +.02 closes this
route as a promotion workstream. Require a positive specificity
control before claiming intrinsic structural support.
[Negative PE acyl pathways](https://doi.org/10.1016/S1044-0305(00)00159-8) ·
[Acyl site by MS3](https://doi.org/10.1002/rcm.7715)

Use registered cached graphs, no new molecular parses or
pretrained models. Forecast 4–20 CPU-s, .2–.6 GiB anon,
floor 2 CPU-s for candidate projection and exact mass tests.
Two CPUs, 2 GiB cap. No fits, GPU or H2.

### Outcome

The exact chain mass equations reproduce m/z 255.232954 for
palmitate and 281.248604 for oleate. A qualified diagnostic
requires a CHO acyl branch, its fat-chain carboxylate and an
eligible [M−H]− acquisition. The joint gate adds the
complementary neutral acid or ketene loss. Anion-only control
retains the same predictions, spectral tolerance and graph.
The two-chain gate asks for two different assigned channels,
one distinguishing the pair. Those rules are blind to
unsaturation location and unordered-equal acyl compositions.

| Panel | Physical scaffold rows / discordant / negative eligible | Native loss scaffold rows / discordant / negative eligible | Right truth:rival on joint |
| --- | ---: | ---: | ---: |
| W1 | 58 / 13 / 2 | 23 / 5 / 0 | 0:1 physical, 0:0 losses |
| H1 | 1 / 0 / 0 | 3 / 2 / 0 | 0:0 |
| NP500 | 11 / 10 / 2 | 0 / 0 / 0 | 0:0 |

The W1 rival witness occurs with both carboxylate alone
and its retained daughter. Neither qualified W1 physical
pair has a matched foreign bag. The two NP500 physical
pairs have signed wrong bags and yield identical all-zero
votes. No negative-eligible native loss has a paired
exact V4-plus-synonym adverse comparison. The source and
polarity checks therefore leave the mechanism conditionally
untested on native losses. The W1 weighted opportunity is
zero, even before hidden-absence sensitivity.

Forecast 1 (<+.01 joint oracle) held, forecast 2 (more
anion-only than joint detections on W1) missed, and forecast
3 (no adverse comparator gain) held with zero eligible
adverse comparisons. Mean Brier .198 across these three
correlated coverage and detection calls. Treat the point
mechanism probability of +.02 as below 1% for the tested
scope. The measured evidence cannot justify a blind
new acyl edit in this roster.

MLQ 29908 took 2.57 scoped CPU-s and .198 GB peak anon.
[Reducer](../../data/tmp/ideate_chem_20261128/ester_chain.py) ·
[Readout](../../data/tmp/ideate_chem_20261128/ester.log)

Failure locus: data. The native loss pairs lack the
negative acquisitions for this chemistry.
