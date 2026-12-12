---
date: 2026-12-11
line: discovery
arm: frontier-ions
status: completed
result: Of 50 W1 one-end repair pairs, 36 have equal one-cut formula sets, 3 equal through two cuts and 1 through three. The held near teacher contains 126/261 one-end pairs with 94, 13 and 0 such ties.
topics: generation, writer, c3-absent-truth, forward-model
---

## 2026-12-11: frontier-ions (discovery)


### Before measurement

Which parts of the spectrum could guide a one-end edit? [Exact proposal products](2026-12-11_discovery_frontier-attach.md) cover five natural misses and 45 natural rank errors. A cut of the moved bond yields the same two fragment formulas before and after. Only other boundaries can change support. Prior [multistep TIC](2026-11-26_codex-multistep-tic_frontier-residue.md) tested observed support in a different population, [the ion teacher](2026-12-11_v33_ion-teacher-fit.md) measured actual co-detection and exclusivity on matched scans. I want to know how often its structural inputs can even represent an attachment contrast.

Use only the same frozen masked K4 and K1 offers respectively, and all near pairs of the [ion teacher](2026-12-11_v33_paired-ion-teacher.md) grouped by train versus held. Reproduce the reach of [one-end edits](../ideas/proposal-conditioned-graph-repair.md) independently by comparing saturated component certificates with one marked endpoint. For each of the 50 recoverable errors compare the target to the earliest eligible parent, tie-breaking by v32 first then key, with all eligible distinct parents as a sensitivity. The eligibility join is retrospective grading and never given to a proposer. Independently count one-end pairs among the registered 1,460 near teacher pairs (261 held) using the stored atom labels. No spectra, claims of observed physical separation, new fits, transfer scores, confirmation or release.

Read stored raw connected fragment formula supports in the shared molstore up to each cut count (1, 2, 3). Compare support sets, support multisets and the teacher's full formula-specific pathway summaries. Distinguish incomplete three-cut records. Equality rules out a distinction based on that representation alone. Inequality is necessary and insufficient for measured discrimination, since the distinguishing ions need to be generated, recorded and resolved. I expect >50% of the 50 pairs to have identical one-cut support, a minority identical through two cuts and at least 20 one-end pairs among 261 near held examples. If many differences emerge only after more cuts, test whether predicting measured vs missing ion groups supplies enough site-specific evidence.

Run `python -m scripts.discovery.frontier_ions` under cpujob, two CPUs, 4 GiB, 0 GPU-s. Fewer than 3,000 near teacher drawings and at most 1,945 frozen masked drawings, all via shared cache. Only matched W1 drawings need fragment access. The floor is ~2 CPU-s for a few million fragment reads and ~.3 GiB resident for mapped numeric libraries. Expect 10–35 CPU-s (.003–.010 CPU-h) and ~1.5 GiB peak RSS including mapped pages. Array tests under cpujob with expected ~6 CPU-s and ~.5 GiB against ~3 CPU-s and .3 GiB import and JIT floor. Aggregate log only.

### 2026-12-11 · Measured structural contrasts

[Job 36257](../../scripts/discovery/frontier_ions.py) independently reproduced the 5 + 45 reachable edits by marking one endpoint and capping both sides of a single bridge. All 122 distinct matched W1 drawings were already present in the shared molstore. No near teacher pair reached a potentially clipped H or charge boundary. Each cell below reports **equal formula sets / equal formula multisets**. Count a connected atom subset once under its exact boundary cut, use the stored H before cleavage, and pool all cut counts up to the column limit, including ring cuts and fragments between two bridges. A cap at two cuts excludes that pair from the three-cut column only.

| Pair population | Pairs | One cut | Through two | Through three | Complete through three |
|---|---:|---:|---:|---:|---:|
| W1 missing, earliest eligible parent | 5 | 3 / 3 | 0 / 0 | 0 / 0 | 5 |
| W1 reachable first wrong, earliest | 45 | 33 / 33 | 3 / 2 | 1 / 0 | 45 |
| W1 missing, all eligible parent drawings | 8 | 6 / 6 | 0 / 0 | 0 / 0 | 8 |
| W1 reachable first wrong, all eligible | 65 | 47 / 47 | 3 / 2 | 1 / 0 | 65 |
| Near teacher train | 1,199 | 513 / 490 | 54 / 7 | 6 / 0 | 1,183 |
| Near teacher train, one-end subset | 538 | 366 / 364 | 48 / 6 | 6 / 0 | 535 |
| Near teacher held | 261 | 124 / 120 | 14 / 4 | 1 / 0 | 259 |
| Near teacher held, one-end subset | 126 | 94 / 94 | 13 / 4 | 0 / 0 | 126 |

The full formula-indexed [teacher pathway summary](../../scripts/v33/ion_teacher_features.py) is unequal for every complete pair. Formula multiplicity alone is already sufficient to give some difference at three cuts. Distinct sets need not stay distinct as more pathways are added. Trivially, adding other cuts can fill in a missing formula on either side. Job 36255 passed nine array fixtures. Job 36257 used 6.90 CPU-s, 1.46 GiB RSS, .46 GB anonymous and 3.80 GB with page cache.

### 2026-12-11 · Implications and testable design

The transfer here concerns which graph transformations are represented. In the previously measured [teacher control](2026-12-11_v33_ion-teacher-fit.md), all 261 near held pairs together gave a full-versus-counts directional NLL reduction of .00094 [−.00154, .00356] and single-choice change of +.00958 [−.02487, .04492]. Those measurements pool the 126 one-end pairs with other pairs. We have no one-end-only learned accuracy or W1 transfer estimate. Raw fragment-formula inequality gives no guarantee that the fragment is charged, a distinguishing peak is recorded, or the alternative explanation is weaker.

The evidence supports testing the following mechanism.

1. Retain native reference, analogue, formula, inverse and forward evidence on each parent. Split a single bridge and predict the side to keep attached. One endpoint operation handles all 50 pooled witnesses. Score every proposed site jointly with keeping the parent and reopening a larger region. Preserve an independent empty-start graph writer.
2. For each alternative, group fragments and cleavage paths by the ions they could jointly explain under acquisition conditions. The moving bridge itself yields the same pair of formulas on both drawings. Emphasize changes in pathways through the affected region including rings, multiple boundaries and changes in multiplicity. Predict signed ion evidence under each site, keeping possible shared peaks, missing peaks and competing channels explicit. Include unaffected context so the model can learn site-dependent intensity and suppression.
3. Use the 538 near training pairs to teach orientation with the same independent acquisition and component controls as the existing teacher. Marginalize over correct edit paths. Require graph exchange to reverse the signed evidence and leave common evidence unchanged. Compare against the count and mass-fit baseline with query-only inputs. Measure exclusive direction, co-detection and reciprocal site selection separately on the 126 held cases. Test a single-cut restriction and removal of changed two-cut pathways. If directional discrimination fails to improve, the nominal pathway separation has yet to become usable spectral evidence.
4. Transfer only through proposal lists built without answer knowledge. Train and evaluate wrong-site starts, genuine missing-answer starts and correct-first controls. At fixed 24 offered slots report novel key reach, after-verification reciprocal rank and damage to correct answers. A gain confined to reachable errors would support verification and leave discovery unresolved. The small reused W1 cells here motivate the test and cannot confirm it.
