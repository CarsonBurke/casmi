---
date: 2026-11-25
line: c3-iterate
arm: formula-c3-reach
status: completed
result: "At K25, guard K1 and reserved K5 with MSG both reach 22/204 z_np and 3/534 z_other. Zero beam hits outside the direct catalogue lanes; ten direct slots give 23 and 3."
topics: formula-adduct, generation, c3-absent-truth, retrieval-recall
code: scripts/editsearch/c3_formula_reach.py
scratch: data/tmp/c3_formula_rank_20261125
---

## 2026-11-25 · Fixed-budget nomination from ranked formulas

Read the guarded incumbent, precursor-only, right-spectrum and matched foreign-spectrum ranks from the [sealed formula scoring run](2026-11-25_c3-iterate_formula-ms2-rank.md). Keep all 738 clean-z bags, existing guarded founder slots, current atom edit and bridge generator and a common cap of 25 issued structures. K1 uses one formula and a cap of 20 founder attempts. Compare each arm before and after a metadata-only MassSpecGym v1.5 lane with the same total 25 slots. Keep the signed drawing variant lane across arms. The fixed direct cap for variants and MSG combined is eight. MSG candidates are nominated by the recorded precursor window with no oracle formula. Use exact-key exclusion for edit founders and join truth only after all candidate arms are sealed. Read both exact direct plus generated reach and strict generated lane reach, with family-level paired intervals. Compare the historical 18→38 z_np discovery only in its archival context.

Predict ≥12 additional z_np combined exact hits for right plus MSG compared with the matched guard without MSG, with positive z_other lift. Predict higher strict generated reach for right than precursor and foreign on at least one panel. A zero edit gain despite a substantial formula gain would identify founder or operator limits. This is fixed-budget candidate availability, with no learned final rank or MRR claims.

The minimum work is one registered baseline projection, one bounded formula generation per new unique query/formula request, and one projection of MSG and drawing-variant 10 ppm hits. Estimate 130–250 CPU-s for 1,200 distinct requests and about 1.5 GiB of shared resident inputs. Forecast 400–900 CPU-s including generation and 3–4 GiB peak anonymous. Use four CPUs, 6 GiB and zero VRAM through cpujob. Reuse identical requests across arms and archived incumbents where bound.

### 2026-11-25 · K1 results

CPU 26159 used 1,508 fresh viable formula requests over the signed incumbent archive. At a common K25 candidate budget, guard and right agree after the independent MSG lane. Right and perm each reconstruct the same z_np identity already present in the MSG direct lane. Across both panels, no beam supplies a truth outside the combined direct catalogue lanes.

| Blind arm | z_np exact (204) | z_other exact (534) |
| --- | ---: | ---: |
| Guard with variants | 3 | 1 |
| Right with variants | 4 | 1 |
| Guard with variants and MSG | 22 | 3 |
| Right with variants and MSG | 22 | 3 |
| MSG only, at most 25 structures | 20 | 2 |

The guard plus MSG deltas are +9.31 points z_np [5.10, 14.14] and +0.37 z_other [0.00, 0.99] by signed scaffold-family bootstrap. One of the 20 MSG keys lies below the shared eight-slot direct cap in a crowded bag with 13 MSG nominees and one variant. The independent historical scope still reproduces 18→38/204. The historical baseline reached 18 truths under a different formula protocol. These counts measure exact candidate availability.

The run used 355.45 scoped nomination CPU-s, 38.57 CPU-s in beam workers, and 361.87 whole-job CPU-s with 102.82 wall s. Anonymous peak was 3.00 GiB and charged memory 5.40 GiB. Initial direct nomination populated missing cached metric keys. [Nomination tape](../../data/tmp/c3_formula_rank_20261125/structures/nomination.json) · [Fixed-budget read](../../data/tmp/c3_formula_rank_20261125/structure-read/read.json)

## 2026-11-25 · Reserved-incumbent K5 reach

The K1 read found no exact keys generated outside the two direct lanes. The right-spectrum and foreign arms generated the same z_np hit already available from MassSpecGym. Test the [reserved-incumbent formula rank](2026-11-25_c3-iterate_formula-loss-graph.md) as the sole K5 generation arm against the signed guarded K1 archive. Its ordering retains the incumbent where it belongs to the native menu and fills remaining formula slots by fragment loss score. Split 20 offered founder attempts and 25 offered draws across each bag's available formula slots, distributing remainders by formula order. Use the same input founders, physical scans and exact-key veto. Count strict generated-only reach, key union with the same signed variant and MassSpecGym direct lanes, formula reach and generated output volume. Keep the paired spectrum control in the formula-rank read and the original K1 structure read. Predict zero to three additional exact generated keys outside direct lanes across both clean-z panels.

Replay the sealed K1 10 ppm direct nominees after checking their exact query roster, measured neutral masses, source inputs and original nomination bindings. The primary issue policy still reserves at most eight direct slots within a total of 25. Report retrospective nine- and ten-slot sensitivities using the same sealed draws and direct rows. The latter can admit a ninth MSG candidate after one variant. Count exact gains and losses plus displaced generated slots. This is a capacity diagnostic on the held panel.

The minimum work is one bounded generation per previously unseen formula and quota pair, a direct tape receipt check and the late exact-key joins. A right-only K5 replay on the first rank tape would inspect about 3,653 fresh formula requests and 14,659 founder attempts. Expect a similar workload from reserved K5. Reference K1 spent 38.57 CPU-s in its beam workers and 355.45 CPU-s over all nomination stages, with the direct-source key generation dominating. Forecast a floor of 25–45 CPU-s and 45–160 CPU-s total after replay reuse, 2.5–3.2 GiB anonymous peak and 6 GiB admission with four CPUs and zero VRAM through cpujob.

### 2026-11-25 · K5 results

CPU 26168 evaluated 3,653 fresh requests and reused the 700 guarded formula requests and signed direct candidates. The K5 policy offered the true formula on 159/204 z_np and 406/534 z_other, up from 105 and 234 under the guarded K1 control. Neither K5 nor guard found an exact beam truth on either panel. The 25-structure budget with eight direct slots therefore yields the same 22/204 and 3/534 exact candidates with MSG, and 3/204 and 1/534 with drawing variants alone. The K5 policy issued fewer generated structures, averaging 4.44 and 4.46 per bag, compared with 15.07 and 15.00 from the guard without MSG. The split policy tests fixed offered budget, with a large difference in realized draw volume.

The nine-slot sensitivity changes no exact counts. Allowing ten direct slots inside the same K25 budget recovers the final z_np MSG hit, reaching 23/204 with zero losses in both policies. z_other stays at 3/534. On z_np this displaces 16 guard generated slots and zero K5 generated slots across all 204 bags.

Nomination used 320.41 CPU-s, of which 319.09 came from beam workers. The whole job used 327.86 CPU-s and 95.85 wall s, with 3.11 GiB peak anonymous memory. The reused direct tape kept CPU off the source key computation. The multi-formula beam cost exceeded the prediction despite fewer founder attempts per formula. The K5 protocol cannot distinguish an inadequate local proposal set from loss of yield under its per-formula quotas. It establishes no exact benefit for this fixed-budget policy. [K5 nomination](../../data/tmp/c3_formula_rank_20261125/loss/structures/nomination.json) · [K5 exact read](../../data/tmp/c3_formula_rank_20261125/loss/structure-read/read.json)
