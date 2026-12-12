---
date: 2026-12-12
line: discovery
arm: observed-physical-centers
status: running
result: unknown
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct, training-recipe
code: scripts/discovery/observed_matched_grade.py, scripts/discovery/observed_physical_centers_grade.py
scratch: data/tmp/discovery_observed_event_20261212/physical_centers_issue/
---

## 2026-12-12 · Do physically supervised shifts improve raw assignment at fixed resolution?

Searches for physical-centers and 40282 found [the detached location loss](2026-12-12_discovery_physical-centers.md), [the learned shift direction](2026-12-12_discovery_precision-mechanism.md) and [the earlier exposure result](2026-12-12_discovery_observed-precision-path.md). The earlier calibrated and conditioned fits were close in RR and retained NLL. The most promising cell in the prior development read was elevated positive predicted shift, where the fitted zeroing control degraded NLL by .00578 prospective and .02385 historical. That contrast disabled both center and scale. The new trial learns location from robust residuals with no ranking-loss gradient to the prediction of location, and allows separate frozen interventions on scale and location.

Use the model author's immutable raw observed_event_direct response after both full and products releases on the 1,438 prospective and 845 historical development queries. Verify calibrated, conditioned, chemistry, cross, repeat against 40244 before any outcomes. Also verify chemistry, cross and repeat against 40008, cross and repeat against 39862 and repeat against 39322 at every position, including padding. No held, protected or test roles. Keep all misses at zero, .85 members and .15 masked historical. Primary products physical vs width. Use all ten raw contrasts from physical_centers_issue plus unit_width vs zeroed, stationary vs zeroed and stationary vs width. Also compare products vs full for physical and width. Within each role, use 8,192 family draws and simultaneous bands over 28 RR contrasts, 39 retained NLL contrasts per policy (formula, structure given formula and total), and 52 products isomer contrasts (physical evidence and posterior over all and strongest symmetric alternatives). Inspect first choices, heavy, NP, low literature, multiple and single scans and source cells.

Reproduce 40282/83 no-shift, low and high cells exactly, split at the median positive RMS predicted_shift over corrected_support > 0. This is an estimate of signed alignment informed by repeat measurements. It is distinct from the new model's predicted centers. Reuse the censoring masks from the [40153](2026-12-12_discovery_observed-residual-clips.md) census. In the high cell on products register the same 39 simultaneous NLL family and a separate diagnostic for the frozen 2 × 2 decomposition on high, low and zero. Each physical, stationary, unit_width and zeroed intervention uses the same fitted weights. Average the displacement effect at learned and unit width, and the width effect at learned and zero displacement. Their sum must be the observed both-on vs both-off improvement. Interaction is how the location effect changes when width is learned. All other subgroup summaries descriptive.

The model author expects less than .002 RR movement vs calibrated on full, and a ≥.005 reduction in structure NLL vs width on high drift. I predict products physical .731/.509 vs width .730/.508, high-shift structure NLL −.004/−.010 vs width, and larger overall dependence on width than center. Coverage agreements limit the scope for shifts to separate isomers. An inaccurate fitted correction could still help by concentrating scores around the right retained structure.

Two CPU grades via cpujob, 2 CPUs 5 GiB 52s each, forecast .006 CPU-h per role, 3.2 GiB RSS and 1.6 anonymous vs measured 40282/83 at 17.24–17.88 CPU-s 2.99 RSS 1.41 anonymous with the same inputs, fewer contrasts and one additional cell interval family here. CPU fixtures 2 CPUs 3 GiB 33s .002 CPU-h .65 anonymous vs .48 imports. No GPU here. No new molecular processing.

### 2026-12-12 · Before opening

40372 had already written the signed fit and then hit its 64s guard at shutdown. [40402](2026-12-12_discovery_physical-centers.md) independently verified fit `718a9594a618c05fa3a1760dd8712f82ce8c6507c1fec29048285209bd56a1bc`, ancestry, weight digest, strict finite parameter loading and both complete four-pass reports. 40400 passed eight CPU fixtures, .57 GiB anonymous, covering each reference response, forbidden role, family order and the two-factor decomposition with unoffered targets. For the high-drift uncertainty read only the matching role's family array from the authenticated [existing outcome archive](../../data/tmp/discovery_rel_raw_completion_20261212/k2/grade.npz) after replay. Require its digest to agree with 40282/83 and the newly authenticated family order.

### 2026-12-12 · First attempt did not release a score

40407 timed out at 37s before the products pass for prospective was complete. The partial historical file has no signed response receipt. No outcomes opened. The model author owns raw reissue. Historical products took 7.92s worker and prospective full 8.72s, slower than 40244. Host peak 2.2 GiB anonymous, 1.65 GiB device reserved.
