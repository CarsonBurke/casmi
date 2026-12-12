---
date: 2026-12-12
line: discovery
arm: observed-orbit
status: completed
result: "39598/99. Resolved vs repeat .71908 vs .71921 prospective (−.00012 simultaneous [−.00406,.00381]), .47996 vs .48724 historical (−.00728 [−.01826,.00371]). Heavy formula NLL 1.832→2.194, or .866 after marginalizing activation."
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct, training-recipe
code: scripts/discovery/observed_event_direct.py, scripts/discovery/observed_orbit_grade.py
scratch: data/tmp/discovery_observed_event_20261212/path_orbit_issue/
---

## 2026-12-12 · Does a correction for repeated products recover heavy formulas?

Records search for path-orbit found [the experiment](2026-12-12_discovery_path-orbit.md), [count release](2026-12-12_discovery_path-multiplicity.md), [activation correction](2026-12-12_discovery_path-opportunity.md) and [prior reader](2026-12-12_discovery_observed-withheld.md). Many distinct fragmentation paths can produce the same neutral inventory. Charging all equally could spuriously punish a drawing on absent observations and reward it on present products. Neither the count of paths nor the count of distinct products is guaranteed to reflect a physical opportunity. Use the learned exponents and separately fitted mark channels.

Before opening any raw labels, reproduce the repeat arm exactly on full and products for history and prospective from the 39293 parent and 39322 prices. Use f115f33015c573358074b48383d6f3ff3e4a08a194d0222068ad600c5f7b830e for resolved, fixed square-root, pure exponent, public-offset fit, the mixed five-node latent evaluation and erased counts. Keep all candidates, offsets, family uncertainty and miss treatment from 39498/99. Training retains the original fixed 38515 support for the comparison. Primary products resolved minus repeat on 1,438 prospective and 845 historical (.85 member .15 masked). Each population uses 8,192 clustered draws and simultaneous intervals on 39 standard comparisons plus every remaining root, exponent, mixed and public vs repeat on both policies, 47 contrasts. Decompose retained-answer NLL into formula and structure. Also measure duplicate burden as one minus distinct products divided by all physical paths per drawing, before weighting by rate. Diagnose truth minus the top wrong drawing under repeat and separately the top wrong formula. Keep a descriptive ±.10 band in each comparison. Inspect heavy550_notwin, natural products and source controls. No panel tuning.

Forecast resolved .724 vs .71921 prospective and .495 vs .48724 weighted historical, heavy .513 vs .490 and formula NLL 1.6 vs 1.832 nats. Expect larger improvement where the answer has more repeated inventory than its strongest competitor. A learned power near zero or opposing effects on absent and observed ions could leave no discernible ranking effect. Mixed should prevent the strongest adverse cross-formula shifts, especially if a single exposure variable explains charged-ion losses.

Use [39484](2026-12-12_discovery_observed-withheld.md) as workload profile. GPU mlq priority 2 2 CPUs 4 GiB host 5 GiB device 35s cap. Forecast 18–24s .006 CPU-h, 3.3 GiB RSS, 2.5 anonymous and 3.1 device vs measured 18.15 CPU-s 3.09 GiB RSS 2.23 anonymous 2.64 device, plus one compressed count table per raw support. CPU fixtures 2 CPUs 3 GiB 32s .002 CPU-h .7 anonymous vs imports .45. Grade 2 CPUs 5 GiB 46s each .006 CPU-h 3.2 GiB RSS and 1.65 anonymous vs 39498/99 13.63–14.85 CPU-s 3.03 GiB RSS 1.4 anonymous. Read the same signed count archive and compute route-weighted redundancy once per drawing in blocks.

### 2026-12-12 · Issued opportunities

39577 [signed effects](../../data/tmp/discovery_observed_event_20261212/path_orbit_issue/issue/receipt.json) 8e9b087524d6c61176fda2a155cd0554bed70d2cc560f9441cca393ab00f5671. All four supports issued under the same geometry. Warm cases took 1.03/.99/1.11s vs 3.28s cold, 13.75 CPU-s 3.20 GiB RSS and 2.18 anonymous, .913 device allocated / 1.742 reserved. Across all shared assignments and arms under different batching, maximum deviation .0000115 with RMS ≤4.62e−8. 39592 four tests passed covering exact redundant path counts, empty blocks, distinct first wrong rivals, 47 simultaneous comparisons and development-only access. Open the two endpoints under the planned CPU caps.

### 2026-12-12 · The activation variable carries the transferable formula evidence in this comparison

[39598 prospective](../../data/tmp/discovery_observed_event_20261212/path_orbit_issue/prospective_grade.json) c1034db0 and [39599 historical](../../data/tmp/discovery_observed_event_20261212/path_orbit_issue/history_grade.json) 948688fd. Exact repeat effect and grade, paired and hazard credits, all exposures verified. 15.31/17.47 CPU-s ≤2.99 GiB RSS ≤1.40 anonymous. 17,394,867 bytes retained.

|Policy|Repeat|Root|Exponent|Resolved|Public|Mixed|Erased|
|---|---:|---:|---:|---:|---:|---:|---:|
|Prospective full|.71507|.71678|.71609|.71407|.71215|.71728|.71542|
|Prospective products|.71921|.72005|.72024|.71908|.71681|.72182|.71994|
|Historical full|.48643|.48727|.48017|.48044|.48170|.48707|.47708|
|Historical products|.48724|.48500|.48266|.47996|.47927|.48855|.47590|
|Heavy550 products|.48976|.51904|.49799|.48032|.48770|.53633|.45609|

Under products the forecast improvement of resolved over repeat did not appear. Versus erasing the same fitted count features, resolved −.00085 [−.00468,.00297] and +.00406 [−.00501,.01313]. Versus mixed under its own weights −.00273 [−.01007,.00461] and −.00858 [−.02763,.01046]. Mixed vs repeat +.00261 [−.00531,.01053] and +.00131 [−.01815,.02076]. No resolved panel-wide ranking advantage. Full resolved vs repeat −.00099 [−.00551,.00352] and −.00599 [−.01929,.00730].

On 1,233 retained prospective answers, formula NLL repeat .1454 → resolved .1488 → mixed .0943, structure .8161 → .8118 → .8127. On 519 historical retained, formula .6995 → .7774 → .4298 and structure 1.8548 → 1.8599 → 1.7155. On the 70 retained heavy, formula 1.832 → 2.194 → .866 while the exponent-only fit reached 1.988, square root fixed 1.398 and erased counts 2.556. Mixed also improved heavy structure loss to 1.639 vs 1.894 repeat. It gained five top decisions and lost two, four and one of those across formulas. Seven heavy formula rescues larger than five nats, no losses that large. The other strata differ. Among historical C2 natural products .49701 → .48725 → .49951, np250 .63277 → .62426 → .62594, prospective Enveda NP .66123 → .65342 → .65171 and Enveda-180 .81469 → .81564 → .81430.

Most answers and their strongest rivals have similar fractions of physically repeated routes. Among the 89 prospective answers with ≥.10 additional fraction, RR .71785 → .71527 → .73310. For 82 with lower fraction .70701 → .70162 → .74299. Historical 43 higher .61162 → .61053 → .61636 and 40 lower .51713 → .50380 → .53048. Restricting the competitor to a different formula, mixed lowered historical formula loss most in the 68 lower group (1.3535 → .6297), less in the 110 higher (.5164 → .4320). There is little support for my directional hypothesis in these exposed slices. Unit-rate redundancy may be a poor proxy for missed opportunity after weighting by actual rates. The improvement of mixed in NLL without a clear RR transfer calls for learning activation and formula odds on real competing inventories, with both overconfidence and first-place changes measured.
