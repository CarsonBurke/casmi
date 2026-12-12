---
date: 2026-12-12
line: discovery
arm: cleavage-dynamics
status: running
result: unknown
topics: inverse, training-recipe, dev-panels
code: scripts/discovery/cleavage_dynamics_audit.py
---

## 2026-12-12 · Is a four-pass fit reaching the capacity of its chemistry?

Records searches for 40077, 39948, 40176, 39845, NorMuon, ANVIL and weight displacement located [the five factor variants](2026-12-12_discovery_conditional-cleavage.md), [the acquisition controls](2026-12-12_discovery_scan-marks.md), [joint geometry](2026-12-12_discovery_cooperative-cleavage.md), [the blind menus](2026-12-12_discovery_cross-formula.md) and [inverse optimizer results](2026-10-02_legacy_inverse-optimiser-and-schedule.md). [Forward cascade](2026-11-27_codex-fwd-cascade_v4-cascade-normuon.md) changed architecture, schedule and optimizer simultaneously. Those gains cannot identify any one mechanism. The local modded-nanogpt checkout 4ea6b93 uses orthogonalized matrix velocities with lane equalization, short and long momentum, separate Adam updates and a plateau before cooldown. No record located measuring the singular spectrum of learned displacement in these small physical readers.

In the signed 40077 report, factor FIT NLL falls 1.11363 → .94134 → .89141 → .86785. First among reached answers rises .65572 → .69582 → .70840 → .71366. The 39963 quality arm follows 1.15456 → .97056 → .91697 → .89417. In 39948 and 40176 the 96-step profiles take 48 steps from each of two passes. Their second windows jump to the scheduled rate at step 555. Use these as timings only. The original .999 variance accumulator halves its initial weight in 693 updates, longer than an entire 554-batch pass. The .0025 schedule with 4% warmup, cosine tail and .1 floor spends almost half its step-size integral by 1.2 passes.

Before any optimization change, read the authorized FIT checkpoint, reproduce initialization and remove decoupled decay from each matrix displacement. Test whether half or more of hidden projections spend >65% of squared displacement on one direction. Predict stronger concentration in transition and reliability than the first shared cleavage projection. These are cumulative displacements. They cannot identify the covariance of noise or the rank of individual gradients. Contrast their geometry with what an isotropic matrix update would encourage. CPU only via cpujob one CPU 3 GiB 24s, forecast 2–6 CPU-s (.0017 CPU-h), 1.1 GiB RSS and .6 GiB anonymous, floor 1.5 CPU-s and .45 GiB imports and lineage checks. No model forward, external data or reserve.

### 2026-12-12 · 40228 and matched interventions

[The audit](../../scripts/discovery/cleavage_dynamics_audit.py) verified the 40077 lineage and measured 3.540 CPU-s, .931 GiB peak RSS and .476 GiB sampled anonymous. The four visits spend 40.68%, 34.20%, 18.35%, 6.77% of total rate 3.03604. Decoupled weight retention .926906. Only five of 15 hidden matrices exceeded 65% in their leading direction. These include exposure 89.1%, product 85.6%, first context encoder 84.0%, repeat 76.0% and mark 75.8%. Transition 59.6%, shared root 26.0%. First four directions account for 97.9% of product, 98.2% of mark and 67.5% of root. A scalar reliability response can legitimately need few directions. Pressure on the geometry of product and mark pathways is the more specific test.

Further search found [38682](2026-12-12_discovery_trajectory.md), an earlier paired-momentum polar intervention on the large retrieval network. Training loss improved but supplied RR fell .03338, and input-power-weighted linear participation collapsed. Do not extrapolate raw update scales or trade training geometry for the transfer criterion. Here every treatment uses the 12,912-parameter factor network, exact original initialization, signed 39845 blind nominations, 70,902 owners and the same four permutations, 65,960 reached each pass, 2,216 AdamW updates. Keep the original loss and catalogue offsets. The archived signed 40077 factor is a separate fixed control, reissued unchanged. No combination. No protected roles.

| Standalone model | Change from preceding treatment | Forecast final pass NLL | Products RR 1,438 / 845 | Supplied joint RR |
|---|---|---:|---:|---:|
| factor | 40077 fixed | .86785 | .73053 / .51193 | .78430 |
| recent | Variance decay .999 → .98, half-life 34 steps | .858 | .733 / .515 | .786 |
| sustain | Hold .0025 through pass three after original 4% warmup, cosine to .00025 in pass four | .829 | .739 / .521 | .790 |
| angular | [Bisect Adam and polar directions](../ideas/angular-adam.md) on chemical matrices | .817 | .742 / .525 | .793 |

Use the same fused AdamW and device LR in all arms. Reconstruct the adaptive component as new weights minus the decayed starting weights. Keep this norm exactly up to roundoff. Rotate hidden chemical maps in their functional coordinates. Stack both sides of each root side by side. Treat the additive product and mark projections as one map on concatenated inputs, likewise the first observation and context. Exclude the reliability scalar network, vectors and heads from rotation. Use the repository Polar Express implementation in BF16 on one zero-padded bank. Record diagnostic gradient, direction and cumulative displacement concentration on matched batches. Compare the rate integral and wall cost explicitly. The aim is better predictive performance per GPU work, never selection by a lower FIT loss.

Primary angular vs frozen factor. Adjacent contrasts identify memory, sustained learning and geometry. Family intervals on raw products, original full offers, and the supplied 18,038 and historical menus under both offset policies. These are reused development populations. The prospective products RR contrast is primary. Check erasure of data and scoring differences with the fixed comparator. A gain in FIT with no change in those measurements is evidence for a transfer or data problem even if the update becomes more isotropic.

Before compute. CPU fixtures and physical plan via cpujob 1–2 CPUs, 3 GiB 29s each, predicted .004 CPU-h combined and 1.1 GiB peak RSS, .65 GiB anonymous, floor 1.5 CPU-s/.45 GiB per import. Real FIT profile subject to lead approval. Four contiguous 96-step traces including control, no weight publication. Forecast 16–24 GPU-s, .006 CPU-h and 2.9 GiB RSS, 1.85 GiB anonymous, 19 GiB device reserved vs 40067's 10.43s load + 1.8s replay and 17.27 GiB allocated. Allow 4G host, 21GiB device, 40s for cold staging. Forecast 47–60 GPU-s and .017 CPU-h for three complete fits on one staged table vs ~31s measured base replay plus 12s loading and controller, 2.6 GiB anon vs 2.32 GiB. Review actual profile before any full fit. Two independent issuances ~10–16 GPU-s each vs 10–11s in 40093/40002, ~2.3 GiB host anon and 8 GiB reserved. CPU grades each ~5–14 CPU-s, .004 CPU-h and 2.1 GiB RSS vs .6 GiB and 2s for signed inputs and imports. No existing signed code edits.

### 2026-12-12 · Preflight 40286, 40292, 40296

Five [unit fixtures](../../tests/test_discovery_cleavage_dynamics.py) passed in 4.62 pytest seconds, .55 GiB sampled anonymous. [Plan](../../scripts/discovery/cleavage_dynamics_fit.py) d2244c7e, source 5e7553c9, .45 GiB anonymous. Contiguous profile on the real stream, four arms by 96 steps. Warm 48-step windows .22096/.22103/.22110/.22681s. [Angular](../../src/casmi/inverse/cleavage_dynamics.py) costs 2.58% extra vs sustain. On step 96 the product+mark gradient's leading singular direction has .9883/.9904 of energy under sustain/angular, but their adaptive steps have .9015/.5064. Angular step norm .03685627 vs pre-rotation .03685627. Root step concentration .4729/.2667. Second-window NLL 1.34813/1.35504/1.35505/1.37495 for control/recent/sustain/angular. Early angular progress trails prediction. No rate retuning or selection from the profile.

Authenticated load 9.599s, total worker 12.525s, 20.61 scope CPU-s, 1.724 GiB sampled anonymous, 17.163/18.605 GiB device allocated/reserved. Measured 30.88s useful replay for three fits plus loading, capture, reporting and physical controller. Forecast 46–53 GPU-s and .018 CPU-h, 2.45 GiB anonymous and 3 GiB RSS (mapped sites), 19 GiB reserved. Full admission 4 CPUs, 4G host, 21 GiB device, 79s limit for cold staging and sharing, subject to lead authorization.
