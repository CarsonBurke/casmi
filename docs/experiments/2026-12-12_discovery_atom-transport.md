---
date: 2026-12-12
line: discovery
arm: atom-transport
status: completed
result: "41908/97/98/42001 held DB128 .79150 vs .80959, joint intact .62853, recovered .60723. E180 649 .92231 vs Council .92727 Δ−.00496 [−.01381,.00360]."
topics: architecture, neural-ranker, inverse, generation
code: src/casmi/inverse/ion_transport.py
scratch: data/tmp/discovery_atom_transport_20261212/
---

## 2026-12-12: atom-transport (discovery)

Search full width competition and conditional transport found no prior test on the combined bank. [41502](2026-12-12_discovery_atom-council.md) full 128-way .80959 on 4,008, E180 within-formula retained .92727 at .25 vs .91047. [41883](2026-12-12_discovery_guided-fit-contests.md) local H and guided competing together under K1 make a substantially tougher contest. [41704](2026-12-12_discovery_reaction-shift.md) supplied limited transfer evidence. [IsoFormer](2026-11-24_gemini_isoformer-stage1-axial-ab.md) compared across candidates over measured events and [V35](2026-12-11_v35_relation-mechanism.md) pooled shared-ion covariance. [S1-RoPE](2026-11-22_inverse2_s1-architecture-pair-pre-registration.md) proposed relative positions inside the spectrum encoder.
Ask how far a complete molecular model can get against the full, strongly selected alternatives. Use 128+8+8 slates with exact metric equivalence across sources. No catalogue priors, price, origin, or rank input. Include owners with unreachable answers via a learned outside score. Full FIT role, original internal validation families. Each intact owner plus recovered leading truth withdrawals, a sample of unrecovered withdrawals and a control deletion independent of the answer. Candidate-specific messages propagate on a directed graph of measured ions. Pair phase uses differences of m/z and complementary neutral losses, at four learned subspaces, with K1/K2 event activations, assignment partition and relative contrasts. Train on graph/spectral alignment, predicting true-ion distributions, choosing molecules and rejecting the slate. Missing structures receive zero RR. Claim only conditional comparisons on each actual schedule. Compare isolating each ion after deposition, eliminating relative phase at inference, and returning the score before the relational update. Controls are feature interventions, not separate fits.
Predict .82 retained intact RR, .43 recovered, .77 all intact, +.012 by message transport and +.004 by relative phase. Predict given E180 retained within-formula standalone ≥.895 and .25 with existing system ≥.930. Delta .25 on raw database slates +.010 prospective +.003 history, W1 −.001, H1 +.003, NP500 −.002. E180 all-700 and retained. Real exposure only, no reserve. 24 nominal passes, stop after four without improvement on validation joint NLL.
CPU fixtures mass translation, permutation, missing, masking and gradients. 3G 2 CPUs 38s .003 CPU-h 1.2 GiB RSS vs .55 imports. Profile and budget after registration of full input IDs.

41896 passed fixtures. Profile against 41899 bank and 41886 geometry. 96 batches after capture and ≥64 validation, 32 GPU-s .011 CPU-h 3.5 GiB RSS vs ~5 s load plus 96×10ms device minimum from 41502 scaled by width, ~2 GiB staging. 7G 2 CPUs 28 device 102s.

41906 corrected int32→int64 length assignment before fitting. 41907 profile passes. 24,597,322 parameters. 96 steps with cold captures 26.04 s, validation 89 rows .115 s, elapsed 32.40 s 32.70 CPU-s 2.95 GiB RSS 2.16 anon 14.09 GiB reserved. 11,112 batches/pass at L24/32/48/64/96 counts 6714/4098/280/15/5 medians 10.30/12.69/18.61/26.36/39.29 ms. Correction from independent review, controls sample one leading deletion but exclude the known truth. Counts in train 66563/8676/5731/7906 intact/recovered/unrecovered/control, held 4339/560/379/514. Only 7 of 331 previously missing held truths are recovered intact. NLL selects over this mixture. Repeated owners across roles can contribute contrastive false negatives if drawn together.
Launch 5G 2 CPUs 17 GiB device 3970s. Expected 3230 GPU-s .91 CPU-h 3.2 GiB RSS if full, vs 3048s device by weighted batch medians and ≥84s validation plus 6s input. Patience may truncate. Include measured cold capture margin, checkpoint I/O and sustained power under load.

### 2026-12-12 · Held assay design and costs

[41502](2026-12-12_discovery_atom-council.md) .80959 on validation families retained in the database. Reissue both signed checkpoints on identical DB128 offers for these 4,008 using full systematic view 0. Separately evaluate all 4,339 held intact joint lists, all 3,531 leading-truth withdrawals, controls and the exact validation mixture used for selection. Score the 560 recoveries separately. Unavailable answers contribute zero candidate RR, their NLL uses the outside option. Compare conditional candidate NLL only on retained targets. Calibrate joint rejection against actual unpaid rate using Brier, binary log loss and fixed bins. Frozen heads include graph, global, evidence before transport, no relative phase, isolated transport and zero K1/K2 support by clearing charge after encoding. Shared outside logit comparisons measure sensitivity including shifts in the score origin. Family-cluster SEs describe selected fits, no blind test or inference to unexposed data.

One focused CPU fixture file .002 CPU-h, 2 CPUs, 3G cap, ~1.1 GiB RSS and .7 GiB anonymous vs ~.5 GiB import floor. GPU command scripts.discovery.atom_transport_assay with fit receipt SHA, after model selection, 4G host 2 CPUs 12 GiB device 81s limit. Estimate .012 CPU-h, 34 GPU-s, 2.8 GiB RSS/1.9 GiB anonymous. Minimum 41886 geometry upload ~4.6s, 41907 validation ~1.3ms/owner including rare widths, 41502 DB128 validation ~1.5s. Share the 8,384 mixed-menu graph and spectrum encodings across controls and reuse the DB128 gather for both readers. Reserve extra room for new batch shapes, hashing and held scoring. Geometry alone peaks at 6.76 GiB reserved and .99 GiB anonymous.

### 2026-12-12 · Exposure protocol

Seal full history, prospective and W1 axes and layouts plus five incumbent-selected 15-way menus in a single forward pass per source and width. Grade only after receiving that pin. Preserve incumbent formula and origin masses on full additions. Compare 41502 E180 directly paired (production decisions conditional on original database menu), also report all 700. Short-menu challenges add the incumbent prior only to provisional contrast estimation, subtract its direct effect, report blind prediction without price too. Standard challenge slots independent/uniform/isolated now carry pre-transport/no relative phase/self-edges. Former three report fields retain the physical interventions at either width. Measure changed first outcomes. No deployment control selection from these grades.
Fixtures CPU 3G 2 CPUs 38s .003 CPU-h 1.2 GiB RSS vs .6 imports. Issue 5G 2 CPUs 10 GiB device 83s .011 CPU-h ~32 GPU-s ~3.3 GiB RSS vs 41557 + 41904 ~22 CPU-s less shared geometry and measurements plus extra graph layers and messages. Grade 6G 2 CPUs 106s .014 CPU-h ~3.0 GiB RSS vs 41905 ~11 CPU-s and complete comparisons with 8192 pooled draws and same choices as 41502. No additional structure extraction.

### 2026-12-12 · 41910 assay fixtures

Three tests passed in 4.03s, 6s queue runtime, .47 GB peak anonymous and 1.77 GB including page cache, 0 GPU-s. Covered padded high scores, outside classes, tied ranks, rank 25 cutoff, paired family errors, missing labels, fixed calibration bins and repeated-owner membership. The signed assay saves the joint and DB128 held scores separately with the role axis. Role 4 completes the withdrawals with 2,592 outside targets omitted from the stopping mixture. Each entry in `heads` is [estimate, family-cluster SE] with a null SE for one family. `joint_minus_*` is transport minus the named control, so negative NLL differences favor transport.

### 2026-12-12 · Shared throughput

41908 first seven passes 129–130s plus validation, then 159, 245, 235, 272s when sharing with 41933. Validation NLL still falling 1.6797→1.6636→1.6391. Allow 4310s elapsed if all 24 passes used, accounting for the shared slowdown for 41933 and subsequent short issuers beside the same device work. Keep all original selection rules.

### 2026-12-12 · Issued measurements

41908 stopped at 15, selected 11, 2572s. Held 41997 26.41 CPU-s 3.00 GiB RSS 6.48 device. The previous .77 intact target was missed. On 4008 matched targets, scoring the database alone .791504 vs 41502 .809593, paired −.01809 ±.00453 family SE. Restoring both generated sources on those same owners costs another .11206 ±.00397. This jointly changes the opposition and the messages computed by the network. Succeeding on deliberate withdrawals did not entail correct competition against generated offers with the database intact.

Held conditional on this schedule. Count, retained and RR by graph, global, joint, pre-update, no relative phase, isolated and zero cut support.

- control 514 470 0.07487 0.28176 0.63208 0.49016 0.62174 0.60741 0.25024
- intact 4339 4015 0.06685 0.26106 0.62853 0.46764 0.60759 0.59652 0.23281
- leading 3531 3531 0.07491 0.29321 0.68295 0.50077 0.66304 0.64910 0.26235
- matched 4008 4008 0.07218 0.28203 0.67945 0.50560 0.65659 0.64477 0.25145
- missing 331 7 0.00231 0.00716 0.01196 0.00797 0.01430 0.01221 0.00704
- natural 136 7 0.00562 0.01742 0.02911 0.01940 0.03480 0.02973 0.01714
- recovered 560 560 0.07087 0.29545 0.60723 0.45898 0.59146 0.59095 0.24532
- sampled_unpaid 379 0 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000
- scheduled 5792 5045 0.06357 0.24914 0.58566 0.43820 0.56753 0.55791 0.22033
- unpaid 2971 0 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000 0.00000
- withdrawals 3531 560 0.01124 0.04686 0.09630 0.07279 0.09380 0.09372 0.03891

42001 exposed E180 within-formula RR on 649 retained of 700. Standalone .87286 vs .91047 base and .88763 Council. At .25 .92231, +.01183 [.00344,.02044], simultaneous [−.00031,.02397]. Matched difference vs .92727 Council addition −.00496 [−.01381,.00360]. On all 700 .80927 standalone, .84414 base, .85511 at .25, .85971 Council at .25. Relative phase removal costs .02983 [.01708,.04265] standalone, yet pre-update .92453 when added at .25. Individual interventions could be off-distribution. No support for using the larger model in the incumbent.
Complete .25 history .57524 vs .57383, prospective .76996 vs .76289, W1 .77822 vs .78051. W1 generated only .78080, member only .77768. Prefix 15 controls in order graph, global, joint, pre-update, no relative phase and isolated.

**transport** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.003491 [-0.002248, +0.008595] 9/10 | -0.00146 +0.00025 +0.00349 +0.00327 -0.00008 -0.00204
- prospective +0.008126 [+0.003066, +0.013488] 14/30 | -0.00063 +0.00350 +0.00813 +0.00696 +0.00509 +0.00628
- w1 -0.006183 [-0.012591, -0.000329] 11/9 | -0.00067 -0.00282 -0.00618 -0.00217 -0.00534 -0.00789
- h1 -0.009751 [-0.025105, +0.004353] 2/1 | +0.00118 +0.00296 -0.00975 +0.00050 -0.00961 -0.01307
- np500 -0.013474 [-0.022242, -0.005575] 12/1 | -0.00063 -0.00439 -0.01347 -0.00603 -0.01443 -0.01826

fit 2559.15 CPU-s 2.84 GiB RSS 2.10 anon 14.19 device reserved.
issue 35.64 CPU-s 2.94 GiB RSS 2.08 anon 2.49 device reserved.
grade 14.06 CPU-s 2.54 GiB RSS 1.06 anon.

