---
date: 2026-12-12
line: discovery
arm: atom-transport
status: running
result: unknown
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
