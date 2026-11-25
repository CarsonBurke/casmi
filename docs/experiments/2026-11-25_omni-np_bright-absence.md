---
date: 2026-11-25
line: omni-np
arm: bright-absence
status: completed
result: Bright veto misses the +.010 gate against conserving score. NP500 −.00096, H1 −.00079, qualified W1 −.00040, z_np −.00007, and perm .09474.
topics: omni, forward-model, spectrum-density, eval-protocol, np-chemistry
---

## 2026-11-25 · Explicit false-positive evidence from bright absent ions

The [conserved intensity read](2026-11-25_omni-np_engine-a-conserved.md) adds a linear-intensity distribution term alongside the native square-root-weighted position likelihood. An outside bin preserves the total unmatched modeled mass, so a single bright false prediction can have the same penalty as the same mass divided among many weak ions. The [heavy fragment audit](2026-11-25_omni-np_heavy-fragment-support.md) found no useful extra exclusive support from its bounded palette. These experiments motivate testing concentration on existing native support.

**Prediction before running.** Retain the conserving score and add a separate veto for the maximum predicted detected ion share among valid native isotope-item identities with no retained mass-window edge. The fraction uses the same native detected normalizer and includes all existing ion rows. An item with multiple compatible peaks occupies one identity. Padded, invalid and empty-spectrum rows contribute zero. The threshold is .12 times the measured retained base peak in linear normalized intensity. On a raw spectrum truncated by the native cap, use the greater of that threshold and the faintest retained positive peak. Apply minus the negative log of one minus the nonnegative excess, clipping only within 1e−6 of probability one. Use coefficient 1.0 and preserve the .5 JSD coefficient. The intervention ranks abundance concentration conditional on surviving the native detector and matcher. Distinct unresolved ions can jointly form a stronger missing peak than the brightest individual ion.

Freeze all original V4 parameters and use the unchanged R, acquisitions, isotope hypotheses and candidate packs. Compare combined score to both V4 and the conserving score. Expect +.000 to +.015 on NP500/qualified W1 and a larger effect on near isomers with shared position support. An effect below the gate can reflect bad predicted abundances. Require +.010 over conserving score on at least one of NP500, H1 or qualified W1, no other deficit >.010, and NP500 perm ≤.11. Report z_np and the fixed V4 rival margins. The registered threshold and coefficients are independent of these held scores.

**Compute before running.** The bit mask is one int64 per existing native isotope row. One reduction over the existing logits finds the strongest absent prediction. The mask uses no second forward pass, matcher, persistent store or added weights. Verify concentrated versus diffuse absence, explicit censoring, legacy reads and signed export on CPU and duplicate/padded identities against the CUDA kernel. CPU verification and frozen preflight use 12–46 CPU-s (floor 7) and .8–1.8 GiB host (floor .55), cap 2.75 GiB, two slots, zero GPU and 130s. For the actual reads anticipate 115–260 useful GPU-s on NP500/H1 (floor 92) and 145–320 on qualified W1/z_np (floor 105), including the extra pass over detected logits. Existing V4 score peaks are 7.74–9.17 GiB device and 3.46–3.81 GiB anon. Forecast 9.2–10.2 / 7.9–9.1 GiB device (floors 8.8 / 7.4) and 3.6–4.7 / 3.8–4.9 GiB host (floors 2.4 / 2.6). Declare 6 / 6.25 GiB host and 10.5 / 9.5 GiB device, four slots and priority 2 with 480/530s leases. The first GPU lease includes the compact correctness fixture. CPU signed reduction estimates are 14–38 and 25–61 CPU-s (floors 7, 12) and 1.25–2.75 / 2.1–4.0 GiB host (floors .8 / 1.3), cap 4 / 5.25 GiB, with two or three slots and zero GPU.

### 2026-11-25 · Frozen export verified on CPU

CPU `26331` passed 43 tests, with seven skipped and 13 CUDA-only cases deselected, at .69 GiB peak anon in 15 wall-s. The fixed checkpoint carries the original 235 tensors, conserving coefficient .5 and bright-absence coefficient 1.0. [Checkpoint binding](../../runs/omni/omni-np/engine-a-bright/ema_15528.json)

CPU `26336` verified both signed table groups. GPU scoring jobs `26337` and `26338` use snapshot `8ed70f8f8b12`. The paired reducers `26339` and `26340` wait for both their bright and conserving arms. [Scoring jobs](../../data/tmp/omni_bright_20261125/held-jobs.json)

**Before testing the combined tree.** Run the touched kinetic, Omni, spectral score and matched readout tests together, with shared-price and bright options defaulting off for legacy fixtures. Use the existing native suite plus the new opt-in fixtures. Forecast 22–74 CPU-s (floor 16) and .85–2.0 GiB anon (floor .65), cap 3.25 GiB with two slots, zero GPU and 155s.

The combined CPU suite `26355` passed 111 tests, with seven skipped and 17 CUDA-only cases deselected, in a 24 s lease at .98 GiB anon. The CUDA identity-bit check passed in `26337` before held scoring.

The review traced native item identities, support, normalization and overflow checks. Censoring uses the raw peak count preserved in the registered full acquisitions. Synthetic degradation and acquisition augmentation currently record the post-degradation count. Those paths need an explicit separate cutoff before the veto can be applied to them. The current read uses only the original signed acquisitions.

**Before the normalization-gradient fixture.** Verify that competition in the shared native normalizer sends the opposite gradient to a matched rival ion when the unmatched signal is penalized. Forecast 3–8 CPU-s (floor 2), .55–.80 GiB anon (floor .45), 1.75 GiB cap, one slot, zero GPU and 55s.

CPU `26361` passed all seven CPU peak-mass tests, with the CUDA check deselected, at .46 GiB anon. The new fixture confirms normalized gradient flow increases relative mass on the matched ion under gradient descent.

### 2026-11-25 · NP500 and H1 held read

GPU `26337` finished the full three-table pass in 177 wall-s at 3.8 GiB anon and 9.4 GiB device. Whole-lease job busy was 52% including 84.0 s of new graph setup and the CUDA fixture. Its signed reducer `26339` gives NP500 .60661, −.00096 [−.00603,+.00354] versus conserving score and +.00345 [−.00296,+.00997] versus V4. The near-isomer cell at Tanimoto ≥.8 has 96 bags and −.00231 [−.01671,+.01329] versus conserving. H1 .17909 gives −.00079 [−.00240,+.00061] versus conserving, and H1 heavy/minor has −.00280 [−.00781,+.00190]. Permutation is .09474 and right/wrong median Spearman .13055. The frozen R tensors and list scores agree exactly. The native R-cell FP16 outputs differ by at most .02140 on NP500-right under the changed graph, with a .00040 R-only MRR change and unchanged null coverage. W1 and z_np are pending.

[NP500 and H1 bindings](../../data/tmp/omni_bright_20261125/nph1.json)

**Before extending the live W1/z_np lease.** GPU `26338` finished its first W1 table after 355 wall-s, with 119.7 s of cold concurrent graph setup and 229.2 s of reading. Startup and first-table read exceed the forecast while sharing the GPU with both writer scoring jobs. Reported loader wait is .002. The remaining 884/1,034 batch ratio projects approximately 196 further wall-s if the same contention holds. Extend this single attempt from 530 to 650 s to allow that continuation and avoid rescoring the completed table. The checkpoint, tables, resource caps and experimental gate are unchanged.

**Before isolating the original R arithmetic.** The frozen R weights agree, but maximum FP16 R-cell drift is .02140 on NP500 and .02679 on W1. Recombine each acknowledged LL export with exactly the archived V4 R on matched physical candidate keys. This post-read diagnostic checks whether the joint verdict depends on those floating-point differences. Expect absolute MRR shifts below .002 and an unchanged promotion verdict. Record the original combined score as the primary read. Forecast 14–44 CPU-s (floor 8), 1.6–3.1 GiB anon (floor 1.1), 4.5 GiB cap, two slots, zero GPU and 140s.

### 2026-11-25 · Bright-ion veto misses the joint gate

CPU `26340` gives copy-qualified W1 .33271 versus conserving .33311 and V4 .33224. The paired contrast versus conserving is −.00040 [−.00127,+.00050]. Clean z_np is .44745 versus .44752, −.00007 [−.00877,+.00978]. Likelihood-only W1 also falls from .30396 to .30208. On the fixed 2,196 qualified W1 truth/rival pairs, adverse LL margins decrease from 1,587 to 1,576. Adverse combined margins increase from 1,156 to 1,162. The frozen R heads and list values agree. Maximum per-cell FP16 drift is .02679 with no changed W1 score coverage. R-only qualified MRR moves −.00025.

NP500, H1 and W1 all miss the +.010 gate relative to conserving. Permutation remains within the .11 ceiling. The result constrains a fixed strongest-absent-ion penalty on V4's native abundances with the registered threshold and scale. It leaves open the effect of learning calibrated abundances with a censored intensity objective.

GPU `26338` finished in 515 wall-s, inside the original 530s allowance after concurrent schedules changed. It used 3.9 GiB anon and 8.1 GiB device, with whole-lease GPU busy 22%. The extended maximum was 650s. [W1 and z_np bindings](../../data/tmp/omni_bright_20261125/w1z.json)

CPU `26424` recombined the original V4 R with each exported LL in 9 wall-s at 1.38 GiB anon. The recombination leaves the conserving rank unchanged at the reported precision. Bright-minus-conserving gives −.00092 NP500, −.00081 H1 and −.00021 qualified W1. The original joint gate verdict is unchanged. [Exact-R analysis](../../data/tmp/omni_bright_20261125/exact-r.json) · [Builder](../../data/tmp/omni_bright_20261125/exact-r.py)
