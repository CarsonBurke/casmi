---
idea: edit-not-write
title: Edit, don't write
status: open
since: 2026-11-09
pitch: seeds from retrieval and networks; the model marks what is wrong, hides it, and decodes under exact valence and formula; the judge scores; repeat
topics: generation, editsearch-guided
---

# Edit, don't write

## Claim

**Edit, don't write.** Seeds from retrieval and from network neighbours (7); the model marks what is
wrong, hides it, and decodes under exact valence and formula constraints; the judge scores; repeat.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-28: Project guarded exact witnesses beyond V5 and MSG

Of 131 routed residuals, 41 have an older one- or two-edit witness at
per-source parent K8 after removing old direct exact reach. The K1 and
K2 counts are 25 and 30. All 28 one-edit witnesses are formula neutral,
while 19 of the 41 retain the parent key on the current V5 K48 shelf.
Historical exact-formula conditioning and downstream action ranking
still limit the result.

Failure locus: none for conditional supply

[Residual edit witnesses](../experiments/2026-11-28_ideate-reach_residual-edit-witnesses.md)

### 2026-11-28: Read contrastive fusion on the corrected archived edit menus

The complete six-menu K64 union adds five exact keys beyond V5/MSG for
204 z_np queries. Subtracting the foreign-spectrum reciprocal rank
retains three at K64, the reversed control two, and the real-only
issuer four. Perfect ranking on all five caps the observed projection
at +.0049–.0066 for the hidden weight. This result applies to the
frozen emitted product menus and the older formula and custody scope.

Failure locus: inputs and objective

[Residual edit portfolio](../experiments/2026-11-28_ideate-reach_edit-portfolio-residual.md)

### 2026-11-28: Compare measured exclusive ions before and after exact switches

Among 28 verified one-switch residuals, 14 have paired protonated scans
and 10 qualify after reading cached graph fragments. Right-spectrum
accuracy exceeds foreign by +.025 [−.175,+.275] against the parent.
Only four same-parent siblings are comparable. This selection assay
leaves the different-carrier and arbitrary sibling mechanisms unmeasured.

Failure locus: inputs

[Switch-exclusive ions](../experiments/2026-11-28_ideate-reach_switch-exclusive-ions.md)

### 2026-12-04: Track H `IsoRefine v1.1` (same-formula isomer-swap supervised refiner + `Atom-pLDDT` wrong-atom maps)

Warm-started from `SpecGen v4` with a zero-initialized per-token + header `AtomErrorAdapter` (`+0.25M` params) conditioning formula-constrained SMILES decoding (`GuidedDecodeWorkspace`) on Top-4 same-formula DB isomer seeds and MCS (train) / `Atom-pLDDT` (test) wrong-atom maps, pretrained on `2.44M` distilled `Forward-v5` COCONUT+LOTUS `timsTOF` same-formula isomer pairs (`label_smoothing=0.0`). Strictly blind at `<= 32` unique `metric_key` proposals (`0` seed repeats, `0.48–0.87 min / 400q` on `2xT4`, `0` FP16 NaNs): `IsoRefine-v1.1-DistillOnly` reached `3/28` on 1-edit `z_np` (vs `0/28` raw `Atom-pLDDT` 2-switches), `11/204` on `z_np` (`1/96` heavy `>=500 Da`, `+4` new beyond `SpecGen v4`, union `14/204`), `78/97` on `W1 C3/np` (1-edit `69/79 = 87.3%` vs `24/83` raw 2-switch), and `208/250` on masked `enveda-np-examples` (`+10.6%` rel vs `SpecGen v4` `188/250`; zero-taut `198/237` `+10.0%` rel; union `217/250 = 86.8%`). `IsoRefine-v1.1-Distill+Real` without error maps reached `81/97` on `W1 C3/np` (`+12.5%` rel; zero-taut `80/96` `+12.7%`; 1-edit `72/79 = 91.1%`; union `85/97 = 87.6%`). Shuffling spectra collapsed hits (`z_np` `6 -> 0/204`, `W1` `81 -> 30/97`, `npex` `205 -> 86/250`), confirming genuine spectrum-guided repair. `Atom-pLDDT` error-map conditioning helped on hard 41-atom `z_np` (`6 vs 4`, `1 vs 0` heavy `>=500 Da`), whereas `no_errmap` was stronger on medium ~23-atom `W1 C3/np` (`81 vs 78`) and `npex` (`205 vs 196`), indicating the adapter needs longer co-training / error-map noise calibration.

Failure locus: none for same-formula supervised isomer refinement (GO); `AtomErrorAdapter` under-trained on medium NPs (`no_errmap` beat `+Atom-pLDDT` on `W1`/`npex`)

[AF-style flipped self-distillation and IsoRefine v1](../experiments/2026-12-03_distill_fwd5-coconut-and-isorefine-v1.md)
