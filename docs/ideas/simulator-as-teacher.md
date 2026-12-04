---
idea: simulator-as-teacher
title: The simulator as an infinite teacher
status: open
since: 2026-11-09
pitch: the forward model writes spectra for 91M structures: billions of isomer comparisons to pretrain the judge, then real spectra
topics: training-recipe, forward-model
---

# The simulator as an infinite teacher

## Claim

**The simulator as an infinite teacher**. fwd-v2 can write a spectrum for any of 91M structures. Train
the judge on simulated pairs at a scale real data cannot reach (billions of isomer comparisons), then
fine-tune on real spectra.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## First test

- Fails if: the judge learns the simulator's habits; test by real-spectrum rank of a simulated-only model, and by mixing a "real or simulated" input flag.

## Attempts

### 2026-11-12: notepad status tag (migrated)

The notepad marked it `[building: spectrum readout's second target, Revision 4]`. No result was recorded.

Failure locus: pending

### 2026-12-04: Track H AF-style flipped self-distillation (`406k` COCONUT+LOTUS `Forward-v5` `timsTOF` -> `IsoRefine v1.1`)

Simulated `2,436,564` dual-polarity `[M+H]+`/`[M-H]-` × `{20, 40, 60} eV` `timsTOF` Top-64 spectra across all `406,094` strictly V4+SpecGen-clean COCONUT+LOTUS NPs (`data/cache/distill_coconut_lotus_fwd5_v4clean/`, `0.8853 GiB`, `17.3 GPU-min` on frozen `Forward-v5-10xData-ZeroCE`, `0` NaNs, strictly monotonic `20 > 40 > 60 eV` precursor survival). This supplied `23,973` heavy `>88`-token NP isomer owners (`239.7x` real `wpack`'s `100`). Training `IsoRefine v1.1` (`label_smoothing=0.0`, `source=1` simulated flag) exclusively on these simulated spectra (`runs/isorefine/v11_distill_ls0/best.pt`, `250` steps, `3 min` GPU) transferred zero-shot to real experimental spectra and beat BOTH `SpecGen v4` and a matched `RealOnly` ablation on every blind panel simultaneously: `z_np` `11/204` (`3/28` 1-edit, `1/96` heavy `>=500 Da`, `+4` new beyond `v4`, union `14/204`) vs `10/204` (`v4`) and `7/204` (`RealOnly`); `W1 C3/np` `78/97` vs `72/97` (`v4`) and `75/97` (`RealOnly`); masked `enveda-np-examples` `208/250` (`+10.6%` rel; strictly zero-tautomer `198/237`, `+10.0%` rel) vs `188/250` (`180/237`) and `194/250` (`185/237`). Two failure modes were isolated: `label_smoothing=0.02` broke exact-H decoding (`valid_draw_rate` `0.77 -> 0.45`, fixed by `ls=0.0`), and sequential real-only fine-tuning on small-molecule `wpack` pulled `z_np`/`npex` back down (`11 -> 6`, `208 -> 196`) while lifting `W1 C3/np` `no_errmap` to `81/97` (`+12.5%` rel), pointing to joint distilled+real co-training next.

Failure locus: none for zero-shot simulated-to-real transfer; sequential real-only fine-tuning domain shift (`wpack` vs `timsTOF` NPs) and `label_smoothing>0` under formula-constrained decoding

[AF-style flipped self-distillation and IsoRefine v1](../experiments/2026-12-03_distill_fwd5-coconut-and-isorefine-v1.md)

### 2026-12-04: `IsoRefine v2` NP-aligned L2-SP anchored mixed-batch co-training (`runs/isorefine/v2_cotrain_ls0/best.pt`)

Diagnosed why naive mixed-batch co-training (`59/41` distill:real with `e180 2.5x`, `source=1` distill only) still pushed `z_np` NLL up (`32.08 -> 33.45`): `95.3%` of real V4-clean `wpack` owners are non-NP synthetic compounds (only `9,932/213,342 = 4.7%` in COCONUT/LOTUS), AND pretrained `SpecGen v4` has antipodal `source(0)` vs `source(1)` embeddings (`diff_norm=4.084`), causing `source=0` to steer away from simulated COCONUT+LOTUS NPs. Fixing all three (`78.5/21.5` distill:real, `8x` real COCONUT+LOTUS NP weighting, `50%` `source=0` mixing on distilled `timsTOF` rows) plus decoupled L2-SP anchoring toward `SpecGen v4` (`l2_sp=1.0`, `lr_dec/enc=5e-6`, `seed_drop=0.20`, `ls=0.0`, calibrated `Atom-pLDDT` noise `mu~U(0.25,0.90)`) dropped `z_np` NLL to `26.72–27.10` (vs `v1.1-DistillOnly` `29.68`) and lifted blind `@32` recall to `88/97` (`90.7%`, `14/15` heavy `>=500 Da`) on `W1 C3/np` (+10 over `v1.1-DistillOnly`, +16 over `SpecGen v4`, lifting end-to-end `SpecUni v29+pLDDT` `W1 C3/np` MRR from `0.000` DB / `0.2367` `v4` to `0.2693`) and `218/250` (`87.2%`, `206/237` zero-taut, `38/46` heavy) on `envnp_250` (+10 over `v1.1`, +30 over `v4`), with 3-way union (`v2 + Modular NP v2 + v4`) reaching `227/250` (`90.8%`, `40/46` heavy) and `89/97` (`91.8%`). On OOD `z_np`, `v2` added a new heavy `>=500 Da` hit (`264204`, `6/204` at `step=500`, `9/204` `no_errmap` at `step=1250`), while `v1.1-DistillOnly` kept higher standalone `z_np` (`11/204`, `227374`).

Failure locus: none for mixed NP-aligned simulated+real co-training (`W1` `90.7%`, `envnp` `87.2%`, `W1` MRR `+0.0326` over `v4`); residual standalone OOD `z_np` gap (`6–9/204` vs `v1.1` `11/204`) under SFT sharpening

[IsoRefine v2 mixed-batch co-training](../experiments/2026-12-04_distill_isorefine-v2-cotrain.md)
