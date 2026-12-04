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
