---
idea: parts-not-wholes
title: Parts, not wholes
status: open
since: 2026-11-10
pitch: separate posteriors over scaffold, substituents and attachment, each with its own evidence, multiplied only at the end
topics: architecture, generation
---

# Parts, not wholes

## Claim

**Parts, not wholes** (frame break: a candidate is a whole molecule). Posterior over scaffold, substituents
and attachment separately, each with its own evidence (scaffold from references, substituents from the
formula difference and neutral losses, attachment from which peaks shift), multiplied only at the end.
The whole-molecule judge then only has to order the few assemblies that survive.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-12-03: CPU two-lane modular NP & conjugate assembler (Lane 1 tailoring + Lane 2 complementary pieces)

Implemented `src/casmi/generate/modular_np.py` (<=32 unique `metric_key` proposals/query, strictly
V4-clean `1.94M` open donor/core store with `379,638` precomputed peak-CSR library donors, zero
NIST / zero `pc_sids` / strict truth-key exclusion). On genuinely DB-absent `z_np` (`204q`), blind
and oracle assembly both recover `3/204` (`1.5%`, `2` NEW beyond `SpecGen v4` including the first
blind `>= 500 Da` hit `qid=221811` at Rank-1 vs `0/96` `SpecGen v4`), stopping before GPU scoring
(`< 5` kill gate): forensic autopsy shows `165/204` (`80.9%`) lack 1–2-step cores or hydrolyzed
halves in the `1.94M` V4-clean store (`DB_NP` alone covers `4/204`), and among the `36` present L2
pairs only `3/36` have an anchor piece in sub-spectrum top-64 (`SpecEmbed-ANN v2` top-64 recalls
`0/12` L1 cores and `1/36` L2 pieces). By sharp contrast, on real `timsTOF` natural products
(masked-truth `enveda-np-examples`, `250q`), V4-clean modular reachability is `109/250` (`43.6%`,
`32/46 = 69.6%` at `>= 500 Da`), and blind CPU assembly recovers `48/250` (`19.2%` vs `49/250`
oracle) and `17/46` (`37.0%`) at `>= 500 Da` (including a `1,108.6 Da` saponin at Rank-3), plus
`17/97` (`17.5%`, `4/15` heavy, rescuing `1/15` hard `generated.parquet` miss Ochratoxin A) on
`W1 C3/np` at `393–416 ms/q` cold 1-CPU (`~0.65 min / 400q` on 4 CPUs). Next lever is a learned
conjugate-spectrum-to-donor retriever trained on synthetic hydrolysis pairs.

Failure locus: inputs

[Modular NP assembler](../experiments/2026-12-03_c3_modular-np-assembler.md)

### 2026-12-04: Audit-clean ModularNP v2 + Self-Supervised Conjugate-MS2 -> Free-Donor Retriever

Fixed all 8 Codex-Retainer (`394d22ad`) bugs in `src/casmi/generate/modular_np.py` (V4 embargo required before DB/hydrolysis indexing, canonical tautomer `metric_key` & hydrolysis-parent exclusion, `pos_K` polarity mapping, distinct-peak 2-piece support, lane-quota max-score preservation, thread-safe score buffers, deterministic hydrolysis cutoff, fail-fast missing assets; 12/12 `pytest`), re-measuring the strictly leak-free V4-clean blind `@32` baseline (`envnp_250` `33/250 = 13.2%`, `W1 C3/np` `12/97 = 12.4%`, `z_np` `3/204 = 1.5%`; masked-truth Kaggle-DB regime `46/250 = 18.4%`, `16/97 = 16.5%`, `3/204 = 1.5%`). Built a strictly V4-clean (`v4_overlap=0`) cross-modal `ConjugateDonorRetriever` (`src/casmi/generate/donor_retriever.py`, 8.18M PeakTransformer+ResMLP, 470,441 pairs from 171k real `library_open_v2` + 241k `distill_coconut_lotus_fwd5_v4clean` timsTOF spectra, step 12.5k EMA `best.pt`, `86.7%` real-val `R@64` on 255k gallery). Over the full `1.6M` donor index, Gate-1 recall jumped vs `SpecEmbed-v2` (`0/12` L1, `1/36` L2 on `z_np`) to `envnp_250` L1 `R@128 = 49.3%` (`v4clean`) / `54.5%` (`masked`), `FC@4 = 65.7%/69.3%`, L2 `any@128 = 87.5%`, `FC_N@4 = 89.6%/86.3%`, and `z_np` L2 `FC_N@4 = 16/36 (44.4% v4clean) / 20/41 (48.8% masked)`. End-to-end strictly blind `@32` assembly jumped `+48.5%` relative on `v4clean envnp_250` (`33 -> 49/250 = 19.6%`, heavy `13 -> 17/46 = 37.0%`), `+58.3%` relative on `v4clean W1 C3/np` (`12 -> 19/97 = 19.6%`, heavy `3 -> 4/15 = 26.7%`), `+37.0%` relative on `masked envnp_250` (`46 -> 63/250 = 25.2%`, heavy `17 -> 20/46 = 43.5%`), `+37.5%` relative on `masked W1 C3/np` (`16 -> 22/97 = 22.7%`, heavy `4 -> 5/15 = 33.3%`), and `masked z_np` `3 -> 4/204` (`k8: 1 -> 3`, heavy `0 -> 1/96`) at `1.046 GiB` peak VRAM and `0.55–0.93 min / 400q` serving (`gpu + asm`). Remaining gaps are OOD `z_np` donor coverage (`~80%` novel scaffolds absent from open NP catalogues) and global `R@128` transfer on OOD heavy oligopeptides/lipopeptides (`2–3/36–41`), plus unfinished cosine-annealed training beyond 12.5k steps.

Failure locus: inputs, training-signal

[Modular NP v2 clean + donor retriever](../experiments/2026-12-04_modular-np_v2-clean-and-donor-retriever.md)
