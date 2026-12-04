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
