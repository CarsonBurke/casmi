---
idea: ionisation-outcome-evidence
title: The ionisation outcome as evidence
status: open
since: 2026-11-23
pitch: which polarities and adducts formed is evidence about the structure
topics: formula-adduct
---

# The ionisation outcome as evidence

## Claim

Whether an ion forms depends on the structure. [M-H]- forms on acidic sites (COOH, phenols, sulfates, imides),
[M+H]+ on basic sites, Na adducts and [2M+Na]+ dimers on polyols and chelating motifs, and formate adducts on
neutral glycosides. Enveda acquires both polarities (e180: 37% of 182,941 molecules both, 59% positive only, 4%
negative only; np-ex 52 / 41 / 7%). So the bag's ionisation outcome (which polarities and adducts formed) is
evidence about the structure that no component reads: the adduct is only a conditioning input.

At full strength it separates exactly the same-formula rivals the spectra leave tied: an acid against an ester or
lactone, a phenol against a methyl ether plus an alcohol. Those differ in where charge can sit, and so in which ions
form at all, even when their fragments coincide.

## First test

A structure model of each ionisation label, trained with every eval truth key excluded, scoring a candidate by the
log likelihood of the query's observed labels. Read the truth-against-rival AUC in the top 100 listed rows, and the
RR@25 of weight2 + lambda * pattern (lambda cross-fitted) on np and e180.

- Becomes a bag-model input and a ranker feature if: the np gain is >= +.01 with the CI above 0.
- Is redundant with the spectrum readers if: the AUC is above .55 but the fused gain is null.
- Fails if: the AUC is <= .53.

## Attempts

### 2026-11-23: F2 label model, withdrawn on red team before running

[Record](../experiments/2026-11-23_ideate_selection-and-ionisation-falsifiers.md). Predictions were registered:
has-negative AUC .82 on held-out e180 truths and .72 on np-ex, pattern AUC np .56, RR@25 np +.006. The red team
argued that the labels on this host are the acquisition, not the structure. Multimers never occur in the test data.
A missing adduct mostly reflects bag subsampling (test median 3 spectra, against e180's 6). Adduct rates are
protocol-specific (NH4+ 8% on np-ex against .4% on e180), so a structure model of the labels learns "is e180".

That is an argument about how a label model trained on e180 would transfer, not a measurement. Nothing was run. It
leaves open a model of ionisation propensity conditioned on the protocol cell, read as a likelihood ratio between
rivals rather than an absolute label rate.

Failure locus: review


### 2026-12-03: Full-coverage `IonizeBayes` (`v1-v4-full` & `v3-coupled`) pre-Arm2 live integration on `v11-Unify` and `v12-Unify`

[Record](../experiments/2026-12-03_physics_ionize-and-ppm-coherence.md). Scored 100% of active `v11`/`v12` Top-48/64 slates (`237k` unique molecules via `MolStore`, SwapGuard STRICT PASS) and injected clean channels (`ll_bpi_only`, `ll_pres_minor`, `ll_bpi_pres_minor`, and decoupled `v1_bpi + v3_pres_minor`) directly inside `Arm1WithinFormulaModel` (before `Arm2`) and `PurePhysicsModel`:
- Standalone AUC confirmed real orthogonal physics (`v1` W1 formate WF `.6260` / CF `.6524`, dual-pol `.5998/.6307`; `v3-coupled` CHO-rich `H1` `.6089/.6500`, `H1 formate` `.6670/.6878`, `NP500 has_neg` `.5874/.6312`, `NP500 dual_pol` `.5866/.6298`) and `58.8–68.8%` truth-vs-rank-1 win rates on `v12` multi-view misses.
- On legacy `v11-Unify` (`configs/v11_unify_bundle.json`), `Arm1` + `v3 ll_pres_minor` (`w=0.10`, chosen by `5/5` W1 OOF folds) delivered statistically significant paired lift (`W1 ALL OOF +.00089* [+.00013,+.00182]`, `HG/HL=4/0`, `W1 dual_pol +.00172*`, `W1 EnvNP +.00142`, `W1 formate +.00669`, `H1 +.00087`, `NP500 +.00154`, `SwapGuard .68358/.09680/rho=.1043 PASS`), and hybrid `v1_bpi + v3_pres` hit `NP500 +.00270` (`Neg +.00228`).
- On `v12-Unify` (`configs/v12_unify_bundle.json`), `_top25_neg_gap` + `wf_anchor_model` already eliminated `v11`'s `+6.0` head-clipping ties (`+0.01063` on `W1 formate`, `+0.00661` on `W1 dual_pol`, `+0.02352` on `H1`), and `5`-fold W1 OOF selected `w=0.00` across every channel/gating (`mg=0/1`, `PurePhysics`, 2-ch, `(1-g)` OOD gate). At `w=0.25 mg=1`, `v3_bpi_pres` still lifted zero-shot OOD `H1 +.00190 [-.00029,+.00487]` and `NP500 +.00220 [-.00024,+.00553]` (`HG/HL=2/0`, `SwapGuard .68355/.09695/.1184 PASS`) but dipped `W1 ALL -.00099`. Miss diagnosis showed `79–94%` of `v12` Top-8 misses share identical ionizable functional groups (`fg_diff = 0.06` on `W1 EnvNP dual_pol`, `0.10` on `W1 dual_pol`, `0.12` on `NP500 has_neg`), bounding post-hoc ionization re-ranking below 4-engine fragmentation consensus.

Failure locus: inputs (ionization inputs carry 0.21-0.44 bits and 79-94% of v12-Unify Top-8 misses share identical functional-group profiles; SwapGuard-clean and SIG+ on legacy v11-Unify only).
