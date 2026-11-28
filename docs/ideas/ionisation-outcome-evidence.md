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
