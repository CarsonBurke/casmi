---
date: 2026-11-11
line: legacy
arm: fragment-kinetics-falsifiers-e1-and-e2
status: legacy
result: E1 complementary pairs decide s0-lost np/pub pairs W/decided .746 (bar .60) but energy edges carry nothing; E2 scalar energy cosine .839 pooled (kill under .70); energy genealogy dropped
topics: forward-model, e180
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10779 at b2b89c7b
---
### Fragment-kinetics falsifiers E1 and E2 (2026-11-11; agent architect-wild; CPU; `data/tmp/kinetics_20261111/`, predictions in `predictions.md`)

Design: `docs/history/fragment-kinetics-design-2026-11-11.md`.
E1 genealogy oracle. Peaks annotated by subformula (max(10 ppm, .003 Da)); constraints are energy-ordered
parent->daughter edges (single-CE spectra at >= 2 energies) and complementary pairs (heavy formulas summing to
M, up to 4 waters); a candidate satisfies them through <= 3-cut fragment masks. Queries with any constraint:
e180 .917, np .804, pub .635 (energy edges alone .61 / .31 / .11). s0 near-lost np/pub pairs (257), constraints
with every peak formable in both: W 53 / L 18 / T 85, W/decided .746 (pre-registered pass >= .60; W/all .206).
Energy edges: truth .996 vs rival .995 satisfied, 1 pair decided: no information. Complementary pairs carry
all of it (truth .745 vs rival .639). s0-won np/pub .614; e180 independent near rivals .787 (decided .106).
Post-hoc control (added after reading): observed bipartitions .656 vs unobserved-but-formable .514 (e180 .825
vs .460): spectral, not a structure prior. Net (W-L)/pairs .14. Predicted kill (.45-.58): missed.
Not tested: whether fwd_readout (which pools complement states per cut) already uses it.
E2 scalar energy. 2,849 molecule-adduct groups in pluskal (Orbitrap) and Enveda-180 (timsTOF); best cosine
against Orbitrap single energies and adjacent mixtures: [M+H]+ 20/40/60 eV .908/.857/.768, [M-H]-
.914/.839/.777, pooled .839 (kill < .70); monotone for .997 of molecules; log o* ~ a_e + .7 log mass;
class-median spread <= .054 (kill > .34); residual IQR .11-.25. 60 eV censored at the Orbitrap top (~39 eV) for
.94 / .83 of spectra. Best match (.86 at 40 eV) below same-instrument replicates (.96): a scalar temperature
explains much of the cross-instrument difference, not all; overlap molecules mostly aromatic drug-like.
Design consequence: energy genealogy dropped; complementary-pair consistency kept pending a test on
fwd_readout's losing pairs; energy as temperature kept with a mass term, a residual instrument channel and
dropout on it.

