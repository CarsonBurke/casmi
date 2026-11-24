---
date: 2026-11-21
line: omni-full
arm: anatomy-of-present-truth-failures-np-vs-enveda
status: legacy
result: pre-registration only: why present-truth failures under S2o-lm are harder on NP than Enveda (isomer count, spectra, inseparable rivals); predicts NP failures 15-35, rival Tanimoto .45-.75; read in the results record
topics: omni, np-chemistry, analogs
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 25668 at b2b89c7b
---
### 2026-11-21 · omni-full: anatomy of present-truth failures, NP vs Enveda, under S2o-lm · pre-registration

Regime: strict HELD_EXCLUDE, bench v3 dev, S2o-lm (+2q) out of fold. The lead asked: is NP hard because of more isomers, less informative spectra, or rivals the channels can't separate? Registered before any failure-level quantity is computed.

**Known going in (base rates, already reported).** S2o-lm's present-truth RR is np C1 .958, np C2 .891, e180 C2 .881 (e180 has no C1). Bench's clean inverse reads .51 on NP and .84 on Enveda, but the full stack does not make NP present-truth harder than Enveda. So the anatomy compares the stack's residual failures: few on NP, and many more on e180 C2 by count.

**Population.** C1 + C2 queries whose truth is among the rows. Failure: S2o-lm's RR < 1. Rivals: the rows scored above the truth.

**Per failure:**
- the truth formula's candidate count among the rows;
- the truth's rank;
- the top rival's and all rivals' Tanimoto to the truth (Morgan r2/2048), whether each rival has a library reference (in_library), its kind, its NP-likeness (COCONUT's value, NaN outside), and whether it shares the truth's formula;
- the query's spectra: count, peaks per spectrum, and precursor share (intensity within 10 ppm of the precursor m/z, over total; raw store peaks);
- per channel, whether it prefers the top rival over the truth.

The same descriptors are computed on solved queries of each pool as the reference.

**Expectations:**
1. Counts: NP failures 15-35 (of about 150 labelled present-truth queries); e180 C2 failures 50-90 (of 517).
2. Isomers: NP failures have more same-formula candidates than e180 failures, median ratio 1.3-3x. NP failures also have more than NP solved queries (a weaker effect, 1.1-2x).
3. Rivals: the top rival is close to the truth on both, median Tanimoto .45-.75, and higher on NP by .05-.15 (stereo and positional variants of natural scaffolds). Most top rivals share the truth's formula (over 70% on both).
4. Spectra: NP spectra are not less informative than e180's. Median peaks within 25% of each other, precursor share not higher on NP by more than .10. Within each pool, failures have fewer peaks and a higher precursor share than solved queries.
5. Channels: on failures, the median share of channels preferring the rival is .5-.7 on both pools. It is higher on NP: rivals the channels can't separate.
6. Answer: where NP's present-truth failures differ, it is rivals the channels can't separate (close analogues of the truth), with more isomers second. Spectrum informativeness is not the driver. The small NP n (expectation 1) will leave most NP-vs-e180 contrasts with wide intervals; I will say so rather than over-read them.

