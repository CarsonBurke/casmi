---
date: 2026-11-22
line: bench
arm: paired-acquisition-crossover-outcome
status: unknown
result: unknown
parent: 2026-11-21: NP-series to bench-v3 NP gap decomposition
---
### Paired acquisition crossover outcome

On 76 bench truths with valid alternatives, changing only the
acquisition bundle and its native instrument conditioning raises
best-drawing catalogue MRR from .25897 to .39242, delta .13345
[.04636, .21969]. With the exact shared one-representative
catalogue it rises .21816 to .33348, delta .11532
[.04487, .18568]. Each side has 166 scans matched in bag size and
adduct multiplicity. The counterpart acquisition deposits are
GNPS (32 bags), MoNA (21), RIKEN (13) and MassBank (10). The
as-issued gains by deposit are .233, .095, .027 and .035.
The selected QTOF records have median 92 stored peaks versus
150 on timsTOF, and several energy units versus timsTOF eV.
This is a paired intervention on the available acquisition
bundle. Its effect combines collection, spectrum measurements
and native conditioning. It does not assign a separate instrument
contribution or a transport effect for the 37 unavailable bags.

Job 22569 scored 448,315 pairs in 31.92 leased GPU-s. Staging
used 43.35 CPU-s and 1.61 GiB anon. The score scope used 20.27
CPU-s and 1.96 GiB anon. The matched one-representative summary
used 1.29 CPU-s. No e180 C2 rerun. The family-bootstrap interval
for the geometry-standardized gap is [-.00111, .13403].
[Paired acquisition](data/tmp/np_gap_20261121/qtof-result.json) ·
[Lease](data/tmp/np_gap_20261121/qtof-lease.json)

The [76-bag list](data/tmp/np_gap_20261121/qtof-queries.parquet)
defines the exact paired query IDs. For a token-only read on the
original timsTOF spectra, select those IDs from the
[original timsTOF queries](data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse/np-queries.parquet),
preserving their original ordered spectrum rows. Use the same
[catalogue drawings](data/tmp/np_gap_20261121/qtof-roster.parquet)
for both sides. The 76-bag list's `spectra` column contains the
alternative QTOF rows. The [input binding](data/tmp/np_gap_20261121/qtof-price.json)
signs both acquisition scopes and both roster inputs.

Inverse2 completed the fixed-spectrum token control in commit
`7050ba2c`. On the shared representative roster, QTOF minus
timsTOF spectra under the timsTOF token was +.012 [−.025, +.054].
For original timsTOF spectra the QTOF token increased MRR@25
by .144. The acquisition crossover changed both spectra and
conditioning, and the factorial read attributes the observed
gain chiefly to conditioning on this cohort.
[Inverse2 factorial read](data/tmp/inverse2_20261121/domain/result.json)

Use a common strict historical NP C2 anchor for all three lines.
Keep series as a separate held-chemistry diagnostic stratified
by deposit, chemistry and rival geometry. A benchmark designed
to match the historical NP cell needs support in genuine measured
NP acquisition, NP-database membership, and same-formula rival
similarity. Keep multiple congeners within held evaluation
families so the joint line can measure cross-query effects.
Recreate W1 roster provenance for retrieval and scoring tests.
Candidate-set matching controls roster definitions, and demographic
reweighting applies on common support. The private acquisition
and chemistry mixture remains unidentified.

