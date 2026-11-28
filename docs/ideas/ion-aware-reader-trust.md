---
idea: ion-aware-reader-trust
title: Ion-aware reader trust
status: open
since: 2026-11-28
pitch: every reader's evidence is weighted by how reliable that reader is on this query's ion chemistry, measured, not assumed
topics: formula-adduct, ranker-gbdt, forward-model
---

# Ion-aware reader trust

## Claim

Served spectral readers read protonated precursors at about three times the within-shortlist accuracy they reach on
sodium, other carrier and ≥550 Da spectra (W1 `fwd_ll` .356 against .108 on pure [M+Na]+). A combiner that knows each
reader's reliability for the query's ion chemistry, instrument and mass puts the evidence where it is informative.
It falls back to the readers and priors that still separate rivals, rather than averaging a reader that has become
noise. At full strength this is a per-query posterior over reader calibration, learned jointly with the readers,
and it makes the combination exact under any acquisition mix the test brings.

## Attempts

### 2026-11-28: query-level adduct mix as six raw Stage-2 columns on v7-fix

[Record](../experiments/2026-11-28_serve-errors_failure-mode-ranking.md). The v7-fix release recipe was refit with
and without the shares of protonated, sodium, ammonium, other-carrier, water-loss and negative scans per query. The
control reproduced the release OOF exactly.

- W1 any-Na fell −.0176 [−.0369, −.0004] chemistry-weighted.
- W1 overall moved −.0002 [−.0069, +.0065].
- H1 overall moved +.0048 [−.0133, +.0223], pure Na +.0123 [−.0045, +.0397].

The two panels disagree in sign, so the attempt does not pass.

Failure locus: inputs. A tree split on a query-level column, with 367 Na training queries, re-weights only
readers that are all weak on those spectra. It measures no reader's reliability per query. The open forms are:
- a per-reader calibration conditioned on ion kind, fit across folds;
- a reader that is strong on carrier ions, which leaves the combiner something to route to.
