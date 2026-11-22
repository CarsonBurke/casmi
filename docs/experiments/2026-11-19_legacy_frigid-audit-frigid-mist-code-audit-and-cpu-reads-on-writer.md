---
date: 2026-11-19
line: legacy
arm: frigid-audit-frigid-mist-code-audit-and-cpu-reads-on-writer
status: completed
result: MIST fingerprint on our spectra Tanimoto .264 (.431 on MSG), ranking A's writes RR@25 .0093 vs F .0796; F's preference for missed truths is spectral (percentile own .84 vs donor .47 z_other)
topics: generation, forward-model, inverse
parent: 2026-11-19: ms-pred multi-CE spectrum weighting on F's np-ex read (CPU, 1 s; null)
moved_from: ABLATIONS.md line 12549 at b2b89c7b
---
### frigid-audit: FRIGID/MIST code audit and CPU reads on writer A's clean-z misses (2026-11-19, completed; CPU only; agent frigid-audit, branch `frigid-audit`; doc `docs/papers/frigid-code-2026-11.md`; scratch `data/tmp/frigid_audit_20261119/`)

**Scope and panel.**
- 688 known-formula clean-z queries (`challenge_write_budget/per_query.parquet`).
- Writer A is novel-z A at step 15k. "A's writes" is the metric-key-deduplicated w_rank ≤ 256 prefix of its 512
  draws (`basin_20261119/l2/written.parquet`). A wrote 124 truths.
- F is f0 step 4737 EMA. No FRIGID or MIST model was run after the scope change, and their checkpoints are deleted.

**Reads.**
- **MIST-msg-aug fingerprint on our spectra** (run before the scope change, `mist_fp.py`).
  - Mean Tanimoto .264 (652 readable queries), against .431 on MSG test with the same featurisation (paper .433).
  - 16 of 652 queries reach .5. By domain: orbitrap .309, timsTOF .276, QTOF .213.
- **Ranking A's writes by MIST Tanimoto** (`fp_rank.py`, writes-only contest, K=256): RR@25 .0093. F gives .0796
  and A's own order .0311. F + 1 × Tanimoto gives .0786; weight 1 is a tie-breaker on F's scale and was not swept.
- **Truth percentile among A's writes** (`pct.py`; unwritten truths, z_np / z_other):

  | Score | n | median percentile | truth in F's top 25 among A's writes |
  |---|---:|---:|---:|
  | A's canonical q | 157 / 407 | .46 / .56 | |
  | F | 157 / 406 | .76 / .98 | 67 / 255 (322 of 563); strictly first 172 |

  - An earlier statistic ("0 of 564 truths above A's best write") is selection-inflated and was withdrawn.
- **T-C, is F's preference spectral?** (`tc_*.py`, `tc/result.parquet`).
  - Setup: 470 queries with a same-formula corpus donor molecule; spectra matched on lib + domain + adduct for
    1,388 of 1,581.
  - Rows: the truth, F's top 25 and 16 random writes, scored on the donor spectra. Own scores are the cached f0
    reads on the matched own spectra.
  - Mean truth percentile among the random writes:

    | Unwritten truths | n | own | donor |
    |---|---:|---:|---:|
    | Donor Tanimoto ≤ .3, z_np | 54 | .75 [.66, .83] | .44 [.35, .52] |
    | Donor Tanimoto ≤ .3, z_other | 212 | .84 [.80, .89] | .47 [.43, .51] |
    | Donor Tanimoto > .5 | 74 | .83 | .86 |

  - A's spectrum-free `writer_prior` puts unwritten truths at .47-.50 and written ones at .68-.72.
  - F first among 26 (truth + top 25) for unwritten truths: 118 on own spectra, 35 on donor spectra.
  - CPU fp32 vs cached GPU bf16 F: median |Δ| .0012 nats.

**Reading.**
- F's preference for the truths A misses reads the spectrum. Against a dissimilar donor it falls to chance.
- A's prior does not favour these truths, and A writes what its prior favours.
- Those truths are the class a steered writer would need to reach.

**Limits** (Astra, via the lead):
1. This is shown on frozen, completed graphs only. It does not show that F-guided generation helps. A steered
   generator must beat a same-compute second incumbent draw (A at matched raw draws and matched verifier calls) on
   natural keys reached and on RR, after its own selected rivals compete for the 25 slots.
2. Canonical-q percentiles price neither the chance of sampling the molecule over all its spellings nor the value
   of a partial edit. "Mid-distribution under A" does not mean "A nearly samples it". A's real sampling probability
   is unmeasured: the symmetrised exact likelihood (`docs/one.md`) is the graph writer's, not A's.

Other scope notes:
- Donor coverage is 470 of 686 queries (z_np 80 of 157 unwritten).
- 31 donors are 2D-identical (Morgan Tanimoto ≥ .99) and sit in the > .5 stratum.

**Cost.**
- T-C read: 11,188 CPU-s (3.1 CPU-h) at 8 threads, 2,535 s wall, anon peak 3.7 GB. Predicted 2.4 CPU-h, 1,900 s
  and 2.5 GB.
  - Miss: the profile came from an earlier plan's bucket mix (large-molecule buckets took 68 batches against 31
    predicted), on a machine at load 57-81.
  - The RSS excess is undiagnosed.
  - The analytic minimum is about 2 s of GPU (46,832 instances at f0's 26k/s). CPU was used as instructed.
- All other reads: under 30 CPU-s each.

**Next.**
- T-D: steered generation vs a second incumbent A draw at matched raw draws and F calls, on a 200-query
  stratified subset.
  - Steering: partial-edit completion from F's top writes. This needs a forced-prefix entry in
    `denovo/sample.py`; or relatives conditioning, if A supports it.
  - Estimate about 2 GPU-min per arm, to be profiled. Not queued; it needs approval.
- T-A and T-B (fingerprint probe of the inverse space) are unblocked and not run.

D1 postprocessing publishes one row per target with the summed probability of its nine
known paths, P512 and the minimum draw count for 50% reach of those paths. All 688 counts
were finite. The median is 78.0 million across all targets. The old-miss medians and P512
replicate the original report. Draw counts use Float64, so very large stored counts have
approximate integer precision. They upper-bound the corresponding whole-key budgets
under the same reconstructed independent-draw law. Postprocessing used .982 scoped
CPU-s against .36 predicted, including interpreter startup and input/output. Peak RSS
was .087 GiB and anonymous peak .036 GiB. No additional GPU inference.
[Per-target budgets](data/tmp/denovo_20261119/draw_budget.parquet) ·
[Input hash and usage](data/tmp/denovo_20261119/draw_budget.json).

