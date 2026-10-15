# Measured alignment: recovered bindings and explicit selection contract

2026-10-14 Vancouver. **Analytical contract, not an executable training freeze or
compute authorization.** No model was loaded or executed. The original preparation,
checkpoints, snapshots and queues are unchanged.

The [original proposal](measured-alignment-protocol-2026-10-14.md) is preserved as
history, including its contradictory base/staging sections. The
[reconciliation](measured-alignment-reconciliation-2026-10-14.md) defines the coherent
prospective sequence; the disambiguations below complete its population and
selection specification. They do not retrospectively change or pass the original
G2 gate. [Source bindings](measured-alignment-contract-2026-10-14/sources.json) and
[selection identities](measured-alignment-contract-2026-10-14/selection.json) are
the machine-readable evidence. Paths in those files are relative to the repository.

## Recovered intent and sources

The original obligation is measured-spectrum-conditioned generation, C3 reach and
eventual full-chain ranking value. The user stopped unchanged B1 generation.
Preparation 13036 froze CPU supervision preparation only, explicitly without
automatic embedding/training dependencies. No original frozen A/F training recipe
exists to recover: the next-method plan deferred it until after this audit.

The source inventory resolves an earlier overstatement. The narrow prepared
manifest omits inverse dependencies, but sibling `source.json` records them.
All 100 measured-preparation copies, 108 G2 copies, 136 original condition-production
copies and 138 earlier decoder-diagnostic copies match their recorded hashes.
The inverse and decoder checkpoint bytes also match their original declarations:

| Artifact | SHA256 |
| --- | --- |
| `runs/inverse/v3_frag/best.pt` | `844936b437742a5db9aa3fc191ade000964e5b0de919f25af34a3d274da803f7` |
| selected decoder EMA 12288 `checkpoint.pt` | `cd5fa83e414ada04a758c8465b3577c2209083f635056a180d004a20216fc9f3` |

Selection/EMA designation is historical documentary evidence; this audit did not
load checkpoint internals or reproduce decoder selection. Large inputs above
200 MiB retain their declared hashes and are explicitly marked **not rehashed**.
In particular, the 8.6 GB retrieval embedding bank was not read for this audit.

For future implementation, use the recovered measured packet's exact inverse
score/model/data and preparation sources as the embedding baseline, rather than
mutable main. Main's three inverse modules differ. Runtime enforcement remains
to implement: `measured.verify()` checks the narrower prepared manifest, not the
entire transitive source registry. A new reviewed source packet must enforce it.
G2 and measured `condition_factorial.py` differ; they are separate recorded
versions, not interchangeable evidence of a production certificate.

G2's recipe binds the full allowed corpus, global exclusions and all validation
identity exclusions for retrieval, oracle formula, first eligible acquisition,
4096 draws, beam512 and retained512. B1 instead has per-query novelty-capped
universes. The earlier ordered 83-prefix result used no relatives,
256 draws/beam32/union128. It supplies motivation, not a replacement baseline for
G2 or this new aggregation. Exact corpus, arrays, masks, recipes and source hashes
are in `sources.json`; this does not certify the new U-derived relatives.

## Fixed identities and acquisition ordering

The existing `validation.parquet` has 900 recomputed unique metric identities;
all 900 stored keys agree. Existing `development.npy` selects the gate half.
Neither this split nor the original preparation is regenerated.

| Population | All identities | Eligible | Unsupported | Eligible acquisitions |
| --- | ---: | ---: | ---: | ---: |
| Calibration selection | 464 | 458 | 6 | 10,322 |
| Development gate | 436 | 428 | 8 | 7,868 |
| Prospective futility subset | 150 | 149 | 1 | see bound rows |

Calibration and gate keys are disjoint, and neither overlaps the 260,145 prepared
adapter identities. Adapter development remains upstream-inverse-exposed; this
is not demonstrated adapter leakage or failure.

The existing `calibration.npz` contains molecular targets for **all 900** identities
and per-acquisition embeddings/ownership for the 886 eligible identities, despite
its name. For each identity, preserve its
original NPZ row order; `spectra` values are store indices, not raw `spec_id`.
The gate's first min(n, 3) eligible rows are explicitly bound. This gives 1,148
gate acquisitions. U/A/F apply their per-acquisition map first, then normalize
the mean of those outputs. Adapting an already averaged input is a different
operation. Retrieve relatives once from U and freeze their identities, order,
scores, tokens and embeddings identically across arms; those new artifacts do
not yet exist.

## Explicit prospective selection and gates

These clarifications are decisions made in this analytical continuation, not
facts recovered from an old freeze:

- **Checkpoint selection:** preserve the implemented angular loss, `1 - dot`
  between unit output and cached unit molecular target. For each of the 458
  eligible calibration identities, average that loss over all its bound eligible
  acquisitions, then average equally across identities. Select the minimum
  per-epoch EMA statistic, with the earliest epoch on an exact tie. A and F use
  the same rule. Record the six unsupported identities; do not fabricate losses.
  Adapter-dev curves are diagnostics. Current trainer selection still uses
  adapter-dev and does not implement this population change.
- **Latent gate:** evaluate `1 - dot` of the normalized first-three output mean
  against the molecular target, equally over the fixed 428 supported gate
  identities. Require paired identity-bootstrap 95% lower bounds above zero for
  error reductions A versus U and A versus F. The eight unsupported identities
  have undefined latent loss and remain in the decoded denominator.
- **Futility:** the prospective 150 IDs are the first 150 of all 436 ordered by
  SHA256 of UTF-8 `casmi-measured-alignment-futility-v1`, a newline, and metric key;
  tie by key. Labels, observed outcomes and support do not enter this ordering.
  At retained512, stop if A-U truth-reach rescues minus losses is <= 0. Retained128 is
  descriptive at this screen. This resolves the prior unspecified screen budget;
  it is a futility decision only, without significance or adoption claims.
- **Full decoding:** if separately approved and continued, complete U/A on the
  remaining 286 and F on all 436. At **both retained128 and retained512**, require
  paired identity-bootstrap 95% lower bounds above zero for A-U and A-F reach.
  All 436 count, with unsupported/failed cases as misses. Report rescues/losses,
  strata, validity, unique yield and cost. Do not use a supported-only denominator.

For both latent and decoded intervals, the prospective numerical contract is
10,000 paired identity-bootstrap replicates, stratified by `enveda-180` membership
in the bound validation `libs` list (e180-containing versus other), retaining
each evaluated population's observed stratum counts. Use equal identity weights,
float64 differences and two-sided percentile intervals (linear quantiles at
.025/.975). Share draws across all contrasts and budgets within the population.
The exact generator/order and unsupported rules are specified in `selection.json`.
This is a new explicit numerical design, not a claim that the old code used it;
its implementation still needs review before execution.

The reconciliation's 1.5/4.3/14 cumulative GPU-hour ceilings remain prospective,
extrapolated hard caps, not measured throughput or authorization. E0 is diagnostic;
the .05 residual-gap prediction does not mandate cross-fitting. C is omitted from
this cheaper design, so no fraction-of-oracle-gap claim is available. S, outer
evaluation and clean DiffMS remain separate unfinished obligations. Development
intervals after this selection/futility sequence are not independent outer evidence.

## Exact boundary of completion

Source recovery, identity split, acquisition order, subset membership and selection
operators are now concrete. The following still prevent an executable freeze:

1. Declare and audit the complete metric-equivalent spelling universe for maximum
   cap/validation-neighbor similarity. Existing one-spelling masks remove 7,970
   identities (7,151 train, 819 dev), leaving 252,175 total, 226,668 train and
   25,507 dev; these are **provisional**, not certified final pruning counts.
   Adapter pruning cannot repair the existing generator's 343 documented
   tautomer-dependent cap discrepancies or remove inverse exposure.
2. Implement/review A/F modules, the 50/50 e180-containing/other identity sampler,
   12-epoch draw budget with repeat exposures, calibration selection and source
   enforcement in a new packet. F retains raw f plus a formula-only correction;
   it is not a spectrum-free system. No new recipe or trained F is implied here.
3. Produce the new aggregates and common U-relative artifacts, and complete G2's
   production-context correctness certificate. Source parity is not that certificate.
4. Implement/review the specified numerical resampling and bind the full execution
   recipe with these identities/operators, then obtain separate compute authority.

No adapter fit, held-job release, automatic continuation, GPU study, tolerance
change or baseline restart follows from this contract.
