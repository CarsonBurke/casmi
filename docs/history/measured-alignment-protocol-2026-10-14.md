# Measured-alignment supervision audit and adapter contrast (2026-10-14)

Status: **proposed, not frozen.** Awaiting GPU availability and user decision. No job was submitted,
no model or embedding executed. Independent red-team review applied (see end). Context:
[execution plan](ambitious-execution-2026-10-12.md) (G2, G3, "Revised next-method execution"),
[generator comparisons](generator-comparison-protocol-2026-10-12.md), [validation contract](../validation.md).
The user stopped unchanged B1 generation on 2026-10-13; nothing here restarts it.

## Question

The v13 decoder was trained on clean g(M) plus transplanted validation residuals, then conditioned on
measured f(S). On an ordered, retained 83-identity prefix of G2 development (known formula, no
relatives, 256 draws + beam32, union128) measured conditioning reached 8 and clean g(M) 30
(ABLATIONS, 2026-10-12 generation review; not the full 436). The adapter tests whether a deterministic
residual map `normalize(f + MLP([f, formula]))` trained toward g(M) on measured competition identities
recovers part of that gap **after decoding**, beyond formula-level shrinkage. Code:
`src/casmi/denovo/{measured,alignment,train_alignment}.py`, byte-identical to the frozen packet
`data/tmp/intellectual_execution_20261012/measured_alignment_v1/src`.

## Audit of preparation 13036 (CPU, verified)

Scripts and outputs: `data/tmp/intellectual_execution_20261012/measured_alignment_v1/audit/`
(`audit_lineage.py`→`lineage.json`, `audit_coverage.py`→`coverage.json`, `audit_strata.py`→`strata.json`,
per-acquisition `acquisitions.parquet`, `library_coverage.parquet`, `b1_adapter_neighbours.parquet`,
`b1_cap_hit.npy`, `max_sim_to_validation900.npy`).

**Counts reproduce the manifest.** 260,145 structures = 260,145 metric identities (one structure per
identity, no empty keys); 1,845,775 unique acquisitions, every structure owns ≥1; owner→mol_id agrees
with the store. Adapter development: 26,326 identities / 187,246 acquisitions; training 233,819 /
1,658,529. Spectra per identity: median 4, q90 12, q99 59, max 1,140; 6.2% have one acquisition.

**Lineage and holdouts are clean.** Zero acquisitions from inverse validation spectra/molecules or
inverse-excluded spectra/molecules; all high-res, known adduct, ≥2 peaks, |ppm| ≤ 20. Metric keys of
every held population were recomputed from SMILES (inverse validation 900, inverse-excluded 3,474,
all 2,750 eval queries, recent/eval-C3 table 3,471); B1/B2 stored keys and generator `keys.npy` were
reused; prepared keys were spot-checked (4,000 recomputed, 0 mismatches). All overlaps are zero,
including the generator global mask (63,526 rows). Libraries (raw `ingest_lib` via meta `spec_id`,
which is not the store row position): enveda-180, gnps, masaryk, massbank, mona, msdial, pluskal_ms2,
riken, spectraverse; no NIST/NPAtlas/NPASS/HMDB label. enveda-np-examples contributes nothing (its 250
identities are the eval np queries); drug_plus (2,537 store spectra) is all low-resolution, ineligible.
42,869 identities (16.5%) also appear unmasked in the generator training corpus. Reviewer check:
library labels do not leak into f; spectra are conditioned with the "unknown" library on both paths.

**Coverage is dominated by enveda-180 (e180).** 178,430 identities (68.6%) and 816,207 acquisitions
(44.2%) come from e180; it is the *only* timsTOF source. e180 identities are 100% N-containing,
0% CHO-only, mass q5–q95 268–391. Non-e180 identities (81,715): 81% N, 15.5% CHO-only, mass q95 796.

| Population | N-containing | CHO-only | Halogen | Mass q50 / q95 | Stereocentres q50 |
|---|---|---|---|---|---|
| Adapter train | 0.94 | 0.05 | 0.31 | 332 / 513 | 1 |
| G2 development (436) | 0.68 | 0.30 | 0.19 | 342 / 760 | 1 |
| B1 (682) | 0.53 | 0.44 | 0.08 | 373 / 868 | 2 |
| Eval np C3 (97) | 0.42 | 0.55 | 0.05 | 354 / 754 | 3 |
| Recent NPs (2,802) | 0.36 | 0.59 | 0.06 | 389 / 1,042 | 4 |

Implications. (1) Instrument and chemistry are aliased: every timsTOF example is e180 synthetic
chemistry, so no data teaches a timsTOF natural-product correction, the presumed hidden-test regime.
(2) Under the implemented identity-uniform sampler 68% of draws are e180, whose conditions are
already clean (existing eval multi-acquisition cosine median 0.80 vs np 0.66–0.68, pub 0.69).
(3) Target C3 chemistry (B1, recent NPs) is larger, more oxygenated and stereo-rich than most
training identities. The visible `test.parquet` (400 molecules, timsTOF, mass q5–q95 270–392)
matches e180 because it is the recorded e180 placeholder; it carries no hidden-test evidence.

**Adapter development is an interpolative split.** Nearest Morgan-r2 Tanimoto to adapter-train
identities: adapter dev median 0.65 (35% ≥0.7); G2 dev436 0.69 (47% ≥0.7, 11% ≥0.9); B1 0.64;
recent NPs 0.44 (11% ≥0.7). Latent dev angular error measures near-neighbour generalization.

**B1 cap leak (new finding).** 238/682 B1 truths have ≥1 adapter identity (train or dev) at/above
their own cap: 3,355 identities (3,008 train, 347 dev; 16,251 acquisitions). Most are absent from the
generator corpus and were never cap-checked. Reviewer finding: 343 of them are in the generator corpus
under a different tautomer spelling whose fingerprint falls below the cap while the adapter spelling
is above it, so the generator is also not cap-clean for those 343 metric identities. Cap checks must
take the maximum similarity over metric-equivalent spellings. The inverse initializer already saw
all these structures; the adapter would add a new learned dependency.

**Initializer exposure is unquantified on CPU.** All 260,145 identities trained the v3_frag inverse
(7 epochs). The only existing f/g pairs are inverse-held-out: validation per-acquisition cosine
q10/50/90 0.42/0.62/0.76, identity-mean 0.52/0.68/0.79 (886 identities). Raw instrument labels are
unnormalized (~30 strings; literal `QTOF` median 0.49 on 2,023 spectra vs 0.62–0.65 for
LC-ESI-QTOF/ESI-QTOF/qTof), so instrument strata need a declared label mapping. TensorBoard train
accuracy (in-batch with decoys) is not comparable to validation MRR. Prediction: inverse-train
residuals are smaller and more structured than held-out ones, so the adapter learns to correct a
cleaner regime than it meets at deployment, and adapter-dev angular overstates held-out improvement.
Checkpoint selection cannot remove this bias; only held-out readouts or cross-fitting address it.

## Proposed frozen selection (requires a new CPU-prepared packet)

1. Remove identities at/above any B1 cap (max over metric-equivalent spellings; ≥3,355) and with
   Tanimoto ≥0.7 to any of the 900 inverse validation identities (6,395; current union 7,970, 819 dev).
   B1 then stays an admissible outer test and G2 decoded readouts are adapter-novel at 0.7.
2. Stratified identity sampling: stratum e180-containing vs other, each p = 0.5, then identity
   uniform, then one acquisition uniform (`acquisition_count = 1`). Needs an `IdentitySampler` change.
   After pruning e180 is 70.5% of training identities, so exposures are unequal: see budget.
3. Aggregation: train single-acquisition. **Deployment and all decoded readouts use the same rule**:
   the normalized mean of per-acquisition adapted outputs (A) or of raw f (U), over a deterministic
   acquisition set, with relatives retrieved from the U aggregate. This matches B1's existing
   `queries.npz` conditions (normalized mean over each query's acquisitions). For dev436, whose
   identities average 18 eligible acquisitions versus 2.25–2.76 per eval query, declare the first
   min(n, 3) eligible acquisitions. This differs from G2's first-acquisition anchor (see sequencing).
4. Formula features as implemented (12 element counts/100, mass/1000); no acquisition covariates.
5. Run `embed()` from the packet source; inverse `score/model/data.py` are not bound by either
   manifest and the working tree differs (fragment cross-head only). Bind them in the new packet.

## Arms and controls

All arms use the frozen inverse v3_frag, decoder EMA step 12288, identical recipe, budget and the
same frozen measured-retrieved relatives (identity, order, scores, tokens, embeddings). Decoding is
already formula-constrained, so a formula-only *condition* would be a weak strawman.

| Arm | Condition | Role |
|---|---|---|
| U | aggregated raw f | unadapted control |
| C | clean truth g(M) | oracle ceiling, not deployable |
| A | aggregated `normalize(f + MLP([f, formula]))` | treatment |
| F | aggregated `normalize(f + MLP(formula))` | formula-level shrinkage control: same residual form, no spectrum-dependent correction |
| P | aggregated `normalize(f + MLP(f))` | optional spectrum-only adapter: is formula input needed |
| S | A on a same-formula other-identity spectrum | conditional: identity-specific use |

F and P need small module variants. A > F is the attribution test: a gain that F reproduces is
shrinkage toward a formula-conditional centroid, not spectrum-specific repair. Every decoded arm still
receives the measured-retrieved relatives and their scores, so none is spectrum-free. S is decoded
only if A passes. The trainer's latent swap readout currently covers only swap-supported dev
identities (17,938 of 26,326, 80% e180), discards the unadapted swap baseline and has no calibration
swap; these must be added before it counts as a control.

## Training and checkpoint selection

Budget: 12 epochs of identity draws (≈443 steps/epoch at batch 512 after pruning, ≈5.3k steps). Under
p = 0.5 stratification a non-e180 identity is drawn ≈1.7 times per epoch and an e180 identity ≈0.7, so
12 epochs give ≈20 and ≈8.5 draws; single-spectrum non-e180 identities see the same spectrum ≈20
times. The budget is set by those repeat exposures for a 0.79M-parameter MLP, not by capacity; it is
judgment, recorded with the stratified curves. Other fields as implemented (temperature 0.07,
NorMuon, cosine to 0.1, EMA 1 epoch).

Selection: per-epoch EMA checkpoint with minimum identity-mean angular on the **calibration half**
(458 of 464 identities have eligible spectra) from existing `conditions/calibration.npz` (same
v3_frag and `prepare.py` code as `embed()`). These are inverse-held-out, adapter-held-out and
generator-target-excluded, used upstream only for the residual bootstrap. Selection identities are
**never** gate identities. Adapter-dev and stratified curves are recorded, not selected on. F/P use
the same rule. Trainer change required (it currently selects on adapter dev).

## Gates (predictions recorded before execution)

- **E0 embedding readout (recorded, not a training gate):** unadapted identity-mean cosine,
  adapter dev versus validation 900, compared within library and within a declared instrument
  mapping (the two populations differ in chemistry: CHO-only 5% vs 30%). Prediction: inverse-train
  cosine exceeds held-out by ≥0.05 median in matched non-e180 strata. A large gap raises priority of
  cross-fitting.
- **G2 gate (before adapter decoding):** C − U reach at retained 512 on all 436 (unsupported count as
  misses). If the paired 95% molecule-bootstrap lower bound is ≤0 or the gap is <10 identities, skip
  decoded adapter arms; production relatives already absorb the condition problem.
- **Latent gate on dev436 (428 with eligible spectra), not used for selection:** A beats U in
  identity-mean angular with paired bootstrap lower bound >0, and A beats F. Necessary, not sufficient.
- **Decoded gate (dev436, production budget, aggregation as above):** A − U truth reach at 512 (and
  128) with paired 95% lower bound >0, and A − F lower bound >0. Report fraction of the C − U gap
  closed, rescue/loss identities, e180/non-e180 and mapped-instrument strata, valid/unique-key yield
  and cost. Prediction if the mechanism holds: A closes ≥25% of the gap. With 30 discordant
  identities a two-sided 5% sign test needs 21 vs 9 (net ≥12); smaller net gains are not resolvable.
- **Continuation:** passing A runs S and is eligible for the outer readout. Failing A stops this
  recipe; next candidates are cross-fitted supervision or the power-spherical posterior.

Outer readout (finalist only, user decision): B1 with the cap-pruned adapter and the same aggregation
as B1's existing conditions. The 409 committed B1 prefix shards could serve as U without new baseline
generation (≈3.8 h for A on the prefix), at the cost of an ordered-prefix population; all 682 needs U
on 273 more queries, which the user's stop currently forbids.

**Cross-fitting alternative (priced, not proposed first).** K-fold inverse retraining gives
out-of-fold f with held-out residuals. v3_frag trained 7,182 steps at ≈4.33 steps/s (≈28 min,
TensorBoard perf); K = 5 at 80% data ≈ 5 × 22 min ≈ 1.9 h plus embeddings. Caveat: each fold has its
own embedding space, unusable by the v13 decoder without a fitted map to v3_frag space, which is
itself an approximation; this is why it is an alternative, not the first contrast.

## Price (GPU; extrapolations marked)

| Stage | Estimate | Basis |
|---|---|---|
| E0: 260,145 molecules | ≈20 s | measured: job 12874 embedded 8,383,807 in 617 s |
| E0: 1,845,775 spectra | ≤28 min, likely minutes | **extrapolated** upper bound from v3_frag training perf/spectra_per_s ≈1,108 (forward+backward with 16× molecule tower; `runs/inverse/v3_frag/tb`); `embed()` is single-shot, so a ≤2 min real-shape profile sizes the lease |
| Train A, F (P optional) | <30 min each | **extrapolated**; host sampler plus per-epoch dev pass over 187,246 acquisitions and a Python swap map (≈11.4M comparisons/epoch); 2 min profile required |
| Decoded U, C, A, F on dev436 | ≈4.1 h each | **extrapolated** from B1 at the same budget: 409 queries, 13,825 s, mean 33.8 s (median 21.65, p90 60.85) |
| Conditional S / P decoded | ≈4.1 h each | same |
| Outer A on B1 409 prefix | ≈3.8 h | same |

Decisive path: U, C, A, F decoded ≈16.4 h, E0 ≤0.5 h, training ≤1.5 h: ≈18 h GPU. dev436
composition (heavier tail, full-universe relatives) may shift per-query cost from B1's.

## Sequencing

1. G2 (`generation_proof_v1`) needs its certificate requeued after the CUDA-init fix. Its frozen cells
   use the first-acquisition anchor. Either amend G2 before requeue to the aggregation rule above
   (then its U/C cells serve this contrast at no extra cost) or keep G2 as is and add aggregated U
   (+4.1 h); C does not depend on acquisitions. Recommended: amend, since B1 and deployment aggregate.
2. In parallel on CPU: pruned/stratified packet, F/P modules, calibration selection, swap-readout
   repairs, condition-file cells in `condition_factorial.py`; then E0 and training.
3. G2 gate; then decoded A and F; S if A passes.
4. Clean DiffMS needs allowed-data graph preprocessing, fingerprint→graph pretraining, MIST spectral
   pretraining and end-to-end finetuning: days of GPU and not runnable now. The best v13 condition from
   this contrast becomes the v13 arm there. The pruned population can serve as shared measured
   training identities (3.3% contain Br/I/B/Si, unsupported by DiffMS, kept as explicit outcomes).

## Open decisions for the user

- Approve the ≈18 h decisive path and its order relative to other GPU workloads.
- Amend G2 to aggregated conditions, or pay +4.1 h for an aggregated U cell.
- Accept pruning (≈−8k identities), 50/50 stratification with a 12-epoch budget and calibration
  selection, or keep the frozen 13036 population (then B1 cannot serve as an adapter outer test).
- Whether a B1-prefix outer readout reusing the 409 committed control shards is acceptable.

## Review record

Independent red-team review (2026-10-14) confirmed counts, zero leak checks, calibration alignment,
checkpoint SHA and cost arithmetic. Applied: formula-only control redefined as residual
`f + MLP(formula)` (decoding is already formula-constrained); gate separated from selection
identities; B1/deployment aggregation made the decoded rule; tautomer-spelling cap leak (343); 238 not
232 B1 truths; instrument-label mapping and library matching for E0; swap readout limitations;
sampler/exposure arithmetic (budget 20→12 epochs); provenance wording; cross-fitting priced.

## Cheaper staging (lead proposal, 2026-10-14; not approved, nothing queued)

The ≈18 GPU-h path above is not approved. About 16 h of it is four 4.1-h decoded arms that run
before any cheap gate can stop them. A parallel finding raises the chance of early failure: the
acquisition readout is also trained on frozen-baseline in-sample outputs, and its only trained
learned readout tied an untrained reduction on outer
([acquisition redesign](acquisition-readout-redesign-2026-10-14.md)). The adapter learns
inverse-train residuals in the same way. This proposal therefore orders stages by information per
GPU-hour, and each stage gates the next. The gates and their thresholds are unchanged; only the order
and the decoded populations change.

| Stage | GPU | Gate to continue |
|---|---|---|
| S0 E0 embedding readout | ≤0.5 h | Recorded. If inverse-train cosine exceeds held-out by ≥0.05 median in matched non-e180 strata, train on held-out-only residuals or cross-fit instead of the pruned train pool. |
| S1 train A and F (P dropped), latent gate on dev436 | ≤1 h | A − U and A − F identity-mean angular, paired lower bound > 0 |
| S2 decode U and A on a fixed random 150 of dev436 (seeded, frozen before S1) | ≈2.8 h | Net discordant A − U ≥ +1 (futility stop otherwise). The 83-prefix C − U gap (30 vs 8) stands in for the G2 gap at this stage. |
| S3 decode U and A on the remaining 286, then F on 436 | ≈9.5 h | The protocol's decoded gate on all 436; C is decoded only to report the fraction of the gap closed |

Hard caps: S0+S1 ≤1.5 h; cumulative ≤4.3 h through S2. Expected cost is ≈2–5 h, because most of the
probability mass stops at S1 or S2. This is a judgment estimate, not a measurement. The worst case is
≈14 h without C. What this staging cannot provide: the full G2 C − U certificate on 436 before the
adapter is decoded (the prefix stands in), and a powered F comparison when S2 stops early. Requeuing G2
under its own approval is unaffected.
