# Full-peak c2 encoder

## CPU inventory prediction

Expected physical peak volume is two to three times the packed training volume.
Enveda should contribute the largest fraction of rich scans. Native eval bags
may benefit even when every scan is below 64, because the released 118 slots
are divided across scans. Expected cost is 2–5 CPU-s (≤.0014 CPU-h), 0 GPU-s,
≤.35 GiB anonymous RAM and ≤.40 GiB RSS. The minimum is one scan of the
projected row and role columns plus offset lookups and small histograms,
about .15–.4 CPU-s and .05–.10 GiB anonymous RAM including the runtime.

The first exact pass was .616 CPU-s, .210 GiB anonymous and .279 GiB RSS. The
memory gap against the minimum included materializing corpus library strings and
repeated NumPy masks and gathers. A second pass uses numeric library codes, shares
the packed TRAIN mask and removes a misleading exactly-512 *bag* count. Expected
.5–.8 CPU-s, ≤.18 GiB anonymous and ≤.26 GiB RSS, zero GPU. Practical memory
minimum is about .12 GiB with the projected Parquet buffers, physical ID/offset
arrays, masks, and checksum buffers. No peak payload is needed.

## Exposure on actual c2 inputs

The final inventory used .699 CPU-s (.00019 CPU-h), .156 GiB anonymous and .279
GiB RSS. Numeric library codes saved .054 GiB anonymous. RSS ran .019 GiB above
the revised estimate, including imported and file-backed pages. Anonymous
memory includes numeric gathers and the standard 16 MiB-block checksum reader.
The count reads no peak payloads.
[Signed inventory and scope](c2-full-peak-inventory-2026-11-20.json) ·
[Count builder](../../scripts/physics/c2_peak_inventory.py)

| Physical scans | N | Mean | P50 | P90 | P95 | P99 | >64 | >128 | At store limit of 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wpack2 TRAIN | 1,863,357 | 140.2 | 56 | 479 | 512 | 512 | 47.3% | 35.0% | 9.0% |
| TRAIN Enveda-180 | 816,337 | 244.0 | 209 | 512 | 512 | 512 | 80.0% | 65.9% | 17.3% |
| wpack2 S1 | 2,986 | 147.4 | 58 | 512 | 512 | 512 | 48.6% | 36.7% | 10.2% |
| Native eval c2 scans | 6,759 | 164.7 | 79 | 512 | 512 | 512 | 54.2% | 40.5% | 12.5% |

| Ordered c2 bags | N | Mean full | P50 | P90 | P95 | P99 | Max | Lose peaks at release 118 | Full ÷ released peaks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Native eval, all | 2,750 | 404.9 | 207 | 1,088 | 1,442 | 1,893 | 3,034 | 71.0% | 5.08× |
| Eval Enveda-180 | 1,000 | 707.8 | 595 | 1,480 | 1,536 | 2,022 | 3,034 | 94.8% | 6.83× |
| Eval NP | 250 | 517.8 | 402 | 1,187 | 1,520 | 2,048 | 2,048 | 87.6% | 5.45× |
| Eval public | 1,500 | 184.1 | 83 | 512 | 671 | 1,446 | 2,114 | 52.4% | 3.01× |
| Signed continuation fit | 1,024 | 732.8 | 472 | 1,716 | 2,048 | 3,185 | 4,608 | 87.7% | 7.40× |

TRAIN has 261.21M stored peaks against 78.53M packed (3.33×). Enveda accounts
for 76.3% of TRAIN peaks. Native eval has 1,113,449 against 219,172 at
released quota 118 and 144,891 at quota 64. The fit has 750,373 against
101,348 at quota 118. TRAIN is the eligible inventory. The writer samples
bags and acquisitions, so the signed fit supplies the budget.

One top-64 cut per scan is applied by the pack and Acquired.of. The bag
reader then keeps at most floor(bag quota / scan count) per scan without
redistributing spare slots. The released quota is 118. Current intensity
features are sqrt(I/Imax) and a logarithm with a .001 internal clamp. Neither
removes a peak at 1% relative intensity. The full input bypasses both count
cuts while keeping the same ordered native acquisitions and collision-energy
convention. Its scope is positive, finite peaks in the registered store after
precursor +2 Da cleanup. The store itself retains up to 512 per scan, and
844 eval acquisitions reach that limit. Recovery beyond 512 requires a
separate raw-input protocol.
[Pack and acquisition reader](../../src/casmi/aligned/pack.py) ·
[Bag reader](../../src/casmi/aligned/wdata.py) ·
[Encoder](../../src/casmi/aligned/writer.py) ·
[Corpus cleanup](../../src/casmi/data/corpus.py)

## Evidence and prediction

22077 held the checkpoint and reader precision fixed (BF16 encoder, true FP32
decoder). Quota 64 minus 118 was −.00586 judge [−.01832, +.00255] and −.00877
C2 [−.03514, +.00833] MRR@25. That explains 90% and 88% of the respective
point losses of quota 64 against the historical .510 release, with wide paired
intervals. Astra's synthetic physics world loses ions at 128 on 1,349/2,155
spectra, averaging about 18 removed per spectrum across the panel. Its separate
constructed likelihood example flips the true odds with multiplicity weighting.
Relative amplitude should enter as evidence about an observed peak.
[22077 receipt](../../data/tmp/c2rank_20261119/discriminative/result/quota_precision.json) ·
[Astra simulation and counterexample](../../data/tmp/toys_20261119/astra/challenge_writer/RESULT.md)

Before a fit, predict full versus matched capped adapter +.003 judge and
+.005 C2, concentrated in rich bags. Predict near-zero C3 change, with downside
from clutter. A gain of that size could still miss .510 if the new objective
damages the scorer. Read the frozen origin and matched adapter on the same
endpoint.

## Encoder and checkpoint

1. Start from served c2 step 3000, SHA
   b8aab786911d20930f236941958a4992419df46c017e1fb8c333fdb831e65450.
   Preserve the width-512 encoder memory and decoder, vocab, formula-only
   path and scores at initialization. The compatibility path keeps the
   exact released 118 inputs and online annotations. An independent peak
   path reads every stored peak using width-128 keys and values, with
   c2 mass features for m/z and precursor loss, scan identity, adduct,
   energy, formula context and the intensity mark. It uses no dense tail
   subformula tables. Cache the legacy derivation once per ordered scans
   and formula and preserve the online float32 m/z convention.
2. Cross-attend with 32 formula-conditioned latent queries to the ragged
   peaks. Perform self-attention among latents and project their evidence as a
   residual into already valid decoder memory slots. Zero-initialize only the
   final projection. There is no formula-only residual or contribution from
   an empty bag. Preserve the exact old attention mask and memory length.
   Appending zero-valued slots would change the original softmax denominator.
   Verify step-zero parity with original batch shapes in the matched BF16/FP32
   reader and separately in historical release precision. Use the same
   adapter on exact 118-selected inputs as the comparison.
3. Treat z = log(I/Imax) as a relative intensity mark, with a discrete atom
   for base-peak ties. Estimate normalized conditional mark densities from
   TRAIN repeat-scan matches in the same instrument, adduct and energy groups.
   Estimate chance matches with mass-offset windows. Label the two components
   recurring and background, allow uncertain matches and include acquisition
   and coarse mass context. Shrink the log ratio toward zero in sparse groups.
   Verify calibration on held-out repeat bags. Repeat agreement measures
   recurrence, with residual correlated-artifact and weak-peak label noise.
4. Add log[p(z | recurring, acquisition, m/z) / p(z | background, acquisition,
   m/z)] once to each peak's mass/context attention logit. Use a broad
   background component so all recorded peaks have finite support. Values
   also carry z and mark evidence. The noise reference and acquisition
   nuisance are shared across hypotheses for that scan. The encoder
   conditions on the recorded set and relative normalization. It makes
   no claim about absolute ion rate, joint independence of normalized
   heights or unobserved detection thresholds. Use the same trained mark
   model in the capped control. Train the structural output with the same
   token CE and, if used, the same signed listwise objective in both arms.
5. The extra attention costs O(P × K × d + P × d² + K² × d), with K=32 and
   d=128 fixed. QK and AV cost about 4 × P × K × d FLOPs, K/V projection
   about 4 × P × d². At 16 bags of mean 733 peaks, those operations total
   .96 GFLOP/step before backward. Use packed offsets and segmented softmax
   or exact blockwise log-sum-exp. Buckets may change padding only. Share
   encoder memory and per-layer cross K/V across physical bag/formula
   spellings. Keep training and read data streamed by the signed support,
   caching the legacy encoder memory during frozen-trunk fitting.
6. The graft has a full-input path and a fixed-cost compatibility path.
   If it passes, a pure latent encoder can replace the latter. Put the 32
   latents plus formula/acquisition tokens into the same six encoder blocks
   and eight decoder blocks, distill on permitted training bags from the
   passing graft, and continue the same objective. This reuses the weights
   with a different memory distribution and cannot guarantee step-zero score
   parity. Migration validates each missing parameter and initializes fresh
   optimizer state. A cold retrain lacks evidence and a measured scaling
   curve.

## Stages and price

The prices are prospective occupied GPU seconds. The historic anchors are
18.16 ms for 16 positive paths and 159.18 ms for about 501 listwise paths per
step, plus 182 occupied GPU-s for the 22077 release-scale read. Listwise
training peaked at 14.40 GiB allocated on device. Freeze the legacy trunk
first. If needed, bound decoder activation memory with exact complete-list
gradient accumulation and profile the recomputation. Do not materialize a
second peak or annotation store.
[Training profile](../../data/tmp/c2rank_20261119/discriminative/profile.json) ·
[Release read](../../data/tmp/c2rank_20261119/discriminative/origin118_read.json)

| Stage | Work and minimum on the measured path | GPU-s forecast | CPU-h | GiB anon / RSS / allocated GPU |
|---|---|---:|---:|---:|
| CPU prep and mark fit | Reuse physical offsets and repeat links. Project 5,271 scan occurrences and 750,373 fit peaks once, ~6 MiB mass and intensity payload plus metadata. Cost the signed repeat panel before wider calibration. | 0 | .003–.015 | .25 / .40 / 0 |
| Device parity and representative profile | Original 64 and 118 and zero graft, full and capped. Profile real short, median and long bags. Roughly 3–6 GPU-s of live work at observed batch timings, plus initialization. | 12–25 | .004–.009 | 1.5 / 2.4 / 15.0 |
| Warm paired fit | Same 1,024 signed bags and 256 whole-list steps at 16 bags, one arm per input. Four passes visit 3.00M full-arm peaks. Historical listwise floor ~41 GPU-s per arm. New encoder work measured separately. | 90–130 total | .03–.05 | 2.0 / 3.0 / 15.5 |
| Placement | Both fitted arms on 1,347,720 signed paths and 935,017 compatible slots. About 3,100 batches at 49 ms gives a ~150 GPU-s decoder budget per arm. Reuse signed origin and unchanged formula-only scores. | 360–440 total | .12–.18 | 3.0 / 4.5 / 3.0 |
| Optional pure latent transition | Only after a passing graft. Two 512-step matched distillation/refit arms, ~81 GPU-s decoder work each, then both placement reads. Reprice using the actual compact-memory profile. | 540–685 total | .17–.24 | 3.0 / 4.5 / 15.5 |

First decision costs 462–595 occupied GPU-s. Update each next stage's estimate
and limit from measured variance. Keep the existing signed same-formula,
own-write and catalogue negatives and training embargoes. If the full arm
fails against the matched 118 adapter, use a small teacher-memory
reconstruction to diagnose optimization before considering a longer fit.
Preserve the signed holdout for release.

## Gate and ownership

Use c2rank2's discriminative cohort, objective, signed spellings and precision
path. Retain the W1 lists and frozen actual c2 writes, exact slots, support,
score normalization, W1/2q and native insert bias. Use Astra's placement runner.
Advance only if full peaks beat .510 on both native judge and C2 MRR@25 and
C3 Δ is at least −.005. Report formula-cluster paired intervals against .510,
fixed-precision 118 origin and the matched capped adapter, plus first-place
wins/losses, initial-rank bands and previously clipped versus unclipped bags.
The gate decides the frozen-proposal scorer. Any subsequent candidate generation
change needs its own matched decode and C3 reach read.

Physics owns the input path, mark fit and encoder design. c2rank2 owns the
signed trainer and placement adapter. The checkpoint migration is the shared
interface. CPU inventory is complete. GPU work awaits lead approval.

## Raw extent and trainer handoff

c2rank2 independently restored cleaned source counts for the same historical
2,750 bags by binding the original competition rows wherever the stored
scan reached 512. This is the exact source extent for those eval acquisitions
under the registered cleanup rule. It contains 1,578,997 peaks, 1.42× the
stored volume and 7.20× the release. The median is still 207, p95 is
2,228, p99 is 4,424 and max is 13,316 (linear-interpolated quantiles in that
receipt). The fit/control counts in that receipt describe a different
registry from the signed 1,024-bag fit. Count and bind the latter before
queueing. [Raw extent receipt](../../data/tmp/c2rank_20261119/protected_blocker_peak_extent.json) ·
Builder: c2-rank ff46b0b, scripts/c2rank/blocker_peak_extent.py.

Prefer all cleaned source peaks in the treatment if both signed arms can
bind their same original acquisitions. Use the current store directly below
512 and recover just the boundary rows, reproducing their stored top-512 subset
and verifying m/z and intensity before admitting the restored tail. Stream the
outliers using the same exact partial softmax merge. The extra 465,548 eval
peaks add about .038 TFLOP of QK, AV and K/V projection per traversal of
the eval bags before formula multiplicity, and leave the fixed decoder
memory length unchanged. Count unique bag/formula owners and prepare this
subset before pricing its final GPU reservation. The 462–595 GPU-s table
prices the stored-peak arm. A provisional additional 35–65 GPU-s covers
raw-shape profiling and wider peak encoding, subject to the exact fit count
and measured iterations. The prior raw extent audit cost 11.54 CPU-s and
1.48 GiB anonymous, for a broader scan panel and counts only. Use that as
the preparation comparator and record peak RSS when staging payloads.

c2rank2 confirmed the integration points in the merged trainer.
Keep full-peak staging on the acquisition side. The bridge is encoded memory
and mask. Use Cohort.batch, load_cohort, update and fit from discriminative.py,
with Writer.encode/_run and DecoderBlock.project_memory as the architecture
interfaces. Use the signed origin118 scorer at matching precision for parity
and the released path independently. The 64-quota job also ran fixed-pair
diagnostics, so its wall time cannot isolate quota throughput.

### Migration checks

- Pin the compatibility trunk to quota 118 at load, save and read in both
  arms. The existing continuation loader defaults to 64, its checkpoint
  records 64, and its scorer forces 64 outside origin118. Assert quota
  118 at all three boundaries. Preserve the original per-scan top-64 cut
  for that compatibility trunk.
- Add packed physical m/z, positive intensity, bag offsets and per-peak
  acquisition slots as a keyword-only full_peaks input. The fit binds it
  to the corpus scan IDs behind Cohort.batch. At read time, reconstruct
  each active memory row from _pack's request indices and raw owner
  positions. Verify that every request for an owner maps to exactly one
  (ordered acquisition bag, hypothesis formula) before attaching its
  evidence. Keep canonical tokens, row support and slot export unchanged.
- The graft returns memory [B,128,512] and a boolean mask [B,128] with
  True for valid slots. The optional pure latent encoder returns
  [B,42,512] and [B,42]. Decoder callers are extent-independent.
  encode_formula continues to return [B,1,512] and an all-valid mask.
- Store a separately versioned adapter state with the checkpoint digest,
  evidence policy and fit binding in its own output namespace. Strictly
  load the original Writer keys. During the graft fit, freeze the decoder
  weights while retaining its gradient with respect to encoder memory.
  The historical objective is a matched encoder control. The targeted
  objective remains c2rank2's separate experiment.

### Observable-region likelihood

The relative-mark log ratio in the graft is an input feature. Each of its
two mark densities normalizes conditional on a recorded peak. Any channel
that exports a **spectrum log likelihood** must also normalize over which
peaks were recorded. A noise or signal gate evaluated at the observed m/z
does not establish that normalization. The same rule applies whether the
conditioned hypothesis is a formula or a candidate graph.

Define the observable bins V(s) from acquisition coverage and known export
rules, shared across candidates on scan s. Use disjoint resolution bins
with an observation law for at most one retained event per bin. If the
readout admits multiple events, it needs an explicitly normalized count
and mark law for those bins. Let d(c,b,s) be the probability of a recorded
event in b, including background and missed detection, and let f(z|c,b,s)
be the normalized conditional mark law, including any atom at the base
peak. For a relative-height mark model, handle base-peak normalization
with a joint observation law or condition on the base-peak reference and
score the remaining marks given that reference. Shared acquisition
nuisance can affect the d's and mark laws. It cannot change across rivals
or turn bin support on and off for one candidate. Observe a bin and its
marks with probability d times f, or an absence with probability 1−d.
With O the detected bins, the bin-level sum is

    log L(c) = sum_{b in O} log[d(c,b,s) f(z_b|c,b,s)]
             + sum_{b in V(s) outside O} log[1 − d(c,b,s)].

Equivalently, add observed log odds, log[d/(1−d)] plus log f, to a
candidate-specific baseline sum of log(1−d) over all observable bins.
Use one form or the other. Combining log odds with only the absent-bin
baseline would double count the observed-bin correction. The factorized
sum assumes independent detection indicators given the shared acquisition
nuisance. Any dependencies introduced by the readout need to be built
into the normalized observation law.

An observed-only score omits the second sum and can reward a candidate
for assigning high detection probability to many bins. Compute the
absence baseline once for the same acquisition and hypothesis, using
shared background and sparse candidate overrides when available.
An out-of-window bin contributes zero. If the scan has an unresolved
top-K export, unrecorded bins may contain censored detections. Score the
known export operation through its normalized truncation likelihood or
omit the absolute-likelihood channel for that scan with an explicit
support flag. Do not infer a detection threshold from its weakest
retained peak. The relative-mark attention feature can still use its
recorded peaks.

**Required unit test for the scoring implementation.** Exhaustively
enumerate a two-bin observation space, each bin absent, detected with
a weak mark, or detected with a strong mark. Use two candidates with
d = (.8,.7) and (.3,.1). Give candidate A conditional weak/strong
probabilities (.25,.75) and (.60,.40) for the two bins, and candidate B
(.50,.50) and (.20,.80). For each candidate, assert the nine probabilities
sum to one within 1e-12 in float64 and the two log formulas above agree
for every outcome. For first-bin strong and second-bin absent the expected
likelihoods are .18 and .135, so the ratio is 4/3. An observed-only term
would yield 4. Score a third bin outside V(s) with an arbitrary changed
candidate probability and assert both results remain identical. Include
a support test that a missing tail from a capped scan does not become
a set of known absences.
