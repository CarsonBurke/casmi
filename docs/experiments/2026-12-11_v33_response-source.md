---
date: 2026-12-11
line: v33
arm: response-source
status: completed
result: "626 source-excluded vs matched mixed training pairs. Near timsTOF single .62971 vs .65272, Δ −.02301 [−.05718,+.01058] on 239, all timsTOF −.01166 [−.01785,−.00554] on 2,829. Alternate-energy references .94222 single on 225 near."
topics: shortcut-leakage, instrument-shift, eval-protocol, training-recipe
code: scripts/v33/response_source.py
scratch: data/tmp/v34_response_source_20261211/
---

## 2026-12-11 · Remove Enveda as a training source

The [16,850 pairs](2026-12-11_v33_paired-ion-teacher.md) come from
training skeleton fold 1. Within this pool the [response judge](2026-12-11_v33_response-judge.md)
found 2,829 internal fold-zero timsTOF pairs, 239 close (Morgan ≥.50).
The [independent checks](2026-12-11_v33_response-checks.md) found one
possible shared acquisition, outside near. [Earlier inverse work](2026-11-22_inverse2_item-1-red-team-and-the-rival-membership-test.md)
found the instrument token was a library selector. The [earlier
replicate analysis](2026-11-20_legacy_matched-real-spectrum-replicates-and-candidate-list-ceilings.md)
used a different population. [Acquisition transport](2026-12-03_c3_modular-np-assembler.md)
found thousands of molecules measured in two domains. Both endpoints
need such measurements for balanced paired evidence.

Keep the original 3,204 local diagnosis pairs in signed file order for
the [response reader](2026-12-11_v34_response.md). The prespecified
source target is its timsTOF subset. Exclude all Enveda sources from
fit. Audit any nominal non-Enveda owner with an Enveda acquisition in
the registered raw library. Also report a stricter cut dropping whole
training chemistry components when either endpoint anywhere in one
has such exposure. No held component may enter training, normalization,
warm starts, early stopping, calibration or selection. No pretrained
Forward physics features, in-sample local_query predictions, source IDs
or pair-order features in this fit. Learned Forward weights excluded
the paired owners but could have seen the source. Exact emission-path
features and acquisition context are separate measured inputs.

Before counting, expect ~1,658 potential non-Enveda training pairs,
fewer than 1,500 surviving component exclusion and fewer than 125 near.
Predict fewer than 800 effective independent timsTOF pairs under equal
pair weights and perfect within-component dependence, <50% with an
exact recorded CE vector and carrier in support, and <10% of close
pairs with analogous paired chemistry at Morgan ≥.50 after excluding
Enveda. Quantify components, effective sample size, acquisition match,
nearest endpoint and paired overlap. Do not attribute source shift to
instrument alone. Compare only against signed original local roles.

Within the source target, search paired repeat acquisitions of the same
owners at a matched alternative condition. Require agreement of both
repeat endpoints on source, domain, ion, charge and recorded energy.
Separate identical condition, changed energy, and cross-source repeats.
Choose once by metadata in stable scan order before reading spectra.
Check physical copies and exclude them from the replicate diagnostic.
Measure how often one original acquisition is closer to its own
alternative than to the rival alternative, using fragment entropy,
ties half. This reference advantage is an empirical diagnostic with
access to both identities. It is not an upper bound on anything a
learned model could achieve. Predict <20 cross-source repeats,
>500 other-energy pairs and weaker accuracy on close structures.
Diagnosis reuses the internal fold-zero questions. No leaderboard,
reserved owners, held confirmation, model predictions or ranking.

Inventory projection under cpujob 2 CPUs, 3G cap and 34s. Minimum
one metadata and signed pair read, .2 CPU-s and .09 GiB. Predict 1–5
CPU-s, .002 CPU-h and .6 GiB RSS. Measurement build 2 CPUs 5G cap
75s, minimum 2 CPU-s and .35 GiB for indexed metadata, sparse 2,048-bit
fingerprints, one pass per eligible pair and repeat scans, ~20 million
fingerprint intersections. Forecast 9–35 CPU-s, .010 CPU-h and 2.9 GiB
RSS including maps, 1.2 GiB anonymous. Fixture tests 2 CPUs 3G cap
44s, floor 1 CPU-s and .2 GiB for imports, forecast 3–14 CPU-s, .004
CPU-h and .75 GiB. Zero GPU-s. Publish only role masks, aggregate
descriptions and diagnostic pair indices at the registered path.

### 2026-12-11 · Inventory and source rule before measuring repeats

36698 identified 1,658 non-Enveda training pairs by library, 1,557 of
them from pluskal_ms2. The separate extension-only spectrum table has
only 179 rows on these owners. In that extension every contributor or
accession containing Enveda also had an Enveda library name. Its rows
alone cannot certify the original base. Use the complete 2,579,713-row
`spectra_store/meta.parquet` (both original and extension), selecting
only the 33,700 participating owners' library and domain rows. Base
data has no contributor field. Reject an entire training component
whenever any of its participating owners has any raw Enveda or timsTOF
acquisition, including other measurements absent from clean epochs.
Exclude components also for any raw copy of an internal diagnosis
acquisition among remaining training pairs. The independent copy flag
was in the Pluskal control. The 1,658 train-only-source count is a
sensitivity ceiling. Primary fit is the stricter component cut above.
No score-based removal of diagnosis rows.

In case both members have no shared cross-source condition, additionally
use each available non-Enveda same-ion scan independently against the
two held timsTOF spectra. Keep these diagnostics out of every fit.
Prioritize matching energy, then lowest scan ID. File order is not a
date. Use the same adduct and charge throughout. Prefer an alternate
matching recorded energy when multiple other-library pairs exist.
Require no selected alternate to be a physical copy on either side.
Use paired noncopy alternatives only for the repeat diagnostic. No
reuse as model training data. Inventory CPU .40 s, .14 GiB peak RSS,
no GPU. Remaining estimated resources unchanged.

### 2026-12-11 · Input result and frozen model comparison

36738 used 10.26 CPU-s, 2.14 GiB peak RSS, .91 GiB anonymous, no GPU.
[Audit](../../data/tmp/v34_response_source_20261211/audit.json) and
[embargo](../../data/tmp/v34_response_source_20261211/embargo.npy)
fix 626 train pairs across 524 components including 106 close pairs.
The [3,204 signed diagnosis rows](../../data/tmp/v34_response_source_20261211/diagnosis.parquet)
are unchanged. The 1,658 non-Enveda candidates fall to 1,597 when
requiring exclusive owner provenance, then 626 after full component
exclusion and the single possible copy's training component. Among
the 626, 527 are Pluskal. This stringent restriction tests absence
of Enveda scans and their selected chemistry components together.

| Input comparison | All target | Near target |
|---|---:|---:|
| Enveda timsTOF pairs | 2,829 | 239 |
| Distinct components | 1,062 | 196 |
| Effective pairs at full within-component dependence | 416.34 | 163.67 |
| Same nominal carrier somewhere in fit | 2,829 | 239 |
| Same carrier and reported energy vector | 1,950 | 162 |
| At least one endpoint at T≥.50 to any fit endpoint | 92 | 8 |
| One whole fit pair matching both endpoints at T≥.50 | 1 | 0 |

Effective count is N² divided by the sum of squared component sizes.
Nominal energies overlap more than expected, but instrument coverage
is zero by construction. Source, acquisition and chemistry are
confounded. The [diagnostic-only replay](../../data/tmp/v34_response_source_20261211/replicates.parquet)
found no exact repeated conditions and one complete same-ion public
pair, outside near. Fifty-six same-ion public scan alternatives cover
55 pairs, just two near endpoints, none with an earlier file index or
matching reported energies. The public-reference estimate is too sparse.
Among changed-energy same-source references 2,668 pairs survive one
physical copy rejection. Fragment entropy accuracy is .99297 single,
.98576 both. Among 225 near pairs it is .94222 single and .88444 both.
The alternative references are spectra for both structures and may
share acquisition series. This does not identify independent-repeat
noise or a ceiling for models without references.

Before model execution fix one source-excluded fit and one deterministic
mixed-source fit. Both have 626 pairs, 106 near and 10 epochs under the
unmodified V34 training function. Draw mixed from nonzero components
excluding every training component with a potential copy. Within each
similarity interval cut at .25, .50, .70 and paired peak count interval
cut at 48 and 72, retain exactly the number in the strict fit, sorted by
a fixed hash of signed pair ordinal. Do not use targets or prediction
quality for control selection. The adaptation is fixed before comparison.
Use only paths, edit and query context. Train and normalize from scratch.
No prior inputs, no physics weights and no external initialization. Take
one final checkpoint at ten epochs and bind all 3,204 margins before the
judge. No prediction-based selection.

Primary contrast source-excluded minus matched mixed single-acquisition
accuracy on the 239 near timsTOF pairs. Report both-correct, exchange,
logistic loss and the entire target, non-target and condition-matched
sensitivity. Component-resample the paired differences 4,096 times.
Expect lower pure-source accuracy on the primary comparison by .01–.07
and a larger all-target deficit. This is a small control with 30 updates
per arm, no claim about scaling. These are previously exposed development
pairs. This is distinct from the original unrestricted physical model.

Reproduction jobs under the shared queues. Real CPU loader verification
and synthetic checks 2 CPUs, 4G host, 54s. One signed 1.4 GB read and
two selected projections, floor ~3 CPU-s and .7 GiB runtime plus mapped
inputs. Predict 6–20 CPU-s, .006 CPU-h and 2.7 GiB RSS. Lead-only GPU
launch via mlq and gpuscope, 2 CPUs 4G host 6 GiB VRAM 58s. Run
`python -m scripts.v33.response_source_fit`. Minimum one signed read,
60 training updates and four held forward passes in batches of 512
scans. At ~1.4M fit query peaks over both graph branches, plus held
projections, ~2 TFLOP and tens of GB of traffic, the arithmetic floor
is <1 active GPU-s. Predict 2–10 GPU-s of kernels and 6–24s lease,
7–25 CPU-s (.007 CPU-h), 2.8 GiB host RSS including maps vs .9 GiB
runtime plus files and batches, 1.5–3 GiB VRAM vs ~.8 GiB including
CUDA runtime. Publish data/tmp/v34_response_source_fit_20261211/.
Judge via cpujob 2 CPUs, 3G, 32s, floor one pinned tape and component
counts, .6 CPU-s plus imports, .2 GiB. Estimate 3–10 CPU-s, .003 CPU-h,
.8 GiB RSS and 0 GPU. No other model outputs.

### 2026-12-11 · Frozen comparison and follow-up question

36764 authenticated both CPU projections in 7.50 CPU-s and 2.09 GiB
peak RSS, .83 GiB anonymous. 36773 passed eight fixtures in 2.14 s
pytest, .43 GiB anonymous. Strict and mixed train 626 pairs including
106 close in each, overlap 102, Enveda measurements 0 versus 332,
32,969 versus 34,971 selected training peaks. Every nonfit peak and
pair is excluded from learned norms, targets, weights and the optimizer.
The loader drops unused pairs before tensorization. Diagnosis uses
only the explicit original 3,204 positions. No score differences on
the simultaneous acquisition-order permutation and structure swap.
Lead-launched 36774 froze [both fits](../../data/tmp/v34_response_source_fit_20261211/receipt.json)
in 5.43 s including 1.96 s authentication and 1.65 s preparation,
5.97 CPU-s, 3.03 GiB RSS (mapped inputs and CUDA startup explain the
.23 GiB above forecast), 1.55 GiB anonymous, .66 GiB GPU allocation,
.93 GiB GPU reserve. Final objectives .71420 and .63322 respectively.

36780 graded that [signed prediction tape](../../data/tmp/v34_response_source_fit_20261211/predictions.npz)
with receipt b66ddce82cf38ea48f2ae984bc2a7bc7e57a481553c988b8e4c6fd85bcfc27e2,
2.51 CPU-s, .27 GiB RSS and .12 GiB anonymous. [Comparison](../../data/tmp/v34_response_source_20261211/contrast.json)
uses pair-weighted means, half credit for single-direction ties, strict
both and strict exchange. Brackets are pointwise paired component
bootstrap 95% intervals from 4,096 draws.

| One acquisition | Pairs | Excluded | Mixed | Excluded − mixed |
|---|---:|---:|---:|---:|
| Near timsTOF, primary | 239 | .62971 | .65272 | −.02301 [−.05718,+.01058] |
| All timsTOF | 2,829 | .90465 | .91631 | −.01166 [−.01785,−.00554] |
| Other libraries | 375 | .88267 | .88400 | −.00133 [−.01837,+.01598] |
| Near, other libraries | 22 | .63636 | .63636 | .00000 [−.11364,+.11364] |
| Near timsTOF with nominal carrier and CE in strict fit | 162 | .62654 | .65741 | −.03086 [−.07229,+.00891] |
| Remaining near timsTOF | 77 | .63636 | .64286 | −.00649 [−.07237,+.06410] |

Near timsTOF both-correct .32636 versus .35983, exchange .73640 versus
.71548 and single logistic loss .66352 versus .60886. Both accuracy
intervals include zero. Loss rises .05466 [.01301,.09761]. Across all
timsTOF both-correct falls .02474 [−.03644,−.01314] while exchange
differs −.00106 [−.00727,+.00517]. The primary comparison does not
establish the sign of the source effect. The smaller all-target gap
opposes the forecast of a larger penalty. These exposures differ along
additional chemical and acquisition axes, and no test here isolates
training-source causality or the asymptotic effect of more training.

Follow-up after seeing the gap between one- and two-scan results.
Decompose logistic loss into response-only loss and the incremental
effect of the shared pair offset. Predict the incremental term explains
most of the all-target gap. This requires the companion acquisition and
can never be used to improve a single-acquisition grade. Keep the frozen
fits. Same CPU judge and test budgets, no GPU.

### 2026-12-11 · Common directional skew on the frozen scores

36791 [decomposed the one-scan loss](../../data/tmp/v34_response_source_20261211/decomposition.json).
For independently acquired X-minus-Y margins s on X and t on Y, write
d = (s − t)/2 and b = (s + t)/2. With L(z) = log(1 + exp(−z)), single
loss is the average of L(d + b) and L(d − b). Subtract L(d) to measure
the incremental cost of the two directions sharing a score offset b.
This exact decomposition uses both queries in the judge. The offset
could arise from common peaks, condition, chemistry or interactions.
It does not establish a structure-only prior.

Across 2,829 timsTOF pairs 95.7% of the +.05441 single loss difference
is the offset contribution +.05209 [.03862,.06664]. Response-only loss
differs +.00232 [−.00344,+.00776]. Across 239 near pairs the difference
splits +.02690 [.00199,.05369] response-only and +.02776 [−.00491,+.06186]
offset. Thus the broad exchange measure can conceal substantial
one-direction errors. On near pairs the offset alone leaves half the
loss difference unexplained. These post hoc intervals are descriptive.

36790 passed all ten role, copy, compaction, leakage and score fixtures
in 1.92 s pytest and .46 GiB anonymous. 36791 used 2.08 CPU-s, .30 GiB
RSS and .11 GiB anonymous. The audit files total 275,893 B and the
frozen comparison packet 793,762 B. Reproduce with
`python -m scripts.v33.response_source` on the registered data,
`python -m scripts.v33.response_source_fit --verify-inputs` for the
CPU projection, and the same command without the flag on the GPU.
Run `python -m scripts.v33.response_source_judge --receipt SHA256`
on the frozen packet. Add `--decompose` for this extra diagnostic.
All producers refuse to replace a published result.
