# Fragment-conditioned pooling protocol (2026-10-09)

Status: proposed; documentation only. No implementation, training, profiling or jobs were started.
The next agent owns implementation and execution. Results belong in [ABLATIONS.md](../../ABLATIONS.md),
using the [record format](README.md#record-format). Read [validation.md](../validation.md) before execution.

## Decision and mechanism

Test **fragment-conditioned atom attention in the standalone forward model** first. Keep the graph
encoder, mean summaries, complement, boundary features, enumerated support, ion vocabulary, formula
aggregation, noise model, acquisition FiLM and spectral likelihood objective unchanged.

The current four atom-scoring functions are shared across fragments. Membership changes normalization,
but two retained atoms have the same relative weight in every fragment. A chemistry-dependent query can
change that ordering according to the fragment's boundary, composition and remainder. This is adaptive
attention pooling, rather than a wholesale switch to Graphormer or a claim that averaging contextual
states is intrinsically wrong. [Current implementation](../../src/casmi/forward/model.py#L197).

**Hypothesis:** adaptive weighting preserves structural distinctions that the existing shared weights
lose, improving intensities on masses shared by competing isomers. The local isomer diagnostic attributes
38% of losses to shared-peak density and finds identical ion-formula support on 69.7% of observed weight
in lost pairs; these motivate the mechanism, not a causal guarantee. [Evidence and alternatives](../../reports/CASMI%20fragment%20scorer%20architecture.md).

**Prediction, recorded before implementation:** the treatment improves fixed-list, same-formula ranking
over a freshly trained matched control; rescues should remain on pairs with mostly shared support.
Higher likelihood without ranking improvement fails this prediction. A gain explained only by extra
capacity remains a useful engineering result but does not identify adaptive weighting as its cause.

Do not combine this first test with fragment-set attention, broader hydrogen shifts, a ranking training
loss, a new encoder, natural-product release, or external checkpoints. Those would change other
mechanisms. No eligible released GLACIER checkpoint was established in the [provenance audit](../../research_notes/CASMI%20fragment%20scorer%20architecture/glacier_evaluation.md).

## Proposed representation

Retain four pooling heads and their 64-dimensional values. Project contextual atom states once into
four 32-dimensional keys; reuse keys and the existing values across fragments. Construct each fragment's
query with a shared MLP, width 256 and output width 128, from its six existing non-attention blocks:
inside mean, complement mean, boundary embedding, formula embedding, cut-count embedding and global
molecule state. Split the output into four 32-dimensional queries. Do not feed observed peaks or truth
labels into the query.

For atom a, fragment f and head p, use plain scaled dot-product attention with the existing atom score
as an additive bias:

```text
base[a,p] = 10 * tanh(pool_q(atom_state[a])[p] / 10)
score[f,a,p] = base[a,p] + dot(query[f,p], key[a,p]) / sqrt(32)
weight[f,:,p] = softmax(score[f,:,p], restricted to member atoms)
pooled[f,p] = sum_a weight[f,a,p] * value[a,p]
```

Concatenate the four pooled heads and retain the existing seven-block fragment MLP. Zero-initialize
the query MLP's final projection while giving keys nonzero initialization: with query zero, the new
pool must reproduce the original weighted average for identical shared weights, up to numerical
tolerance. This offers a meaningful implementation invariant; it does not prescribe warm-starting
training. Use a stable masked softmax; padding fragment slots must produce zero pooled values rather
than NaNs from an all-masked row.

Acquisition conditioning stays in the existing downstream FiLM. Moving it into queries would multiply
pooling work across spectrum–fragment pairs and change the mechanism; defer that contrast.

## Arms and training

First run one complete, deterministic recipe per arm:

| Arm | Change |
|---|---|
| `fcp_ctl` | Current pooling, fresh matched training |
| `fcp_query` | Add fragment queries and keys as specified above |

Both arms use the same eligible competition corpus, identity exclusions, sampling, common-parameter
initialization, optimizer, schedule, batch exposure and checkpoint rule. Start from scratch. Production
`runs/forward/v2/best.pt` is an additional practical reference, not the matched causal control.
Copy identically initialized shared tensor states between arms or isolate initialization streams;
adding modules changes subsequent random draws, so matching the configuration alone does not match
initialization. Re-establish the same training random state after construction so new-module draws
do not alter sampling or dropout. This does not freeze the trunk: both arms train it end to end.
Construct clean configs from the [v2 recipe](../../runs/forward/v2/config.json): its saved top-level
`shape` is output metadata, not an accepted `TrainConfig` field. Keep the full 30-epoch schedule,
learning rates and EMA settings; do not substitute a shortened training run for the experiment.

**Selection work is required in both arms.** The current forward trainer selects and autoculls only on
raw/EMA validation likelihood. Add a fixed-list development ranking evaluator and select checkpoints
on the equally weighted mean of NP C2, NP C3, PUB C2 and PUB C3 MRR@25. Use exactly the same evaluator,
cadence and raw/EMA eligibility in both arms. Log likelihood separately. Retain resumable state and
inference snapshots at the existing half-epoch evaluations; compute ranking before discarding a
potentially useful checkpoint. Cull from a preregistered ranking plateau, not density alone. Freeze the
plateau tolerance/patience after inspecting the existing development evaluator's precision and before
training; do not tune it independently per arm.

Before training, freeze development query identities from the existing 102-query NP folds 0–1 and
400-query PUB development manifests. Map them to the **real W1 guided shortlist**, without inserting
truths. Reserve the remaining NP/PUB query identities for the final outer comparison. Verify these
populations and all acquisition/metric-key exclusions against actual manifests: historical counts
are lookup expectations, not permission to manufacture missing IDs. The outer queries must not select
checkpoints or hyperparameters. C1 is included in final regression checks, not the selection objective.

## Compute and correctness requirements

Keep atom keys/values shared; do not materialize per-fragment copies of width-256 atom values. V2's
recorded shape has 2479 chunks, 256 fragment slots/chunk and 256 tokens/row. A full four-head score
tensor has about 650 million entries, or 2.60 GB in FP32 before gradients and temporaries. Use fused or
tiled masked attention with bounded temporary storage and GPU-side packing. Avoid a Python loop per
fragment or atom and redundant molecular encodings. Keep BF16/compiled/CUDA-graph execution supported.

Queue all GPU work and substantial preprocessing through `mlq`; inspect shared jobs and do not
interrupt them. Profile realistic full batch shapes before decisive training. Measure step throughput,
peak memory, candidate throughput and tail latency; profiling is feasibility evidence, not quality
evidence. Aim for ≤1.5× control scoring cost and ≤1.5× control training time at matched exposure. If
that fails, redesign the kernel or explicitly amend the cost budget before training rather than
silently shrinking the data or changing only one arm's batch regime.

The [v12 execution constraints](v12-plan.md#constraints-carried-over) cap jobs at 29 minutes. Forward
training has exact `run_dir/last.pt` resume but no graceful session-duration option; `best.pt` is not a
resumable checkpoint. Implement graceful roughly 25-minute session checkpointing if needed. Preserve
optimizer, EMA, sampling progress, autocull state and the full schedule across sessions. Do not assume
the inverse trainer's session flags exist in the forward trainer.

Extend [forward tests](../../tests/test_forward.py) with zero-query baseline parity, changed relative
weights for shared atoms under different fragment queries, member-mask/padding invariance, consistent
atom permutation, finite gradients, and captured/compiled agreement. These test the proposed mechanism
and numerical contracts. CUDA checks also go through `mlq`.

## Frozen evaluation and gates

Before compute, record the checkout and hashes of configs, corpus/split identities, query acquisitions,
metric keys, fragment cache, candidate lists and all fitted dependencies. Use separate output paths;
never overwrite historical W1 scores. Main and omni worktrees have differed in metric and evaluator
behavior; pin compatible scoring/readout code rather than mixing live versions.

The starting W1 artifacts under `data/eval_v2g/` are:

```text
pool.parquet
shortlist_v3_frag_nosid_f.parquet
ranked_v3_frag_hn_nosid.parquet
scores/fwd_v2_pk.parquet
scores/fwd_v2_readout.parquet
ranked_v3frag_g_s2.parquet
```

Use [feval.sh](../../data/tmp/v12/fwd/feval.sh) as a scoring/readout interface reference and
[fit.sh](../../data/tmp/v10_g/fit.sh) for W1 stage-2 dependencies; neither is a new frozen protocol or
safe-to-run unchanged command. Record per-peak evidence for both arms. Compare likelihood alone,
matched learned readouts, W1 replacement of its forward evidence, and W1 with the new score added.
Fit readouts and rankers inside outer folds using the existing nested-audit machinery; disclose the
historical stage-1 → guided-reference → pool residual.

Report top-1, MRR@25, same-formula margins, rescues/losses, support/failure counts and cost separately
for NP/PUB C2/C3, with C1 regression checks. Missing or unusable truths count as zero on the all-query
measure; common-supported comparisons are diagnostic. Paired resampling unit is query/molecule.

**Continuation screen:** development macro MRR@25 improves by at least 0.015 over `fcp_ctl`, with neither
NP nor PUB C2/C3 aggregate down by more than 0.01. These are practical compute gates, not an assumed
effect size or significance threshold. Passing warrants outer evaluation; it is not deployment evidence.
A smaller gain with useful precision can be recorded as inconclusive and used to revise a future
protocol explicitly, rather than retrospectively changing this gate.

**Deployment gate:** on the reserved outer queries, require a paired W1 gain of at least +0.008 averaged
over the frozen composition posterior, PUB regression no worse than −0.005, a positive lower bound of
the paired 90% interval, and the declared cost budget. Run eight new matched stage-2 jitter fits following
the historical procedure for ranker sensitivity, plus mixture sensitivity at C3 shares 0.1/0.2/0.39;
do not reuse historical fitted boosters or confuse fit jitter with
independent neural-training replications. Refit the control under identical nesting and selection.
Report reduced outer sample sizes and selection uncertainty. A result too imprecise to meet the gate
is inconclusive. No automatic Kaggle submission is part of this plan.

## Conditional follow-ups and handoff

If adaptive pooling helps, run a capacity-matched constant-query/PMA-style control before claiming
that fragment conditioning caused the gain. Then ablate the direct inside/complement mean blocks
from the final fragment MLP while retaining query construction; that tests redundant direct summaries.
A separate query-input ablation is required to claim a representation that does not depend on means
at all. Preserve boundary sums: they summarize up to three cuts and are not interchangeable with
mean atom pooling. Treat every follow-up as a new frozen contrast.

Only after this mechanism supplies useful evidence consider bounded fragment-set interaction or
acquisition-conditioned queries. Do not launch an all-pairs Transformer over 8192 fragments.

The executor's first deliverables are implementation plus focused tests, full frozen manifests and
accepted configs, ranking-selection/session support, and a compute-feasibility record. Append protocol
amendments before runs and preserve failed attempts. End with matched ranking and marginal W1 evidence,
not a selected likelihood or attention visualization. Update maintained research context with the
measured scope and unresolved explanations.
