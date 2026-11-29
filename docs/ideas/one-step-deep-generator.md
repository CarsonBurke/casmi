---
idea: one-step-deep-generator
title: One-step structure generation with depth in the network, not in edit rounds
status: open
since: 2026-11-27
pitch: write the whole structure in one forward pass (or a few distilled latent-diffusion steps) from a deep spectrum-and-analog trunk, so capacity buys accuracy without inference rounds
topics: generation, architecture, writer
---

# One-step structure generation with depth in the network, not in edit rounds

## Claim

From the user (2026-11-27): "not sure if we need a bunch of edits, feels like we should be able to one-step this
stuff (though that may need depth). And maybe latent diffusion or such will help. We don't want to increase
inference a bunch of marginal gains."

Iterative editors (SpecWorld's Editor, EditSearch, GRPO-refined writers) pay for accuracy with inference rounds:
propose, score, edit, rescore. Each round re-reads the spectrum through the same trunk, so the rounds mostly
re-derive what a deep enough network could compute once. Put the depth in the network instead. A deep trunk reads
the query's scans and its aligned library analogs, and a generator writes the whole structure in one pass, as a
graph or as a latent decoded once. If the posterior over structures is multimodal, generate in a learned molecular
latent with diffusion or flow matching, then distil to one or a few steps (consistency or rectified-flow
distillation) so serving stays one pass. The samples are drawn in parallel, not in sequence, and ranked by a
confidence head trained on them (`rollout-confidence-head`).

At the ceiling this replaces the writers, the CoreDecorator and the edit loop with one generator whose inference
cost is a fixed number of passes. It also makes the samples diverse by construction (latent noise) rather than by
temperature on a token sequence, which spends samples on invalid SMILES and tautomer copies.

## First test

The generator at matched serving cost against the incumbent writers and the editor: distinct metric-key hits at
K = 16 and 48 on W1 disjoint, NP500 and H1. Inference time per query is reported with every number.

## Attempts

### 2026-11-27: conditional whole-graph VAE (gen-v1)

The formula fixes heavy-atom slots, and a continuous latent correlates the charges and every bond
in a single six-block decoder pass. The decoder reads shared spectrum and peak-shift states. It
uses a graph posterior for supervised training and samples the prior in serving. A controlled
fixture emits cyclohexane from C6H12, outside the bounded edit menu from 1-hexene. Its weights
were constructed for the fixture, so the result establishes graph reach in the implementation.
The [experiment](../experiments/2026-11-27_specworld_gen-v1.md) records the signed fit and blind reads.

Failure locus: pending (held validity and exact-key recall determine the first learned read).

### 2026-11-27: gen-v1 completed

After 133,600 signed updates the held loss plateaued at .512936. The checkpoint
sampled five Murcko scaffold keys absent from the packed fit, but only 17 of
54,864 blind draws passed exact-formula validation and none hit the truth. All
768 packed targets rendered exactly in the held control. The posterior mean
disconnected 672/768 graphs and the prior disconnected 1,519/1,536. Prior edge
recall dropped from .726 to .427 relative to reconstruction. See the
[experiment](../experiments/2026-11-27_specworld_gen-v1.md).

Failure locus: implementation (marginal bond readout rarely produces a connected
whole graph, with a further loss of bond accuracy when sampling the prior).

### 2026-11-27: gen-v2 oracle gate

A formula-indexed graph autoencoder reconstructed 2,764/2,773 locked signed keys
exactly and with valid connected formula. All successes took the direct certified
path. The nine fallback solves timed out, seven at 41 or more heavy atoms. The
[oracle gate](../experiments/2026-11-27_specworld_gen-v2-gate1.md) qualifies the
decoder for a separately fitted spectral latent prior.

Failure locus: implementation (residual large-graph reconstruction and projection latency).

### 2026-11-27: gen-v2 spectral latent flow

The [locked development read](../experiments/2026-11-27_specworld_gen-v2-flow.md)
reconstructed 763/768 oracle queries exactly. The distilled student used one
field and one decoder pass. Across formula, spectrum and analog conditions it
reached zero exact keys at 16 draws and roughly 0.6% formula-valid yield. The
four-field teacher also reached zero exact keys, with 1.07% valid yield.
The raw analog student and teacher disconnected 9,076 and 6,379 of 12,288
draws. Projection timeouts raised sampled latency to about 294 ms/query.

Failure locus: implementation (the learned prior misses the narrow geometry
where the certified decoder reconstructs connected chemistry, and the
bounded fallback rarely rescues its output).
### 2026-11-27: supervised fixed-menu graft generator

On matched blind raw draws, the graft generator reached 19.59%/20.96% at @16/@48 on W1 disjoint
and 5.40%/5.80% on NP500, against 54.44%/64.46% and 10.20%/15.40% for V5. Its single-pass
distinct draw recovered the entire legal-menu ceiling on each panel, including z_np. The menu
contained the truth for only 22.10% of W1 disjoint, 6.00% of NP500, and 0.98% of z_np. The measured
loss is specific to the fixed graft action space and its prepared cap. [Generator record](../experiments/2026-11-27_specworld_generator-v1.md)

Failure locus: implementation (the fixed menu excludes most held truths).

### 2026-11-27: Formula-constrained autoregressive control

[Gen-AR-V1](../experiments/2026-11-27_specworld_gen-ar-v1.md) estimates how much generation ceiling comes from the graph bridge's factorization. The control writes atom states and backward bonds directly, with exact formula, connectivity and valence masking, and reads the shared spectral state, Module-1 posterior and admitted analog atoms. It can leave a single-graft neighborhood.

Failure locus: pending. the locked conditioning ladder and paired blind comparisons.

### 2026-11-28: Blind result for the autoregressive control

The [plateau-fit control](../experiments/2026-11-27_specworld_gen-ar-v1.md) produced distinct structures outside the graft menu and recovered six W1 and three NP500 exact keys there at 48 draws. It fell far below V5 on the full blind panels. On locked development, its donor-conditioned gain was concentrated among queries with an admitted donor.

Failure locus: unexplained. Valid graph yield and broad off-menu sampling localize the observed shortfall to exact-key selection under the blind inputs. The graph factorization, signed measured-only training and donor roles vary together in this comparison.
### 2026-11-28: gen-v3 discrete analog bridge

A formula-indexed Pairformer denoises all heavy-atom pairs and formal charges in
three batched evaluations. Its condition uses a shared spectrum encode, a
frozen 8,192-bit posterior fitted outside all generator-held keys and copy
roots, and up to four admitted molecular donor graphs. Bounded spanning-tree
and valence repair certifies each issued graph against the known formula. The
registered supervised fit reached plateau at 48,800 updates and 13.189 signed
owner passes. The locked score tape contains all four K16 arms on 768 owners.
The full-condition neural path averaged 3.687 ms/query on a 5090 before
chemistry, with 1.405 ms/query input collation. The chemistry and exact-key
read waits on CPU admission. [Experiment record](../experiments/2026-11-27_specworld_gen-v3.md)

Failure locus: implementation (the measured shared-card training path fell short of the GPU activity target).

The locked chemistry read reached 5/768 raw and 10/768 projected exact keys
in the full-condition arm. Projection raised formula-valid draw yield from
5.05% to 99.85%. It added 65.79 ms/query to an 8.15 ms raw path. The
donor-graph arm gained five and lost four projected exact hits on the 452
donor-covered owners compared with spectrum plus posterior. [Locked record](../experiments/2026-11-27_specworld_gen-v3.md)

Failure locus: implementation (raw argmax disconnected most draws, and bounded chemical repair dominated latency).

### 2026-11-28: frozen Gen-v3 oracle copy

Direct truth alignment and chemistry recovered 768/768 exact keys. With the
same drawing as its sole molecular donor, the first learned evaluation
recovered one raw key at K1, and the full bridge recovered 52 raw and 65
projected keys at K16. Masking four positive donor bonds reduced those K16
counts to 16 and 27. [Experiment record](../experiments/2026-11-28_specworld_gen-v3-bridge-diagnostics.md)

Failure locus: implementation (the first learned field deleted 39.7% of observed truth-donor bonds even with identity alignment, before stochastic resampling or projection).
### 2026-11-28: Catalogue-absent proposal envelope

On z_np, the native catalogue has zero of 204 truth keys [0.00, 1.85%]. The tested catalogue, fixed graft menu and guarded eight-donor two-edit routes leave 194/204 out (95.10% [92.04, 98.03]). Even if the nearest V4 analog can take any sequence of four registered tailoring actions, formula arithmetic alone admits at most 51.96% [44.77, 58.83]. Covering the remainder requires different seeds or a proposal grammar with broader support. The archived 48-attempt V5 and autoregressive results reach 3/204 and 0/204, respectively, so representational access alone has yet to yield useful probability on these truths.

Failure locus: inputs

[Ceiling audit](../experiments/2026-11-28_lead_ceiling-audit.md)

The same audit's expanded approved catalogue lookup reaches 24/204 z_np truths. Combining it with the local menus still leaves 173/204 out (84.80% [79.60, 89.22]). This gives the remaining proposal gap against the wider audited universe.

The released Gen-v3 bridge initialization measured by the audit places 61.81% [58.76, 64.98] of retained z_np bonds in conflicting atom slots. This measures the released fixed-slot alignment and can include ordering error between equivalent atoms. The model can overwrite all transferred bonds. The result motivates assessing information transfer after an element-preserving alignment under the same held donor guard.

### 2026-11-28: Gen-v4 learned seed preservation

A three-evaluation seeded Pairformer reached its fixed selection plateau at 24,000 updates. Raw exact copy was 312/768 at K1 (40.63%, Wilson 95% CI [37.21%, 44.14%]). On 56 retrospectively selected near analogs, the bridge reached 3/56 exact after projection at K16 versus 5/56 for the frozen posterior-only read. The paired difference was −3.57 pp [−14.29, +5.36]. The measured/AR-proxy mixture and existing archive do not supply the deployed C3 comparison. [Experiment record](../experiments/2026-11-28_specworld_gen-v4-c3-seeded.md)

Failure locus: implementation. The final learned field changed 4,681 correct bond labels on oracle identity seeds, with zero charge errors. The positive-only corruption control disclosed missing edge locations, yielding a nonmonotone dose curve. The copy gate keeps blind evaluation and structure-prior pretraining sealed.

### 2026-11-28: Frozen-field timestep and keep/change probe

The frozen late field recovered 678/768 exact keys on untouched oracle seeds, versus 312/768 after scheduled draws fed back into the model. A one-field keep/change head cleared the identity threshold at 757/768. The positive-only mask case at dose one reached 764/768, so the full observed curve missed the registered monotonicity requirement. Fully observed synthetic switches yielded a net gain of three exact structures over keeping the seed among 377 cases. [Experiment record](../experiments/2026-11-28_specworld_gen-v4-fixed-point.md)

Failure locus: training-signal. The fixed-point probe preserved most correct bonds and left observed switch repair weak. The corruption fixture still exposed the missing bond positions at low doses. The one-pass frozen-backbone result keeps a long fit gated.

### 2026-11-28: Historical W1 C3 seed distances

Among 220 historical C3 shortlist misses, the oracle nearest of the archived acquisition-admitted generator candidates and V4 measured analogs was certified within six graph changes for 60, beyond six for 142 and unresolved for 18. A separate standalone Writer V5 archive already contains 107 exact truth keys. Its oracle nearest was within six in 55 of the 113 cases where its prefix lacked the truth. [W1 distance experiment](../experiments/2026-11-28_specworld_w1-c3-seed-distance.md)

Failure locus: inputs. Under the audited routing and seed sources, local repair has limited reach across the W1 misses. Wider archived candidates put substantially more truths and near graphs within reach when their queries and candidates can be selected. The historical audit supplies no permission or clean ancestry for a new training tape.

### 2026-11-28: Gen-v5 combined keep and three-pass repair

A single supervised fit with visible wrong labels and self-fed graph states passed the locked identity and switch gates. It copied 736/768 oracle seeds and recovered 146/377 dose-four switches at raw K1, versus 73/377 for Gen-v4. On the 55 historical W1 oracle near seeds at K16, Gen-v5 recovered zero raw and projected truths, versus one and two for Gen-v4. Warm query latency was 18.67 ms including projection on the historical cohort. [Experiment record](../experiments/2026-11-28_specworld_gen-v5-combined-repair.md)

Failure locus: training-signal. The keep decision retained 45 non-exact historical seeds and reduced exploration on those queries to one distinct structure. The observed switch gain measures synthetic local repair. The historical comparison supplies no evidence on broad de novo reach.

### 2026-11-28: natural-product Writer V5 structure prior and far conditioning

The archived AR control lost its matched-cost comparison to the earlier
Writer V5 on z_np and W1 disjoint. Use the clean native V5 decoder family
for a matched graph-only pretraining dose comparison at fixed spectral
fine-tuning. The formula-only admission releases 320,401 measured-free
structures. The six-edit preflight retains four certified donors for
236,130 of 236,189 fit owners. Drop whole donor contexts and condition
the same decoder on the clean V5 spectrum states and the V4 8,192-bit
posterior. Strict grouped decoding checks atom inventory, hydrogen,
local valence and syntax. The fixed draw caps and timed read use
[the registered W1 far-only and z_np cohorts](../experiments/2026-11-28_np-denovo_prior-dose.md).

Failure locus: implementation. The current representation still issues
tokens sequentially and shares the native spelling and length support.
The admission and grammar checks establish trainable and issuable
inputs. This attempt needs a plateau-qualified reach and timing read.

### 2026-11-28: group autoregressive decode and share blind budget prefixes

The timed native Writer V5 control now encodes each formula route once
and measures 64/128/256/512 from successive GPU and chemistry prefixes.
Interleaved width 32 was 2.31× faster than width eight at the same
8,192 sampled draws. Heavy-count grouping cuts observed lockstep
replay work in the archived W1 routes by 41.8–43.4%, with a smaller cut
on the complete z_np route. Its separate wall contrast changed sign
by ABBA order. The width-32 grouped clean comparison reached a blind
issuance receipt in 21m00s from launch, dominated by exact key
certification. [Speed and custody record](../experiments/2026-11-28_np-denovo_prefix-decode.md)

Failure locus: implementation and resource scheduling. The larger draw
batch fixes repeated autoregressive work at measured cost, while the
true-key join and NP treatment comparison are still sealed.

### 2026-11-28: overlap exact issuance with grouped GPU sampling

Warm replay of the signed clean tape preserved all 20 issued artifacts
byte for byte. Four CPUs took 96.34 s admitted, including 88.36 s to
produce and publish offers, with 82.86% shared key-cache hits. The first
issuance took 1,081.95 s admitted. In the streamed implementation,
each completed query batch enters the same exact-key frontier while
the GPU samples the next batch. The GPU reservation drops before
the CPU-only drain.
[Replay and streaming record](../experiments/2026-11-28_np-denovo_prefix-decode.md)

Failure locus: implementation and measurement. Warm keys remove most
of the exact-chemistry work on repeated draws. Previously unseen
spellings require exact normalization. The replay establishes output
parity and the warm floor. The cold treatment wall and reach are pending.

### 2026-11-28: measure ordering headroom at fixed formula

The signed z_np shelf holds 9 exact truths across 204 bags at
128 attempts, with 6 in the first 16. Keeping the same keys and
ordering by the frozen formula route alone yields 4.85 expected
hits, giving the signed order a paired +0.56 pp [−0.52, +1.76].
Among the 131 clean V5 and MassSpecGym misses with the correct
formula in the reference top five, two exact keys exist below
rank 16 on the 128-attempt shelf. The 512-attempt shelf has zero
truth keys on that residual.
[Fixed-shelf comparison](../experiments/2026-11-28_np-denovo_prior-dose.md)

Failure locus: inputs. The residual shelves limit exact support. Ordering can
move two truths up the smaller shelf. A claim about graph-specific
conditioning needs the same offer keys scored under matched
foreign spectra and fragment-label controls.

### 2026-11-29: independent catalogue ceiling on absent truths

The copy-closed V4 census finds zero primary or additional allowed catalogue witnesses for 467 timsTOF PubChem absences (95% Wilson 0–0.82%). The primary DB still provides the correct-formula bag for all 467. QTOF has 38/941 incremental keys (2.96–5.49%), including 36 from MassSpecGym, largely on GNPS-origin acquisitions. [Catalogue audit](../experiments/2026-11-29_absent-coverage_local-catalogues.md)

Failure locus: inputs. The absence of a candidate imposes an exact recall ceiling regardless of the orderer. Enveda-180 development chemistry dominates the timsTOF absence measurement. The finding motivates catalogue-free conditional writing on that domain and leaves its hidden-set reach and the one-step implementation unmeasured.
