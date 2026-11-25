---
date: 2026-11-25
line: c3-iterate
arm: verifier-preference
status: planned
result: "Signed source audit admits 19,024 distinct fit bags and owners with native same-formula choices. RWR and DPO runtime verified on CPU fixtures. GPU updates await the guarded measured-only writer."
topics: generation, writer, c3-absent-truth, shortcut-leakage
---

## Offline verifier feedback in a separate guarded fit cohort

The [guarded parent diagnostic](2026-11-24_c3-iterate_guarded-feedback.md)
supports measuring whether the writer can use stronger parents. The
[earlier fitted rival exposure probe](2026-11-20_legacy_t-b-outer-reader-exposure-and-matched-spectrum-controls-cpu.md)
shows that a verifier may prefer examples it saw in training. Prepare a
stationary offline preference experiment first. Generated-policy training
and on-policy RL require a separate fit-rollout protocol.

Use distinct measured fit owners with verified ROLE_TRAIN spectra, excluding
all signed C3 outer identities, held series and processed acquisition
components. Verify candidate and donor keys as well as their physical scans.
Begin with the guarded fit menu and the frozen Omni/forward reward across
same-formula candidates. Keep identical candidates, queries and rewards for
RWR and DPO. Fit-only data may overlap the verifier's fit. Treat this as a
source of reward bias and check a matched within-query reward shuffle.
A fit-only development split must be disjoint in owner and acquisition
components. Commit the optimizer budget before opening held labels. The
held test samples a fresh checkpoint lineage at equal draw count.

Use one canonical conditional token score including EOS, without padding.
RWR forms Boltzmann weights from same-query verifier advantages and optimizes
weighted likelihood with equal bag weights. DPO chooses a higher/lower
ranked same-query pair, compares their policy log probability difference
against the frozen writer's, and weights bags equally. Cache the initial
reference read once per exact prompt/candidate/configuration. Freeze the
encoder in the first adapter arm so measured context representations and
formula evidence are fixed. Train the decoder and its context-attention
weights from the admitted writer. Record complete optimizer state and reference
binding for exact resume. Compare against untouched input and permuted reward
fits. Drop groups with no reward separation for preference comparisons.

Predict a positive fit reward shift and a small or zero gain in raw z_np reach.
Advance only on positive held lift against the reward permutation and original
writer with no copying-rate rise. Report Tanimoto/deduplication statistics,
held reach and MRR, reward gain and likelihood drift from the frozen writer.
Require a representative packed GPU profile before any sustained fit.
CPU staging floor is one existing identity and scan join with one writer
context per fit bag and one deterministic candidate spelling read for each
eligible candidate. Target .03–.15 CPU-h and <1.5 GiB anon initially for a
bounded 256–512 bag immutable shard, four workers max. Price GPU training
after the admitted checkpoint and exact resident shape are available.

### 2026-11-25 · Fit source admission before the writer release

Audit the existing Stage 3 fit menus against v4's signed carrier bank and the
guarded pack's ROLE_TRAIN overlay. Enforce joint exact key, acquisition-copy
component and owner checks. Count native same-formula query support and v4 donor
availability. No checkpoint, tokenization, rewards or held labels are needed.
Predict at least 512 fit bags with at least two reviewed same-formula rows.
This CPU source audit has a 2 CPU-s and .15 GiB anon minimum for metadata joins.
Forecast ≤15 CPU-s and .8 GiB anon. Reserve two CPUs, 2 GiB and zero VRAM.

Job 25528 admitted **19,024 distinct fit bags and owners** with native
same-formula choices against 78,620 excluded metric keys and 1,676,302 eligible
physical fit acquisitions. Raw v4 neighbors are available for 19,021 of the
admitted bags before per-donor exact key and copy rejection. The check ran
3 lease-s at .12 GiB peak anonymous memory.
[Source audit](../../data/tmp/c3_iterate_20261125/preference-source-audit/audit.json).

After writer admission, freeze a 512-bag shard with at most 12,288 candidate
drawings, then score the exact fit slate with the independent verifier. Reject
nonfinite reward rows from the trainer and require at least two distinct
finite rewards in each retained query, identically across RWR, DPO and placebo.
Use the actual singleton and donor attrition counts to interpret the result.
The source audit measured availability, before candidate tokenization,
per-donor filtering, reward attachment, or neural updates.

Reserve one eighth of the immutable fit copy-component groups for a development
diagnostic before score attachment. Transitive physical copy links stay together,
and owners are unique. Optimize neither objective on those rows. Keep the
development rewards unchanged in the shuffle control. Read one final
reference-relative preference loss and canonical logp drift on this split,
with no development selection of epochs or parameters.
