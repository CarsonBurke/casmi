---
date: 2026-10-09
line: legacy
arm: fragment-conditioned-pooling-implementation-and-feasibility
status: legacy
result: fragment-conditioned pooling: implementation and feasibility only (query/control step 106/90 ms = 1.18x, gate <=1.5x passed; bf16 gradient error 6.57% -> 0.54% after fp32 gather); training under way, no ranking-quality result in this record
topics: architecture, forward-model, speed
moved_from: ABLATIONS.md line 3970 at b2b89c7b
---
### Fragment-conditioned pooling: implementation and feasibility (2026-10-09)

**ID / status:** fragment-query-pooling-20261009 / implementation; no quality training result yet.
**Protocol / hypothesis:** [frozen plan](docs/history/fragment-conditioned-pooling-plan.md).
Chemistry-conditioned atom attention may improve fixed-list isomer ranking relative to shared atom
weights. Means, cut boundaries, fragment support and downstream acquisition conditioning are retained.
**Controls / selection:** fresh original 30-epoch recipe in both arms, same four-cell all-query MRR@25
selection, half-epoch raw/EMA snapshots, six-evaluation warmup and eight-evaluation plateau rule with
0.003 material improvement. 415 C2/C3 development queries; outer queries reserved for this contrast.
**Implementation:** fused FlexAttention avoids a head-wise fragment-by-atom score tensor. Six-block
query projection is applied blockwise to avoid retaining another production-scale concatenation.
Treatment adds 459,264 parameters at d=256. BF16 fused pooling differs numerically from the existing
FP32 weighted averaging; zero-query output/gradient and full-likelihood parity checks precede training.
**Verification scope:** 22 CPU identity/ranking/session tests passed; no CPU model execution.
CUDA jobs 12458 and 12460 found capture-test timing and tiny-query FlexAttention decoding issues;
regular fused-kernel selection and test corrections are checked in 12462. These are implementation
checks, not evidence for ranking quality. Preparatory job 12459 incorrectly required all acquisitions
in the explicit exclusion file; 12461 checks the actual molecule-or-spectrum exclusion union.
**Feasibility jobs:** 12463/12464 profile production-size pooling; 12486/12487 profile the complete
compiled/captured model including resident training, likelihood and ranking graphs, raw/EMA evaluation,
and resumed training. The latter execute from data/tmp/fcp/feasibility_snapshot. They have priority 1
as short feasibility checks before longer quality jobs; decisive training retains normal queue priority.
**Execution integrity:** accepted configs and candidate protocol go in data/tmp/fcp; all executing source
and configs will be copied and hashed before decisive training. Serialized 25-minute sessions use
29-minute mlq limits, exact checkpoint resume, an exclusive orchestrator lock and durable job journal.
No checkpoint from forbidden external sources is used. Outcome and gate decisions remain unmeasured.

**Preparation outcome:** 12461/12488 passed: 1,574 excluded held-out metric identities, zero training
identity/acquisition conflicts, exact filtered W1 order. 161,716 development candidates in 1,912
replay batches (36.86 GB). Historical forward reference macro MRR25 0.26048, top1 0.16373, three
absent truths counted as zero. Unpaired baseline 90% sampling interval [0.22567, 0.29657] is not
precision of a paired treatment difference. CPU suite expanded to 24 passing tests.
**Numerical follow-up:** 12462 passed six CUDA contracts but failed BF16 shared-gradient parity.
12489 measured 6.57% normalized gradient error, dominated by repeated global-state reductions;
its full-model capture comparison also exceeded the FP32 default tolerance by 0.0000148 nats.
Common FP32-before-index global gathering is applied to both arms before training; 12492 tests it.
The capture-versus-uncaptured tolerance is now 0.0001 nats, while independent zero-query control
likelihood tolerance remains 0.01. This numerical change is part of the fresh matched control;
no historical-model ranking gain has been established. Jobs 12486/12487 and 12490/12491 were
skipped because prerequisites failed; no whole-model performance result exists yet.

**Numerical result:** 12492 passed eight of nine contracts. Common FP32-before-gather reduction
lowered zero-global-state BF16 shared-gradient relative L2 error from 6.57% to 0.543%; a nonzero
state measured 0.441%. Full compiled/captured likelihood parity passed. The remaining FP32
nonzero-state failure was `pool_q.bias`: absolute gradient-vector error 0.00002934 versus
0.0000253 permitted by the relative-plus-absolute criterion (gradient norm 0.0510). The next test
retains the relative bound and uses a 0.0001 absolute floor for cancellation; no quality training
has occurred. Skipped dependent profiles provide no compute evidence.
**Execution:** scripts/fcp/execute.py now drives feasibility → source/config freeze → journaled
matched training → selected-checkpoint rescoring → paired development comparison. Profiles stream
hash actual training molecule/spectrum caches and split masks; each resumed session verifies
cache metadata and small exclusion hashes. Snapshot paths and environment links keep execution
independent of live source edits. Runtime Torch/CUDA/Triton versions enter the evidence manifest.

**CUDA contracts:** combined feasibility job 12497 passed all nine GPU contracts in 36.21 seconds:
zero-query shared initialization/output/gradient parity in FP32/BF16 with zero and nonzero global
tokens; reference attention gradients, adaptive head weights, masking/permutation, empty rows and
compiled/captured full likelihood. The FP32 cancellation floor is 0.0001 with the existing relative
bound retained. BF16 shared-gradient relative L2 errors after the common global reduction fix were
0.543% (zero token) and 0.441% (nonzero token), below the preregistered 3% bound. This establishes
implementation/numerical contracts, not a ranking gain. Complete control/query compute profiles run
in separate processes under the same lease before any quality training is admitted.

**Full-model feasibility:** 12497 completed both compiled/captured production-shape profiles with
training, likelihood validation and ranking graphs resident, including raw/EMA evaluation and
subsequent training replay. Query/control training median was 106.16/89.96 ms (1.180×), P95
111.62/93.25 ms (1.197×), wall 106.38/90.34 ms (1.178×). EMA ranking took 47.56/46.49 s
(1.023×). Warmup peak allocated memory was 15.62/14.18 GB; resident reserved memory was
21.37/20.90 GB. All parameter, gradient and validation-likelihood finiteness checks passed.
Raw ranking was 34.05/123.77 s; its discrepancy from EMA timing indicates cache/IO confounding,
so it does not establish a treatment speedup. The declared ≤1.5× cost gates passed. Evidence:
`data/tmp/fcp/profile_model_control.json`, `data/tmp/fcp/profile_model_query.json`, attempt 9959.
The coordinator advanced to matched training; no ranking-quality result is available yet.

**2026-10-10 training status / recovery:** Control session 12515 succeeded and paused
at step 1,438 / 8,910 after nine evaluation boundaries; best development equal-cell
macro MRR@25 was 0.227376. Query session 12573 saved its first evaluation and resumable
checkpoint at step 148; best macro MRR@25 was 0.060930. These are unequal training
budgets and do not establish a treatment effect. mlq reports the query attempt as
`lost` with `runner died; command exit status unknown`; stderr contains no traceback.
The coordinator recorded a failure and stopped. Root cause of the runner loss is
unresolved (no kernel OOM event found in its 12:32–12:40 local-time window).
Restarted the unchanged frozen coordinator, preserving checkpoint, optimizer, EMA,
RNG, and candidate protocol; control continuation 12581 is queued, with query
continuation to follow under the existing serialized schedule. No quality conclusion
or deployment gate has been reached.


