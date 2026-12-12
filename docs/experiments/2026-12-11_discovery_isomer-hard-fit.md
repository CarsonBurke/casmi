---
date: 2026-12-11
line: discovery
arm: isomer-hard-fit
status: completed
result: "38104. Two matched 1,680-update catalogue fits on 588,272 mixed alternatives completed in 31.67 s including upload. Training conditional catalogue loss .01673 stratified and .02012 overweighted hard. Independent paired grade tracked separately."
topics: inverse, retrieval-recall, eval-protocol, training-recipe
code: scripts/discovery/isomer_hard_fit.py, tests/test_discovery_isomer_hard_fit.py
scratch: data/tmp/discovery_isomer_hard_fit_20261211/
---

## 2026-12-11 · Are close collisions too rare in the training denominator?

[38057](2026-12-11_discovery_isomer-fit.md) trained catalogue energy on up to
32 uniformly sampled rivals shared by formula. [38066](2026-12-11_discovery_isomer-grade.md)
scored .528454 vs .502333 for the earlier joint model, but nearest pair win
rate on ≥.80 changed only .57703 → .58866. [Sampled softmax](2026-11-20_recall_arms.md)
anticipated a different exposure mix. The new comparison isolates training
exposure on the same frozen ranker implementation and list-level loss.

Use exactly the 38057 catalogue model, parameters, epochs, order hash,
physical pairs, formula grouping, 24 epochs, gradient, optimizer and layout.
A separate signed producer supplies up to 16 nearest alternatives shared
by composition plus a uniform draw from the remainder. Match the same sampled
structures between two interventions. Stratified contributes weight one for
every hard census entry and tail population / tail count for each tail draw.
Hard gives all sampled entries the same original population / total count
weight, overpricing near alternatives whenever the formula exceeds 32.
The latter changes the target distribution. Do not infer exact unbiased
log-normalization from an unbiased mass estimate. No receiver reads, holdouts,
pretrained heads, selection or repeated validation in the trainer.

Forecast .535 all-catalogue RR@25 for stratified and .528 for hard against
.528454 catalogue. Predict nearest-pair ≥.80 win rates .602 and .618 respectively.
The stronger pressure on hard decisions may cost distant negatives, and the
nearest alternatives to other fitting owners may differ from a given query's
own nearest structure. Transfer requires measurement by the independent judge.

CPUjob tests and preflight plan each 3G, 2 CPUs, 32s, predicted 2–7 CPU-s,
.5–1.8 GiB RSS, minimum ~1.4 CPU-s / .35 GiB to import torch/scipy and validate
the roles. Reuse the complete 38055 timing of the exact scheduled graph.
The catalogue negative rows differ in content and corrections only. Verify
shape, IDs, weights, code, order, roles and exact projected offsets before
training. Predict 2 × 1,680 × 8.6ms plus 5–11 seconds of overhead, GPU lease
≤52s, 1 CPU, 4G host and 12G VRAM using mlq and gpuscope. Predicted 3.25 GiB RSS,
1.95 GiB anon and 10.5 GiB device reserved. Floor ~21 GPU-s and 1.9 GiB host,
9 GiB device per 38055. Combined cap .05 CPU-h and 85 GPU-s.

### 2026-12-11 · Scope and construction before training

The phrase “no receiver reads” describes fitting inputs and grade access.
As in [38057](2026-12-11_discovery_isomer-fit.md), the trusted data loader
authenticates complete approved TRAIN packs containing fold 0 and projects
the fitting role before any model or prior construction. It does not provide
a physical isolation boundary around fold 0. No receiver outcomes enter
optimization or recipe selection. 38074 passed 5/5 synthetic tests including
tail weights, census weights, mass and invalid layout guards (.45 GiB anon).

### 2026-12-11 · Isolated optimizer process before final declaration

The [physical role projection](../../scripts/discovery/fit_projection.py)
allows a stricter separation than 38057. The trusted parent verifies all
raw blocks and the exact teacher schedule with Plan.fit. A fresh process
receives only the immutable source contract and the exclusively opened
weights output via [fit_worker](../../scripts/discovery/fit_worker.py).
The optimizer loads only the fixed fitting projection and fitting alternatives.
The driver verifies numerical binding, positive rows, schedule, every
negative correction and architecture against 38057. This is separation of
loader paths. The trusted parent still has access to all TRAIN collections.
Add a routing fixture preventing the optimizer from requesting any role
plan or full-TRAIN loader. Same CPU test admission as above.

Account for an idle parent and fresh worker import. GPU budget 54s
estimated 36–45s, floor ~24s. Declare 5G host and 12G device, expect
2.6 GiB aggregate anonymous, 3.4 GiB process RSS, 10 GiB GPU. The timed
kernels, two 24-epoch fits and 85 GPU-s cap are unchanged.

### 2026-12-11 · Verify authenticated inputs before final declaration

38086 passed 6/6 synthetic tests, including routing. 38092 verified the
same packed candidate gather used for training. Before GPU admission,
check the actual weight profiles against the two released receipts and
the exact 38057 input bindings on CPU. Estimate 4–8 CPU-s, 1.1 GiB RSS,
floor 1.4 CPU-s and .45 GiB for imports and authenticating 1.3 GiB.
Use cpujob 3G host, two threads, 32s. Immutable input hashes follow.

```
3585d4de29107647d2dc345df1d0ca48aa7aad1f4dd8f5642c98bfc71b8f5a89 fit_projection
770c0e639346b68550bbef18839061798e200dca0407b17c5af4164dd21edf94 hard_support
6a1436c193ba1be5d429cd2f00e76cff97c4e03b98a1f8329438aa21f5417d43 isomer_hard_fit.py
```

38097 preflight (3s, .82 GB anonymous) verified exact projected inputs,
298,249 targeted and 290,023 tail examples, 573,152 changed corrections,
both group masses. 38101 froze the training declaration (2s, .38 GB
anonymous). Plan and source hashes are in the invocation.

```bash
scripts/host/cpujob --mem 3G --threads 2 --time-limit 32s --name discovery-isomer-hard-preflight -- env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=2 .venv/bin/python -c 'from scripts.discovery import fit_projection as f,isomer_hard_support as h,isomer_hard_fit as x; a=f.load(); b=h.load(); v,c=x.proposal(b); x.previous.check_support(a,v); assert a.binding==x.original()["binding"]; print(c,x.contract_digest(x.contract()),v.bits[:48].shape)'
scripts/host/cpujob --mem 3G --threads 2 --time-limit 32s --name discovery-isomer-hard-fit-plan -- env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=2 .venv/bin/python -m scripts.discovery.isomer_hard_fit plan
mlq submit --json --name discovery-isomer-fit-hard --cwd "$PWD" --priority 2 --memory 5G --cpus 1 --vram 12G --time-limit 54s --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus -- "$PWD/scripts/host/gpuscope" --mem 5G --vram 12 --time-limit 54s -- env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 "$PWD/.venv/bin/python" -u -m scripts.discovery.isomer_hard_fit fit --pin 17c1b387f59479b4ef3ad6d6956850fb3670f4ccaf76d4e985806364a3a02098 --sources 6e87619a3bc200108ed657efd609d94d02a8ca4eed3a6f08d82385cbf2e9d1ac
```

### 2026-12-11 · 38104 frozen weights

[Training receipt](../../data/tmp/discovery_isomer_hard_fit_20261211/fit/fit.json)
SHA-256 d0d511f553c1571ec6531f7726c08f8be0a6d29997c10f29efdc612f51ea9314.
[Weights](../../data/tmp/discovery_isomer_hard_fit_20261211/fit/weights.pt)
SHA-256 b71cc94599ccbf169737de7b470e4d96047f054c7771d0c8dbdadb7acb9088ae.
Total package 182,336,535 B. Each arm has 22,354,176 parameters.

| Training quantity | Stratified | Hard |
| --- | ---: | ---: |
| Catalogue sampled loss, first epoch | 4.71973 | 5.85558 |
| Catalogue sampled loss, last epoch | .01673 | .02012 |
| BCE, last epoch | .05949 | .05984 |
| Same formula within batch loss, last epoch | .00555 | .00557 |
| Total optimizer seconds | 14.23 | 13.05 |
| Mean ms per update | 8.47 | 7.77 |

Changing the weights changes the objective and its scale. The two
training losses alone cannot rank these models. Both near-zero losses
are compatible with memorizing the fixed negative sets. The
[independent paired comparison](2026-12-11_discovery_isomer-hard-grade.md)
measures transfer to unseen owners and structures.

Worker elapsed 31.67s including 3.66s for input preparation and upload.
Peak allocation 2.90 GiB, reserved 10.35 GiB. gpulog sampled 271 W
and max 8.5 GiB whole-device memory. Scope 34.42 CPU-s, 2.27 GiB
peak anonymous memory and 3.01 GiB peak charged memory. Worker RSS
2.70 GiB, parent RSS 3.76 GiB. Parent authenticates file-backed
raw blocks before invoking the worker. Those mappings count toward
its RSS and do not require the same anonymous footprint. The scope
includes parent and worker, so adding their peak RSS would double-count
shared pages and mix peaks from different times.

### 2026-12-11 · Scope of the comparison

“Unseen” above means held out as labelled fitting examples by family.
The catalogue itself is available without labels. A receiver structure
can occur among the alternatives for a different training owner with
the same composition. No receiver keys or roles enter either draw.
An evaluation in which every receiver is absent from the catalogue
has a different target.
