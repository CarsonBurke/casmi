---
date: 2026-12-11
line: discovery
arm: isomer-fit
status: completed
result: "38057. Two 1,680-step fit-only models in 28.25 s including upload. 38066 TRAIN catalogue RR@25 .52845 catalogue and .51133 contrast vs .50233 old joint on 18,038."
topics: inverse, retrieval-recall, eval-protocol, training-recipe
code: scripts/discovery/isomer_fit.py, tests/test_discovery_isomer_fit.py
scratch: data/tmp/discovery_isomer_fit_20261211/
---

## 2026-12-11 · Change the ranking task seen during training

[37936](2026-12-11_discovery_refit-model.md) trained on other labelled library owners.
[38015](2026-12-11_discovery_refit-model-catalogue.md) found .50233 RR@25 vs .37385
for a bit-only recipe when scoring the 18,038 TRAIN receiver keys against 20.79M
catalogue representatives. [37994](2026-12-11_discovery_rank-objective-grade.md)
attributes .141591 of .153757 exposed ranking error to within-composition competition.
[Earlier sampled softmax](2026-11-20_recall_arms.md) proposed corrected uniform
draws in a different population. These observations motivate the changed denominator.

Hold the 37936 70,902-owner, 424,020-scan (0,) complement, physical binding, supervised
inputs, grouped batch ordering, BF16 optimizer path and 24 passes fixed. All training
passes see each fitting owner exactly once. Use K≤32 catalogue alternatives sampled
within each fitting composition by the independent support issuer. Require exact owner
and group projection from the signed TRAIN role. A catalogue key that is also a known
fitting target must not become its own negative. Each formula contributes its projected
negative block once per mini-batch, regardless of the number of query owners with that
formula. Copy the log population / sampled count correction to each eligible row.
Cover the fitting positive keys present in this batch, with large formulas split
across batches as in the base model. This estimates the training competition. It
does not sum every fitting-positive or catalogue key per step.

Two arms use this schedule. Catalogue learns to rank against the richer support.
Contrast also models differences among isomers. Both are initialized anew.
Forecast .518 and .524 respectively against .50233 for the prior joint
recipe on the same full, given-formula TRAIN receiver. I expect weaker gains
on very similar competitors, because a uniform 32-key sample rarely includes
the closest structure. Negative transfer remains plausible from catalogue-specific
shortcuts such as structure drawing conventions. Only the separately frozen judge
measures success. This training job cannot read any receiver, outcome, selector,
holdout or protected panel. It emits a weight package, exact plan, training-only
losses and compute receipts. No leaderboard inference.

### Compute before execution

One synthetic suite and one plan declaration via cpujob 2 CPUs, 3G, 32s each.
Expect .8–6 CPU-s and .5 GiB RSS per job, floor .65 CPU-s / .2 GiB imports and a
small array projection. A representative admitted GPU profile includes exact
negative projection parity, the actual dense spectrum path selected by 37930,
gradients, optimizer steps and CUDA graph replay under both arms. Use mlq plus
gpuscope 2 CPUs, 5G host, 13G device, 44s with the shared compiler cache. Predict
9–25 GPU-s and 2.8 GiB RSS, 2.3 GiB anonymous and 7 GiB GPU, minimum ~5 s,
1.5 GiB host and ~3 GiB GPU from the authenticated sparse training inputs, packed
negative rows, optimiser and activations. Initial CPU estimate .007 CPU-h profile.

Expected fitting admissions 45–120 GPU-s both arms, .034 CPU-h, 3.1 GiB RSS and
9 GiB GPU, to refine from the actual profile before launch. The schedule has
3,360 updates total. At 8,700 negatives per batch two 1024 × 8,700 × 9,472
BF16 matrix products alone cost about 1.13 PFLOP across training, plus ~.28 PFLOP
for 9,216 → 256 projections and their gradients. These and 37936's shared work
set a lower bound of ~12 GPU-s with a 200 TFLOP/s effective dense rate plus startup.
Use fused packed gathers and CUDA graphs. Reassess the profile if launch costs,
padding or materialized score gradients dominate. Combined budget 195 GPU-s,
.08 CPU-h with lead authorization.

### 2026-12-11 · Before the real profile

38044 passed seven synthetic tests at .43 GiB anonymous. Added independent pair, label,
owner and group digest checks between the fitting and negative collections. A further
two synthetic tests under the same admission cover changed label or group hashes.
The GPU profile will interleave assembled BF16 matrix operations on a real masked
catalogue gradient, including full structure gradient versus the last 256 active
coordinates alone. This estimates the cost of differentiating 9,216 immutable
coordinates. No fit produced by the profiler is published.

### 2026-12-11 · Frozen support and profile command

38046 passed 9/9 synthetic tests at .43 GiB anonymous. The issuer authenticated
588,272 sampled alternatives from 31,766,682 eligible non-fitting representatives
and excluded 69,112 fitting identities. [Support](../../scripts/discovery/isomer_support.py)
receipt 051f5810 ties owner and group order to the fitting role. Each batch uses
one slice per represented composition. The measured matrix profile uses
the first real batch after the packed upload.

```sh
mlq submit --json --name discovery-isomer-profile --cwd "$PWD" --priority 2 --memory 5G --cpus 2 --vram 13G --time-limit 44s --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus -- "$PWD/scripts/host/gpuscope" --mem 5G --vram 13 --time-limit 44s -- env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 "$PWD/.venv/bin/python" -u -m scripts.discovery.isomer_fit profile
```

### 2026-12-11 · 38049 profile and cost correction before training

The first profile used 7.35 process CPU-s, 2.47 GiB peak RSS / 1.76 anon and 2.89
GiB peak allocation / 5.38 GiB reserved VRAM. It reused distinct alternatives
14,445,344 times over 24 epochs, down from 54,002,784 query-wise projections.
Fused MSB gather was bitwise equal, .154 vs .520 ms. Width 11,648 covered a mean
8,598 alternatives per batch. Padding consumed 26.18% of slots. Per-step times
10.67 ms catalogue, 8.36 contrast. Dense immutable fingerprint gradients cost
.992 ms vs .043 ms for the 256 latent coordinates, maximum discrepancy zero.

Lead 38052 verified new backward on both precisions. Measure its real profile with
four separate CUDA graph widths. Solve the ordered four-bin optimization via
dynamic programming, minimizing total projected rows with every fitting draw in
its original step. Compare fixed and variable widths A-B-B-A for two full epochs,
excluding warm-up and recording separate capture times. Profile has no exported fit.
Forecast ~7–17 GPU-s, cap 32s using 4G host, 12G VRAM, 2 CPUs. Peak 2.8 GiB RSS,
1.95 GiB anonymous, ~8 GiB GPU. Floor ~6 s, 1.8 GiB host and 5 GiB GPU including
four graph pools and startup. Additional width-optimization fixture with previous
CPU declaration.

### 2026-12-11 · 38054, 38055 and 38056 before the two production fits

38054 passed 10/10 fixtures at .43 GiB anonymous, including brute-force checks
of schedule optimality. 38055 used 8.44 CPU-s / 2.48 GiB peak RSS and 1.80 GiB
anonymous, 2.93 GiB peak allocation and 9.92 GiB in the four GPU pools.
Widths 8,192, 8,960, 9,856 and 11,648 cut padding from 26.18% to 6.58% on
the same 14,445,344 valid draws (address hash bc1f91be). Interleaved mean
replay ms per step fell from 8.973 to 7.725 for catalogue and 7.409 to 6.506
for contrast with the revised model 2c36e167. The added capture cost was
.229 s across both arms against 3.61 s saved. Latent-only and dense gradient
on active coordinates remained exactly equal. The first profile used a
different model and does not isolate this backward change.

38056 pinned the one-pass physical training complement and code manifest.
Prediction <1,680 × (7.73 + 6.51) ms plus 5–12 s startup, verification, four
captures and serialization. Budget 46 s, 1 CPU, 3G host and 12G VRAM. Analytic
floor ~17 s plus ~4 s fixed, 2.0 GiB host and ~9 GiB device including the
dedicated graph pools. Expect ~2.55 GiB RSS / 1.9 GiB anonymous and ~10 GiB GPU;
CPU <.013 CPU-h. The declaration includes no validation or checkpoint choice.

```sh
mlq submit --json --name discovery-isomer-profile-packed --cwd "$PWD" --priority 2 --memory 4G --cpus 2 --vram 12G --time-limit 32s --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus -- "$PWD/scripts/host/gpuscope" --mem 4G --vram 12 --time-limit 32s -- env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 "$PWD/.venv/bin/python" -u -m scripts.discovery.isomer_fit profile
scripts/host/cpujob --mem 3G --threads 2 --time-limit 32s --name discovery-isomer-fit-plan -- env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=2 .venv/bin/python -m scripts.discovery.isomer_fit plan
mlq submit --json --name discovery-isomer-fit --cwd "$PWD" --priority 2 --memory 3G --cpus 1 --vram 12G --time-limit 46s --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus -- "$PWD/scripts/host/gpuscope" --mem 3G --vram 12 --time-limit 46s -- env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 "$PWD/.venv/bin/python" -u -m scripts.discovery.isomer_fit fit --pin 5096d9911fdda6fe5c348360dab384172b52c683cedad095ff0f94a8f46d8ee4 --sources 523a25606e2224985defb06e49b73a44c0cea66cb01a2d6e0e0cdcf6bc9495ad
```

### 2026-12-11 · 38057 production package and 38066 paired test

[Fit metadata](../../data/tmp/discovery_isomer_fit_20261211/fit/fit.json)
SHA-256 562a17e0bb62d6205f2d82cabbc74d66d275b031cde732ae318f74182cf40b9b.
[Both weights](../../data/tmp/discovery_isomer_fit_20261211/fit/weights.pt)
4f5c38a4bfd522b706d83be69086e5f54b71732094404df8a7f35455a710a4c6.
182,348,244 B complete package. The [producer](../../scripts/discovery/isomer_fit.py)
uses panel_nested.Plan.fit and the exact fit-only physical schedule. The
[model](../../src/casmi/inverse/isomer.py) trains with BF16 autocast at
matrix contractions and FP32 loss reductions, like the earlier joint model.
Nearby training logits may tie after the contraction. Issued scores use the
separately declared numerical policy.

Both arms completed 1,680 updates. Catalogue training sample loss
4.79848 → .01078, contrast 4.82601 → .00862. Catalogue BCE ended at .05944,
contrast .06014. Total elapsed including upload 28.25 s, 14.44 s and 11.42 s
in optimizer loops. Scope 31.31 CPU-s, process 32.42 CPU-s. Anonymous peak
1.88 GiB, charged memory 2.86 GiB and process RSS 3.22 GiB above the estimate.
The source mappings contributed file-backed pages and mlq recorded 11,163
memory.high reclaim events. Use the measured footprint to improve future
streaming. Device peak allocated 2.90 GiB and reserved 9.55 GiB. gpulog
sampled 213 W and 7.4 GiB max device on standalone samples, 414 W and 8.7
GiB on samples shared with 38059. Those samples cannot isolate this job's
average power. No evaluation outputs entered training.

[38066](2026-12-11_discovery_isomer-grade.md) reported .528454 catalogue vs
.502333 old joint on the labelled receiver formula, Δ+.02612 [.02164,.03062].
Contrast .511327, Δ+.00899 [.00403,.01400]. My forecast underestimated
catalogue by .01045 and overestimated contrast by .01267. A smaller sampled
training loss for contrast did not indicate superior retrieval. Neither
intervention resolved the closest (R2 ≥.80) pair comparison. Check whether
the fitting sample ever contained those difficult competitors.

### 2026-12-11 · Scope correction on the trusted input loader

The preregistration overstated physical isolation of the receiver. The trusted
[adapter](../../scripts/discovery/refit_model_data.py) invokes panel_targets.load(),
which authenticates and materializes the complete approved TRAIN target package
before selecting teacher rows. The structural and spectral collections similarly
have full-TRAIN storage. A projected model input contains only the verified
70,902 fitting owners. The full TRAIN package is accessible to trusted loading code.
Fold 0 never enters the optimizer, fitting prior or feature statistics. The
trainer performs no receiver scoring, grading or selection. The separate
protected evaluation and reserve populations are outside these collections.
