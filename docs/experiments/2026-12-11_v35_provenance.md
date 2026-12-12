---
date: 2026-12-11
line: v35
arm: provenance
status: completed
result: "Uniform FoldA scoring of 135,312 multiway slots changed the top likelihood set on 4/13,730 fit and 0/2,998 local validation scans. Zero match or missing flips across 6,337,696 ion comparisons."
topics: shortcut-leakage, forward-model, training-recipe
---

## 2026-12-11 · Remove the archival versus supplemental distinction

[The fit](2026-12-11_v34_nomination-grid.md) and [local hold](2026-12-11_v34_nomination-hold.md) inherited two candidate slots per scan from 36695 and scored the rest in 37031/37025. [The independent replay](2026-12-11_v34_nomination-audit.md) found last-bit differences in observed weights. [The numerical adversary](2026-12-11_v34_nomination-bias.md) reads substantial signal in the bottom eight bits. Signal alone does not locate leakage. Saturation and cancellation leave predictable mantissas. Paired slots and additional candidates also differ in their chemistry.

Remove the operational distinction directly. Keep all signed axes for both roles, separate fit and local fold-zero scoring with one frozen cassette of scorer hashes, acquisition cells, graph IDs, top-48 selected positions, FoldA be0e1c8a and bound 12ab76b29 joint scorer. Every multiway candidate enters an identical graph-first scheduling rule based solely on drawing row and scan ID. No archival transition, no answer-aware grouping, same 131071 fragment and 511 instance ceilings across roles. Binary controls have no mixed provenance. Keep both original binary slots bitwise. No labels, grade, external reserve, deployment scores or model changes. The separate issuer must independently permute queries and slots. No order fields are model features. Correctly canonicalizing measured weights across alternatives is a separate downstream input transform. Raw arrays keep all 16 channels unchanged for the audit.

Predict 112,684 fit and 22,628 internal hold slots recomputed, 135,312 total. Use the resulting full grids at data/tmp/v35_provenance_20261211/{fit,held} for the matched audit and as the clean input to the reader. Authenticate each role's start, candidate and ion_off against 37031/37025, match every slot back to the exact same historical scan and graph, separately for archived and supplemental positions. Measure all four global shifts, posterior, near-zero p_pred, missing/matched flips and log residual sensitivity. Expect nonzero shifts particularly from BF16 geometry changes, <.01 mean absolute ll_fwd shift, very rare or absent support flips. Compare within-scan top likelihood against itself under the changed geometry without reading labels. Differences alone are not role predictability.

### 2026-12-11 · Costs before execution

CPUjob synthetic fixtures 2G / one CPU / 32s, imports and arrays floor .15 GiB and .6 CPU-s, estimate ~.45 GiB and 2–6 CPU-s. CPU proof 4G / 2 CPUs / 57s. Floor one signed roster and sparse offset pass plus one real CPU fixture per role, ~3 CPU-s and .7 GiB anonymous. Estimate 6–23 CPU-s (.0064 CPU-h), 1.3 GiB anonymous and 2.5 GiB RSS. Readback and paired diagnostics via cpujob 4G / 2 CPUs / 56s. Floor one hash and matched comparison pass (~2 CPU-s, .7 GiB resident), estimate 4–18 CPU-s and 2.5 GiB RSS. GPU via lead only after CPU proof. Minimum one full label-independent multiway pass per role at ~65M expanded fragments, ~15 busy GPU-s and .9 GiB plus CUDA and bounded batches. Expect 25–50 lease seconds, 22–45 CPU-s (.0125 CPU-h), 2.7 GiB anonymous, 4.4 GiB RSS, 3–4 GiB CUDA reserved. Set declarations after measured geometry.

### 2026-12-11 · Authenticated joint launch, separate role calls and receipts

37180 passed paired versus unpaired CPU identity on 48 peaks × two drawings in each role, verified all historical axes, selected centroid ordinals and frozen scorer. Fit 13,730 multiway scans, 112,684 slots, 420 blocks. Internal hold 2,998 scans, 22,628 slots, 82 blocks. Total 65,590,878 expanded fragments, graph-first gather 8,278,732 against a one-gather minimum of 8,041,166 and scan-first cost 63,846,989. Process 6.79 CPU-s, 2.49 GiB peak RSS, .78 GiB anonymous. Using measured 37031 and this census, expect 27–48 lease seconds and 24–46 CPU-s, ~2.8 GiB anonymous, additional reclaimable file mappings and up to ~4 GiB CUDA reserved. Declare 6G host, 3 CPUs, 5 GiB CUDA and 74s. Lead only.

```bash
mlq submit --json --name casmi-v35-provenance --cwd "$PWD" --priority 2 --memory 6G --cpus 3 --vram 5G --time-limit 74s --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus -- "$PWD/scripts/host/gpuscope" --mem 6G --vram 5 --time-limit 74s -- env CASMI_SRC="$PWD/.worktrees/v34-physics-bound/src" PYTHONPATH="$PWD/.worktrees/v34-physics-bound/src:$PWD" POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PWD/.venv/bin/python" -m scripts.v35.provenance_export issue 9fd1562b81d9a627e499f7baed7ff60ef8d93b2f2e59173f873d3b719bf148df
```

### 2026-12-11 · Uniform grid and matched readback specification

37190 issued [fit](../../data/tmp/v35_provenance_20261211/fit/receipt.json) 016779078d797e14abd91d26dd9d70cf68aa8566daa7fcdb818a59ec3cf74e4a and [local internal hold](../../data/tmp/v35_provenance_20261211/held/receipt.json) c803065d25ab3f39a9a60bb64c9da108f39ac8b944888fd40dfc5dd8a799a698. 20.48 and 3.56 scoring seconds. 27.09 process CPU-s, 4.44 GiB RSS, 2.56 GiB peak anonymous, CUDA 1.51 GiB allocated and 2.48 GiB reserved. The two ordered input grids total 500,856,478 bytes. 37195 passed the source selection and mixed-width scatter fixtures, 3.36 s pytest, .45 GB peak anonymous.

For missing evidence count exact support and match changes, crossings of posterior .5, and positive p_pred ≤1e−8 on either side. Report absolute global and posterior shifts by historical origin separately. Test reconstruction of channel 9 from a common measured weight and stored log_p under the same clipping. [The original extractor](../../src/casmi/v33/joint_forward_pairformer.py) uses the internal log_p before clipping p_pred, so measure the change caused by this transformation before recommending a replacement. No model intervention or outcomes. Same CPU readback budget.

### 2026-12-11 · Matched readback

37233 passed all three fixture tests including signed zero corruption of a binary control. 37234 ran [provenance_check.py](../../scripts/v35/provenance_check.py) on the full grids in 3.03 CPU-s, 1.06 GiB RSS and .529 GiB anonymous. [Matched details](../../data/tmp/v35_provenance_20261211/matched.json) c66ebef440933abd702556340cf9c35a3c7ea2272ba2187def83b1dc98a4e55e. Both historical loaders returned exactly the same ordered query, candidate and ion axes as the two new grids. Every binary control remained bitwise equal. The top set of raw ll_fwd changed on four of 13,730 multiway fit scans and zero of 2,998 multiway local validation scans. These are self-comparisons without grades.

Mean absolute changes on the identical physical keys follow. The first four means weight each scan–graph once and posterior weights each selected ion once.

| Role | Historical slots | ll_fwd | ll_obs | unmatched_mass | smooth_log_m | posterior |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fit | paired | .001789 | .001698 | .000470 | .001296 | .000254 |
| Fit | supplemental | .001833 | .001717 | .000368 | .001624 | .000246 |
| Local validation | paired | .001829 | .001735 | .000478 | .001351 | .000259 |
| Local validation | supplemental | .001972 | .001850 | .000380 | .001691 | .000251 |

Among 6,337,696 multiway ion observations, zero matched or missing indicators flipped, 1,548 posteriors crossed .5 and 19 p_pred values crossed the positive ≤1e−8 boundary. The maximum absolute raw ll_fwd change was .04693, the largest posterior change .03907. Despite these changes, [the independent weight audit](2026-12-11_v34_nomination-audit.md) reports the modal signature shortcut shrinking from +.02283 to +.00179 top-1 on local validation. [The numerical adversary](2026-12-11_v34_nomination-bias.md) checks a narrower issue of whether the low bits add further classifier power. Use uniform input and one shared measured weight per ion. Other source correlations can remain when two candidate populations have different chemistry.

On the uniform grids, reconstructing intensity error as clipped log of shared weight minus the stored log probability changes the raw residual by ≤9.54e−7, mean absolute change 2.15e−8 to 2.28e−8 across these groups. No observed p_pred reached the upper clamp. Recomputing this derived channel before scaling can remove candidate-specific weight rounding. The exported grids retain original values.

Proof 9fd1562b is computed in memory over the joint fit and held contract, repeated at GPU entry. Reconstruct it from both receipts by removing proof, score_s, files, shapes and dtypes per role and hashing Python's sorted-key JSON of the resulting role dictionary. The exporter digest ba0b1d2b remains fixed. The matched report adds 16,143 bytes to the two retained grids.
