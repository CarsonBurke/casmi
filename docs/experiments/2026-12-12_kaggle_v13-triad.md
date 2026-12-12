---
date: 2026-12-12
line: kaggle
arm: v13-triad
status: running
result: unknown
topics: kaggle-serving, release, forward-model
code: scripts/discovery/v13_portable_ion_provider.py
scratch: data/tmp/discovery_triad_host_20261212/
---

## 2026-12-12: v13-triad (kaggle)

[41652](2026-12-12_discovery_atom-weak.md) with 41589 held-price conditional low-abundance evidence added .00038 W1 .00322 H1 .00148 NP500 and .00442 prospective. [41662/67/68](2026-12-12_discovery_atom-trace.md) caution on model sensitivity. [41709/26](2026-12-12_discovery_v13-portable-ion.md) isolated candidate 812f1702 exact updates on identical 8 H1 BF16, .00713 FP16 RMS unchanged order. Original seven v13 engines, private Triad model, no new proposals, .25 conditional <1% physical support on top 15, preserve scores as multiset. Test pinned offline T4 both baseline and changed positions over all 400 visible questions in one run. These are public training placeholders, never an accuracy read. Require no failures or fallback, exact model and code pins, 400 distinct owners, 25 unique valid keys each, only head positions eligible. Forecast ≥95% eligibility, <5% of firsts change. Private rehearsal only. If submitted expect .530 with substantial paired uncertainty and high chance of rounding tie. No new outcome data.
Model upload and source audit .001 CPU-h .14 GiB RSS vs CLI .08 minimum plus weight 28,840,374 B. Hosted replay 5800–11000 T4-pair seconds, 4–6 CPU-h 17–28 GiB host relative to v13 historical time budget and seven unchanged engines. Increment ~60s pair wall incl ~16s cold compilation, ~1.4s per 112 unique drawings scaled to ≤6000, and dense K3 read, .14 GiB measured 8q device in addition to context. Preflight forecasts from [portable](2026-12-12_discovery_v13-portable.md). Keep model private under casmi-discovery-inverse.

### 2026-12-12 · Guarded inference and model mount

Private parent verified before upload. Kaggle model variant 798823 Triad 1 ready, size 28,840,374 B. First local package held for raw ID and optional CE schema handling, geometry memory bounds and nonfinite results. 41748 and 41750 [guarded tests](2026-12-12_discovery_v13-portable-ion.md) include all three. Exact archived H1 eight-query replay of 41726, 8 applied zero abstentions. Use guarded a8b6f1600f3318cff4acde01aec33b86eae8b7937cae6db45b0599258b21a44f, unchanged image, .25 policy and model. 32-owner batches, ≤8M K3 events. Reject silent systematic fallback in rehearsal.

### 2026-12-12 · Hosted rehearsal

[Pushed v1](https://www.kaggle.com/code/marvintmb/casmi-v13-triad) at 16:55 UTC. Running. CLI pull matched c761f7ff42fea4e2ad79e40886981f40f1e00e64f62b2004a2fbcc7baa92ec66. Kaggle normalized code filename, framework case, dataset order and numeric ID only. Private visibility, offline T4, pinned digest and model version confirmed.

### 2026-12-12 · Rehearsal output audit

Use discovery_parity metadata verification, test owner order and 25 distinct literal predictions per owner. Verify metric keys through casmi.chem.MetricKeys, cached by exact spelling and filled once when needed. Require resulting 10,000 valid keys distinct within each owner. Check published stage receipt and telemetry against earlier guards. CPUjob 4 CPUs 5 GiB 168s .025 CPU-h expected 2 GiB RSS 1.25 anon relative to ~4s imports and metadata reads plus rare cache fills. Upper bound 10k new proposed keys × ~30ms mean = 300 CPU-s. Network CLI for pulled receipt and logs .001 CPU-h .14 GiB RSS vs .08 minimum.

### 2026-12-12 · Audit implementation controls

The guarded script emits a visible v8_stage_receipt.json, runtime device list, stage and provider hashes, Ion result, v13 contrasts and published CSV binding. Read all against the immutable v1 code. Validate changed positions ≤15 per changed list, zero new metric keys and no new offers. The log only aggregates rank movements. Interval-specific tail equality is supported by the locked code, local per-position rehearsal and telemetry bounds. The visible archive cannot independently reconstruct a second simultaneous baseline submission. Distinguish any guard abstentions from the ≥95% eligibility forecast. Report reasons and separate the structural pass from forecast checks. Synthetic schema and negative tests predict .001 CPU-h and 0.15 GiB RSS at Python/pytest startup cost, source-only audit reads the signed model once (28.84 MB) plus manifests.

### 2026-12-12 · Preflight for the running hosted session

`scripts/kaggle/v13_triad_check.py --source-only` via the project interpreter passed source, image, runtime manifest, sample, and model checks. The pulled script, local guarded script, original metadata under the allowed Kaggle normalizations and uploaded weight file are consistent. The mounted private v1 status remained RUNNING, so no output or prediction evidence was available at this check. The 17 tests in `tests/test_v13_triad_check.py` passed in .13 s. These exercise clipped log chunks, mismatched receipts and altered CSV digest, missing shard, nonfinite engine, coverage arithmetic, rank bounds, metric-key duplication, and version change during fetch.

Use `.venv/bin/python -m scripts.kaggle.v13_triad_check --status` to check the current session. Kaggle CLI 2.2.4 discards the parsed version on status and output. The helper checks the live metadata's private flag, kernel ID 151621801, reference and current_version_number both before and after output retrieval. Once complete run `scripts/host/cpujob --mem 5G --threads 4 --time-limit 168s --name v13-triad-check -- .venv/bin/python -m scripts.kaggle.v13_triad_check --fetch` for a private local download and audit. If the output directory is already present, omit `--fetch`. The audit writes a new `audit.json` only after validating the submission against the nested and published receipts, runtime logs, source and sample pins, 400-owner axis and all 10,000 metric keys. Review any guard abstentions independently of the eligibility forecast. This audit does not assess accuracy.

### 2026-12-12 · Independent audit review

The second read confirmed the dual-shard plugin names and order, engine fields, device IDs, visible publication stamps, CLI output names and version handling. The final 18 tests passed in .12 s. The audit reports on-demand isomer calculation under disk pressure separately from an actual failed copy and exposes unconfirmed mounts. Listed-candidate shard population can be smaller than full owner coverage, so report it independently and reject any overflow. The 400×25 literal and metric-key requirement is the preregistered rehearsal criterion, stricter than the launcher's 1–25 rule. Flag no movement as a separate observation, alongside guard abstentions, before making a release decision.
