---
date: 2026-12-11
line: v34
arm: release-preflight
status: completed
topics: release, checkpoints-ema, kaggle-serving, eval-protocol
result: 125 files. FoldA 286 tensors loaded strictly. Nine signed outputs identical after isolation. No deployable runtime, eligible raw ranking or bound replay. 25 CPU tests passed.
---

## Standalone preflight for matched response readers

[Six frozen readers](2026-12-11_v34_response.md) use FoldA stage-1 evidence. The matched physical calibration also uses that checkpoint. Prediction: a CPU-only isolated package can load all six and the Forward weights, reproduce the physical channels and return nine finite, antisymmetric margins with aligned synthetic peaks, but cannot supply eligible raw rankings or establish production readiness. A Direct finalist receipt cannot qualify. Test rejection of changed weights, reordered channels, missing dependencies, wrong OOF folds, false or stale evidence and incomplete replay groups.

Stage only pinned inference weights, local source closure and metadata under data/tmp/v34_reader_fixture_20261211. No prediction archive, training examples, reserved queries, platform or external network. Verify the original calibration against the projection and checkpoint hashes, strict Forward load and complete sibling config, the five-fold component fit provenance separately from the four-fold Forward exclusion, normalization and graph orientation. Run an isolated CPU process with its own cache and import path. Check that a second invocation from the package produces the same identity and verification. Compare with the existing [release protocol](../validation.md) for raw replay. Report missing evidence explicitly.

CPUjob tests 3G two CPUs 60s, estimate .002–.005 CPU-h and 1 GiB, floor .001 CPU-h and .6 GiB for test imports. CPUjob stage and recheck 3G two CPUs 84s, estimate .004–.010 CPU-h and 1.6 GiB resident, floor .002 CPU-h and .8 GiB from two imports, checkpoint reads, CPU weight construction and small projected readers. Both zero GPU-s. Persistent output should be under 105 MB, mostly the 90.65 MB Forward weights. There is no OOF invocation or held-label read.

### 2026-12-11 · Initial check and stronger evidence

CPU 36845 staged 125 files at 6173a775a, 0.47 GB resident, 5 s. CPU 36850 loaded the detached copy, 0.54 GB, 4 s. Scores matched. Subsequent physical-grid changes added optional graph-first packing, with unchanged default scan order. Pin its final backend hash. Cross-check issued ranks against actual rows, the ordered unlabelled roster, linked OOF exclusions and raw per-query overlap. CPU 36876 first caught one synthetic test carrying a corrupted OOF digest into its duplicate-issuance case. Split those fixtures. CPU 36904 passed 25/25, 0.40 GB resident, 3 s. Repeat staging and detached preflight within the original aggregate budget, using a sibling directory until verified. Expect identical scores and rejection under the default candidate check when no runtime receipts exist.

### 2026-12-11 · Final closure

CPUjob 36914 at 1e0402561 staged [the diagnostic fixture](../../data/tmp/v34_reader_fixture_20261211/reader_manifest.json) and independently launched its own preflight under Python isolation. [Results](../../data/tmp/v34_reader_preflight_20261211.json) match across processes. The fixture has 125 inventory entries plus its manifest, 95,167,016 bytes total. Peak resident 0.63 GB, 7 s elapsed. Strict Forward load covered all 286 tensors at step 11,988. The physical issuer and neural physics reader each matched their direct projected scores through the shared grid. The six readers plus three physical outputs returned finite, antisymmetric margins. The original temporary fixture was superseded after checking its entire inventory.

These are two synthetic acquisitions on CPU. The live Forward backend imported, but the fixture supplies projected peak observations. It does not demonstrate raw spectrum generation, mixed-precision parity or production timing. The package depends on the local runtime versions in the report. FoldA excluded skeleton folds 0 and 1 of 4, with zero retained/excluded IK14 or skeleton overlap. The neural fit uses component folds 1–4 of 5. Those two fold definitions differ. Neither assignment alone establishes absence of training exposure for an issued query.

Default verification returned exit 1. No separate V34 end-to-end runtime or dependency bundle, eligible raw issuance with query-matched OOF evidence, or bound raw parity and stress checks was supplied. A Direct finalist receipt has scope `casmi.v34.direct-decision.v1` and is ineligible. No submission. No ranking gain measured.

### Reproduction

Run in a new directory with the pinned assets using `python -m scripts.v34.preflight stage --root . NEW_DIRECTORY` under CPU admission. Staging never overwrites an existing directory. Check the archived fixture with its independently recorded manifest identity.

```sh
fixture=data/tmp/v34_reader_fixture_20261211
scripts/host/cpujob --mem 3G --threads 2 --name v34-check --time-limit 45s -- \
  env CUDA_VISIBLE_DEVICES='' .venv/bin/python -I -B "$fixture/preflight.py" check "$fixture" \
  --manifest-sha256 6b5a5fa5b7dc61526be60dde25395139b6eb702198409939ee8b2f9c42d4c8c8
```

`--diagnostic-only` accepts reader verification alone. `--candidate DIRECTORY` checks the local evidence interface defined in [preflight.py](../../scripts/v34/preflight.py) and exercised by [synthetic tests](../../tests/test_v34_preflight.py). The interface is a proposal for the future runtime. The tool never assigns promotion authority.

* `runtime_manifest.json` binds the diagnostic identity, selected reader dependencies and the separate `runtime/` inventory. Names for the raw runner, builder, projection, ranker, kernel and environment must resolve to actual files.
* `eligible_ranks.json` binds the runtime SHA and exact `issued.csv`, `roster.json` and `oof.json`. Check query order, 25 distinct nonempty strings, completeness, fallback count and exclusion coverage. Chemical key validation remains an issuer attestation. Preflight cannot independently reconstruct training membership or verify an unsupported claim in the upstream receipt.
* `gate2_summary.json` binds the same runtime and follows the [raw replay](../../scripts/kaggle/run_v33_gate2_replay.py) structure. The check requires ten distinct owners per group, agreement between raw per-owner and summary overlap, and at least .99 mean top-25 overlap in each of three groups on both raw and common-slate paths. It checks heavy stress, complete roster, zero fallback and the existing conservative runtime budget.
