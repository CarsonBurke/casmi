---
date: 2026-12-11
line: discovery
arm: system-pure
status: completed
result: "Exact 739 replay. On Direct, generated primitives filled 18,800/21,125 slots across 776/845 owners from 4,856,944 legal routes. Zero donors or outcomes."
topics: generation, writer, eval-protocol, retrieval-recall
scratch: data/tmp/discovery_system_pure_20261211/
code: scripts/discovery/system_pure.py
---

## 2026-12-11 · Generated primitives on the 845-owner Direct roster

[37178](2026-12-11_discovery_assembly-rank.md) consumed the four 25-position ballots from [36937](2026-12-11_discovery_assembly-union.md). The generated primitive ballot came from [36739](2026-12-11_discovery_cross-source.md), no measured donors, 701/739 owners had a proposal. Search found no Direct 845 run with that isolated policy. This is a no-outcome issuance for a separate matched comparison against Direct on repeatedly used development. No truth, candidate lists from other methods, mask predictions, protected roles, score files, training examples or catalogue queries in proposal generation.

Use the signed chemistry and site files unmodified (6ae63351, 920e4967), the original Policy.propose and Policy.write (9941d454) and exact factual intensity arm. Search precursor mass from every observed acquisition, with its recorded adduct. At most 25 slots in original order, no replacement for unavailable positions or duplicates. Retain the first 25 route numbers, scores and total count, and digest all legal routes by owner. The new worker only changes the outer roster and output binding. It receives signed generated arrays and five physical columns including an opaque grouping identifier. Never pass that identifier to Policy. In the controller bind the new [queries](2026-12-11_discovery_system-queries.md) and common donor receipt. The admitted training population is empty for every deployment. The donor mask and chemistry labels cannot enter the isolated worker.

Before Direct issue require exact replay of all 739 factual ballots, legal support digest, first 25 route IDs, score bits at historical float32 precision and counts from 36739 using only its physical input and signed source-free prediction logs. On all 2,053 scans for 845 development owners predict 650–830 owners receive a nonempty ballot, given broad precursor coverage but different masses. No scoring here. Keep ordered empty lists as charged nulls. Publish a signed primary role for the system reader.

CPU only under cpujob, 1 CPU / 2G / 23s per role, 0 GPU. 36739 observed 1.83 process CPU-s, .31 GiB RSS per factual worker. Floor one read of generated chemistry and two binary searches per precursor and each of 1,220 endpoints, one linear evidence traversal per owner and each supported route, ~1.5 CPU-s and .3 GiB. Estimate 2–6 CPU-s (.0017 CPU-h), .5–.8 GiB aggregate RSS including controller and JIT. Small tests 1 CPU / 2G / 18s, minimum .8 CPU-s/.2 GiB imports and arrays, estimate 1–4 CPU-s and .4 GiB.

### 2026-12-11 · Lock before issuing

37350 passed four fixtures covering empty, repeated, shuffled and truncated roles, owner and slot changes, unapproved files, columns and score order. Bind query receipt 527e90bf7f1462c9aab735eee377608f2a2b5bff9b8db4fa5d405f1666d14a8e. Run the two registered workers serially in one CPUjob (1 CPU / 2G / 40s combined, 4–12 CPU-s, .8 GiB RSS). Preserve the resulting ballot digest before separately binding the common donor release to the same 845 owners. The separate seal reads anonymous axes and hashes only, 1 CPU / 2G / 18s, estimate 1–3 CPU-s and .6 GiB RSS against ~.6 CPU-s, .3 GiB import floor. No donor exposure conditional on the vetoes. If the shared projection API changes, retain the exact ballot and verify it by its independent receipt before sealing.

### 2026-12-11 · Signed listings

37360 [ballot](../../data/tmp/discovery_system_pure_20261211/ballot.json) SHA-256 `9930712de67781e6e4b7dc225c470be7df59a8cc7949a06b6a3724cc8cd6ae1c`. The [worker](../../scripts/discovery/system_pure_worker.py) reproduced 4,280,665 legal routes by grouped digest, every offered string, route number and stored float32 score bit in the 739-owner top 25. That arm filled 16,708 positions over 701 owners. On Direct the same policy found 4,856,944 supported routes (grouped digest a9e96ddd), filling 18,800 of 21,125 positions with at least one proposal for 776 owners, within the predicted range. Keep all 69 empty owners and all 2,325 unfilled positions. These are proposal counts. The number of correct proposals is unknown to the generator. Scope 4.54 CPU-s, .237 GiB anonymous, controller .272 GiB peak RSS, replay and Direct workers .300 and .309 GiB RSS respectively.

37371 [release](../../data/tmp/discovery_system_pure_20261211/release.json) SHA-256 `9d1230ee529c6b486378c8125619207e3f4869829004b9ea19fe9e7a7fd73856`. All 845 opaque identities were in order a3e26f59 on the [common eight deployments](2026-12-11_discovery_system-donors.md). The shared custody loader checked source names and reconstructed mask assignment in the controller after generation. It used no outcomes. The seal cost 1.19 process CPU-s, .722 GiB RSS and .34 GiB anonymous. The additional .12 GiB over forecast included imports from the common custody module. 37380 passed all five [fixtures](../../tests/test_discovery_system_pure.py), including changed ballots and reordered donor axes.

[pure.parquet](../../data/tmp/discovery_system_pure_20261211/pure.parquet) SHA-256 `52baa78c976cb0290ca5d82f77d4e4cc5ac4cdc3d2d62b6d5d9f21576959cd58` contains the 25-position ballot consumed by [system assembly](2026-12-11_discovery_system-assembly.md). [routes.npz](../../data/tmp/discovery_system_pure_20261211/routes.npz) SHA-256 `a95791fb170b30f11271f808a294a2749c00334342508c006b78892080b681bc` retains aligned int32 IDs, float64 scores and total legal counts. A negative ID marks padding. Both files and the two receipts occupy 455,688 bytes.

The [controller](../../scripts/discovery/system_pure.py) guards existing output. For fresh issuance run `scripts/host/cpujob --mem 2G --threads 1 --name discovery-system-pure --time-limit 40s -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -m scripts.discovery.system_pure generate --query 527e90bf7f1462c9aab735eee377608f2a2b5bff9b8db4fa5d405f1666d14a8e`. Then use the same wrapper with an 18s limit and `seal --ballot <new-ballot-sha> --masks 63d2ead3ec12c34a8ccab1a0f992de1dfd257d17b689feb4d0439a460d1ffe77`. Runtime measurements make the generated ballot receipt specific to each execution.
