---
date: 2026-12-11
line: discovery
arm: system-measured
status: completed
result: "Frozen measured parent and site ballots issued for all 845, 21,057 of 21,125 positions each. Site adds 199 spellings across 92 owners. Six byte-matched projections and two new source-vetoed fits. No grading."
topics: writer, generation, retrieval-recall, data-sources, eval-protocol
code: scripts/discovery/system_measured.py
scratch: data/tmp/discovery_system_measured_20261211/
---

## 2026-12-11 · Measured parent and site listings for the 845 system comparison

[Assembly rank 37178](2026-12-11_discovery_assembly-rank.md) improved RR@25 on a separate 739-owner source-exclusion comparison. This issuance tests transfer of the **same** measured routes to the 845 public development questions. [Assembly union](2026-12-11_discovery_assembly-union.md) uses two measured ballots. The [parent](2026-12-11_discovery_parent-rank.md) ballot is `fit_joint`, four bridge then one ring for five rounds. The [site](2026-12-11_discovery_attachment-apply.md) ballot is `site_joint`, with the protected within-parent site swaps and the same ring listing. Keep all nulls, no refills, and all 845 questions. These are inputs to a single downstream budget of 25. The separate judge will compare against frozen Direct with no changes to its denominator.

Use the isolated historical attachment worker and verified compact 4,492 fit projection. For each deployment, the worker may see its own approved contributor dictionary, measured profile and matched weights only. Match each historical eligibility vector exactly and verify every projection against its signed constituent bytes. Unmatched deployments require explicit fitting using the frozen fit-only recipe or a documented blocker. No fallback to a nearby mask or unconditioned control. Preserve the signed measurement roster and input order, no acquisition source or training role as a worker feature. No answers, held results, other proposal roles or grading in this process.

I expect the two measured ballots to agree on most owners, with ≥1 distinct protected site replacement. I expect a typical 20+5 list to use all slots for most queries. No outcome tuning. First check verified masks, inputs and projection availability. Unit checks and inventory ~4–16 CPU-s each (.0045 CPU-h), floor .5 GiB imports plus a single tape and one mask join, .85–1.3 GiB RSS, anonymous ~.7 GB, 3G cap, two CPUs. Factual worker through cpujob only, no GPU. Forecast 35–85 CPU-s (.024 CPU-h), floor ~25 CPU-s for one search and site matrix per query plus staging a projected table per distinct eligible set, 2.3 GiB mapped RSS, 1.7 GB anonymous vs ~1.1 GB imported controller and worker. Use 5G cap, two CPUs and 133s limit. Refine before queueing if new deployments require fresh models.

## 2026-12-11 · Projection preflight

37311 verified the 95,174-piece inventory with 120,638 contributor records, 11,009 measured spectra and 32 matched weight sets of widths 38, 60 and 92. Cost 1.55 CPU-s, .80 GiB peak RSS, .35 GB anonymous. 37324 identified two unmatched source deployments, Enveda (496 questions, 2,880 donors) and MS-DIAL (6 questions, 4,472 donors). 37347 reports zero donor vetoes from acquisition or chemical overlap. Fit both new models inline with the original sampler, single-threaded fit, training-only roles and source projections. Expect an additional 8–18 CPU-s (.005 CPU-h), floor 3 CPU-s for two passes of projected conditional training, incremental ~.8 GiB anonymous on the controller, 5G cap and two CPUs with 150s limit, 0 GPU. The six matching projections must agree bytewise with the historical artifacts. Use the locked donor and measurement releases and archive the compact new coefficients only.

## 2026-12-11 · Issuance and readback plan

37393 passed all 9 tests including slot preservation and rejection of unsupported supervision (.43 GiB anonymous). 37397 sealed both 845-row lists on the [system queries](2026-12-11_discovery_system-queries.md) and [donors](2026-12-11_discovery_system-donors.md) with no missing dictionary. Release `cf60fa59c2ca578ddce4bcf4f31038a4d436fc0991d2c0b029f9160f1e46f5bd` includes the worker responses' hashes, all input projections and fresh weights.

Read back the four outputs against their locked bytes and independently reconstruct the source of each charged position from bridge and ring lengths. Compare slot-by-slot differences and distinct additions by literal spelling to separate site reorderings from extra drawings in the fixed menus. Keep empty questions in the denominator. Expect fewer distinct additions than changed lists. Budget ~1–3 CPU-s (minimum ~.3 CPU-s import and one read of <3 MB), .25 GiB anonymous and RSS (.15 GiB runtime floor), 1G cap and one CPU, 19s limit. No answers or grading.

## 2026-12-11 · Locked result

[Parent and site issuer](../../scripts/discovery/system_measured.py) matched six projected dictionaries, signal matrices and coefficient pairs byte for byte to the original attachment run. These cover 343 questions. The [training adapter](../../scripts/discovery/system_measured_fit.py) fit the other two groups from the same training roles. Enveda used 135 parent groups including 16 rings, and 11,719 site questions from 1,703 owners. MS-DIAL used 235 parent groups including 39 rings, and 17,116 site questions from 2,667 owners. These receive the same source withdrawal during fitting and proposal issuance. The 739 worker saw a single projection and its raw test input at a time.

[Independent readback](../../scripts/discovery/system_measured_read.py) 37420 verified every output digest, all six fresh coefficient vectors, the order of the 845 questions and all charged positions against the unpadded route logs. Each ballot filled 16,847 bridge plus 4,210 ring slots, leaving 68 empty out of 21,125. Both retained all 845 questions, with 841 full lists, two partial lists and two empty lists. The site ballot changed 681 positions across 126 owners. It added 199 literal spellings for 92 owners. The prediction of fewer added spellings than owners with movement was wrong on total spelling count. These counts precede key collapse and convey no hit rate. [System assembly](2026-12-11_discovery_system-assembly.md) consumes both frozen listings for the common comparison.

37397 measured 39.74 CPU-s in scope (.011 CPU-h) plus controller import, 1.40 GiB controller peak RSS, .49 GiB worker peak RSS, .93 GiB peak anonymous. The controller reached both fresh fits at 4.20 process CPU-s. Work stayed below the forecast owing to only 135 and 235 eligible parent groups, and bounded projection reuse. The readback used .14 process CPU-s including imports, .13 GiB RSS and .08 GiB scope peak anonymous. Zero GPU. The 2.81 MiB release keeps `{parent,site}.parquet`, `routes.parquet`, `models.npz` and `release.json` under the scratch path above. The issuer never overwrites the release.

Reproduce via `scripts/host/cpujob --mem 5G --threads 2 --time-limit 150s --name discovery-system-measured -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.discovery.system_measured` on a fresh output root. For the existing release use `scripts/host/cpujob --mem 1G --threads 1 --time-limit 19s --name discovery-system-measured-read -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.discovery.system_measured_read`.
