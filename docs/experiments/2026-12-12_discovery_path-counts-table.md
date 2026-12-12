---
date: 2026-12-12
line: discovery
arm: path-counts-table
status: completed
result: "39486 and 39508. Supplied receiver + four raw policy mounts preserve peak features and recover unit-rate counts to 2e-6 relative across 10,792,449 routes. Receiver supplement .762s. Shared raw projections 74,976,641 bytes."
topics: inverse, architecture, speed
code: scripts/discovery/path_multiplicity_table.py, scripts/discovery/observed_counts_issue.py
scratch: data/tmp/discovery_observed_counts_20261212/
---

## 2026-12-12 · Bind exact retained-composition counts without changing an observation axis

Search for path-counts found no previous mount. [39379](2026-12-12_discovery_path-load.md) showed 6.603s to the authenticated full FIT table. [39431](2026-12-12_discovery_path-multiplicity.md) measured .10445 ms for lookup and full K2 adjoints on historical B128 at arbitrary learned exponent. Add compact count projections and unchanged [yield acquisition fields](2026-12-12_discovery_yield-reader.md) to those readers. No learning, prior mixing, evaluation, new anchors or protected data. Preserve the base tuple and expose unmodified transfer and joint offsets.

Verify signed count payloads via path_archive.Column, staging only the actual hashed bytes. Raw historical and prospective full/products each have one shared physical drawing order already bound by observed_two_channel_issue. Reuse authenticated catalogue counts where K1 cuts, masks and K2 inventory match exactly. Compute the remainder once. Validate the final projection by explicit signed integer coordinate arithmetic across drawings including the longest. Expect ~92k shared source drawings and ~240k additional, under 115 MB for the two raw role projections. Existing raw issuers resolve complete menus carrying identical physical keys over both policy variants.

CPU fixtures two CPUs 3 GiB .003 CPU-h .9 GiB RSS, floor import .35 GiB and 2 CPU-s. Raw issue through cpujob 4 CPUs 6 GiB, .009 CPU-h including signed mounts and CPU verification, 4.8 GiB RSS mostly mapped pages, ~2 GiB anon vs ~.55 GiB plus physical raw arrays and one byte per product. Expect <1s for warm generation from 55M additional rows at 39385 throughput. At least ~5s for SHA of previous projections and opening physical axes. Predict B128 GPU profile via gpuscope priority 2 4 CPUs, 4 GiB host 7 GiB device 30s, .006 CPU-h, ~13 GPU-s, ~2 GiB anonymous, <4 GiB RSS, 5 GiB device vs ~3 GiB static inputs, ~2s for the staged receiver, ~5s imports and CUDA setup. Use a supplied receiver slice plus complete raw policy mounts. Check exact physical inputs, cached observations and unit-rate conservation. No training.

### 2026-12-12 · Signed inputs and supplied verification

39486 [verified receiver](../../scripts/discovery/path_counts_profile.py) with the unchanged four-owner physical oracle, prior and joint offsets and independent BF16 coincidence reconstruction. At unit rates the zero-exponent K2 integral exactly recovered every exposure, and combined K1/K2 unit exponent recovered distinct counts to maximum 4.58e−5 over 2,167,084 products in the first scheduled B128, 1,270,096 observed hits. 3.87s load including supplemental upload and cache .762s, 11.37 CPU-s, 1.81 GiB RSS, 1.12 GiB anonymous, 4.72 GiB reserved.

39495 [raw projection](../../scripts/discovery/observed_counts_issue.py) handled both raw physical inputs. [History](../../data/tmp/discovery_observed_counts_20261212/history/receipt.json) 5401e96acb982709e33c6550d4f8115a723955402e60287f6a9e6e08f7624c54, 125,770 drawings, 39,436,954 products, 39,945,195 bytes. [Prospective](../../data/tmp/discovery_observed_counts_20261212/prospective/receipt.json) ba7b415dd2c1b8d93b332fb867a4736f0e3778f3a12bcb44b048578467f61132, 212,267 drawings, 34,177,985 products, 35,031,446 bytes. Both policies verified to share every raw physical inventory coordinate. 238,788 novel physical drawings across roles, 99,249 reused after matching both 64-bit words of each cut, prefix and mask as well as order, group, offset lengths and parent. Independent signed arithmetic matched 103,949 and 62,413 products on 172 and 171 stratified drawings respectively. 18.21 CPU-s, 3.72 GiB mapped / 1.17 anonymous. 39504 passed three CPU fixtures for identity, crossed roles, altered contents and independent raw reuse, 3.54s and .51 GiB anonymous.

Raw rates of one under common exponent .5 retain .60037 and .71069 of all opportunities on history and prospective. At 1, they retain .43756 and .57119. A slight shift from supplied panels survives in both raw roles. The maximum m values are 561 and 741. Use the signed projection on both raw roles and complete policy pairs in one GPU profile process, same 4 CPUs 4 GiB host, 7 GiB device, 24s cap, .005 CPU-h and ~12 GPU-s with .6 GiB imports and ~4s data minimum, expected 1.4 GiB anonymous, 3 GiB mapped and ~2 GiB device.

### 2026-12-12 · 39508 raw tables

[EventTable](../../scripts/discovery/path_multiplicity_table.py) and every signed observed dependency loaded together on both history and prospective for both full and products. First scheduled B128 per arm covers 8,625,365 theoretical routes and 3,656,311 measured K2 marks. Neighbor cache matched BF16 direct coincidence features exactly, no quota error. At zero exponent the integral reproduced all original K2 counts exactly. At one the combined rates matched the independently summed distinct identities at rtol 2e−6, atol 2e−5. Maximum absolute discrepancy .001343 at history full with all rates set to 1, large distinct counts and FP32 additions of reciprocal multiplicities. No ranking test.

Warm table readiness after the virtual input is available, in order, history full 1.04s including initial CUDA launch, products .347s, prospective full .251s and products .335s. The four independent loads and checks in one process used 9.42 CPU-s, 2.64 GiB RSS, 1.57 GiB anonymous, 1.04 GiB reserved on GPU. The wrapper keeps the original batch tuple and condition-specific offsets, with counts and cached neighbors separate. The original unmodified signed K1 and K2 axes remain the only source of observations.
