---
date: 2026-12-11
line: discovery
arm: system-queries
status: completed
result: "All 845 opaque W1 owners, 2,053 scans and 389,815 peak pairs match indexed originals exactly. Eight source groups, zero multisource owners. Query schema matches the 739 development arm."
topics: eval-protocol, data-sources, dev-panels
code: scripts/discovery/system_queries.py
scratch: data/tmp/discovery_system_queries_20261211/
---

## 2026-12-11 · Bind measured W1 inputs for the assembly comparison

[37178](2026-12-11_discovery_assembly-rank.md) scored four generated lists with held-source supervision on 739 owners. [The masked W1 archive](2026-12-11_v33_masked-policy.md) and [reference inventory](2026-12-11_v33_reference-ceiling.md) identify 845 separate development owners and 2,053 scans. Before any new scoring, predict every original measurement maps exactly in signed opaque owner order to the [distant panel](2026-12-11_discovery_far-panel.md) query schema. Require exact row agreement with the signed archive and the original acquisitions including both peak arrays. Reject duplicates, dropped scans, mutated measurements and unrecognized schema. Compare with no fit, generation, grade or model, using only archived development inputs.

Export one measured test file. Keep per-owner library membership isolated in a custody sidecar for the [source veto](2026-12-11_discovery_far-proposer-source.md). No UID, source, exclusion, split or target information in the scorer payload. No confirmation or competition rows. The projection establishes alignment only. Donor eligibility and conditions on the ranking comparison belong to their respective studies.

CPU only via cpujob, two CPUs and 3G cap, 37s limit, no GPU. Single filtered metadata scan, exact indexed peak checks and one output write. Estimate 2–8 CPU-s (.0022 CPU-h) with .5–1.5 GiB RSS, .35–.9 GiB anonymous. Floor ~1 CPU-s and .3 GiB for imports, three small tables, filtered columns and mapped pages. Single-file synthetic tests 1 CPU, 2G cap, 32s limit, 2–6 CPU-s (.0017 CPU-h), .45–1 GiB RSS vs ~1 CPU-s and .3 GiB for imports.

### 2026-12-11 · Query and custody release

Job 37328 ran `scripts/host/cpujob --mem 3G --threads 2 --name system-queries --time-limit 37s -- env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.discovery.system_queries`. [Release](../../data/tmp/discovery_system_queries_20261211/release.json) SHA-256 `527e90bf7f1462c9aab735eee377608f2a2b5bff9b8db4fa5d405f1666d14a8e` binds the [builder](../../scripts/discovery/system_queries.py), signed inputs and two independent projections. Total 3,234,724 bytes including 1,554 for the receipt. CPU 1.46s, peak RSS .83 GiB, anonymous .42 GiB, 1.85 GiB including mapped files and page cache.

| Consumer | File | Bytes | SHA-256 |
|---|---|---:|---|
| Assembly inputs | `query/test.parquet` | 3,218,519 | `f3e932a65ab7f44930e1b317001c5d6e440bd99569c224eeda6d9a8e67bedd04` |
| Donor eligibility only | `custody/domains.parquet` | 14,651 | `ddd4ea8bacff288277075cc115ed231ae1e9ca572d228eb0476f108700f510e3` |

The UID-only W1 projection maps through `masked_policy.opaque` onto 845 ascending masked owner IDs. Newline-joined IDs without a trailing newline give SHA-256 `a3e26f59e7a3cf978eaf7d5e9309be54b4f668dc3b240e8fa14d3f60a30af051`. Exactly 2,053 distinct original acquisition rows preserve owner and scan order. Precursor, adduct, instrument, finite nonnegative energies, peak counts and all 389,815 mass and intensity pairs matched the signed raw archive. Scan IDs are opaque. The runner receives only the two grouping fields and six fields from `far_panel.OBS`. The custody table applies `far_proposer_source.family` to all constituent acquisition libraries of each owner. Eight distinct source sets, each a singleton. This is an archive-specific veto opportunity. Source tags are unavailable as raw competition features.

37351 could not collect the tests with the standalone pytest entry point because it omitted the repository root. 37353 used `.venv/bin/python -m pytest -q tests/test_discovery_system_queries.py` under the predicted cap, one CPU and 32s limit. Seven [fixtures](../../tests/test_discovery_system_queries.py) passed in 1.85s with .45 GiB anonymous peak. They check changed spectra and provenance, dropped, duplicate or reordered rows, reserved fields, schema drift and multisource vetoes. Ruff checks passed. No grades, masks or model parameters entered this release.
