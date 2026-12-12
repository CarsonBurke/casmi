---
date: 2026-12-12
line: discovery
arm: observed-bundle
status: running
result: unknown
topics: inverse, kaggle-serving, metric-key, speed
code: scripts/discovery/observed_bundle.py, scripts/discovery/observed_bundle_build.py
scratch: data/tmp/discovery_observed_bundle_20261212/
---

## 2026-12-12 · Raw observation to portable molecular answer

Records search for Kaggle, smiles_heap, submission.csv and transfer_prior found [sequential mount measurements](2026-11-20_legacy_kaggle-mount-and-reachable-catalogue-decision.md), [prior schema](2026-12-12_discovery_transfer-prior.md), [physical axis](2026-12-12_discovery_observed-bank.md) and [legacy CSV checks](2026-12-03_makefast_kaggle-stagea.md). The competition sample has two fields molecule_id,smiles with 25 semicolon-delimited strings. Test the exact input-only deployment path locally, without any external sends, training inputs or fixed queries in its payload. Match the signed raw issuer. Preserve all supported physical rows and resolve each requested drawing without SMILES parsing. The portable reader must use bounded buffers on high-latency mounts. The public projection concerns each unmasked physical candidate only. It cannot be used on the masked 845 historical observations.

Prediction for the 90,821,723 physical drawings including nonrepresentative tails, 4.68 GB of drawn text and 727 MB of offsets compress to 1.35–2.10 GB in independently authenticated sequential Zstd blocks. Public 7-byte evidence compresses to <220 MB. Check three mass strata of 65,536 entries, compare profile decode to the unmodified mapped source, and measure duplicate skeleton coverage over the signed representative prefix to choose the compact metric identity proof. Compute a single pinned SHA-256 for each unpinned source during profiling. Forecast 8–20 CPU-s (.0056 CPU-h), ~2.6 GiB peak RSS and 1.5 GiB anonymous vs 6s and .95 GiB working arrays and imports. Two CPUs, 5G, 48s including cold physical reads. CPU fixture checks 1 CPU 2G 25s, 1–4 CPU-s and .4 GiB RSS against .3 GiB/.7 CPU-s import floor. Full stream pre-estimate 55–126 CPU-s, four CPUs, 3.5 GiB RSS and 1 GiB anonymous vs minimum 30 CPU-s including roundtrip and .8 GiB imports, source maps and buffers. Refine after the profile. No GPU. No scored claims.
