---
date: 2026-12-11
line: discovery
arm: catalogue-replay
status: running
result: unknown
topics: inverse, retrieval-recall, eval-protocol, metric-key, speed
code: scripts/discovery/catalogue_replay.py, scripts/discovery/catalogue_replay_issue.py
scratch: data/tmp/discovery_catalogue_replay_20261211/
---

## 2026-12-11 · Reissue the retired matrix for new consumers

The [original catalogue](2026-12-11_discovery_refit-catalogue.md) published 20,785,817 representatives over the 8,352 supplied TRAIN fold 0 formulas and retired its temporary 23,945,261,184-byte expansion after the original grades. New registered model comparisons need precisely that matrix. Source lookup in [the registry](../data.md) found the same inverse catalogue and isomers/fp.npy. No recomputation of fingerprints, formula assignment or answer support. Reuse the signed assignment layout verbatim and keep the original independent 17,592 answer and 446 miss ledger. The producer reads only the original input receipt, assignment layout and feature stores.

Predict an exact match to the original raw digest baa0e657, 45,633,209,236 authenticated wide CSR bytes, 88,171,434 comparisons for 18,038 receivers and fresh physical identity pins. Reject a change of any ordered row or any feature. Reissue only the transient expansion and its proof, then verify a read-only consumer against the archived controls. No scores, training, model choice, reserved data or promotion. Do not overwrite previous releases. Keep this generation available until the last new consumer finishes.

Single cpujob 1 CPU / 6 GiB / 210s for issuance, forecast 65–110 process CPU-s (.031 CPU-h), 3.3 GiB RSS, .30 GiB anonymous, 5.75 GiB with file cache. 37973 measured 73.59 CPU-s, 93s elapsed including a witness recomputation omitted here. A minimum near 56 CPU-s follows from sequential source integrity reads of 69 GB, streaming SHA of the 23.95 GB product plus readback SHA at roughly 2.1 GB/s. The remaining work scatters ~5 billion existing indices. Keep one sequential reader because source I/O and hashing dominate. Separate synthetic tests cpujob 1 CPU / 3 GiB / 28s expected 2–5 CPU-s, .58 GiB RSS against 1s, .25 GiB import floor. Consumer identity check 1 CPU / 2 GiB / 19s, 1–4 CPU-s, .54 GiB RSS against .6 CPU-s, .20 GiB floor, no GPU.
