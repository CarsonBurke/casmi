---
date: 2026-12-11
line: discovery
arm: catalogue-replay
status: completed
result: "38167–38168 reproduced all 23,945,261,184 packed bytes (baa0e657) and 88,171,434 TRAIN comparisons on fresh identity 33268276. Unchanged 17,592 answers, 446 misses, 11,794 edges. 38171 passed 7 checks."
topics: inverse, retrieval-recall, eval-protocol, metric-key, speed
code: scripts/discovery/catalogue_replay.py, scripts/discovery/catalogue_replay_issue.py
scratch: data/tmp/discovery_catalogue_replay_20261211/
---

## 2026-12-11 · Reissue the retired matrix for new consumers

The [original catalogue](2026-12-11_discovery_refit-catalogue.md) published 20,785,817 representatives over the 8,352 supplied TRAIN fold 0 formulas and retired its temporary 23,945,261,184-byte expansion after the original grades. New registered model comparisons need precisely that matrix. Source lookup in [the registry](../data.md) found the same inverse catalogue and isomers/fp.npy. No recomputation of fingerprints, formula assignment or answer support. Reuse the signed assignment layout verbatim and keep the original independent 17,592 answer and 446 miss ledger. The producer reads only the original input receipt, assignment layout and feature stores.

Predict an exact match to the original raw digest baa0e657, 45,633,209,236 authenticated wide CSR bytes, 88,171,434 comparisons for 18,038 receivers and fresh physical identity pins. Reject a change of any ordered row or any feature. Reissue only the transient expansion and its proof, then verify a read-only consumer against the archived controls. No scores, training, model choice, reserved data or promotion. Do not overwrite previous releases. Keep this generation available until the last new consumer finishes.

Single cpujob 1 CPU / 6 GiB / 210s for issuance, forecast 65–110 process CPU-s (.031 CPU-h), 3.3 GiB RSS, .30 GiB anonymous, 5.75 GiB with file cache. 37973 measured 73.59 CPU-s, 93s elapsed including a witness recomputation omitted here. A minimum near 56 CPU-s follows from sequential source integrity reads of 69 GB, streaming SHA of the 23.95 GB product plus readback SHA at roughly 2.1 GB/s. The remaining work scatters ~5 billion existing indices. Keep one sequential reader because source I/O and hashing dominate. Separate synthetic tests cpujob 1 CPU / 3 GiB / 28s expected 2–5 CPU-s, .58 GiB RSS against 1s, .25 GiB import floor. Consumer identity check 1 CPU / 2 GiB / 19s, 1–4 CPU-s, .54 GiB RSS against .6 CPU-s, .20 GiB floor, no GPU.

## 2026-12-11 · Signed reissue and release checks

38167 verified the archived 37973 source and consumer, read the original signed layout, checked 45,633,209,236 bytes of wide CSR plus the original pinned Morgan and row-map sources, and re-expanded exactly 20,785,817 representatives. The streaming and on-disk SHA-256 both matched `baa0e657da7d049d72c8d7f47cac48f73efc02afdf79f50965ed84a343e70873`. The physical receipt changed, as required for a new device/inode/timestamp tuple. The signed [producer](../../scripts/discovery/catalogue_replay_issue.py) at ff08b4894 is `bd49254fe34a76bd80595f68179b421662cd569a6f9b9c9925e3a0866077e316`. The new [receipt](../../data/tmp/discovery_catalogue_replay_20261211/receipt.json) is `33268276a66df33b98e283f19b29999506d3af3554f9ca21d461ed12c0fdf1b4` (6,113 bytes). The temporary bits payload is 23,945,261,184 bytes. All archived receipt, answer and layout files remain intact. 71.69 process CPU-s, 91s elapsed, .517 GiB process peak RSS, .256 GiB peak sampled anonymous, 5.70 GiB with file cache. Reusing the signed answer axes avoided the earlier witness scan and its high RSS.

38168 exercised the [consumer](../../scripts/discovery/catalogue_replay.py) SHA-256 `3df68dc8db9c8bdfec195a75c2cbc1c72cacf030a86bb32c0f25735fef8f0e55`. The score route rechecks the fresh physical release, exact equivalence of content proofs, all source axes and the original reader. It requires no answer ledger. The independent grade route additionally verifies the original witness and compact control receipts. Verified 88,171,434 comparisons, 446 misses among 18,038 TRAIN receivers, 10,668 families and 11,794 nearest-rival edges. 2.19 CPU-s, .746 GiB process peak RSS, .404 GiB peak sampled anonymous. This exceeded the initial .54 GiB RSS forecast because the prior-control reader pulls in the full legacy grade dependencies. No score tape or model was read.

38171 passed seven [fixtures](../../tests/test_discovery_catalogue_replay.py) in .58 pytest seconds. The 1s CPU scope reported .01 GiB peak anonymous with very few samples. Tests include a moved inode with identical bytes, corrupt historical axes and answer bytes, re-signed digest and CSR drift, missing witnesses during score issuance and rejection of the old catalogue identity for the new payload. No GPU used.

CPU admission for reissuance, from a clean destination only, was `scripts/host/cpujob --mem 6G --threads 1 --name catalogue-replay --time-limit 210s -- env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1 .venv/bin/python -u -m scripts.discovery.catalogue_replay_issue`. Subsequent physical releases must bind their own receipt, never assume identity with the current inode. The [round issuer](2026-12-11_discovery_round-issue.md) consumes `catalogue_replay.open_bank(catalogue_replay.RECEIPT_SHA)`. Only the [round judge](2026-12-11_discovery_round-grade.md) consumes `catalogue_replay.prepare(catalogue_replay.CONTROL)`. Keep all misses, all ties and the established order.
