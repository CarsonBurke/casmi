---
date: 2026-12-12
line: kaggle
arm: discovery-duplex
status: running
result: unknown
topics: kaggle-serving, release, inverse, writer
code: scripts/kaggle/discovery_parity.py
---

## 2026-12-12 · Production dual amplitude model with generated competition

Records search duplex and 40945. [40887](2026-12-12_discovery_retrieval-amplitude.md) found +.02517 under supplied composition and +.00616 on the frozen reader. [40921](2026-12-12_discovery_retrieval-production.md) refits production. Neither result implies the same raw effect under the [40945 package](2026-12-12_discovery_observed-duplex.md). Predict +.007 prospective over 40893, uncertain sign on history. Stage two private archives only. Verify 40945 release 2f677f5ed4ea36dccaa39d3c9f1f9b54289c16fef2ef1faf428c0d012ee23042. Expect 809,717,760 model and 4,024,320 reader bytes. CLI and hashes .003 CPU-h / .25 GiB RSS vs .0006 CPU-h / .08 GiB imports and transfer. Zero GPU. No competition decision pending actual diagnostics and rehearsal.

### 2026-12-12 · Private model packaging

Uploaded the new private reader and matched seven expanded file sizes. The separate 772.207 MiB inverse archive failed creation after upload (474.013 MiB remaining private dataset quota, CLI exit status zero). Do not delete or publish existing assets. Stage the same weights in a private Kaggle model with no public distribution, using a separately sealed wrapper. Preserve both original file digests. Same transfer budget as above. No score or training change.

### 2026-12-12 · Full precision model and rehearsal

Created [private Kaggle model](https://www.kaggle.com/models/marvintmb/casmi-discovery-inverse) 803008 and verified isPrivate before sending both inverse.pt 664a488f818504f1230f168f48887a5ecf33d408c17d67519b5d7cfbd6c14de8 and inverse.json 680f4307d42ca54e9434d888c6558c87250168cc558a5d58c504f6c22ec65342 as PyTorch variation duplex (798747). The model mount wrapper 40997 release 9bf5fde8e6e5cfa7034b63c9c2e9a16cf91d3520339244dc5b9abba57665ac4d, source 1a7fec431efe90e2e84e7e185843ef28cf0c90e9d3d7c24e1375afb5e879591b, metadata 76825e24d7b3f4696cb3c04593e30fd3193ed697e254330fc359e7f0e0959f6b. Private pinned T4, offline. Require 40952 CSV e6fa37882da52e6cf5471b6179662847c07aa942e07231bb6de1b23660bc622d, 400 IDs, zero fallback. 399/1/0 DB/C/W first and 3127/6332/541 positions. Expect 610–880 GPU-s, previous 639, floor ~500s including both writer paths, 6–13 GiB host, 3–6 GiB device. CLI .001 CPU-h .12 GiB RSS vs .0003/.08 import.

Kaggle listed version 1 private with both file sizes matching. Pushed [Duplex v1](https://www.kaggle.com/code/marvintmb/casmi-discovery-duplex) 13:53 UTC for hosted rehearsal only.

### 2026-12-12 · Source audit while queued

At 15:04 UTC the [pulled v1](../../data/tmp/discovery_duplex_check_20261212/) has exact script SHA-256 1a7fec431efe90e2e84e7e185843ef28cf0c90e9d3d7c24e1375afb5e879591b and matches the local metadata including private visibility, pinned image and model version. Kaggle rendered the framework component as PyTorch. Updated the checker to accept that exact enum spelling only in the framework field and tested unchanged owner, model, variant and version requirements. Three fixtures pass. No hosted output yet.

### 2026-12-12 · Do not submit v1

[41530–31](2026-12-12_discovery_retrieval-race-physical.md) recovered one generated witness with two invalid nonring flags. Both archived catalogue paths verify topology, as does public Scalar 59755626. The separate generated writer in Duplex calls an older path that raises on this valid graph. The counterexample was found with a new proposal network. It establishes a latent exception, not that original Duplex would encounter that witness. The stored isolated correction passed the witness. Any new submission using generated structures on this path needs a repacked artifact and full rehearsal. No existing archive modified.
