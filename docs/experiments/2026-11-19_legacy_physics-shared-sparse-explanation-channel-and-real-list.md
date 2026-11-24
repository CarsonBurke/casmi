---
date: 2026-11-19
line: legacy
arm: physics-shared-sparse-explanation-channel-and-real-list
status: legacy
result: interface and resource profile only, no ranking result: listwise gradient reaches the fragment encoder, scores invariant to writer inputs; 16 lists give 10.6M edges (median 388 per view), bank ~490 MiB
topics: forward-model, compute-infra
parent: Centred-f0 fixed lookup packages
moved_from: ABLATIONS.md line 15558 at b2b89c7b
---
### Physics · Shared sparse explanation channel and real-list resource profile

The independent assignment-only fit 21797 was canceled before execution when
the user moved to one jointly trained judge. The new channel projects actual
peak–fragment edges into c2-rank's listwise Judge. A fixture using c2-rank's
current implementation confirmed that a listwise output gradient reaches
the fragment encoder and that scores are invariant to changing the writer's
conditional/prior likelihood inputs. This is an interface check, with no
ranking result.

The CPU resource profile used 16 complete lists selected by the fixed query
hash across source and class, 7,977 candidates and 16,444 supported exact drawing
and scan requests. It produced 10,613,647 edges and 3,444,429 referenced fragment
tokens. Edge counts per view were median 388.5, p90 1,576, p99 3,457 and max 5,698.
The bank occupied about 490 MiB, above the forecast because the referenced
fragment token table alone was 365 MB. Scoped CPU was 12.71 s, .43 GiB anonymous
peak and .83 GiB process RSS, with zero GPU. Cold mapped I/O dominated elapsed
time. The first attempt caught a read-only view-index assignment before edge
expansion. The corrected projection preserves missing views and was used for
this result.

Batch budgeting must use actual edge counts and keep complete candidate lists
intact. Full pretraining should build banks in reusable shards or compact the
fragment descriptor table before scaling to DB-sized batches. The trainer
shares one checkpoint across synth2 pretraining and measured listwise
fine-tuning. The measured roster requires actual c2 writes, same-formula
isomers, and search-pool or judge-mined rivals. Neither source stage has been
trained yet. [Profile protocol](docs/history/physics-2026-11-19.md#shared-judge-replaces-the-standalone-physics-arm) ·
[Measured resource receipt](data/tmp/physics_20261119/fragment_profile/build.json).

