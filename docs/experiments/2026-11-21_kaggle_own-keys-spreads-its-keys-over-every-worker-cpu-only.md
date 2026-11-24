---
date: 2026-11-21
line: kaggle
arm: own-keys-spreads-its-keys-over-every-worker-cpu-only
status: completed
result: own_keys chunk sizing spreads tautomer-keying over all workers: 220.0 -> 150.0 s at 400 queries (-51% vs first port 304.5 s), gate 240.8 -> 147.0 s, keys byte-identical
topics: speed, kaggle-serving
parent: 2026-11-21 · prior2 M1 · Selection and complementarity on the series panels
moved_from: ABLATIONS.md line 30514 at b2b89c7b
---
### 2026-11-21 · kaggle: own_keys spreads its keys over every worker (speed is every line's job, AGENTS.md 86d65d55) · CPU only

**Profile** (the parity gate `nbl_parity.py analogs_mk`, 1.37M dev rows, 6 workers, fresh caches): 231 s in all.
`own_keys` took 173 s, `fps.rows` 39 s, the analog fingerprints 10 s and the features 8.5 s.

**The gap:** `_tag` cut every stage into fixed 10,000-structure chunks.
- At about 25 ms a structure, the dev shortlist's 20k structures to key made 2 tasks, so 2 of 6 workers ran.
- The kernel's 400-query pool has 10,090 keyed structures, also 2 tasks: one ran 10,000 and the other 90. So one
  worker did essentially all the tautomer canonicalisation, about 250 s, against an analytic 63 s on 4 cores.

**Fix:** `_map` sizes chunks at min(10,000, ⌈n / (8 · workers)⌉), with at least eight per worker. The
short, costly key list now spreads over every worker. The cheap stages keep 10k chunks.

**Result** (back to back, same host, load 93–136 on 24 cores):
- Kernel scale, 400 queries, 6.38M rows, 4 workers: 220.0 s → 150.0 s. Keys are byte-identical on every row.
- Against the port as first committed (1c43269, 304.5 s), that is −51%.
- The gate (`analogs_mk`, 6 workers): 240.8 s → 147.0 s. anb_* are still 0 rows off `anb_mk.parquet`, and the ranker is
  still bit-exact.
- The kernel-scale minimum for this design is about 150 s on 4 cores: keys about 63 s, skeletons about 64 s,
  tokenizing about 24 s. The next lever is a stronger exact prefilter before the skeleton, for example a heavy-degree
  multiset read from the SMILES text.

**Also merged main into kaggle** (904161e7):
- `src/casmi/chem.py` keeps writer's `skeleton_key` and main's `heavy_*` / `MetricKeys`; `ABLATIONS.md` keeps both
  sides.
- `tests/test_kaggle_assets.py`: 9cadebe's precision guard had broken the qualification fixture, which has no receipt.
  The fixture now carries fp32 receipts, and the test checks the guard's three refusals (fd979269).
- 215 chem, kaggle, analogs and serve tests pass.

