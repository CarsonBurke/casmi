---
date: 2026-12-11
line: discovery
arm: writer-core
status: completed
result: CPU fixtures matched 6b86f17e9 byte-for-byte across retrieval and 1,536 draws. Three synthetic queries issued the same offers with all scripts blocked. 28 focused checks passed.
topics: writer, generation, eval-protocol
---

## 2026-12-11: writer-core (discovery)

### Before CPU fixtures

The live Writer CPU checks passed on main, but the package still imported the [V4 builder](../../scripts/aligned/build_analog_store_v4_clean.py) for numeric kernels. The [analog protocol](2026-11-24_writer-analog_stage2-v2-clean-certified.md) specifies carrier-specific direct and neutral-loss retrieval and exact bipartite reranking. Move those kernels into the package and preserve the original interface for builder callers. The historical raw issuer remains pinned to its old tree.

Against 6b86f17e9, predict identical packed arrays, selected donor ordinals, two-channel similarities, and all 512 token draws, scores, done masks and emitted offers for the same synthetic inputs. Check the production import path in a process where scripts are unavailable. Exercise multiple carriers, duplicate peaks, absent matches and owner exclusions. Use CPU fixtures only, no GPU, protected scans, model assets or leaderboard measurements. The minimum work is an import, Numba compilation on a new module path and streaming a few synthetic queries through a 16-channel model. Expect 3–20 CPU-s per suite and .7 GiB peak resident, about .5 GiB for shared imports plus dense offsets of two 800,001-entry indexes. Bound each cpujob to two cores and 2G.

### 2026-12-11 · Extraction and checks

[Packaged kernels](../../src/casmi/aligned/analog_retrieval.py) supply peak merging, packing, bipartite matching and retrieval. [LiveWriter](../../src/casmi/v33/live_writer.py) imports those directly. The current V4 builder re-exports its existing helper names. The four functions have identical syntax trees to their pre-move versions after accounting for names and docstrings. No changes to the historical issuer or its required checkout.

Jobs 36554 and 36561 ran the same synthetic CPU fixtures before and after the move (.60 and .63 GiB anonymous). We hashed shapes, dtypes and raw bytes in order. The packed query arrays matched (SHA-256 prefix 833b974fd0d7), as did indices and channel scores with full, clipped and excluded nominations (bb1e48175421, 47daaca4f0cc, da37d0f69602). Three independent input queries each made 320 + 128 + 64 draws. Tokens, scores, completion masks and formula prompts matched (ed2bbc38b707), as did all emitted proposal fields (53542d9ac596). Job 36564 repeated the model check in isolated Python with the entire scripts package blocked and reproduced both hashes (.49 GiB anonymous).

Job 36573 passed 28 tests across [retrieval](../../tests/test_aligned_analog_retrieval.py), [live issuance](../../tests/test_v33_live_writer.py) and [offline language scoring](../../tests/test_discovery_leader_channel_writer.py) at .52 GiB anonymous. No production weights, reference arrays or query data were read. Approved deployment assets, device execution and ranking efficacy remain unverified.
