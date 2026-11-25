---
date: 2026-11-24
line: analog-ctx
arm: neural-context-pack
status: completed
topics: analogs, training-recipe, architecture
result: "Staged 4,096 guarded training lists with 71,767 cached graphs, 4,063 donor-supported lists, and mapped atoms for 93,518 of 262,144 candidate–donor slots."
code: scripts/analog_ctx/prepare.py
scratch: data/tmp/analog_ctx_20261124/training-pack
---

## 2026-11-24 · Stage physical neural reader inputs

`casmi.records find analogs` identified the registered older judge donor bank. These arrays use the joint-key [training roster](2026-11-24_analog-ctx_neural-training-roster.md), direct and separately measured neutral-loss and formula-shift evidence, and paired atom correspondence. The host reads the shared drawn graph cache. It builds local atom mappings from its arrays and never embeds key, source, catalogue membership or retrieval rank. A candidate's own donor is masked by its exact key. Take four physical donors and up to 32 peaks per donor; extra edges remain available in the original donor roster.

**Prediction and cost.** At least 3,950 original training lists survive graph validity and at least 35% of admitted candidate–donor pairs contain a mapped atom. CPU estimate .065 CPU-h, 3 GiB peak anon and zero GPU-s. The work floor is approximately .02 CPU-h and .42 GiB of packed graph, peak and correspondence arrays for roughly 65,000 drawings and 262,000 comparisons. Remaining work covers graph/fingerprint disk reads, compiler startup and array receipts. Four CPUs, 5 GiB cap, six-minute limit.

### 2026-11-24 · Retry after compilation error

Job 24935 stopped before writing the pack. Numba could not lower an expanded tuple shape in the parallel correspondence allocator. Use explicit dimensions and keep the same input and compute budget. The initial attempt had 2.81 GiB peak anon and populated the shared graph and fingerprint caches, so retries can reuse those rows.

### 2026-11-24 · Result

Job 24939 staged 4,096 lists and 71,767 distinct graph drawings. At least one donor with a retained peak was present on 4,063 lists. There were 93,518 candidate–donor entries with at least one paired atom out of 262,144 slots (35.7%, including padded and withheld slots in the denominator). The pack used 25.88 CPU-s and 1.47 GiB peak anonymous, with 4.75 GiB inclusive peak. A signed receipt binds the input roster and writes each array's hash.
