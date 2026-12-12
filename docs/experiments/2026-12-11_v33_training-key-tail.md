---
date: 2026-12-11
line: v33
arm: training-key-tail
status: completed
topics: speed, metric-key, kaggle-serving
result: "Synthetic signed-training lookup, four chemistry calls fell to one for the same ordered keys. One streamed suffix build served concurrent readers. 21 tests passed. No timing or model read."
---

## 2026-12-11 · Read recently committed exact keys during masked training

[Stage key reuse](2026-12-11_v33_stage-key-reuse.md) showed exact literal spelling lookups save repeated tautomer enumeration. [36529](2026-12-11_v33_issued-key-overlap.md) found 181 of 1,720 apparent stage-one misses and zero of 752 guided misses in 1,445,052 committed but unindexed rows. [37450](2026-12-11_discovery_system-assembly.md) paid 443.06 CPU-s for 20,995 new spellings. [37545 and 37552](2026-12-11_discovery_system-reach.md) paid 37.75 CPU-s for a further 2,682 and then authenticated that appendix. The most recent records establish the cost and growth of the persistent store. They do not establish the fraction of those drawings a future training export will use.

The shared resolver on signed training exports sees only the immutable prefix. Capture one bounded read-only hash view of contiguous committed records after that prefix, using the current RDKit-version cache, only with the explicit training cache path and a valid prefix generation. Never fill or refresh the shared index here. Preserve the prefix-only default for ordinary serving, isolated replays and stores lacking a verified prefix. No catalogue identities, graph-equivalence shortcuts, held outputs or submission changes. A failed or oversized extension must leave exact fallback available.

Use only private synthetic fixtures, via cpujob. Expect identical emitted spelling keys in order, zero fallback calls for a valid appended literal including stored empty keys, one fallback per unknown spelling, no extra tail scan across repeated queries or a second resolver using the unchanged root and generation. Test append visibility, stale-generation rejection, hash collision handling, incomplete input and allocation bounds. Expect the regression check to fail on the original resolver. One CPU, 2G, 25s per focused test run, ~2–6 CPU-s (.0017 CPU-h) and .55 GiB anonymous vs a .25 GiB, .9 CPU-s interpreter/import floor. Combined synthetic stage and isolated-training checks via two CPUs, 3G, 42s, ~5–12 CPU-s, .85 GiB RSS and .65 GiB anonymous vs a ~2 CPU-s and .45 GiB import floor. No GPU or real cache reads. No throughput or model claim from fixtures.

## 2026-12-11 · Synthetic regression and corrected path

37574 reproduced four chemistry callbacks on a synthetic store with one indexed spelling and three later entries, including a cached empty key. Only the fourth callback was for a genuinely missing spelling. The output values agreed with the expected keys on both passes. The call-count assertion failed as predicted.

[The resolver](../../src/casmi/v32/input.py) now checks the stored prefix first and probes the append snapshot only for misses. A training export calling [run_v33_serving](../../src/casmi/v33/serve_pipeline.py) already supplies the explicit `training_cache` root via its masked assembly capture. This covers normal and augmented training exports using that path. A missing, stale or unindexed root still falls back to exact chemistry. Ordinary serving and isolated replays have no shared training root and continue to use the indexed prefix alone. No change to ranking, chemistry rules, shared cache format or write behavior. As with any source update, fresh masked release inventories bind the current stack hash.

The process holds at most one memoized read-only extension for the same root, generation, covered row count and immutable part list. A lock prevents duplicate builds during concurrent initialization. The resolver reads only committed append parts in batches of 16,384 and verifies row continuity. A new append becomes visible to the next resolver. A changed generation during setup disables both lookups. The extension uses the existing 128-bit indexed hash and absolute offsets into `key.bin`. It is skipped above the 2,097,152-row append threshold. Arrays occupy up to 48 MiB per snapshot with a temporary 32 MiB digest table at that bound plus sorting and batch buffers. No persistent artifact.

[Regression fixtures](../../tests/test_v33_training_key_tail.py) passed 7/7 in 37584. The same ordered requests made just one callback. 37587 passed 21/21 including the 16,387-row cross-batch check, existing stage-one tests and isolated training cache tests. The latter run used .53 GiB peak anonymous and ~.53 GiB resident (.65 GiB including file pages). The new test file used .11 CPU-s outside imports and setup. 37574 and 37584 used .46 and .45 GiB peak anonymous. No production chemistry or cache reads. The speed tradeoff depends on tail overlap and how many observations amortize the upfront read and hash. There is no measured throughput or score result.

## 2026-12-11 · Binding scope

[37553 and 37555](2026-12-11_discovery_system-reach.md) identified an intervening append that changed 11 historical lookup states while the store generation stayed the same. A generation alone cannot identify the row cutoff. Holding the ordered committed part names fixed during resolver initialization preserves that distinction. A second resolver notices new part names even if the generation is unchanged. [Compact reach](2026-12-11_discovery_compact-reach.md) found all three of its distinct witness spellings already cached. That small read does not identify how many came from a recent append.
