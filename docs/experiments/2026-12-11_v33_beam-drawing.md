---
date: 2026-12-11
line: v33
arm: beam-drawing
status: completed
result: Both reported beam spellings failed RDKit kekulization. Explicit bonds recovered both keys, scored masks and usable molecule rows. 56 CPU checks passed. No ranking run.
topics: generation, metric-key, eval-protocol
---

## 2026-12-11: beam-drawing (v33)

### Before CPU fixtures

The shortlist team reports two empty Morgan fingerprints among 395,050 archived v32 tail entries, both from the two-step beam. Search found no earlier beam round-trip check. v33 uses that generator. The beam scores edited molecules and keys them before publication. Candidate comparison bits and forward evidence instead use the serialized SMILES. Predict a discrepancy if a sanitized edit emits text that cannot be reparsed or represents a different structure.

Test only the reported generated strings and small synthetic edits, never owner labels, rankings or protected inputs. Compare the raw RDKit parse, packed Morgan result, molecule row and score-domain behavior. Check any repair in the real beam path, with a valid sibling, a duplicate and an intentionally unusable product. Forecast <8 CPU-s per suite under cpujob, 2G cap and at most two threads, .6 GiB peak from imports against a floor of a few molecule parses and ~.4 GiB Python and RDKit/Torch. No GPU, model, corpus or leaderboard work.

### 2026-12-11 · The graph survives the edit but its canonical spelling fails

The two generated C67H64 strings flagged by job 36610 are in the [regression fixture](../../tests/test_v33_beam_drawing.py). Job 36620 (.45 GiB anonymous) found SANITIZE_KEKULIZE on both with RDKit 2026.03.3. The shared retrieval packer then returned all zeros. ServeMolCache assigned nonnegative rows with status 2. Changing the atom order in the fixture let both graphs sanitize and reproduce the failing spellings through the production edit serializer. AZCBNPLTVWNGJK and FYOQOHQCGIMAPD have identical Morgan-2 masks despite different identities.

The [beam](../../src/casmi/c3gen/beam_2step.py) scores the edited molecule before serializing its answer. [Serving](../../src/casmi/structure/drawing.py) now compares the emitted drawing's bits with those of the scored graph. If needed it writes explicit bonds from the graph and requires the recovered formula, key and nonempty packed mask to match. CSV formatting preserves a readable rescue. Guided edits compare against the actual packed scoring row. ADM and BRICS lack the original graph at reranking, so unreadable spellings are excluded before their quotas. Live Writer checks its own reserialization. An 8,192-entry process-local cache shares immutable packed bytes between checks and downstream packing.

Job 36677 passed the first four checks. Job 36681 exposed a missing required argument in the new ADM fixture. After fixing it, job 36688 passed 56 checks including both exact strings through the serving beam with synthetic edits and scorer weights, the joint context packer, molecule processing, CSV selection, Live Writer and the staging import closure. Peak anonymous memory was .50 GiB on one CPU. Pytest took 7.27 s including 1.92 CPU-s for the serving checks. The archived incidence is two rows in one query among 395,050 archived rows per the shortlist audit. No old cache was rewritten, and the frequency in a fresh run and leaderboard impact remain unknown.
