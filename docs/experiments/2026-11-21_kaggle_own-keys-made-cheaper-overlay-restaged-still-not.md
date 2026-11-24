---
date: 2026-11-21
line: kaggle
arm: own-keys-made-cheaper-overlay-restaged-still-not
status: completed
result: tokenizer composition and ring-count prefilter makes own_keys 304.5 -> 210.6 s (-31%, 400 queries, 6.38M rows) with byte-identical keys; S2o-nbL-mk overlay restaged but not uploaded (score-neutral)
topics: speed, kaggle-serving
parent: 2026-11-20 — Write gate: one distribution over catalogue rows, writes and neither (proposed, predictions)
moved_from: ABLATIONS.md line 24896 at b2b89c7b
---
### 2026-11-21 · kaggle: own_keys made cheaper (lead's make-fast request); overlay restaged, still not uploaded · CPU only

**Lead's decision (67e3614c).** Don't upload S2o-nbL-mk on its own: it is score-neutral and costs serve time. Keep
the overlay staged. It ships with ranker's winning stage-2 recipe, refit on the mk analog features, in one upload.
First, cut the filters' cost.

**Why the literal fold doesn't fit.** `fps.rows` parses only fingerprint-cache misses, in the cache's workers, which
return CSR bit arrays. It has no channel for a composition string. Microbenchmark on 20k pool SMILES:
- unsanitised parse 38 µs; composition 57 µs;
- skeleton 303–336 µs: rebuild 164 µs, of which about 125 µs is per-atom Python, plus canonical SMILES 58 µs.
Rebuilding the skeleton graph from scratch saves 7%. RDKit's C++ `MolHash` ElementGraph (H removed, metals routed to
`heavy_skeleton`) is 1.7× faster but splits 34 of 19,938 skeleton groups, so it is not a valid filter.

**Change.** In `casmi.chem.heavy_composition_rings`, the composition is read from the SMILES text by a tokenizer.
- Any text outside the subset it reads goes to `heavy_composition`.
- With it comes the skeleton's ring count. The chain and branch bonds of a SMILES span its components, so ring-closure
  labels / 2 = E − V + C of the heavy graph, a property of the graph, not the spelling.
- The ring count is unknown, and matches anything, when the text holds an explicit H, a metal or a dummy. The skeleton
  removes or cuts those.
- `own_keys` narrows rows by (query, composition, ring count where both are known), then by skeleton, then keys.
  This is a necessary condition only, so keys are unchanged.

**Expected.** Byte-identical keys, and about 45% less time (projected from a 1-core tokenizer run: 1.55M → 0.84M
skeleton inputs, composition 92 s → about 24 s).

**Results** (`scripts/kaggle/own_keys_check.py`; full dev pools of 400 random queries, 6,383,809 rows, 4 workers):
- Keys are byte-identical to 1c43269's on every row (10,090 keyed).
- Wall time, back to back on the same host: 304.5 s → 210.6 s (−31%). The host's load average was 120–137 on 24
  cores, so the absolute figures are inflated: the old version took 287 s earlier.
  - New stages: tokenize 37 s, skeleton 85 s (851k structures), keys about 80 s (10k structures), joins and
    frames about 8 s.
  - The cut is smaller than projected because the key step does not shrink. It is now the largest part.
- Tokenizer composition equals RDKit's on all 6,291,468 unique pool and corpus structures.
  - It never gives a composition where RDKit cannot parse.
  - 13 structures have an unknown ring count.
- Ring count is a single value within each of 9,022 multi-member skeleton groups (500k-structure sample).
- Restaged `casmi-overlay-s2o-nbl-mk`: `analogs_mk` gives 0 rows differing from `anb_mk.parquet` and frozen ana_* equal
  on all 1,371,319 rows. `ranker --release nbl_mk` is bit-exact on 199,903 rows.

**Serve cost now.** About 210 s on 4 loaded local cores, likely less on a quiet host. That is roughly 5–9 min on
Kaggle under the same unmeasured 1.5–2.5× vCPU assumption, against 7–12 min before. The key step (about 25 ms a
structure, tautomer canonicalisation) is the floor of this design. Only a stronger exact prefilter before the
skeleton, or a cheaper skeleton, would go further.

