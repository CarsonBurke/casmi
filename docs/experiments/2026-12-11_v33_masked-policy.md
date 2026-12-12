---
date: 2026-12-11
line: v33
arm: masked-policy
status: completed
topics: eval-protocol, kaggle-serving, shortcut-leakage, c3-absent-truth, metric-key
result: "845 raw queries (2,053 scans) share a 264-row DB, 104-row prior and 6,274-spectrum exclusion. 46/48 C1 retained references. Copy prefilter ~27× on 30 scans, identical exclusions."
---

## 2026-12-11: masked-policy (v33)

[Prior catalogue counterfactual](2026-11-29_ideate-chem_c3-membership-counterfactual.md) found 86 reversals from restoring catalogue metadata. [Arm A](2026-12-11_v33_joint-forward-pairformer-factorial.md) only confirms ranking on retained slates with zeros for missing cases. [Global withholding](../ideas/global-catalogue-withholding.md) asks about discovery against real competing keys. A development read, with known adaptive and upstream exposure.

Materialise a single catalogue mask for all 845 distinct answers in the fixed exact comparison. Remove the 238 masked structures globally, including other drawings, from the whole DB, curated prior, missing-structure injection, seeds and reference spectra. Require all 607 member controls remain unmasked. Supply row ordinals and raw measurements to inference, no truth strings or per-query catalogue hints. Match the stored index by raw and canonical keys, charge-independent skeleton candidates checked by metric key, and closure through known alias links. Predict at least 200 excluded DB rows, at least 200 excluded reference spectra, nonempty curated removals and zero answer-key overlap with controls. Report incomplete support, membership and alias risks. Verify actual serving routes with adversarial fixtures. A generated correct key remains eligible. Upstream trained models and synthon vocabularies remain unchanged.

Preparation only, no model scoring or reserved folds. Store data/tmp/v33_masked_20261211. CPU floor a sequential pass over 90.8M keys, skeletons, sparse identities and rechunked reference metadata plus raw scan lookup, ~6 CPU-s, ~350 MiB working set with mmap. Project ~20–65 CPU-s and 3–5 GiB RSS with page cache and structure indices. Cap 7G, two CPUs, 139s, 0 GPU. Persistent digests and metric keys use existing stores. Synthetic tests under cpujob. Register actual GPU read separately when a trained model qualifies.

### 2026-12-11 · Reference policy before compilation

A per-question list of removed reference rows can itself reveal the C2 answer, even if it contains only numeric pointers. Use the same reference mask for the entire exact population. Globally exclude all C2 and C3 truth spectra plus the union of all own-acquisition and unified copy masks. Leave other C1 replicates eligible and measure how many of 48 retain any. Hide query and spectrum IDs behind fixed opaque identifiers. Compare global withholding only against results from the same policy. This intervention can remove a legitimate analogue of a different query.

### 2026-12-11 · Remove exact nonmatches before copy comparison

The raw acquisition exclusion pass in 36004 exceeded the CPU estimate. It calls entropy similarity even for wholly unrelated spectra in a 3 Da window plus adduct windows. [Earlier isomer study](2026-11-22_omnirow_isomer-discriminator.md) used an entropy margin diagnostic. Here each matched pair of weights x,y contributes at most (x+y)/2 to the entropy similarity because Bernoulli entropy is at most log(2). All matched reference weights sum to at most one. Therefore more than 2×(1−COPY_SIM) missing query weight certifies a non-copy for that comparison. Check support against **raw** reference peaks. Centroiding keeps one measured mass and never creates another. Use this upper bound separately for full and fragment scores. Retain all possibilities for the existing exact kernel and peak-count rule. Measure expected query coverage equality on synthetic adversarial fixtures and compare 12 physical queries on identical reference indices under cpujob. Predict exact equality and >3× kernel speedup, same row set and 0 GPU work. One sampled pass ~3 CPU-s plus compilation, estimate 8–24 CPU-s at <2 GiB RSS, 4G cap and two CPUs. The full assembly budget remains 7G/2 CPUs, 139s limit.

### 2026-12-11 · Physical copy bound profile

36004 stopped at its 139s limit, .85 GiB anon and 6.65 GiB incl page cache, while comparing reference spectra. 36010 passed 41 CPU fixtures. 36011 [ABBA profile](../../data/tmp/v33_masked_20261211/entropy_profile.json) over 12 uniformly spaced real queries (30 scans, 25 exclusions) found identical excluded indices in all four passes, baseline 21.287/21.195s against bounded .792/.774s (~27×). Actual 91 CPU-s mostly dominated by the two full legacy passes, 2.04 GiB RSS. Rerun assembly with the exact bound and one Numba worker for the remaining small candidate batches. Project 50–100 CPU-s based on the sample, unchanged cap. Final bundle under inputs/.

### 2026-12-11 · Global mask result and independent readback prediction

36014 [assembly](../../data/tmp/v33_masked_20261211/inputs/audit.json) found 264 removals out of 90,821,723 structure rows, 104 matching curated prior entries and no curated missing injection rows. Checked 1,031 matching skeleton candidates and closed 271 aliases for the 238 masked cases. 231 of 238 have DB matches in the skeleton check. The library loses 6,180 spectra to identity and 94 more to the joint acquisition and copy rule. 46/48 original C1 retain a reference after global withholding. Keep the two losses in their original stratum. The 607 catalogue controls are disjoint from withheld aliases. CPU 40.64s, 3.31 GiB RSS, .84 GiB peak anon. Inputs under data/tmp/v33_masked_20261211/inputs (test.parquet, catalogue.json, references.json). The builder uses a single numeric removal set for every query.

Read back through the production argument parser, verify assets, all SHA-256 bindings, both directions of the representative relation for sparse aliases, opaque IDs, coverage of every cell and the same library mask for every query. Predict zero unremoved duplicates and one reference array shared by 845 queries. Cost floor one streaming hash over ~1.6 GiB and one representative gather, ~2 CPU-s, ~100 MiB transient plus imports and mapped rows. Budget 5–15 CPU-s, 1.5 GiB RSS, 4G and two CPUs, 52s and 0 GPU. No model claims.

### 2026-12-11 · Verified production inputs

36052 hit an argument parser error before reading inputs. After wiring the verify subcommand, 36061 reproduced 845 unique IDs, 2,053 scans, 264 DB ordinals, 104 curated prior entries, zero curated missing rows, and one shared 6,274-spectrum removal array. All sparse aliases of blocked representatives were excluded. Actual 4.17 CPU-s, 1.25 GiB RSS and .48 GiB anon. Reproduce with `python -m scripts.v33.masked_replay verify` under cpujob.

36039 passed 86 CPU fixtures across raw and assembly-only replay, catalogue, policy, readback, and existing serving tests. Multi-precursor unions can exceed 640 slots. The model now uses the actual union width with no truncation. Empty assemblies bind scan identities in the receipt. The external grader checks for withheld catalogue keys across all questions, and credits only canonical issued keys in the scored support. List padding, empty bags and missing answers score zero. This does not include a trained checkpoint run. Formula vocabularies, pretrained weights and prior development choices can still encode historical exposure. A global removal can also exclude a legitimate analogue of another query.

### 2026-12-11 · Independent stage evidence

36267 confirmed all 845 signed raw inputs in the integrated reader. The archival [30-query audit](../release-audit-2026-12-11.md) separated 282 missing candidate slots from 63 changes to rank among shared candidates. eb98b4900 fingerprints the actual acquisition, reference mask, seed list, added keys, activation inputs, occupancy and issued order under independent issuance. A missing optional template block broke the first combined test after compact packing. 68d92256a records that absence and rejects a partial block. 36445 passed 64 tests including the full independent CPU audit.

A paired precursor comparison uses the same checkpoint and signed inputs with and without --disable-alt-hyps, then compare --precursor-treatment. Both arms retain the measured precursor clusters. 36415, 36428 and 36430 checked real tiny generation and isolated packaging including schema v4. Holding the roster fixed measures total policy effects because older [IsoRefine](2026-12-11_discovery_isorefine-cohort.md) shares draws across queries. No new score inference.
