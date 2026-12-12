---
date: 2026-12-11
line: v33
arm: guided-key-reuse
status: completed
topics: speed, metric-key, kaggle-serving
result: "Guided graph equality avoided 609 of 1,462 InChI calls for 768 fold-1 proxy products with exact key and skip decisions, improving total key CPU by 4.5%."
---

## 2026-12-11: guided-key-reuse (v33)

Training-slates job 36148 spent 58.333 s in non-IsoRefine C3. Regio-speed and guided-pack each account for a small absolute saving. Records find returned no prior guided key optimization based on ToBinary. The guided fast path calls MolToInchiKey twice for reactive products if the first key survives the collision checks. Hypothesis: reusing the first key when tautomer canonicalization returns the same serialized structure can avoid ≥25% of all calls, with exact keys and skip flags. Preserve current bypasses, tautomer limits and fallbacks. No change to the chemistry of the baseline, including bounded enumeration, and no cross-query cache.

First characterize the baseline on guided-pack's 16 bags. Take each bag's first 48 surviving sanitized proxy products in deterministic insertion order, equal to the default budget. Use the standard key function with empty seen sets. Measure fraction equal by RDKit binary serialization before and after canonicalization and verify outcomes against recomputing each second key. No panel, labels, model, or DB. If promising, run ABBA timings for exactly this proxy sample, reject any disagreement, and add adversarial unit fixtures. A different candidate distribution in deployment could change absolute savings.

Estimate 4–14 CPU-s (about 3 s imports, .3 s product generation plus .2 s minimum for 768 InChI computations) for profiling, up to 24 CPU-s for timing. Expected .98 GiB RSS (~.9 GiB import floor), 0 GPU-s. Tests 4–11 CPU-s including ~3 s imports at .9 GiB RSS (~.5 GiB floor). CPUjob caps 2 GiB, two CPUs, 53 s profile and 45 s tests.

## 2026-12-11 baseline characterization

CPUjob 36533 measured 1,462 calls on 768 products, 694 second calls, 670 unchanged keys and 609 identical default binary graphs. No differing keys for identical graphs. RDKit AllProps included computed metadata and gave 0 identical comparisons. InChI CPU .15585 s. Ordered digest cb62c2120a6017047f6fdc67012b592a410594fb529ab3eea00820008d6e3f47. Total 3.78 CPU-s, .979 GiB RSS, .53 GB anonymous and .74 GB with pages. For the paired run, require full serialized graph equality on these coordinate-free generated products and fall back if serialization fails. Forecast 8–20% CPU reduction over the whole key path. Keep every chemistry decision unchanged.

## 2026-12-11 paired measurement

CPUjob 36535 ran `python -m scripts.v33.profile_guided_keys ../..` with the equality check disabled for A. ABBA totals 2.14278 → 2.04601 CPU-s and 2.15246 → 2.05438 wall-s across two passes per arm. Median per-bag ratio 1.075×, minimum 1.0003×. Every key and skip decision matched, including digest cb62c2120a6017047f6fdc67012b592a410594fb529ab3eea00820008d6e3f47. The check saves 4.5% of total key CPU, below the 8–20% forecast. InChI calls took only .156 CPU-s for one baseline pass versus 1.071 CPU-s for the key path including tautomer enumeration. Graph reuse therefore cannot account for much of the 58.333 s total C3 cost on a different workload. This changes no enumeration limit and establishes no new claim about the validity of the existing bounded keys.

Job total 7.08 CPU-s, .980 GiB RSS, .53 GB anonymous and .58 GB with pages. CPUjob 36541 passed all 48 regio, guided-pack, guided-key, serve-slate and stage-key tests with .54 GB peak anonymous and .61 GB with pages. Ruff passed all changed Python files.
