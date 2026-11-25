---
date: 2026-11-24
line: iso-rag
arm: c1-cross-adduct-opportunity
status: completed
result: "Carrier-adjusted independent-reference coverage added 7 public W1 C1 truths (70→77/136), kept all 33/40 NP C1 truths, and lost no existing C1 support."
topics: library-matching, eval-protocol, analogs, formula-adduct
code: scripts/iso_rag/c1_census.py
scratch: data/tmp/iso_rag_20261124/c1-w1-cross-adduct
---

## 2026-11-24 carrier-aware C1 opportunity

The [same-adduct opportunity census](2026-11-24_iso-rag_c1-reference-coverage.md)
retained nominated truth references on 33/40 NP and 70/136 public C1 bags.
The prior library reader included cross-acquisition and coarse-tolerance
comparisons. The strictly same-adduct test could hide independent
acquisitions that support the same neutral molecule.

Repeat the frozen W1 census with the identical copy, source and key
policies. For two reported singly charged monomer adducts in the same
polarity, additionally allow independent pairs whose measured neutral
precursor masses agree within 20 mDa after the explicit adduct carrier
correction. Keep existing same-adduct support. Predict 0–3 additional
NP and 10–25 additional public C1 truth bags. Require the original
opportunities to survive. This measures accessibility under the wider
acquisition rule. The branch is still a candidate-conditioned diagnostic.

Same-adduct job 25280 processed 7.61 million windows in 5.66 CPU-s.
Expected evidence expansion below 1.7 times. Use a 15 million window
count limit, 60 s command limit, two CPUs, 3.5 GiB peak inclusive cap,
zero VRAM. Expected .002–.006 CPU-h, with 1.15 GiB anon and 2.8 GiB
inclusive. Floor one signed physical metadata/peak payload read plus
scan comparisons within the exact precursor windows.

## 2026-11-24 observed opportunity

The wider rule recovered seven new nominated public C1 truths and
preserved every originally supported C1 candidate key. Public coverage
rose to 77/136 (.566) and NP stayed at 33/40 (.825). The public gain
fell below the registered 10–25 prediction. This acquisition correction
addresses a small share of the gap to the broader historical reference
inventory. Independent raw support still leaves 59 public C1 queries
uncovered in this lane. The remaining model gain must draw on the
measured-spectrum trunk as well.

Job 25292 audited 10,018,308 precursor windows against the signed store,
retaining 365,393 candidate/acquisition pairs after containment-copy
closure. It used 5.43 CPU-s, 1.10 GiB peak anonymous and 3.33 GiB peak
inclusive. The wider search found additional processed-copy witnesses,
so the C2/C3 pair ledgers should not be interpreted as paired ranking
outcomes. This arm made no model or probability read.
