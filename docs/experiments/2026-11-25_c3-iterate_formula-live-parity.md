---
date: 2026-11-25
line: c3-iterate
arm: formula-live-parity
status: completed
result: "Raw-scan inference reproduced all 71,477 fitted hypotheses exactly. K128 nominated drawings and writer schedule are byte-identical to the archived-input replay."
topics: formula-adduct, retrieval-recall, eval-protocol
code: scripts/editsearch/c3_formula_predict.py
scratch: data/tmp/c3_neural_portfolio_20261125/inference
---

## 2026-11-25 · Reproduce the fitted top five from raw acquisition ordinals

The [sealed fit](2026-11-25_c3-iterate_formula-posterior.md) reaches 173/204
z_np and 456/534 z_other at five. The first
[unified slate](2026-11-25_c3-iterate_neural-formula-catalogue.md) replays
that fitted rank table. Add the inference entry point so a new
label-free query roster can use the same model. Read only `qid` and scan
ordinals. Derive neutral masses from recorded precursor and adduct,
extract measured fragments, and run the original subformula-complement
features against the exact signed native formula index. Keep formula
softmax normalization over the entire menu before taking a top prefix.
The fit-only coefficient and temperature are fixed.

Exercise all 738 original physical queries in a single CPU lease
and compare directly to the archived right-spectrum formula ranks.
Predict identical formula membership and order and absolute
probability differences below 1e-10. No held formula or key labels
are consumed. The required work is one peak read per physical scan
and one feature pass per candidate formula. Expect about 30k formula
rows, 18–90 CPU-s (minimum 15), .7–1.2 GiB anonymous (minimum .5),
four CPUs, 2.8 GiB cap and 110 s wall limit. Reuse the index
and compiled feature kernel.

CPU 26353 predicted 71,477 formulas for the signed 738 acquisitions.
Every row, score, probability and ordinal is identical to the fitted
archive. Scope used 24.39 CPU-s and .71 GiB peak anonymous, with 15 s
wall inside the measured path. [Predictions](../../data/tmp/c3_neural_portfolio_20261125/inference/prediction.json)
· [Parity](../../data/tmp/c3_neural_portfolio_20261125/inference-parity.json).

Stage the resulting formula menu through the same K128 MSG/native
nomination builder. Require byte-identical formula, draw-request and
candidate parquet files against the archived-input arm. Estimate one
small signed table join and catalogue projection, 2–10 CPU-s (floor 1)
and .6–.9 GiB anon (floor .45), measured with four CPUs and 2.8 GiB
cap under a 90 s CPU limit.


CPU 26357 took six lease-s with .80 GB peak anonymous. The physical
acquisition, formula, decode plan and candidate parquet files are all
byte-identical to the archived-input result. The adapted stage validates
the model, original query ordinals, raw store and measured neutral masses
before loading fitted predictions. [Nomination parity](../../data/tmp/c3_neural_portfolio_20261125/inference-portfolio-parity.json).
