---
date: 2026-11-25
line: iso-rag
arm: v4-flash-analog-readout
status: completed
result: "24 signed native Flash sidecars preserve all 12 R4/R25 feature and physical roster prefixes. R25 fit has raw Flash on 516,269/516,269 measured slots and W1 66,193/67,426. Real CPU readout responds at both widths, 185 tests pass."
topics: library-matching, analogs, eval-protocol, shortcut-leakage
---

## 2026-11-25: V4 Flash analog input

The [matched guarded donor audit](2026-11-25_iso-rag_v4-preflight-donor-completeness.md)
compared Flash⁴ and ModCos⁴ weights on identical measured
candidates and donors. Flash gained +.01330 MRR@25 on np500,
+.00515 on H1 and +.00421 across copy-qualified W1. ModCos
led by .00712 on 49 pure-analog W1 NP C2 queries. Raw Flash
scores and literal candidate-own key equality enter the
new readout alongside the existing modified-cosine features.
Authorized same-key exact evidence remains a separate branch.

Use signed v3 sidecars with a per-bag Flash score and literal
candidate/donor key mask, opt-in through `--library-flash-analog`.
R4/R25 consume the same four aligned donors, six signed fit
exclusions, protected W1 denominator and physically matched
held roster. W1 prefix values are recovered only when the
guarded archived Flash result addresses the exact donor row
and a permitted acquisition. Missing archive hits carry the
unavailable mask. Fit, held, H1, np500, and clean-z use the
recorded Flash scores from their signed input ledgers. The
augmentation reuses former alignment and pair bytes through
shared extents. The model preserves the old checkpoint tensor
shapes when the flag is disabled and initializes the added
projection at zero.

Predict bit-exact R4/R25 new feature prefixes, fewer measured
Flash slots only on W1's partially matched aligned prefix,
finite nonzero Flash contribution in the real V4 CPU batch,
and full exclusion/held-veto parity. Build both feature widths
for fit and held, W1, H1, np500 and seven clean-z shards, then
verify the native reader including the new signature. Forecast
15–55 CPU-s, floor 13 CPU-s for inherited array digests,
pair-key comparisons and native batch projection. Predictions
2.0–3.2 GB anon and 8 GB inclusive. Four CPU slots, zero VRAM
and 160 s. The focused CPU tests cover archived legacy modes,
new signature gating and exact/analog separation. Predict
14–40 CPU-s, floor 12, 1–2 GB peak anon, 4 GB inclusive, two
CPU slots and a 90 s limit. The feature study keeps the existing
GPU and exact S2 co-training geometry gates.

Also exercise the original offline and live sidecar writers.
They share the same dataclass field enumeration. Optional
absent arrays must be omitted so the old manifests and
legacy archive ABI stay readable. Six-second import and
fixture floor, 6–15 CPU-s, .7–1.1 GB anon, 3 GB inclusive,
two CPUs, 55 s, zero VRAM.

The unchanged native preflight previously used 2.05 GB
anon and 4.40 GB inclusive. The feature augmentation
streams one pack at a time and adds about 22 MB to the
largest pair mask. Reduce the pending CPU declaration to
two slots and 6 GB inclusive. Keep the original 160 s
limit and zero VRAM. This uses the same signed inputs
and computation.

The live producer currently emits v1/v2 evidence. Asset
staging therefore rejects a Flash-enabled head at release
binding. Native signed scoring accepts its v3 packs. Also
check intermediate donor width 16 and older checkpoint
configuration serialization. Repeat the focused CPU tests
under the original declarations.

## Native Flash pack results

CPU 26104 published 24 signed v3 packs over 12 matched
R4/R25 views, covering fit, held, W1, H1, np500 and
all seven clean-z shards. The two matched fit views
retain the six signed exclusions 3561, 4377, 6501, 8302,
13912 and 20131. The held R25 view retains the
physical veto for qid 458. All 12 pairs keep the
same physical axes and bit-exact aligned feature
prefixes. Real native fit batch probes received 16
and 100 available Flash scores at R4 and R25.
Changing Flash values changed the opt-in readout
at both widths. The CPU augmentation and proof took
12.59 scoped CPU-s, 2.07 GB anon and 3.92 GB inclusive.

R25 fit exposes raw Flash on all 516,269 measured slots,
with 2,466 candidate/donor pairs sharing the literal key
without exact authorization. W1 has raw Flash on
66,193/67,426 measured slots, including 9,346/10,579
measured prefix slots. The remaining 1,233 prefix
slots retain their signed non-Flash evidence and
their unavailable Flash state. The archived source
validates the physical donor, corrected metric key
and winning acquisition. H1, np500, held, and clean-z
recover raw Flash on every measured slot.

The opt-in learned projection reads raw similarity,
availability, Flash × Tanimoto, Flash⁴ × Tanimoto and
its normalized aggregate. Literal identity is withheld
before analog attention and normalization. Independent
exact evidence stays in the existing branch. The added
projection is zero-initialized and the new inputs introduce
no popularity or catalogue counts. These are native
fit/eval packs. The Kaggle asset check refuses a Flash
head until the live producer can generate signed v3 evidence.

The common counted S2 plan and the registered
V3/V4 checkpoint gates remain prerequisites for
the flagship fit. This arm validates the inputs
and CPU readout. The trained feature effect remains
open. [Pack manifest](../../data/tmp/iso_rag_20261125/v4-flash-sidecars/manifest.json)
 CPU 26106 confirmed all 12 paired physical
rosters, exact Flash and literal-key prefixes and 185
focused tests in 54 lease-s with 1.31 GB peak anon.
