---
date: 2026-11-24
line: iso-rag
arm: shifted-support
status: completed
result: "Shift-only peaks cover 93/113 W1 NP C2, 73/97 NP C3, 149/204 z_np and 31/49 H1 ≥550 Da. Heavy H1 has 23/49 mixed six-ion cases and .170 shift-only weight."
topics: analogs, architecture, library-matching, eval-protocol
code: scripts/iso_rag/shift_audit.py
scratch: data/tmp/iso_rag_20261124/shift-audit.json
---

## Native shifted alignment coverage

The [guarded analog census](2026-11-24_analog-ctx_guarded-coverage.md)
measured distinct direct and shifted ions in 108/154 H1 top-25 lists.
The [fixed-roster shuffle](2026-11-24_analog-ctx_peak-attribution.md)
retained the learned near-isomer gain, so peak-local value remains
unproven. Read the actual first four donors used by the
[native sidecars](2026-11-24_iso-rag_native-sidecars.md).

For W1 C2/C3, clean-z, np500 and both H1 mass bands, count query
coverage of an invariant-only ion, a shift-only ion and both kinds
in the same donor/acquisition. Require six distinct matched query
peaks for the stronger read. Raw precursor-difference neutral-loss
alignment and carrier-corrected shifts are counted separately.
Use original query denominators, including unsupported clean-z
queries. Predict shift-only coverage above 40% in W1 NP C2/C3,
clean-z and heavy H1, and mixed six-ion coverage above 30% in
heavy H1. This is a physical coverage read without ranker scores.

CPU floor .001 h for the signed arrays and pooled reductions
over fewer than .5M sparse peak keys. Expect .002–.006 CPU-h
and .4–.7 GiB anon including imports and signed metadata joins.
Use one CPU, 1.8 GiB inclusive and zero VRAM with a 30 s limit.

## Channel intervention

The v1 sidecars already retain independent direct, carrier-adjusted
and measured neutral-loss weights and signed residuals. The current
reader produces one shared token per donor and weights its value by
their maximum overlap. Test optional separate hypothesis attention
on those exact same arrays. Compare geometric assignment with a
fixed-donor, within-scan reassignment of the non-direct peak features,
holding candidate structures and total channel distributions fixed.
The primary question is whether aligned shifts add evidence beyond
donor retrieval and graph similarity on C2, C3 and H1 heavy. Record
fit budget and minimum before a matched GPU run.

## Observed native support

Job 25412 verified the signed peak arrays and counted distinct query
peaks on each physical donor/acquisition. The heavy H1 band has 31/49
queries with a shift-only ion and 23/49 with mixed invariant-only
and shift-only matches among at least six matched query peaks.
Shift-only matches account for .170 of matched intensity product in
heavy H1 and .346 below 550 Da. Only one heavy H1 query had a
carrier-corrected match with neither a direct nor a raw loss match.

| Cohort | Shift-only | Mixed with six matched query peaks | Shift-only weight |
| --- | ---: | ---: | ---: |
| W1 NP C2 | 93/113 | 87/113 | .049 |
| W1 NP C3 | 73/97 | 71/97 | .049 |
| W1 public C2 | 511/779 | 425/779 | .075 |
| W1 public C3 | 361/585 | 303/585 | .069 |
| clean-z z_np | 149/204 | 105/204 | .336 |
| clean-z z_other | 428/534 | 329/534 | .267 |
| np500 | 446/500 | 332/500 | .326 |
| H1 ≥550 Da | 31/49 | 23/49 | .170 |
| H1 <550 Da | 91/105 | 67/105 | .346 |

The mixed statistic counts unique query positions within each donor
match and does not require unique donor positions. W1 shifts are
often present but weak by summed intensity product. This supports a
controlled peak-local comparison on heavy H1 and novel NP. It does
not establish that a shifted donor separates the true candidate
from an isomer. The peak-array read used .15 CPU-s, .53 GiB anon
and 1.02 GiB inclusive inside its measured scope.

## Separate peak hypotheses

`--library-separate-alignments` adds one key/value token for every
admitted donor and alignment hypothesis. The candidate's grounded
peak state scores each token. A zero-initialized alignment-specific
chemistry projection reads the signed elemental difference and
similarity. The exact-reference channel still requires independently
admitted identity and direct mass alignment. Hypotheses compete with
each other and the null reference. All 11 existing sidecar layouts
retain their signed bytes and the default reader path remains available
as the matched control.

For B=4, K=64, P=160, four donors and projection width 32, the
dominant added attention arithmetic floor is 41.94 MFLOPs.
Additional shared bf16 keys and values occupy 0.625 MiB and one
extra fp32 logit tensor costs 1.25 MiB relative to the original shape.
The actual compiled training and inference costs remain unmeasured.
