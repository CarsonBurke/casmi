---
date: 2026-11-28
line: ideate-reach
arm: fragment-localization-challenge
status: completed
result: "Among 131 z_np V5/MassSpecGym misses with correct top-five formula, spectral and mass-only top-five exact cores each reach 2, disjoint (paired 95% delta −2.75 to +3.15 pp), with one spectral one-cut witness. On 123 matched V5/MassSpecGym misses, right over foreign adds +5.69 pp formula reach [1.48,10.57]."
topics: c3-absent-truth, generation, formula-adduct, eval-protocol
scratch: data/tmp/ideate_reach_20261128
---

## 2026-11-28 · Predictions before reading the joined subset

The [first support census](2026-11-28_ideate-reach_admitted-np-support.md) finds two close
whole-structure donor witnesses among the 193 clean V5 K48 z_np misses. Open generation
ranks first in the ideation report because it can leave a whole donor. Attack the possibility
that its proposed product-ion observations carry mainly formula evidence. The
[product-ion reader](2026-11-26_codex-subspec-np_product-ion.md) found exact cores on three
of a differently defined 180 misses. The [formula-swapping control](2026-11-25_c3-iterate_formula-loss-graph.md)
found a modest positive right-minus-foreign top-five difference after reserving the incumbent formula.
An [edit-site control](2026-11-25_c3-iterate_site-posterior.md) tied the shuffled mask at K25.

Join the signed formula read and product-ion archive to the 204 clean V5 query IDs. Keep
the historical 193 K48 misses, then isolate those outside MassSpecGym and already correctly
routed within five formulas. Product-ion candidates were generated without the formula read
or the truth labels. Measure exact proper top-five cores, one-cut complements and the matched
mass-only control in each subset. Keep all failures in the core denominator. For formula effect
report only the signed matched views, use the same reserve in both arms and bootstrap the
paired difference by the archived scaffold families. Conditioning on having the correct right
formula selects on the treatment, so omit the paired formula effect in that subset.

Predict 0–5 exact cores and at most two one-cut witnesses on the 193 misses, with fewer than 10%
top-five core coverage on correctly routed residuals. Predict a positive paired formula
advantage before conditioning on route success, with a 95% interval that may cross zero on
the reduced residual. If the exact core rate exceeds 10% after correct-formula and source
restriction, or the archive shows a substantial spectral advantage in true core retrieval,
reopen the hard-anchor branch. Otherwise drop mandatory exact anchors. Without a direct
localized right-versus-foreign effect on same-formula candidate graphs, lower confidence in
the soft branch and use it only as a measurement target. The cost is a three-way join and
5,000 small resamples. Floor ~1 CPU-s, forecast 2–10 CPU-s, <.6 GiB peak anon, zero GPU.

### Matched residual result

| z_np subset | n | Exact core, spectral / mass only | Spectral one-cut | Right / foreign top-five formulas on matched views |
| --- | ---: | ---: | ---: | ---: |
| Full roster | 204 | 5 / 4 | 3 | 116 / 107 of 149 |
| V5 K48 misses | 193 | 3 / 2 | 1 | 106 / 99 of 139 |
| V5 and MassSpecGym misses | 174 | 2 / 2 | 1 | 92 / 85 of 123 |
| V5 misses, correct top-five formula | 148 | 3 / 2 | 1 | — |
| V5 and MassSpecGym misses, correct top-five formula | 131 | 2 / 2 | 1 | — |

The paired formula advantage is +5.04 pp [0.74, 9.94] among matched V5 misses and +5.69 pp
[1.48, 10.57] among matched V5 and MassSpecGym misses. Both exceed zero. The fixed exact-core
reader has two right-only and two mass-only-only successes on the 131 correctly routed
residuals. Its paired change is 0 pp [−2.75, +3.15], while the one-cut predicate reaches
one truth. Intervals use 5,000 archived scaffold-family bootstrap resamples. The
correctly routed subset selects on the right-spectrum result, so it is diagnostic for exact core
availability only. The whole script took about five wall seconds with no fit or GPU.
[Joined receipt](../../data/tmp/ideate_reach_20261128/challenge.json)

The counts reject a mandatory top-five exact measured core for broad z_np reach. Even if every
right-core witness in the residual gave rank one, the observed two keys contribute at most
+.0020 to +.0026 at .20–.27 absent weight. Validation of both exact cores required truth-side
containment. The soft posterior may obtain information below exact-core resolution, but this
test supplies direct evidence for formula-level signal and no directly demonstrated increment
in graph localization. The next cheap discriminator should compare graph-local evidence at
fixed formula, rival and emission load against matched foreign and fragment-label reassignment
controls. Do this before adding a new trainable proposal path.
