---
date: 2026-11-25
line: iso-rag
arm: e2e-route-gradient-dose
status: completed
result: "Native item gradients can reach 61.6% / 44.6% / 46.5% / 58.4% of signed retained intensity on fit / held / NP500 / H1. Detach/live are bitwise equal, and 56 analytic VJPs pass."
topics: library-matching, analogs, shortcut-leakage, eval-protocol
code: scripts/iso_rag/route_dose.py
scratch: data/tmp/iso_rag_20261125/e2e-route-gradient-dose
---

## 2026-11-25

Measure the amount of signed retained intensity on which the
uniform-drawn-route branch can train native ion responsibilities.
For each signed lane, choose 16 evenly spread candidate-bearing
physical acquisition groups with MCS evidence and keep the lowest
eligible native bag ID in each group. Replay all its signed scans
and the native candidates with signed site rows. Use Omni V4
`ema_15528.pt` pinned by the counted fit manifest, peak cap 160
and scan-token cap 12. Use the same sidecar, physical joins, formula
mass guard and Flash calibration as the native topology readout.
This is a diagnostic conditional on signed topology support.
[Independent companions](2026-11-25_iso-rag_e2e-topology-lanes.md)

For each candidate, peak and active donor event, record variation
in the exact joint event fraction across positive-posterior native
items. Count query retained intensity once per candidate and peak,
as the square of the packed query's square-root intensity. Include
signed peaks with zero modeled matches in the denominator. Also
report Flash-normalized signed alignment strength and the naive
multiple-matching-edge intensity ceiling. A uniform
formula/isotope or column alias group gives no variation when
its event fractions match. Unknown and lattice items carry zero
event values and retain their conditional posterior mass.

Compare `detach` and `live` joint-event forward values bitwise.
In each batch with variation check a deterministic elementary
VJP, including the full within-peak normalizer, against
`pi_e * (g_e - sum_i pi_i*g_i)`. Use the native emission scores
as frozen leaves for this check. Predict exact forward parity,
a finite nonzero VJP where event fractions differ, and less than
half of signed retained intensity carrying that gradient dose
on at least one lane. This estimates availability and gradient
routing. Fit no weights and keep the queued CE-FiLM source and
inputs unchanged.

Each independent lane needs one frozen forward on up to 16
representative query bags, one sparse event join and one sampled
backward per varying batch. Read only signed candidate/scan
instances and reuse the counted geometry. Forecast 12–165 CPU-s
per lane and .9–2.8 GiB peak anon (minima 6 CPU-s for hashing
and native read, .65 GiB for runtime and integer geometry).
Use four slots, 5G cap, 480 s time limit and zero GPU. Alias,
lattice and single-item null cases are checked in fixtures.


### Native route-dose result

Jobs 26489, 26490, 26491 and 26488 replayed exactly 16 sealed
acquisition groups per lane. The sparse read counted native items
before the ranker and used the unmodified V4 spectra and weights.

| Lane | Signed candidate-peaks | Candidate-peaks with an event gradient | Multi-edge share of signed intensity | Event gradient share of signed intensity | Varied signed alignment share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fit | 1,984 | 1,073 | 89.9% | 61.6% | 45.5% |
| Held | 635 | 261 | 98.6% | 44.6% | 28.5% |
| NP500 K128 | 4,750 | 2,209 | 80.7% | 46.5% | 49.4% |
| H1 K128 | 6,258 | 3,832 | 98.3% | 58.4% | 52.7% |

The naive multi-edge criterion overstates the dose by 28.3 to
54.0 percentage points. All live and detached event tensors match
bitwise. The 56 elementary native VJPs match the conditional
softmax derivative with worst absolute error `5.27e-8`. Largest
reference derivatives ranged from .248 to .250 across the lanes. Variation
and clamp-surviving gradient counts agree in this sample.

The CPU reads used 32.6–86.4 CPU-s and 1.23–2.35 GiB anonymous
memory, with producer wall samples under 25 s per lane. Native
edge counts matched the existing archives for every sampled bag,
705,427 edges in total. These are topology-bearing acquisitions
with signed MCS candidates only. The fractions measure where an
event could train ion scores once its readout coefficient is
nonzero. Ranking lift and the learned-route posterior remain
outside this read. The queued CE-FiLM experiment was unchanged.

[Fit](../../data/tmp/iso_rag_20261125/e2e-route-gradient-dose/fit.json) ·
[Held](../../data/tmp/iso_rag_20261125/e2e-route-gradient-dose/held.json) ·
[NP500](../../data/tmp/iso_rag_20261125/e2e-route-gradient-dose/np500-k128.json) ·
[H1](../../data/tmp/iso_rag_20261125/e2e-route-gradient-dose/h1-k128.json)
