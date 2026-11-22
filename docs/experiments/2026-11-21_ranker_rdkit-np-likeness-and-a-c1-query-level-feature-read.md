---
date: 2026-11-21
line: ranker
arm: rdkit-np-likeness-and-a-c1-query-level-feature-read
status: legacy
result: unknown
parent: 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)
moved_from: ABLATIONS.md line 31078 at b2b89c7b
---
### 2026-11-21 · ranker: RDKit NP-likeness (npl) and a C1 query-level feature (qlib) · read

Reads are `read_npl.json` and `read_qlib.json`, each against g-m1 at 800 trees, +2q best-of, with a family bootstrap.

| | npl − g-m1 | qlib − g-m1 |
|---|---|---|
| np·member | +.005 [+.000, +.013] | −.004 [−.018, +.009] |
| np·non (np/C3) | +.005 [−.025, +.035] | +.009 [−.023, +.043] |
| pub·member | +.002 | −.005 [−.016, +.005] |
| pub·non | −.004 | +.001 |
| pub/C1 | −.002 [−.029, +.024] | −.010 [−.038, +.015] |
| e180/C2 | +.001 | −.001 |
| boardw | −.0005 [−.013, +.010] | +.002 [−.007, +.013] |

**npl is null, as registered.** Every population is inside its predicted band (np·non +.00 to +.02; members and pub
within ±.01). The RDKit score replaces a column that was NaN on 88% of rows and doubled as an in_coconut flag on the
member copies, and the replacement costs nothing. I recommend adopting it. Its noguide twin (g-m1-noguide:npl) hit the
old time limit under load 180 and is re-queued under the 4× limit. Adoption waits for that twin to confirm the null.

**qlib's prediction failed** (pub/C1 −.010 against a predicted +.01 to +.03). The trees do use the feature:
q_lib_sim ranks 9th by gain (1.5%). The diagnosis is in `diag/qlib_diag.py`.

pub/C1 RR (+2q) by the truth's own library match and whether it is the query's best:

| truth lib match | best? | n | g-inc | g-m1 | g-m1:qlib |
|---|---|---|---|---|---|
| ≥ .8 | yes | 44 | .850 | .832 | .842 |
| .6–.8 | yes | 25 | .933 | .840 | .847 |
| .6–.8 | no | 7 | .798 | .608 | .498 |
| < .6 | yes | 8 | .509 | .241 | .129 |
| < .6 | no | 8 | .567 | .477 | .478 |
| ≥ .8 | no | 5 | .483 | .433 | .400 |
| no lib match | – | 39 | .683 | .733 | .728 |

C1 share by the query's best library match (np+pub, every dev query):

| query lib match | n | C1 | C2 | C3 |
|---|---|---|---|---|
| ≥ .8 | 284 | .296 | .419 | .285 |
| .6–.8 | 323 | .149 | .502 | .350 |
| < .6 | 935 | .041 | .529 | .430 |
| none | 208 | .029 | .558 | .413 |

Reading:
- m1's pub/C1 loss against e-inc is concentrated in truths whose library match is weak (< .6) or is not the query's
  best: 28 truths, about 20% of pub/C1. On strong, best matches m1 is within .02 of e-inc, and qlib does not hurt them.
- On the weak strata qlib deepens the loss (< .6 best: .241 to .129). That is what a query-level library strength
  should do. A weak best match means C1 is unlikely (4% of such queries), so the trees learn to discount library
  members there. The 8 to 16 C1 truths that do sit under a weak match pay for it.
- So the hypothesis behind qlib was wrong. The pub/C1 losers lack the per-query context they need, but that context
  is not the query's library strength. Their own library evidence is weak, and what beats them is analogue-similar
  generated rivals.
- What could recover them is evidence that compares a member against its rivals beyond library similarity. That is
  the set ranker's attention form (n-m1; the lead keeps it for that), not another GBDT column.
- qlib is not adopted.

