---
date: 2026-11-25
line: c3-iterate
arm: w1-absent-replay
status: completed
result: W1 20% absence allocation recovers 43/140 observed top-25 gains for +.010253 exact frozen-slate lift; 322/550 false requests and full extension bounds [-.029951,+.099867].
topics: c3-absent-truth, retrieval-recall, eval-protocol, generation
code: scripts/editsearch/c3_w1_gate_replay.py
scratch: data/tmp/c3_w1_absent_replay_20261125/
---

## 2026-11-25 · Can untouched Stage 3 absence probabilities allocate W1 beam work?

The [fixed-K128 injection](2026-11-25_c3-iterate_w1-beam-injection.md) increases exact no-RAG Stage 3 V2
MRR@25 by .031356 over 2,750 W1 bags and reaches 140/143 newly supported truths in the scored top 25.
This materialized intervention was pre-screened to 470 historical catalogue misses. It does not establish
the proposal effect on the 2,280 other queries. The [original Stage 3 V2 W1 read](2026-11-24_gemini_isoformer-stage3-unified.md)
measures C3 absence AUROC .6238 without RAG under its own cells. Use its archived full no-RAG prediction
tape strictly before candidate injection to determine which requests would have been issued.

Bind the old native scored candidates and scans to the exact fixed four-reader control, including the
packed row ordinals and spectrum generation. Check corrected checkpoint and backbone bytes against the
[admission](2026-11-25_iso-kaggle_stage3-v2-fp16-gated.md) and sealed injection reader. Open only baseline
`p_absent` for request scores. Preserve all 2,750 query identities, including any bag without an output
probability. Define its finite-score gate as no request and retain an unconditional all-request control.
Use exact candidate truth keys for expected-tie Stage 3 and family-OOF incumbent W1 +2q loss. Check the
published +2q baseline and the existing paired injection sum without changing denominators.

Read fixed probability thresholds .05/.10/.20/.35/.50/.65/.80/.90/.95/.99 and request budgets
5/10/15/20/25/30/40/50% of 2,750, taking the floor and descending pre-injection probability with
numeric qid as a deterministic tie rule. Use the same replay decisions on full W1 and the 470 slice.
No setting is picked by held rewards or tuned in this read. Report triggered bags, false requests
(control truth present), observed positive effects, gains captured, exact replay lift and rank
correlation versus signed Stage 3 and incumbent +2q loss. For an unconditional extension of the policy
beyond the chosen source cohort, an activated unobserved bag has unknown new RR in [0,1]. Its contribution
is bounded by minus its original Stage 3 RR and one minus its original RR. Sum these bounds with the
known paired numerator and keep offscreen requests visible. The replay on already frozen issuance
remains exact, including observed zero proposals inside the 470. No costs or chemical success are
imputed outside the issued cohort.

Predict positive but weak correlation with baseline loss. The 20% full-budget allocation will capture
30–80 rescues from the 140 observed top-25 hits, with at least half of its requests outside the 470.
Predict positive replay lift on the available slate and full extension bounds that include zero at
practical budgets. These describe conditional evaluation and do not certify an out-of-cohort request policy.

The analytic floor is one projected read of the signed baseline candidate and score columns, one exact
bag/order join and grouped uncertainty-free RR replay, about .7 CPU-s and .28 GiB peak anon. Estimate
2–20 CPU-s and .5–1.2 GiB peak anon including native Python imports and source hashing. Use two CPUs,
2.5 GiB cap and a 90-second attempt limit through cpujob, with CUDA hidden. No GPU.

First seal all 2,750 numeric qids and baseline probabilities independently of intervention bytes.
Bind the no-RAG score artifact to the corrected checkpoint and backbone, native candidate/order
evidence and original packed acquisitions. Read no truth or late injection outputs in this stage.
The 2,750 acquisition rows are directly cross-walked by `bag_id == qid` and exact packed scan lists.
The late step rechecks and uses this sealed gate. Each step uses the stated CPU forecast and cap.

## 2026-11-25 · Measured baseline-only routing

The independent gate ledger retains every qid, with 2,749 finite probabilities. All 470 originally
issued queries have a probability. The exact expected-tie unmodified Stage 3 W1 MRR@25 is .28983735.
The family-OOF +2q loss replay matches the archived .62934103. The original union omits the truth
on 643 bags, of which 173 fall outside the issued cohort. The association of the routing probability
with rank loss (one minus reciprocal rank) is Spearman +.2103 for Stage 3 and +.1484 for +2q on
probability-bearing W1. Outside the 470 these are +.1582 and +.0246. Both loss measures are constant
on the 470. The probability's correlation with realized injection RR delta there is −.1025.

| Fixed budget | Requests | Within 470 | False absence | Outside issued cohort | Captured top-25 gains | Exact W1 replay lift | Exact 470 lift | Broad W1 extension bounds |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5% | 137 | 78 | 47 | 59 | 18 | +.004548 | +.026612 | [−.001544,+.019911] |
| 10% | 275 | 128 | 127 | 147 | 24 | +.005812 | +.034008 | [−.012169,+.041286] |
| 20% | 550 | 193 | 322 | 357 | 43 | +.010253 | +.059988 | [−.029951,+.099867] |
| 30% | 825 | 240 | 537 | 585 | 65 | +.014750 | +.086305 | [−.049266,+.163461] |
| 50% | 1,375 | 316 | 974 | 1,059 | 88 | +.020124 | +.117747 | [−.094702,+.290389] |
| Unconditional | 2,750 | 470 | 2,107 | 2,280 | 140 | +.031356 | +.183467 | [−.258481,+.570610] |

For fixed probability thresholds, .80 requests 680, captures 52 gains with +.012278 W1 replay
lift and makes 428 false absence requests. The .99 threshold requests 55, captures nine gains
with +.001579 lift and makes 17 false absence requests. Every preregistered nonempty full extension
interval includes zero. False absence counts are cases whose original candidate list has the truth.
They do not measure failed generation on the unissued cohort. The replay lift sums only outcomes
from the exact archived injection, with the full denominators. It is not a measured lift for
executing the beam on all gated queries.

At 20% allocation, 35 of the 357 unknown requests are genuinely truth-absent from the original
union. The remaining 322 can lose their original per-query reciprocal rank under a forced
replacement. As an arithmetic comparison, a uniform 550-request draw over the same available slate
expects +.006271 lift. Uniform selection over 193 of the 470 expects +.012876. The pre-injection
probability concentrates requests on the screened cohort, while the choices within that cohort
recover less than its matched uniform expectation at this budget.

CPU 25905 sealed the independent prediction table using .66 CPU-s and .65 GiB peak anon.
CPU 25909 completed the full 19-policy grid with 1.08 CPU-s and .86 GiB peak anon inside its scope.
CPU 25910 passed three focused tests. No GPU ran and no post-injection probability column was read.
[Independent probability gate](../../data/tmp/c3_w1_absent_replay_20261125/gate/gate.json) ·
[Exact policy replay](../../data/tmp/c3_w1_absent_replay_20261125/read/replay.json)
