---
date: 2026-11-28
line: ideate-system
arm: ordering-redteam
status: completed
result: 'W1 C1/C2 weighted promotion oracle at ranks 2–5 +.05886 [.04734,.07124], but only +.00771 [.00238,.01432] among owners with a qualified higher rival; H1 v7-fix issued +.13961 [.09733,.18300]. Frozen W1 C3 choose-base-or-append oracle +.01149 [.00572,.01823] conditional; genuine z_np K48 adds 6/204 beyond expanded+edit support.'
topics: decision-layer-2q, eval-protocol, library-matching, forward-model
---

## 2026-11-28 · Predictions before the second pass

Attack the proposed .031 C1/C2 recovery using only the incumbent's top five and the measurements that could support a correct promotion. On the same W1 qualification tape, predict that a perfect top-2-to-5 selector has at least .031 board-class-weighted headroom from C1/C2. Falsify if rank-limited oracle gain falls below .031. Predict that the generous oracle restricted to archived matched independent replicate evidence among higher rivals yields less than .02 even after crediting each actionable case with a perfect rank-one placement. Falsify if weighted gain is at least .02. Report any qualified higher rival and any observed separation separately, along with the clean-donor sensitivity.

On the matched incumbent H1 frozen v7-fix final issued tape, predict more than .02 headroom from ranks 2–5, while absence of qualified H1 comparisons leaves no mechanism demonstration. Falsify the headroom prediction if the H1 oracle is smaller. Use archived signed pair evidence and exact ties, requiring a truth to lie entirely at ranks 2–5 on the score tape. The replicate assay is sparse, subject to high placebo separation, and only supplies an eligibility diagnostic. On a wrong promotion where truth was first, a single swap to second costs .5 RR, so also price the error rate the mechanism can afford. Keep H2 sealed.

CPU-only signed projections and per-family reductions. Estimated 1–5 CPU-s, floor ~.15 CPU-s, peak RSS <.4 GiB. No fit, new inference or GPU work.

## 2026-11-28 · Second-pass results

| Oracle action | Scope | MRR@25 gain and 95% family interval |
| --- | --- | ---: |
| Promote any truth at ranks 2–5 | W1 C1/C2, .16/.45 unnormalized weights | +.05886 [.04734,.07124] |
| Promote strictly rank-two truth only | Same | +.02692 [.01983,.03476] |
| Promote at ranks 2–5 if any higher rival qualifies for the replicate assay | Same | +.00771 [.00238,.01432] |
| Promote at ranks 2–5 if any higher rival shows replicate separation | Same | +.00562 [.00113,.01150] |
| Promote any truth at ranks 2–5 | 154 H1 complete frozen v7-fix issued lists | +.13961 [.09733,.18300] |
| Pick the better issued list per owner | 739 W1 C3, frozen v7-fix versus K16 append | +.01149 [.00572,.01823] |
| Keep base, promote newly issued key to rank one if correct | Same C3 archive | +.02706 [.01577,.03973] |
| Perfect order of the incumbent's already-issued keys | Same C3 archive | +.22212 [.19704,.24735] |

All three preregistered ordering predictions hold. The W1 bootstrap keeps family members together within C1 and C2. Dropping the 21 flagged exact-donor owners leaves all C1/C2 point estimates unchanged because the flagged owners are C3. Untied v7-fix H1 issued ranks are read from the digest-bound RR tape and joined by exact owner and truth key to the audit roster. The H1 acquisition-matched panel still has zero qualified replicate comparisons in the archive. Confidence intervals are conditional on these archived compositions. The replicate oracle credits the entire remaining loss when even one higher rival qualifies, irrespective of unqualified competitors. It therefore bounds an intervention confined to coverage of this recorded assay. It gives no bound on a new assay or independent evidence outside the archive. The placebo separation rate above 30% makes it particularly optimistic.

At the W1 point estimate, +.02 requires recovering 34.0% of all rank-2-to-5 C1/C2 loss before harm. Recovering half gives +.02943 gross. That permits a first-to-second mistake on at most 1.89% of board-weighted queries while retaining +.02, assuming no other losses. Confining changes to the top two leaves at most +.02692 gross, requiring 74% of its oracle for +.02 with zero harm. Allow wider promotion support when independent evidence warrants it. A fixed top-two reread or the currently covered exact-repeat assay falls short as the sole mechanism for the proposed +.031 working scenario.

The independent reviewer predicted that even hindsight choice between the two exact v7-fix C3 issued policies gains under .02 conditional and promoting all newly issued keys gains under .03 conditional. Both point predictions hold. At .39 C3 weight the bounds are +.00448 and +.01055, respectively. Perfect reordering of existing issued keys gives +.08663 under the same arithmetic. The C3 archive uses masked W1 guided inputs. The new-issuance bound does not include proposals that never made the final list.

### Independent genuine-absence check

Before joining, the reviewer expected at least six of the 11 clean K48 hits to lie outside the expanded catalogue and tested edit union, and at most two incremental hits on ≥550 Da. Both predictions hold. Clean K16 contributes 4/204 unique truths (1.96%, Wilson 95% .77–4.93) and K48 contributes 6/204 (2.94%, 1.35–6.27). Neither adds a new hit on the 80 heavy owners. Verify the signed 204 qid/metric-key roster; take the OR of `z_expanded`, `graft` and `exact_one_v4_any` plus the signed z_np spectral K8 pairs at edit distance one or two. That reproduces 31/204 previously reachable. Exact-key matching on clean offers at source rank ≤16 or ≤48 reproduces 6 and 11 total hits before subtracting prior support. This support union is an oracle across existing admissible sources. It is not a v7-fix release replay.

At .20–.27 absent weight and perfect new-key rank, K48 after union is worth +.00588–.00794. Even multiplying the Wilson upper end by .27 gives .01693. This kills the +.02 case for simply widening the current clean writer on this proxy. It leaves the genuinely novel proposal project open. The separate read used .10 CPU-s and 166 MiB RSS. [Clean offers and signed receipts](../experiments/2026-11-28_np-denovo_prior-dose.md) · [Expanded support and signed pair sources](../experiments/2026-11-28_lead_ceiling-audit.md)

The ordering read used .24 process CPU-s and .175 GiB peak RSS. No new inference or fit ran. [Reproducer](../../data/tmp/ideate_system_20261128/redteam.py) · [Bootstrap intervals and input digests](../../data/tmp/ideate_system_20261128/redteam.json)
