---
date: 2026-12-12
line: discovery
arm: reaction-density
status: completed
result: "41764 strict FIT amplitude joint held +.00375 SE .00093, prospective +.00230 [.00063,.00431] simultaneous [−.00061,.00521], W1 +.00079, history −.00142. Generated wrong .0691 versus truth .0673 nats/site."
topics: forward-model, inverse, library-matching, eval-protocol
code: scripts/discovery/reaction_memory_density.py, scripts/discovery/reaction_memory_density_grade.py
scratch: data/tmp/discovery_reaction_memory_20261212/
---

## 2026-12-12 · Conditional amplitude likelihood on the offered competitors

Records find quantitative strength, intensity likelihood and reaction-transfer. [41747/53](2026-12-12_discovery_reaction-intensity.md) motivate a measurement hypothesis only. No supplement, neither labels nor source data nor counts, can enter this strict pipeline. Use [41658](2026-12-12_discovery_reaction-memory.md) signed strict 61,952 donor events and measurements. [41688/92](2026-12-12_discovery_reaction-transfer.md) top-15 axes and prior activation responses. [41704](2026-12-12_discovery_reaction-shift.md) matched 496 exposed owners explain the competitor gap. [Idea](../ideas/reaction-memory.md). No protected roles, export, promotion or model selection.

Query matches 41658, recording normalized maximum across matching scans for each side, exact ≥.01 criterion. A site without activation receives no amplitude evidence. For one side active, measure log(active/.01) in [0,ln100]. For both sides, log(light/heavy) in [−ln100,ln100]. For each activation mask, start from opportunity then endpoint then R1 then R2. Shrink raw first and second moments towards the preceding distribution by 12 pseudo-owners with uniform prior. Each donor has total mass one per context-mask, divided across eligible sites. Score via a normalized truncated normal on this interval using the shrunk mean and variance directly, with 0.35 log-unit SD floor. Compare with 8-bin log-uniform conditional histogram, same hierarchical shrinkage. Main contrast matched identical native masses, mode and activation as 41688, posterior-weighted, fixed .25 addition. The conditional evidence compares two models of exactly the same measured amplitude. Global opportunity cannot score matched sites by construction. Include independent own log-density relative to this no-site opportunity. Repeat on 4,008 held and five authorized development panels under 41692 rules. Grade only after freezing all predictions.

Preserve common grader names. Graph is negative divergence bias, the expected log score under the opportunity reference via midpoint quadrature (individual offsets relative to exposure). Global uses endpoint-only. Joint uses R2. Independent sums site-to-exposure differences without a shared-rival requirement. Uniform and blind use uniform opponents, blind also removes expected null margin. Isolated uses one-side only. Additional controls use both-sides only, reflect strength within its support, score with histogram, subtract expected margin at original weights, and add amplitude to fixed 41688 joint or independent activation evidence. Direct grade with random ties on retained, pointwise .25 changes and family intervals for the exposed menus using atom_challenge_grade, matched 496 history and W1 by both answer and rival source, and matched direct strength beyond activation. Report per-structure observed strength likelihood gains against exposure on answers and wrong options. Predicted standalone independent retained .33–.45 held vs .22122 chance, .25–.35 prospective, near chance W1 and H1. Predict joint +.003 to +.009 held, ±.002 W1, +.001 prospective, stronger shift from wrong-slate composition than availability in history. The primary result is anchored joint, other reads diagnostic.

3 CPUs 6 GiB 90s issuance .008 CPU-h 3.6 mapped RSS/1.45 anonymous vs 41688 12.6 CPU-s/3.44 RSS/1.04 anonymous plus true peak intensity pass and interpolation. Reuse 41688 axis reader and exact authenticated keys. Grade 3 CPUs 6 GiB 84s .008 CPU-h 2.8 RSS/1.35 anonymous vs 41692 ~17s 2.45 RSS/.94 anonymous. One fixture file 1 CPU 3 GiB 38s .003 CPU-h/.7 anonymous vs 41745 8s/.59. No GPU. Keep authority and price tape with diagnostics, no new peak or chemistry store.

### 2026-12-12 · Independent amplitude evidence has limits against generated opponents

41758 passed ten fixtures incl normalized density integration and posterior contrasts. Seven seconds, .65 GiB anonymous. [41760 issue](../../data/tmp/discovery_reaction_memory_20261212/density.json) 6f9027d7 used 11.24 process CPU-s, 3.36 GiB RSS/1.15 anonymous. 239,985 active strict donor site opportunities, none lost when recomputing peak maxima. 96 exposure-response, 12,800 endpoint, 63,175 R1, 143,046 R2 response keys. Across issuance, one NP500 candidate observation had an inconsistent side activation when recomputing from the sum of cut masses and was omitted. The [tape](../../data/tmp/discovery_reaction_memory_20261212/density.npz) contains 19 MiB of prices and diagnostics. [41764 grade](../../data/tmp/discovery_reaction_memory_20261212/density_grade.json) 1f52cc88 used 15.31 CPU-s, 2.45 GiB RSS/.98 anonymous.

Joint uses .25 amplitude updates only versus the original incumbent, with paired pointwise family intervals for the five exposed panels. Held interval from family SE .00093. Independent Δ uses sums over all active sites rather than shared ones. Direct reads are unweighted over retained truths, uniform tie order (random .22122). Last column adds two independent log likelihoods without an incumbent.

| Panel | Nonconstant joint / all | Joint Δ [95%] | Independent Δ | Direct amplitude | Direct activation | Direct sum |
|---|---:|---:|---:|---:|---:|---:|
| FIT-held | 3859/4008 | +.00375 [.00192,.00558] | +.01224 | .41829 | .52666 | .56980 |
| History | 574/845 | −.00142 [−.00327,.00005] | −.00245 | .25536 | .25763 | .26222 |
| W1 | 522/845 | +.00079 [−.00001,.00190] | +.00070 | .21583 | .21151 | .21070 |
| Prospective | 1177/1438 | +.00230 [.00063,.00431] | +.00141 | .30604 | .37493 | .39503 |
| H1 | 63/154 | .00000 [.00000,.00000] | −.00006 | .20818 | .22039 | .22023 |
| NP500 | 284/500 | .00000 [.00000,.00000] | −.00100 | .19974 | .20494 | .19692 |

Prospective 7 firsts rescued, none lost. W1 1 gained, history 2 lost. Prospective primary simultaneous interval [−.00061,.00521], no simultaneous interval excludes zero. Prospective NLL −.00210 vs reversed-strength +.03495, anchored reciprocal changes single side +.00154, both sides +.00058, histogram +.00016, reversed −.00143. Held direct incremental sum over activation +.04314 SE .00446, prospective +.02009 SE .00587, W1 −.00081 SE .00361. Incremental anchored .25 gain on held +.00302 SE .00094 joint, +.00619 SE .00158 independent. Adding activation and amplitude simultaneously to the incumbent gives prospective +.00155 joint and +.00204 independent, W1 +.00010 and −.00019.

Direct independent Δ vs exposure means nats per activated site below, aggregated over site-polarity events. FIT-held truth/wrong .1600/−.0525, prospective .1202/−.0109, W1 .0701/.0576, H1 .0148/.0032 and NP500 .0167/.0205. R2 support for true active site responses .492/.360/.201/.075/.078 respectively.

Same 496 answers on both historical lists. Direct amplitude .25414→.21232, Δ −.04181 family SE .00985. Answer .0673 nats/site vs history competitors .0148, W1 .0601, specifically .0691 on 4,646 generated competitors. On those offers, direct RR .31218 vs random .31474 for that width, half-tie win .5142 with 54.1% ties. Uniform shared-evidence win .5014. W1 member competitors .0243 nats/site, active subset answer .0409, direct RR .4292 vs chance .4237. Generated competition erases much of the amplitude gap, consistent with prior physical selection. A useful next test needs more than marginal strength. Shared peaks may mask severity of alternative assignments or differences among linked products across scans. No deployment recommended.
