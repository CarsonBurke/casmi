---
date: 2026-12-11
line: board
arm: target-premise
status: completed
topics: board-probes, eval-protocol, dev-panels
result: "Even optimal reweighting of four W1 v7-fix classes misses public rank-plus-miss probabilities by ≥.15500 TV at point, ≥.04587 with jitter. Perfect rank-only menus need 10/15 challengers to cover .65/.70 at point."
code: scripts/discovery/target_premise.py
---

## 2026-12-11 · Which ranks would a better spectral decision have to see?

[The new V34 evidence](2026-12-11_v33_response-transfer.md) is directional on 18/22 salvageable cross-source challenges and spoils 38/130 prior wins. [Rank limits](2026-12-11_v34_rank-limits.md) tests calibration on those fixed comparisons. [Target accounting](2026-12-11_board_target-score.md) shows a .121/.171 gap from v13 and leaves the amount of transferable gain uncertain. The [earlier rank moment analysis](2026-11-28_ideate-system_rank-moment-identification.md) bounds reach from head and score. New question here is whether correcting just a few early rivals can suffice under a different hidden error distribution. The answer would change the unit of training from a duel to a choice over multiple ranks. Search for challenger slots and minimax rank found no prior robust allocation across the issued ranks.

Use only v7-fix [rank and channel probes](2026-11-29_board-anatomy_channel-split.md) on the public side. Hold .518 aggregate RR25, .440 head, .074 generated credit and reach at the recorded shuffled-tail point. Then stress the recorded reach interval with ±.0005 credit error and the jitter interval with ±.003 on all three credits as a broader sensitivity. The arms used separate executions. Credit consistency, common roster and unique effective keys are assumptions. Generated credit labels a route through the producer, leaving the hidden provenance and prevalence unresolved. No attribution of those measurements to v13. Keep v13's development outcomes out.

Represent all nonnegative rank by route masses compatible with the moments. One swap can place any admitted challenger at the head, leaving all other slots alone. For k=1…24 challengers, compare exact bounds for ranks 2 through k+1 against uniform random slots and the optimal randomized rank menu in the worst compatible distribution. Menus are independent of the hidden answer. Check the latter by a second optimization in the opposite direction. Compute what fractions of admitted tail error must be recovered if 0%, 5%, or 10% of correct heads are displaced. Charge each such error at 24/25 RR loss. Contrast perfect admission with 80% recovery and 5% spoil. Also report member-only and generated-only oracle ranges. This prices hypothetical capabilities without estimating their likelihood or assuming per-duel transfer.

From the signed development [projection and primary grade](2026-12-11_v33_response-transfer.md) recover only aggregate weighted rank masses under canonical ties. Keep omissions and overshoots. Price the same agendas on Direct as a measure of support shift, with the original signed strict/cross read alongside. No new model or tuning. Expect one fixed second-rank opponent to be insufficient even optimistically on v7, the point minimax solution to require at least six challengers for .65 and ten for .70, and extra breadth beyond the first four to matter more in the hidden point case than on Direct. Expect no guaranteed .70 at 5% spoil over the full reach interval, even when every admitted tail is fixed.

Analytic floor one read of five small authenticated files and a pass over the Direct candidate rows, plus small linear programs on 50 mass variables or their dual. Estimate .6 CPU-s and .15 GiB for imports, 1–7 CPU-s (.002 CPU-h) and .35 GiB RSS total. CPUjob 2G one CPU 30s for report and separately for fixture checks. Zero GPU. Retain aggregate data/tmp/board_target_premise_20261211/report.json. No protected, platform or web access.

### 2026-12-11 · Adaptive composition challenge

36881 first read .78944 public point reach versus .93152 on Direct, and conditional tail RR (B−H)/(R−H) .22322 versus .32158. This discrepancy could reflect composition, cohort, architecture, replay, or sampling error. Before any class-conditional read, test a sharper null on the [same historical release's OOF W1 replay](2026-12-11_board_transfer-table.md) too. Hold its 845 exact development views. The stored expected RR comes from uniform placement among exact ties in [strata.py](../../data/tmp/serve_errors_20261128/strata.py). Invert positive RR by checking every possible start rank and tie length analytically beyond 25. Reject ambiguous decodings. Keep ties at the cutoff and all misses. Compare with Direct under the existing tie-aware policy.

Test whether any distribution across ranks 2–25 matching the public moments can equal the historical development conditional rank distribution, then relax the .85/.15 weights to **any mixture of member and masked conditional tail distributions**. Also allow arbitrary C1, C2 NP, other C2 and masked-C3 tail weights on historical v7. Give the null maximal freedom over heads, misses and the two route splits on each rank. Quantify the least fraction of conditional tail mass needing reassignment by minimizing total variation to the convex hull. The weights among tail hits cannot identify population weights. I expect v7 and Direct's two-class mixtures to miss the point even under this flexibility, with the stated jitter plausibly erasing the miss. Previously discovered discrepancies informed these choices. No additional models or grade probes. Same compute budget plus pinned roster, queries and W1 RR reads, expected .3 GiB and 1–7 CPU-s, 2G one CPU 30s for fixtures and report separately.

### 2026-12-11 · Test the full distribution

36933 failed closed on the equality case because two optimizations rounded in opposite directions. 36935 uses the exact moment ratio at the point. Historical v7 and Direct need conditional reassignment of at least .22495 and .21044 respectively under free two-class mixtures at the point. The jitter band permits both shapes. Four v7 classes permit the point using near-exclusive weight on the six C1 tail answers. A separate discrepancy survives even jitter. None of those four classes has a rank-2–25 occupancy above .20473, while the lowest jitter value is .23091. Quantify the *joint* discrepancy before closing. Minimize total variation across the unconditioned 25 ranks plus a miss bin. Again allow arbitrary mixtures and arbitrary public route splits. Also report the minimum conditional C1 share that could match the point. This is a post hoc diagnostic of whether reweighting local classes alone could be sufficient. Same data and CPU budget.

### 2026-12-11 · Where local calibration breaks

**No reweighting of these historical classes alone reproduces the empirical v7-fix public rank distribution.** For rank 1, each rank 2–25, and one miss bin, minimize total variation over both the local mixture and every public distribution satisfying the selected constraints. A value of .155 means at least 15.5% of probability has to move across bins. Preserve separate member and generated route variables on each public rank, granting the hidden distribution freedom to split the routes. The .074 alone cannot identify where the remaining order gains are. At the point, removing every ordering error on member-slot truths alone permits +.00400 to +.27144, and on generated-slot truths alone +.00000 to +.26744. The upper endpoints cannot both hold.

| v7 public constraints | Reach | Fixed v7 OOF TV | Free two-class v7 TV | Free four-class v7 TV | Free two-class Direct TV |
|---|---:|---:|---:|---:|---:|
| Point | .78944 | .25443 | .17242 | .15500 | .16070 |
| Probe interval with rounding | .70149–.88800 | .25393 | .08550 | .07371 | .15579 |
| Jitter sensitivity | .67391–.92969 | .25143 | .05591 | .04587 | .14829 |

The fixed weights are .85 member, .15 masked on 607 and 238 owners. Free two-class weights span all mixtures. The four classes split members into C1, C2 natural products and other C2, then add masked C3 using the same historical roster definitions. v7 OOF put 12.50%, 20.47%, 14.04% and 17.23% of those classes respectively at ranks 2–25. Any mixture stays below the public tail's 34.94%, even below the jitters' minimum of 23.09%. This simple occupancy check explains why forcing agreement only on overall RR can give the wrong optimization signal.

Conditional on ranks 2–25 the member and masked mean reciprocal ranks are .32669 and .32847 for v7 and .32226 and .32002 for Direct. Public-compatible values are .22322 at point, .17207–.30154 with rounding and .14794–.35456 with jitter. A free two-class mixture thus needs .22495, .05469 and zero conditional TV adjustment across those stresses for v7. Direct needs .21044, .04018 and zero. Among four v7 classes only C1 (.21913) is below the public point and C2 NP (.31719) is next lowest. To reproduce even this one conditional average, at least (.31719−.22322)/(.31719−.21913) = 95.8% of tail hits must follow C1, estimated on six hits. The minimum falls to 16.0% in the rounding band. The joint test above also accounts for the frequency of entering the tail.

The class mixtures are probability distributions over empirical cells, with no sampling correction. Local v7 was an OOF replay, public v7 a full serve, and Direct is a different system. The conditional exercise permits arbitrary head and miss rates. The full test holds each class's entire empirical distribution fixed. [The shuffled-tail rehearsal](2026-11-29_board-anatomy_score-probe-design.md) changed visible multisets on 72/400 owners and [the channel rehearsal](2026-11-29_board-anatomy_channel-split.md) kept 399/400 heads. Those facts cannot bound hidden drift. Even the jitter range is an assumption. These distances diagnose a mismatch between archives. They do not separate acquisition shift, different producers, local adaptation, sample variation and execution drift. The probe bands carry no joint coverage guarantee here. The results cannot identify the true hidden class prevalence.

### 2026-12-11 · A wider comparison with a measurable ceiling

For the [open-support key posterior](../ideas/open-support-key-posterior.md), study one head swap with an explicit option to keep the first answer. Each rival at rank r pays 1−1/r if it is the answer, costs the same if the head is correct, and otherwise changes no credit. On a full menu with calibrated probabilities this makes the conditional value of promoting r equal to (1−1/r) × (p_r−p_1). Score all distinct issued keys together with probability for unissued answers. Condition the probabilities on the full choice set, frozen leader's margin, acquisition evidence and candidate scores. Preserve an action that leaves the list intact when the best supported change has nonpositive value. This decision rule admits any spectral reader. A smaller exact-key generator can add new challengers when the unissued mass warrants it, beyond the ceiling studied here.

For a rank-only budget k and an ideal reader, choose rank inclusion probabilities summing to k. A single random phase on the cumulative probabilities realizes exactly k different ranks. Solve the largest worst-case expected reward using linear programming duality. Check the game value independently by fixing each hypothetical hidden distribution and pricing its k largest rank-specific gains, then minimizing over all distributions. A random menu is drawn independently of truth. The worst-case score is an expectation over that draw. Content-aware retrieval can beat a rank-only budget. This analysis gives no lower bound on how many content-selected candidates would be needed.

| Challengers beyond rank 1 | Perfect first k rivals, public-compatible range | Uniform floor | Best random floor | 80% recovery and 5% spoil floor | Direct perfect first k rivals |
|---:|---:|---:|---:|---:|---:|
| 1 | .51800–.58759 | .52931 | .54440 | .51800 | .82999 |
| 4 | .54764–.78944 | .56324 | .59814 | .56099 | .87940 |
| 10 | .57666–.78944 | .63110 | .65553 | .60690 | .91026 |
| 15 | .58310–.78944 | .68765 | .70335 | .64516 | .92171 |
| 16 | .58391–.78944 | .69896 | .71292 | .65282 | .92362 |
| 23 | .58759–.78944 | .77813 | .77987 | .70638 | .93018 |
| 24 | .78944 | .78944 | .78944 | .71403 | .93152 |

All public columns here use the point. For ten challengers the optimal lottery always takes rank 2, takes rank 3 with probability .654 and rank 25 with probability .337. An adversary can put substantial error at the last omitted rank under any first-k cutoff. Both extremes in the first-k column are feasible under the moments. Broader support beyond the first four rivals can add zero to .24180 on public versus .05212 on Direct. The prediction of greater public gain from breadth remains unresolved. What matters for a robust design is how large that omitted gain *could* be. These bounds concern one correction restricted to issued slots. Reranking all 25 has the same perfect-score ceiling.

**Recovery and damage are separate requirements.** Charge a fraction e of correct heads as lost at cost 24/25 each. With all ranks admitted the sufficient recovered fraction of weighted tail error is the worst of (target−B + .96 e H)/(R−B) over the specified moments. For subsets require this recovery on the admitted weighted error. This is a joint menu property. Pair AUC and the fraction of winning duels do not establish it. A value over 100% means this conservative guarantee fails.

| Recovery needed for .650 / .700 | No head error | 5% head error | 10% head error |
|---|---:|---:|---:|
| Point | 48.6% / 67.1% | 56.4% / 74.8% | 64.2% / 82.6% |
| Probe interval with rounding | 72.0% / 99.2% | 83.5% / 110.7% | 95.0% / 122.3% |
| Jitter sensitivity | 85.0% / 117.1% | 98.3% / 131.0% | 112.2% / 144.9% |

Perfect randomized decisions reach the two targets in the worst point-compatible distribution starting at 10 and 15 rivals. At 80% recovery with 5% spoil those counts rise to 16 and 23. All 24 yield .71403 under the point and only .64355 or .62087 as the lower bound under the two wider stresses. Under jitter a plausible reach of .67391 rules out .700 by any ordering on that fixed list. Extending support is a separate research lever even if a much stronger spectral decision emerges.

The archived [V34 full comparison](2026-12-11_v33_response-transfer.md) risked .10263 and could gain at most .00955 under its narrow eligibility. It recovered .00728 and spoiled .03294. Its .82867 AUC masks that loss and the conditional AUC increment over Forward is unresolved. A decisive next comparison would freeze one broad issued list, train on family-disjoint complete menus with their real incumbents and omitted-answer examples, charge every wrong promotion, and report recovered and lost RR by original rank plus new support separately on a held acquisition source. Retain all owners when no rival is offered. One useful negative control holds the incumbent evidence and replaces the spectral vote with a source-matched permutation. Confirm retrieval and exact deployment parity before interpreting a comparison. Avoid using the empirical public stress or any best-case mixture for checkpoint selection.

### 2026-12-11 · Reproduction

[Aggregate results](../../data/tmp/board_target_premise_20261211/report.json), SHA-256 ecf9401a6a733d3b6d095665a7a67c8e735efa03164e26334ba019b17f8905ac. Run `scripts/host/cpujob --mem 2G --threads 1 --time-limit 30s --name premise-joint -- .venv/bin/python -m scripts.discovery.target_premise` at the main checkout. The JSON includes process statistics that vary across runs. 36881 used .847 CPU-s / .173 GiB, 36935 .846 CPU-s / .219 GiB, 36950 .954 CPU-s / .202 GiB RSS. 36879, 36930, 36949 passed 7, 9 and 10 focused synthetic tests respectively. No model fits, no platform action, no unobserved evaluation set read.
