---
date: 2026-11-19
line: legacy
arm: toy-discriminate
status: completed
result: flavonoid toy: best design (frag) reaches RR .407 outer, top-1 .24 vs c2 .56-.64 on same queries; transfers nothing outside class (S .113, P .059, untrained level .07-.08); c2 stays primary, frag a feature
topics: toy, forward-model, neural-ranker
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 12045 at b2b89c7b
---
### toy-discriminate (2026-11-19, completed; agent toy-discriminate, toy T-B)

Question: can a scorer rank the truth first among all of its same-formula DB rivals about 100% of the time on
truths whose series it never trained on, in one chemically rich domain (flavonoids)? Which design gets closest?
Where do c2 and F stop, and why? Predictions, every round's outcome and the protocol change are in `NOTES.md`.

- **Domain D.** 1,696 corpus truths holding a flavonoid core by SMARTS, of which 1,585 have [M+H]+ spectra within
  20 ppm. S (292) and P (3,476) are out-of-class NPClassifier tiers, for widening only.
- **Lists.** Each list is the truth's whole same-formula store bucket: median 271 rivals, 91.7% of them Tanimoto
  < .3, and 6.7% hold a flavonoid core. Five folds over series (Tanimoto .9 components). The dev split is 10% of
  the training series.
- **Read view.** Up to 16 spectra from one library, picked by a fixed, label-free library order. Every matched
  peak becomes a token (heavy formula, H, 40 features: element and loss counts, weights, CE bins).
- **Arms:**
  - prior: structure only;
  - dual: contrastive two-tower;
  - cross: token-atom attention;
  - fwd: a truths-only noisy-OR presence likelihood over the same fragment states;
  - frag: each token is explained by the candidate's k <= 3 bond-cleavage fragments of its heavy formula
    (H within +-3). A pair MLP gives per-fragment logits, then logsumexp per token, or a null logit if no
    fragment matches. The score is sum over tokens of gate x term. Training is listwise softmax over 256
    candidates, half of them in-core.

Protocol: fold 0 is development. Rounds 1-9 chose the architecture, lr, gates, head and negative policy on fold
0's test reads, so every fold-0 number below is a development score. The configuration was then frozen and
written in `NOTES.md` before folds 1-4 were read once each (Astra challenge, 2026-11-19).

Development (fold 0, 310 read views, RR@25):

| arm | RR |
|---|---|
| prior | .242-.251 |
| dual | .258-.278 |
| cross | .176 |
| fwd | .275 (noncore .634) |
| frag, 12k steps (r7) | .429 |
| frag, 24k steps | .411 |
| frag+prior, 24k steps | .429 |

- frag converges by about 10k steps.
- The factorised first pair layer collapsed training: gates died, the grad norm went to 0, and every head
  failed with it. Isolating it in round 6 restored the concat form.
- Truth-negatives fell to .371. That policy was not symmetric: 348 of 1,130 fitted truths are never a negative.
  It was not adopted.

Outer test (folds 1-4, frozen frag config, 1,251 views):

| | RR | top-1 | far | mid | near | core | noncore |
|---|---|---|---|---|---|---|---|
| frag | .407 | .244 | .606 | .641 | .778 | .420 | .898 |

- frag was predicted at .38-.44. Per fold it scored .390, .387, .446 and .403.
- An earlier count (.405 on 1,247 views) dropped the 4 lists that hold only the truth. `outer.py` now keeps
  them.
- Controls on folds 1-2 (622 views): frag .386, fwd .256, prior .227. The fold 3-4 controls were cancelled
  because they could not change the ordering or the decision.

Same clean queries against c2 and F. Both are trained with the eval queries held out, but their series
neighbours were trained. Unscored rivals rank below a scored truth (`casmi.metric.grouped_rr`). Before that
correction, unscored rivals were tied with the truth, which put c2 at np .610 and pub .407.

| pool | n | scorer | RR | far | mid | near |
| np | 25 | frag | .455 | .703 | .797 | .810 |
| np | 25 | c2 | .644 | .844 | .840 | .840 |
| np | 25 | F | .337 | .527 | .595 | .725 |
| pub | 9 | frag | .328 | .661 | .630 | .759 |
| pub | 9 | c2 | .479 | .688 | .683 | .944 |

- On np, frag is net -.189 against c2 (CI [-.338, -.022]). It gains on 5 queries and loses on 14.
- Over its 45 D queries, c2 scores .564 overall and .762 on far rivals.

Populations:
- **Known vs never-positive rivals.** In matched strata (same view, band, popularity, COCONUT/LOTUS membership),
  rivals that were training positives sit +.223 score-percentile above never-positive ones.
- **Memorisation control.** Fitted truths and never-fitted D truths in the same views sit at .888 vs .880
  (+.009; known above in 53% of 650 views). This is not memorisation: measured flavonoids outrank DB structures
  whether or not they were seen.
- **Exposure.** RR is .528 when a list holds no corpus-truth rival and .353 when it holds at least one. This
  measures crowding by real flavonoids.

Residuals (946 outer failures, the top rival above the truth, per-token support):

| window | identical | small difference (< .05 of weight) | differ, net tie | rival explains more | truth explains more |
|---|---|---|---|---|---|
| +-3 H | 296 | 310 | 112 | 109 | 119 |
| exact H | 191 | 217 | 247 | 168 | 123 |

- Each candidate explains about 73% of a view's weight at +-3 H and about 37% at exact H, and the truth and the
  top rival explain almost the same amount.
- Identical support grows with similarity: at +-3 H it is 11% at Tanimoto < .3 and 66% at >= .85.
- "Truth explains more" (13%) is a plain model failure: the formula evidence favours the truth and frag ranked
  the rival higher.
- The band ceiling (toy-observe's replicate rates) is .408 on D and .348 on np-ex D. Outer frag (.407) sits at
  the D ceiling, and dev frag on fold 0 beat that fold's ceiling (.429 vs .412). c2 beats the np-ex ceiling by a
  wide margin (.644 vs .348). The ceiling is therefore not a bound for a pooled, multi-spectrum view within one
  class.

Data scaling (fold 1, outer, 313 views, frozen config). The prediction was 1/8 .25-.30, 1/4 .30-.34,
1/2 .35-.38, and +.04-.05 per doubling at the top.

| fitted truths | RR | far | mid | near | core | noncore | best step |
|---|---|---|---|---|---|---|---|
| 139 | .297 | .439 | .547 | .750 | .327 | .737 | 3k |
| 283 | .341 | .507 | .584 | .769 | .355 | .819 | 6k |
| 561 | .368 | .564 | .605 | .786 | .383 | .867 | 6k |
| 1,123 | .390 | .585 | .625 | .788 | .401 | .888 | 7k |

- Each doubling added +.044, then +.027, then +.022.
- The first three points fall inside their predicted ranges. The top-end gain fell short of the prediction:
  the curve is still rising, but it decelerates.

Widening: frag trained on all D (1,406 truths), read on S and P. The prediction was S .25-.35 and P .20-.30,
with far rivals above .8.

| tier | n | RR | top-1 | far | mid | near | band ceiling | untrained explained weight |
|---|---|---|---|---|---|---|---|---|
| S | 253 | .113 | .079 | .146 | .644 | .827 | .54 | .073 |
| P | 321 | .059 | .056 | .072 | .603 | .838 | .51 | .071 |
| D (outer) | 1,251 | .407 | .244 | .606 | .641 | .778 | .41 | .077 |

- The prediction failed badly.
- The median S/P truth has 88 of 730 rivals above it; 72% of views put it below rank 25.
- Top-5 rivals hold a flavonoid core 21% of the time, against a base rate of 1.9%. The class bias is real, but
  most of the rivals winning there are not flavonoids.
- Control: an untrained score, the explained token weight at +-3 H, gives .07-.08 in every tier. D-trained frag
  sits at that untrained level outside flavonoids. Its in-domain lift (.08 to .41) is a learned, class-specific
  weighting of which ions and fragments matter.
- Unmeasured: whether frag trained across classes would hold the lift.

Interpretation (inferred; scope is flavonoid [M+H]+ views and same-formula store buckets):
- **The answer is no, by a wide margin.** The best trained design reaches RR .407 and top-1 .24 against whole
  buckets, and c2 reaches .56-.64. The loss is to rivals holding a flavonoid core: noncore RR is .90, and core
  RR .42 is close to the overall RR. Inside the class, the Tanimoto "far" band is not separable: its rivals are
  glycoside/aglycone permutations, C- vs O-glycosides and substituent placements.
- **Why frag beats the other trained designs.**
  - It ties each observed ion to a substructure of the candidate, so the contrast is between which atoms
    explain which ions.
  - It trains listwise against real same-formula rivals, reading all peaks and all CEs.
  - dual pools the spectrum into one vector and scores about the same as the prior.
  - fwd has the same fragments but no contrast, so it loses to out-of-class rivals that make more ions
    (noncore .63).
  - cross is underfit or unstable at this data size.
- **Why c2 still beats frag.** c2 wins by .14 on far and less on mid and near rivals. It was trained on the
  whole corpus and every flavonoid series neighbour, while frag trained on about 1.1k in-domain truths.
  Doubling the in-domain data adds about .02, and the corpus holds only about 1.7k flavonoids. More flavonoid
  truths cannot close a .19 gap. If frag closes it, the gain must come from training across classes
  (fragment-ion chemistry is shared), or from evidence c2 reads that frag does not: structure plausibility, and
  neighbours' spectra.
- **Where the formula reading stops.** In 43-64% of failures the two candidates explain the same ions or
  nearly the same ions; the share depends on the H window. Separating those needs intensity and CE patterns
  that the fragment-formula match does not encode, or a structure prior (toy-observe: near isomers carry the
  spectral floor). Another 12-18% are cases where the rival explains more. These are ions the truth makes by
  rearrangement or H transfer outside k <= 3 / +-3 H, so the representation points the wrong way.

Decision at 2026-11-19 (sent to the lead and c2-rank):
- **c2 stays the primary ranker. frag is a feature, not a replacement.**
- **What c2-rank should take from frag:** per-token support, meaning which observed ions each candidate's
  fragments explain and which the rival's do not, read listwise against the real same-formula bucket. Do not take
  net explained weight; equal net weight hides differing support.
- **No negative-policy change is needed.** Sampled negatives plus in-core rivals suffice. Truth-negatives hurt,
  and there is no membership effect to remove.
- **For the one model:** the fragment-explanation read needs an intensity and H-transfer channel, and a structure
  prior for the support-identical pairs.
- **frag is not yet a verifier feature outside the class it was trained on.** It is at the untrained level on
  S/P, and none of its in-domain discrimination transfers. As a feature it has to be trained on every class
  the hidden set holds. Whether one cross-class model keeps the in-domain lift is the open question and the
  next measurement.

- GPU: 35 runs, 2.83 GPU-h in total. A frag step takes 28 ms; a frag run is 340 s of training plus about 30 s of
  read.
- GPU peak is 11 GB, of which the fragment pack is 5.7 GB resident. Anon RSS is 2.2 GB, against a minimum of
  about 1.5 GB.
- Defect, not removed: about 28 ms/step of eager launch overhead, against an analytic minimum of about 30 s of
  model FLOPs per run.
- prepare: 543 s, 191 CPU-s, anon peak 11.2 GB (predicted 5-8 GB). Its chunk outputs were held and
  concatenated; this was not removed because the job is one-off.
- The molstore_k3 extension is +840k records (about 20 GB, shared).

Code: `scripts/toys/discriminate/{domain,prepare,views,train,analyze,outer,residuals,baselines}.py`,
`tests/toys/test_discriminate_*.py`, `casmi.metric.grouped_rr` (branch `toy-discriminate`).
Reads: `data/tmp/toys_20261119/discriminate/` (`NOTES.md`, `baselines.parquet`, `runs/*/{result.json,test.parquet,residuals*.parquet}`, `runs/outer_frag.parquet`; `docs/data.md`). The untrained explained-weight control: `oneoff/explained_rr.{py,parquet}`.

