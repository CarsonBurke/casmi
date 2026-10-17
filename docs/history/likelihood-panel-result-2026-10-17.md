# Likelihood panel: result and scientific decision, October17

The completed panel gives no adoption case for A and no evidence that the seven misses are merely
retention failures. It also exposes a limitation of our diagnostic: **all144 canonical margins are
negative, including all four identities that generation actually recovered**. Matching the seven-miss
forecast therefore does not establish an embedding, chemistry or search explanation.

Job13934/attempt11139 succeeded once, exit0, on2026-10-17 at21:34:14.341UTC. The supervisor wall is
41.953444s; scheduler attempt timestamps span42.591s (not measured GPU-kernel time or a monetary
charge). All1,818 cases,24 queries and87,180 active predictions completed in native BF16 compiled
factorized teacher forcing. No fallback, rerun, new sampling or training occurred. The60–330s
planning forecast overestimated this actual run; this is now useful calibration for diagnostic cost.

## Fixed-string results

Margins below are canonical truth sum constrained log probability minus the maximum fixed wrong
string. They are nats, not MRR, identity probability or a complete enumeration. U is the measured
baseline; A is the measured-conditioned offset; F adds a formula-conditioned offset while retaining
measured evidence. The NP/Pub strata each have12 queries.

| Population | A−U, common | A−F, common | U common−empty | A common−empty | F common−empty |
|---|---:|---:|---:|---:|---:|
| All24 | -1.5619 | -0.3170 | +0.0386 | +0.1119 | +0.0885 |
| Seven misses | -2.7444 | +0.6267 | +0.3435 | +0.3829 | +0.3214 |
| NP12 | -1.6242 | +0.2062 | +0.0644 | +0.2278 | +0.1541 |
| Pub12 | -1.4995 | -0.8403 | +0.0129 | -0.0040 | +0.0229 |

The preregistered ≥5 negative misses in each common arm matched7/7 in U/A/F. Only q11 improves
by≥2nats under A versus U (+3.8089), within the predicted maximum of two. The competing prediction
of≥4 robust positive misses has zero qualifying cases. This predicts the string-panel outcome but
does not discriminate the seven misses from successful generation: all24 canonical targets are
negative in all six cells. Do not convert that forecast match into proof of a representation failure.

| qid | Pool | Neither edit nor saved generation | U common | A common | F common | A−U |
|---:|---|:---:|---:|---:|---:|---:|
| 0 | np |  | -34.427 | -32.557 | -34.650 | +1.870 |
| 1 | np |  | -6.260 | -7.340 | -6.623 | -1.080 |
| 2 | np | yes | -20.749 | -18.851 | -17.362 | +1.898 |
| 3 | np |  | -7.557 | -8.057 | -8.002 | -0.500 |
| 4 | np | yes | -21.320 | -31.425 | -27.852 | -10.105 |
| 5 | np | yes | -26.234 | -35.770 | -35.963 | -9.536 |
| 6 | np |  | -48.119 | -56.714 | -58.562 | -8.595 |
| 7 | np |  | -19.669 | -15.501 | -18.832 | +4.168 |
| 8 | np |  | -0.493 | -1.041 | -0.564 | -0.548 |
| 9 | np | yes | -9.114 | -8.435 | -10.036 | +0.679 |
| 10 | np |  | -2.098 | -3.647 | -2.523 | -1.549 |
| 11 | np | yes | -17.884 | -14.075 | -14.921 | +3.809 |
| 12 | pub |  | -2.205 | -12.174 | -4.955 | -9.969 |
| 13 | pub |  | -9.814 | -10.265 | -11.633 | -0.452 |
| 14 | pub |  | -8.755 | -7.720 | -5.063 | +1.034 |
| 15 | pub |  | -3.007 | -3.551 | -3.238 | -0.544 |
| 16 | pub |  | -7.547 | -11.806 | -13.530 | -4.259 |
| 17 | pub | yes | -20.649 | -24.106 | -30.396 | -3.458 |
| 18 | pub | yes | -39.106 | -41.604 | -42.124 | -2.498 |
| 19 | pub |  | -9.345 | -5.909 | -6.646 | +3.436 |
| 20 | pub |  | -6.915 | -5.437 | -6.577 | +1.478 |
| 21 | pub |  | -10.934 | -10.993 | -7.855 | -0.058 |
| 22 | pub |  | -6.790 | -10.641 | -2.567 | -3.850 |
| 23 | pub |  | -3.841 | -2.695 | -2.237 | +1.146 |

## What the controls identify

The four saved generated-truth identities are q8/q10 (NP) and q15/q23 (Pub). Under U/common their
best observed truth-equivalent spelling lifts the canonical score by0.886/1.420/2.869/3.552nats.
Only q8 then beats the wrong-string maximum (+0.393); q10/q15/q23 remain at−0.679/−0.138/−0.290.
Under A, q8 also becomes positive (+0.157); none do under F. These success-selected controls reveal
serialization sensitivity and failure of a negative canonical margin to diagnose an identity miss.
They cannot estimate unseen target spelling mass or calibrate seven never-generated truths.

Every missed canonical prefix has strict local rank≤6 under every common arm (maximum ranks4–6).
All targets are legal under the frozen heavy-atom mask. Those ranks are evaluated at supplied
teacher-forced prefixes among formula-allowed tokens, not grammar-valid molecular completions.
They do not establish survival among competing full prefixes in beam search or prove search adequate.

Common versus empty effects are small in this experiment: across all24 their mean magnitude is
below0.12nats; no query/arm absolute margin effect exceeds1.370nats. This weakens a generic claim
that this particular four-relative bundle controls the large canonical deficits, not the value of
better retrieval. Empty changes both memory content and length. Deprioritize the previously proposed
100-score best/worst-relative contrast behind a serialization/condition control.

The source audit already recovered all80 allowed-source witnesses. The seven truths remain absent
from every saved valid proposal; retention cannot recover an absent saved candidate. Hydrogen-only
errors waste support, but1,280 valid wrong samples on the seven misses and three wrong exact EOF
completions prevent attributing all misses to H/termination. Five NP and two Pub misses, plus only
two generated successes per pool, do not identify an instrument or source mechanism. Source closure
does not establish chemical coverage or make the hard-rival task trainable.

## Numerical and source admission

The frozen arithmetic replay, standalone/bundle equality, original launch/preregistration chain and
all412 source/checkpoint/data bindings pass. A new CPU auditor additionally checks every active
prefix mask count, token/position, exact tie interval and rank/gap/probability mass consistency.
Fifteen mutation/composition fixtures pass. It imports no neural runtime and performs no inference.

Saved-score differences are real:282 wrong-rival origins have mean absolute TF−cached difference
0.208569nats, max0.778080; pair ordering agrees369/401 (92.02%). Separately78 observed-positive
origins have mean absolute difference0.184028, max0.618706. These anchors are selected and cannot
bound unobserved-target discrepancies. Full-forward/factorized/cached equivalence remains explicitly
INDETERMINATE; frozen receipt wording mentioning “full teacher-forced forward” does not change its
actual `factorized_teacher_forced` implementation. Do not alter original artifacts or demand another
model run to erase this limitation.

## Decision and next discriminating proposal

Stop unchanged A fitting and more unchanged draws as the next move; preserve them as experimental
variants. Do not adopt U as a new production winner from this panel, either. The new priority is an
identity-balanced **serialization × U/C** diagnostic. CPU readiness recovered all24 C vectors from
the original inverse molecule tower and mapped every query/key/formula/source row. C is privileged
true-structure information; it must be the same query C vector for every truth and wrong candidate,
never candidate-specific self-conditioning. All24 source graphs match the target graphs after
stereo removal. It is a decoder-interface oracle, not a deployable feature or clean holdout.

CPU deterministic root enumeration admits canonical plus three unique graph-preserving spellings
for all236 fixed query/identity records (24 truth,212 wrong), vocabulary and max_len162 intact.
Canonical is one of four. Use all current wrong identities, unchanged between U and C; their count
varies1–12 across queries. Empty context isolates this contrast from the existing relative bundle.
The proposed panel has944 strings,1,888 scores,98,924 active predictions,48 memories and30 decoder
batches at64. Primary: truth finite logmeanexp of four sum-LLs minus the maximum wrong-identity
finite logmeanexp; canonical margins remain separate. Equal finite support is not identity mass.

New subjective forecast: C−U improves this finite margin by≥2nats on≥4 of the seven misses. Also
report absolute margins: improving−40→−35 is not rescue. If≥4 have C margin≥2 while U<0, prioritize
repairing the measured spectral interface, with direct spectral/fragment evidence a stronger candidate
than repeating this alignment fit. If enumeration rescues both conditions, prioritize serialization
and proposal-objective work. If neither rescues, test decoder/chemical-prior limitations; four
spellings cannot establish that mechanism. Conditions and serialization gains interact.

Using the actual42s run and equal decoder-batch count, forecast30–90s including startup for a future
full panel, with a proposed120s cap. This is an estimate: C/new length shapes may compile differently,
and actual GPU peak memory was not recorded. The prepared graph/vector registry is not a launch
contract. It still needs a bound C request/consumer/readout extension, arithmetic fixtures, exact
source review and separate execution authority. **No new model job is authorized or submitted.**

Keep NP forward-intensity weighting (+≈.035 selected same-formula RR with Pub losses/coverage gaps),
RL lens (+.0112 uncertain with C1 regression), attention alternatives and clean DiffMS comparison
as separate promising lines. This generation diagnostic neither adopts nor rejects them. No clean
DiffMS quality comparison or new leaderboard submission follows.

Exact audit: `scripts/v13/analyze_likelihood_panel.py`; local complete analysis:
`data/tmp/likelihood_finite_execution_20261017_v1/analysis-v2.json`. Independent source/code review:
`result-review-bindings.json` in that packet. C and deterministic serialization readiness plus the
unexecuted proposal: `data/tmp/likelihood_panel_interpretation_20261017_v1/`. The adjacent JSON receipt
binds original raw outputs, audit, reviews and next-test artifacts. All original packets are retained.
