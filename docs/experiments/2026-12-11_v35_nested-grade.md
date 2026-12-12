---
date: 2026-12-11
line: v35
arm: nested-grade
status: completed
result: "2,998 measured half-lists. Nested vs hard withheld NLL −.000878 [−.001377,−.000416]. Expand 25% of scans, nested RR@25 .731432 vs uniform .609504, Δ+.121929 [.117137,.126412]. Hard ties nested after matching width."
topics: eval-protocol, neural-ranker, retrieval-recall, shortcut-leakage
code: scripts/v35/nested_grade.py
scratch: data/tmp/v35_nested_20261211/held/
---

## 2026-12-11 · Hidden keys and expansion value at fixed budget

### 2026-12-11 · Register before issuance

Records search located [nested slates](../ideas/nested-slate-posterior.md), [outside-mass fixtures](2026-12-11_v33_outside-mass.md), [37246](2026-12-11_v35_hold.md) and [V35 choices](2026-12-11_v35_choices.md). On the 2,998 local multiway scans complete choices reached .993218 MRR. Such high separation makes the next diagnostic useful for testing whether an answer is withheld. A randomly withheld key does not reproduce an unknown structure, prospective rival retrieval or a proposal failure. No fit, model choice, protected reserve, competition observations or other evaluation cohort.

Independently grade the [frozen issue](2026-12-11_v35_nested.md) only after receiving its receipt digest. Bind the fit receipt, publishing code, exact arrays and [uniform local grid](2026-12-11_v35_provenance.md) c803065d. The first half of each independently permuted list is visible. Reconstruct that mask on the canonical axis with the original permutation routine and verify it independently through hold.restore. Reconcile all 29,448 positions, the 6,408 known alternative identities and 1,190 formula-skeleton components with existing fingerprints. Fail on missing entries, drift, infinities except hidden scores exactly −∞, nonuniform within-scan outside log odds or an incorrect answer index. Authenticate the half mask before joining each scan's correct index. The standard restoration routine checks owner and group separation on global ID metadata. Only component zero supplies observations or outcomes.

Primary paired difference is nested minus hard in binary log loss of answer withheld, on 2,998 scans of width ≥4 in 312 components. Lower is better. Controls are constant probability .5 and the summary arm. The withheld event has prior probability .5 by design, realized prevalence can differ. Check mean predicted escape, class means, balanced binary log loss and accuracy, Brier and AUROC. The visible distribution is normalized on visible scores alone. Its conditional loss enters joint loss only when the answer remains visible. Measure full RR@25 and visible RR@25 with every miss at zero, as well as visible-only RR and conditional losses on visible answers. Use repository metric tolerance and uniform credit through the fraction of each tie occupying ranks ≤25. Report all 6,408, binary and multiway groups separately. Use paired 95% percentile intervals over 4,096 whole-component resamples, fixed scores and visibility. No adjustment for secondary contrasts.

Hold the nested half and full rankings fixed. Spend a quarter of each cohort's scans in expectation on expansion. Rank by outside log odds with equal fractions across exact ties at the cutoff, recomputing the cutoff in each paired component draw. Compare nested selection with hard, summary, uniform and hindsight optimal policies. Include no expansion, all expansion, gross gains and displacement losses. This budgets scans, with different numbers of candidate evaluations across scans. Predict nested below .5 in binary log loss and below constant log(2), nested minus hard within ±.02 nats and nested routing at least +.05 RR over uniform on multiway. Require a negative upper bound for superiority in primary loss. Gains cannot establish value in genuine retrieval without an independently reconstructed proposal process.

All work via cpujob and zero GPU. Grade cap 3G, 2 CPUs, 46s. Minimum .5 GiB for imports, authenticated grid mappings, small batched reductions and metadata. Estimate 7–22 CPU-s (<.007 CPU-h), 1.05 GiB RSS. The floor of about 3 CPU-s includes signed inputs, one sort per policy, reweighted cumulative budgets and paired reductions. Three isolated fixture jobs. Main grader 2G, 1 CPU, 24s, floor .7 CPU-s/.2 GiB, expect 1–5 CPU-s and .55 GiB RSS. Independent contract tests 2G, 1 CPU, 24s, floor .6 CPU-s/.15 GiB, expect 1–5 CPU-s and .55 GiB. Routing tests 2G, 1 CPU, 20s, floor 1 CPU-s/.25 GiB, expect 1–5 CPU-s and .55 GiB. Retain only the aggregate judgment in the issuer's held folder.

### 2026-12-11 · Scoring lock and secondary cost checks before grade

37535 passed all 47 [independent contract cases](../../tests/test_v35_nested_contract.py) in .46s pytest and .194 GiB RSS, including the exact visible slots, repeated logits and one-ULP drift. 37537 passed 12 [route fixtures](../../tests/test_v35_nested_route.py) including 137 literal component replications, .37s pytest. 37550 passed five [numerical cases](../../tests/test_v35_nested_grade.py), .31s pytest including an explicit 193-draw component check. The short jobs 37537 and 37550 gave coarse .01 GB anonymous samples. Issuer 34a69e8a, fit f7d2c320, teacher a30278f8. Before reading outcomes require identical full and visible logits across arms and verify all pairwise comparisons, ties and absolute logit agreement to 1e−11 with the [37244](2026-12-11_v35_hold.md) full teacher. Only the outside odds can change.

Add two pre-read secondary diagnostics. Exclude the single flagged component identified by the independent [37051](2026-12-11_v34_nomination-audit.md) check, leaving 2,978 multiway scans. Count marginal candidate slots revealed by each policy across all primary and secondary groups. Reallocate within each exact initial width, spending .25 of each width's scans in expectation, giving identical expected scan and candidate-slot volume. The latter comparison is descriptive. Slot counts do not measure ion work, graph work or actual serving cost. Primary .25 scan budget and all hypotheses unchanged. The sensitivity involves another 2,978 scans in bootstrap aggregates only. Estimate 2–5 CPU-s additional within 3G, 2 CPUs, 46s and no new scoring. Additional synthetic coverage under the same fixture budget.

### 2026-12-11 · Held receipt

37554 passed the six numerical fixtures including equal-slot routing, .34s pytest. Bind [37551](../../data/tmp/v35_nested_20261211/held/receipt.json) SHA-256 `526efbb8fa0bc42acdc2c9aa54ebb51c80fb5095adbe9ec76fe7a982a3e2593d`, judge ae15c099 and routing code 40541b8b. Maximum reversal difference on the issue receipt was 3.55e−15.

### 2026-12-11 · Component representation correction

37556 stopped after signed input and teacher comparisons, before any metrics, due to an integer cast on opaque component hashes. One second wall. Remap identical strings to equal consecutive integer indices using NumPy unique and its inverse. The bootstrap uses the same operation internally. No change of membership, order of sorted groups, contrast or score. Repeat the grade under the same CPU envelope.

### 2026-12-11 · Signed grade on complete measured choices

37558 [aggregate grade](../../data/tmp/v35_nested_20261211/held/grade.json) SHA-256 `8475f2a332aded40bec819b5518caeccd5577d0cd58e7d12d5380a72573edaae`. [Judge](../../scripts/v35/nested_grade.py) 077a5a64 and [routing](../../scripts/v35/nested_route.py) 40541b8b verified every issued field, canonical restoration and hidden membership. Maximum absolute full logit change from 37244 was zero over 29,448 slots. Process 1.90 CPU-s, .427 GiB RSS, .247 GiB peak anonymous, zero GPU. Both time and memory beat the estimated minimum. Input hashing needed little private memory with signed mappings. Sorted tie groups, multiplicities in 64-draw blocks and fixed conditional rankings avoided repeated sorting or a full sample matrix. Retained 55,102 bytes in the aggregate file.

Primary population 2,998 full lists of at least four candidates in 312 components. The random half withheld the key on 1,550 scans (.51701). The **primary binary NLL difference was −.000878 [−.001377,−.000416] nats** for nested minus hard. Differences against summary and constant were −.092962 [−.107847,−.078157] and −.531544 [−.554262,−.508314]. The small teacher benefit met the directional criterion. Joint NLL differences are identical because the conditional scores are fixed. The teacher was trained on the fitting role and the labels for the issue were held independently of this fit. Repeated prior study of this cohort limits generalization.

| Missing-answer treatment | Binary NLL | Joint NLL | Brier | AUROC | Balanced accuracy | Mean predicted missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant .5 | .693147 | .699795 | .250000 | .500000 | .500000 | .500000 |
| Summary only | .254566 | .261213 | .074077 | .959215 | .903830 | .488476 |
| Hard | .162481 | .169128 | .044836 | .978761 | .945543 | .502823 |
| Nested | .161603 | .168250 | .044642 | .979035 | .945543 | .502487 |

Nested mean missing probability was .904959 when withheld and .071665 when visible. Giving each class equal weight yielded .488312 mean probability and .159589 binary NLL. On the 1,448 visible answers, conditional NLL was .013763 [.008467,.020426] and visible RR@25 .997122 [.994996,.998905]. Expanding all these same scans gave .993209 [.989695,.996083]. On all 2,998 scans the unexpanded RR@25 was .481599, with every missing score kept at zero. Full expansion gave .993218, displacing 12 existing answers to worse ranks and improving all 1,550 initially withheld answers.

### 2026-12-11 · Search value

The primary budget is 749.5 scans in expectation. The last column spends exactly one quarter within each full width and therefore uses 2,828.5 additional candidate slots in expectation for each ordinary policy. The number of peak and graph operations can vary.

| Expansion policy | Expected added slots | Expected RR@25 | Nested minus policy, paired 95% | Width-matched RR@25 |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 2,828.5 | .609504 | +.121929 [+.117137,+.126412] | .609504 |
| Summary | 2,700 | .729431 | +.002001 [+.000628,+.003898] | .728986 |
| Hard | 3,040 | .731265 | +.000167 [0,+.000181] | .731432 |
| Nested | 3,051.5 | .731432 | — | .731432 |
| Hindsight best | — | .731599 | −.000167 [−.000723,0] | — |

Nested improved 749.5 ranks in expectation, with no adverse moves, gross RR gain .249833. Uniform improved 387.5 and harmed 3, with gross gain .128377 and loss .000473. The estimated advantage of directing computation persists at identical expected slot count. Hard and nested are tied in that control. Most of the difference from uniform survives with summary logits alone. This is consistent with the high accuracy of deciding whether a visible key explains the scan in these exceptionally well separated measured choices.

| Secondary group | Withheld / scans | Nested minus hard NLL, 95% | Nested routed RR | Nested minus uniform RR, 95% |
| --- | ---: | ---: | ---: | ---: |
| Excluding copy-linked component | 1,538 / 2,978 | −.000878 [−.001399,−.000389] | .731979 | +.122076 [+.117525,+.126588] |
| Binary | 1,681 / 3,410 | −.000590 [−.001018,−.000200] | .756012 | +.128702 [+.124301,+.133034] |
| All | 3,231 / 6,408 | −.000725 [−.001050,−.000420] | .744434 | +.125455 [+.122389,+.128774] |

Across all scans, nested added 4,225 candidate slots and uniform added 3,681. Restricting each width equally gives .744512 for both hard and nested vs .618979 uniform. This comparison tests informative selection when an expansion is guaranteed to contain the hidden correct answer. It does not show that a learned proposer can retrieve the missing answer or that this policy can detect naturally missing structures. No deployment or leaderboard claim follows.

Run after issue with `scripts/host/cpujob --mem 3G --threads 2 --name v35-nested-grade --time-limit 46s -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m scripts.v35.nested_grade 526efbb8fa0bc42acdc2c9aa54ebb51c80fb5095adbe9ec76fe7a982a3e2593d`. Existing judgments are protected against overwrite.
