---
date: 2026-12-11
line: board
arm: panel-grade
status: completed
result: "8 grader fixtures and 1 integrated synthetic TRAIN-to-ledger test passed. 2,600 owners and 36,094 scans, one private read, .02 RR at a 25/26 tie. A re-signed scan swap failed. No real grade."
topics: eval-protocol, dev-panels, shortcut-leakage
code: scripts/discovery/panel_grade.py, tests/test_discovery_panel_grade.py
---

## 2026-12-11: panel-grade (board)

### 2026-12-11 · Before synthetic tests

Can a private, pure grader implement the [prospective plan](../reports/prospective-refit-2026-12-11.md)
without silently conditioning on hits or supported slates? Records search for prospective-refit,
panel-feasibility, panel-grade, paired-bootstrap and slate-judge found [37422](2026-12-11_board_panel-feasibility.md),
the [training-only allowlist](2026-12-11_board_panel-allowlist.md) and the earlier
[family intervals](2026-12-11_v34_slate-judge.md). No existing prospective grade was located.
The earlier global family bootstrap and the new fixed within-stratum sample sizes differ.

Use synthetic arrays only. The blind issue and a separate private mapping must agree on every
opaque ID and acquisition count. Require exactly one owner per family, 2,338 members and 262
natural absences, 36,094 scans. On a common complete menu grade the four vectors with
`casmi.metric.grouped_rr(keys=...)`, retaining empty slates and missing targets at zero.
Predict .02 RR for a two-way tie starting at position 25 and exactly zero paired improvement
for identical orders and ties or empty bags. Report all denominators, fallback and paired losses.
In each stratum order by family, sample its original size uniformly with replacement 8,192 times
using PCG64(0) on members then absences. Reuse each draw for both priors and both mixtures,
mixing absence means at .15 and .39. Use linear percentile endpoints .025 and .975. The joint
criterion requires all four lower endpoints strictly above zero. Predict invariance to independent
permutations of private rows and whole issued bags. An unchanged or losing comparison must block
the conjunction even if the other prior wins.

No historical, private or reserve inputs, no model, training, real scoring, publication or promotion.
Synthetic cpujob only, 1 CPU, 2G, 24s, zero GPU. Minimum about .7 CPU-s and .15 GiB imports plus
one linear pass through the fixture and 21.3 million paired family draws per complete test.
Forecast 1–6 CPU-s (≤.0017 CPU-h) and .7 GiB RSS. Stream draw blocks to avoid panel-sized
resampling matrices. The tests write no persistent data.

### 2026-12-11 · Binding before synthetic issuance

Counts alone cannot distinguish equal-size scan bags reassigned between two owners.
Commit both the independent acquisition release digest and the exact ordered opaque
groups in the private receipt, before any proposals. Require both to match the
[issuer](2026-12-11_board_panel-issue.md), which rehashes every ordered scan tuple.
A separately re-signed equal-count swap must fail before private target access.
Whole-bag permutations preserve arithmetic once the correct order is independently
committed. They must fail against the old commitment. Check each realized delta against
the [blind bounds](2026-12-11_board_panel-opportunity.md) before returning aggregates.

Include a signed synthetic issue with all 2,600 owners and 36,094 synthetic scan IDs,
plus a re-signed swapped axis. Allow a second fixture invocation for integration with
the concurrent issuer. Per invocation estimate 2–9 CPU-s (.0025 CPU-h), .9 GiB RSS.
Floor ~1 CPU-s and .3 GiB for the extra code imports, hashes and in-memory issue.
Same cpujob limits. No real custody or source authentication is claimed by these tests.

### 2026-12-11 · Synthetic results

37713 passed eight [fixtures](../../tests/test_discovery_panel_grade.py), including the
re-signed equal-size swap. 37721 passed all eight again with a second legal whole-bag order
and a stronger mixture check. One member lost .5 RR and one absent owner gained .5. Full
prior change was exactly the weighted combination of −.5/2338 and +.5/262 to test precision.
The cleared contrast had zero width at zero and prevented a positive joint decision.
Each signed complete issue had one empty owner, one nonempty fallback, two offered answers
and 2,597 nonempty slates missing their target. Reversing both private row order and
independently committed query groups reproduced all score summaries and percentile endpoints
exactly. The separate small dense reference reproduced both priors at both weights.
The two-way metric tie across the cutoff earned .02. Fully empty cases retained every owner.

The [grader](../../scripts/discovery/panel_grade.py) receives verified predictions, private
targets and the independently frozen acquisition and grouping digests. `target_digest` binds
the private rows and both acquisition commitments to the locked plan. `grade` requires separate
issue and target SHA-256 digests. Blind opportunity calculation verifies the production issue
format and score exchange before joining targets. Output contains only aggregate results.
The synthetic producer mocked upstream training verification. Independent private reconstruction,
physical byte and alias checks, authentic refitted ancestry, code pinning and a one-use grading
release remain external obligations. No real evaluation or promotion is authorized.

CPUjob 37713 used 1.224 process CPU-s and .212 GiB peak RSS. 37721 used 1.517 CPU-s and
.213 GiB. Both reported .11 GB peak anonymous. The shared fixture uses a synthetic projection
and a two-key control, so it avoids full model imports. Resampling holds just 128 draws at a time.
Ruff passed. No GPU or retained products.

### 2026-12-11 · Before the independent pipeline fixture

Can authenticated physical TRAIN role consumption, producer ancestry, issue, blind bounds and
private scoring work together without replacing any verifier? Records search for panel-ancestry,
panel-training, panel-issue, panel-grade and panel-pipeline found [37705](2026-12-11_board_panel-ancestry.md),
[37724](2026-12-11_board_panel-issue.md) and the above fixtures. No integrated panel-pipeline
record appeared. Reuse the [small synthetic spectra stores](../../tests/test_discovery_panel_spectra.py),
pin the plan, fit a toy linear calibration to allowed physical peaks and derive the six required
producer artifacts. Keep direct and cleared Direct on the same search and writer menu.
Exercise real key, formula and fingerprint creation for a few distinct fixtures and the production
inverse projection, ranking exchange, receipt, load, opportunity and grade APIs. No patch of
verification or input filtering. Synthetic paths, counts and expected digests stand in for real data.

Generate 2,600 opaque owner groups, 36,094 scan identifiers, an empty owner and one owner
with zero support. Predict one full-prior half-point gain and one half-point loss in opposite
strata, plus an unchanged writer-only hit on fallback. Cleared treatment should retain its
incumbent and block the joint decision. Test interrupted publication, substitution of the shared
parent and stale receipts. No real data, model or grading authorization. All temporary files in
pytest isolation. Targeted cpujob 1 CPU, 3G, 29s. Forecast 3–10 CPU-s (≤.0028 CPU-h), 1.1 GiB
RSS per integration pass, up to two invocations if necessary. Floor ~2 CPU-s, .45 GiB import cost
including the writer type, one physical pass over three scans, about 8 billion floating-point
operations for the batched synthetic inverse projections plus 21.3 million family selections.
Zero GPU.

### 2026-12-11 · Pipeline and ledger

37748 passed the complete generated pipeline with direct invocation of the private grader.
4.934 process CPU-s, .930 GiB RSS, .49 GB anonymous. The [single-use ledger](2026-12-11_board_panel-once.md)
is now available. Use the second integration invocation budget above to register acquisition
and private pins before issue, grade through the ledger and request the committed report again.
Predict identical bytes and exactly one private read.

37761 passed the [integrated test](../../tests/test_discovery_panel_pipeline.py) with exactly
one private read and identical committed bytes on replay. It fit a slope of 1 and intercept .5
on six peaks from three admitted scans via the [training wrapper](2026-12-11_board_panel-training.md).
All six producers derived their toy parameters from that shared calibration. The issuer authenticated
the complete ancestry, resolved three real isomer spellings per nonempty menu and issued 7,797 slots.
An exception between proposal groups left no partial output directory. The retry succeeded.
Substituting the shared ancestor blocked a new issue and a stale digest blocked loading, while the
independently pinned closed package remained portable. Blind bounds allowed full movement on 2,598
owners and no cleared movement. Both half-point changes and the unchanged writer-only fallback hit
matched predictions. The joint criterion failed as designed. This tests software contracts only.
No verifier was replaced. Only fixture paths, namespace constants and synthetic inputs were supplied.
4.777 process CPU-s, .914 GiB RSS and .48 GB anonymous. Ruff passed. No persistent files or GPU.
