---
date: 2026-10-16
line: legacy
arm: targeted-source-closure-and-saved-prefix-failure-audit
status: legacy
result: no finding recorded: 80/80 target source proofs closed; saved-prefix audit finds 2,422 hydrogen-only formula mismatches of 12,686 outcomes, which do not explain truth failure (no H-repair gain)
topics: generation, data-sources
moved_from: ABLATIONS.md line 5562 at b2b89c7b
---
### 2026-10-16 — Targeted source closure and saved-prefix failure audit

Completed the remaining34 source-witness pairs using disjoint bounded reads:129,496,526 selected
compressed bytes within the128MiB cumulative allowance. Final targeted subset:80/80 source proofs,
four direct canonical-row flags and76 original-row flags with reproduced graph canonicalization,
79 physical database rows. No canonical flags are inferred from raw aliases; all remain nontrainable.
Independent review verified small receipts, ranges, owners, flags and graph edges without rereading
database payload. Prior packets and the original source cache remain unchanged.

Main a2d2aaa adds a source-bound formula/prefix audit. Actual12,686 saved outcomes contain2,422
formula mismatches, all hydrogen-only, and zero heavy-prefix budget violations. Among9,216 samples,
1,976 have wrong H counts;1,872 differ by two H. This is not sufficient to explain truth failure:
the seven misses still produce1,280 full-formula-valid samples, while successful q15 has185/384
H-mismatched samples. No H-repair quality gain follows.

All167 unfinished samples are q18 at162 stored tokens:111 retain unplaced heavy atoms,56 permit EOS
under the heavy mask. A separate exact-prefix audit, with no character repair or extension, finds
ten parseable and three formula-correct strings among those56. Three pinned metric-key calls find
three new wrong identities, none q18 truth and none in the existing valid union. EOF admission would
expand that query's observed identity union11→14 without recovering truth. Production is unchanged.

Main df29c63 adds pure likelihood preflight, exact parent/config checks and context-shape admission.
Independent review found and closed ragged/nonnumeric-context readiness gaps; taxonomy review also
closed original-shard hash binding and unfinished-prefix conflation. The immutable launch packet
`data/tmp/alignment_likelihood_launch_readiness_20261016_v1` pins argv, source/request/parent snapshots
and hashes. Actual preflight verifies412 source files without neural imports. It retains false
execution authority and an explicit future queued-job-ID placeholder; no job or output scores exist.
CUDA compilation/admission, memory, timing and numerical equivalence remain untested.

A committed-source archive ofa2d2aaa passes138 tests with two local-artifact skips; both actual
packet tests pass separately using the archived consumer. Ruff and native independent reviews pass;
all60 inventoried unrelated files retain their hashes. No model/GPU execution, jobs, holds, watchers
or queue priorities changed. Exact final bindings and objection dispositions:
`docs/history/cpu-source-completion-2026-10-16.json`.


