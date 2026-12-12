---
date: 2026-12-11
line: board
arm: panel-once
status: completed
result: "37768 passed 10 synthetic tests. One callback despite concurrent calls and two exact replays. Re-signed alternatives and retries after child exit failed. Recovery after commit returned the original aggregate. No real grade."
topics: eval-protocol, dev-panels, shortcut-leakage
code: scripts/discovery/panel_once.py, tests/test_discovery_panel_once.py
---

## 2026-12-11 · One private read per prospective comparison

Records search for cumulative-screen, single-use, one-use, panel-grade and panel-once found
the [development register](2026-12-11_board_cumulative-screen.md) and
[pure grade](2026-12-11_board_panel-grade.md). The former accumulates many contrasts.
The latter accepts already loaded rows. Neither implements the [single prospective
invocation](../reports/prospective-refit-2026-12-11.md#4-grade-once). Can a local ledger
enforce this on one fixed, independently pinned synthetic plan?

Before the synthetic issuance, store a canonical plan with the primary lock, judge code,
target and custody commitments, file identity and fresh nonce. Retain its SHA-256 outside
the ledger. Validate the independently supplied prediction digest, complete issue and
ordered acquisition commitments before any private callback. Under a nonblocking exclusive
lock durably bind the reserved plan and issue before reading. Treat any failure there or
later as spent. Accept exact replays only if a complete aggregate and its checksum survive.
Return immutable bytes. Never initialize or recover an empty ledger inside the grade call.

Predict a single callback through concurrent access and repeated exact replays, unchanged
aggregate bytes, no access on malformed public inputs, no retries on changed or re-signed
issues, missing or relocated state, bad private commitments, torn results or interruption
after reservation. Exercise the actual issue and arithmetic code on synthetic rows with
the fixed panel dimensions. No real evaluation, model, data, authorization or GPU. The
custodian must hold the sole accepted plan and issue pins and prevent rollback, copying,
replacement, alternate plans and direct access outside the wrapper. This tests local
coordination and durability on POSIX, with no claim of authentication by a digest alone.

Synthetic CPU fixtures only under cpujob, 2 CPUs, 2G, 31s. Minimum ~1.5 CPU-s and .21 GiB
RSS based on 37721, one complete synthetic issuance and grade, a few local writes and
hash checks. Forecast 2–8 CPU-s (.0023 CPU-h), .55 GiB RSS including an interrupted
child and .40 GiB anonymous. Budget one additional admission for fixture corrections.
No retained data products.

### 2026-12-11 · Synthetic ledger and interruption results

37768 passed all ten [fixtures](../../tests/test_discovery_panel_once.py). The
[wrapper](../../scripts/discovery/panel_once.py) graded a synthetic issued roster of
2,600 owners and 36,094 scans with all targets missing. Concurrent calls with the same
issue and with a re-signed index change both failed while the private callback held
the lock. Two subsequent exact replays returned the same canonical bytes with no
callback. A changed score or re-signed index with identical scores failed. Independent
acquisition or grouping mismatches, a signed subset, missing pins, a moved or linked
ledger and newly initialized state with the old pin failed before private access.

`preregister(path, custody=custody, target_sha=target_sha)` exclusively creates and
syncs the plan and parent directory. Keep its returned SHA-256 independently before
issuance. `grade_once(path, plan_sha=plan_sha, issue=issue, issue_sha=issue_sha,
read_private=read_private)` checks the plan, issue and measurement commitments under
a nonblocking exclusive lock. The reservation contains both external digests. The
file is read-only and the reservation has reached fsync before the callback supplies
synthetic Targets to the pure grader. Only the already open writer can append the
canonical grade and checksum in this workflow. Replay rechecks the entire issue and
record, including the binding to the target commitment. No private rows or errors
were returned or written.

An injected reservation fsync failure blocked access. A child exiting inside the
callback left a spent reservation. A private exception, wrong target digest, truncated
tail or corrupt result gave no replay path to the callback. Interrupting after a
complete durable commit allowed exact replay. Recovery rule for this ledger is to
return a verified complete result or retire the comparison. Never reset, re-register
or retry a private read after an uncertain outcome. This deliberately permits losing a
comparison if a process dies between reservation and callback. The local tests do
not cover power loss or protect against a custodian replacing every commitment.
Separate custody, execution control, training and release verification remain external.
Evaluation and promotion remain disabled.

`scripts/host/cpujob --mem 2G --threads 2 --time-limit 31s --name board-panel-once -- env CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q -s tests/test_discovery_panel_once.py`
used 1.773 scope CPU-s (.00049 CPU-h), .203 GiB main process RSS and .164 GiB sampled
anonymous peak including the interrupted child. Ruff passed. Source SHA-256
`d1867246b17a3bd99e5a0ced75ff629c7af9510c470dd51c9b58765ef987b97c`, fixtures
`df7e32e7543213b74bd138147a42d3814980c3def308d3dc8f9cb3fd5fc97bce`.
