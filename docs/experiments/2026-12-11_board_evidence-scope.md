---
date: 2026-12-11
line: board
arm: evidence-scope
status: completed
result: "Nine signed historical JSONs reconcile 15 W1 contrasts. Primary loses five hits and 33 ranks. Public signs agree on 20 of 35 matched pairs, with a .056 three-category monotone error floor across protocols."
topics: eval-protocol, dev-panels, board-probes, shortcut-leakage
code: scripts/discovery/evidence_scope.py
---

## 2026-12-11: evidence-scope (board)

Can the historical scope be audited automatically from signed aggregates, including the difference between new slots, answer support and reciprocal-rank movement? Records search on 37415, 37485, loss-atlas, evidence card and public calibration found [system grade](2026-12-11_discovery_system-grade.md), [loss atlas](2026-12-11_board_loss-atlas.md), [historical exposure](2026-12-11_discovery_historical-exposure.md), [panel feasibility](2026-12-11_board_panel-feasibility.md), [paired forecast](2026-12-11_board_paired-forecast.md) and [transport envelope](2026-12-11_board_transport-envelope.md). This verifies existing results only. No new grading, fitting, protected or row-level reads, choices, stored data products or deployment.

Predict the registered Direct to mixture contrast has zero incremental answers and negative reciprocal credit from both support and ordering, despite displacement well beyond the 5% posterior fraction. Predict the signed release archive retains a .056 monotonic absolute error floor. The diagnostic must reject mixed receipts, preserve the inherited limits on masks and exposure and distinguish exact key novelty from graph novelty. Compare the signed links against synthetic altered links and accounting defects. Input restricted to the registered historical policy, grade, assembly fit, graph, score and release JSON, loss-atlas slices, transfer table and paired forecast JSON. Output to stdout only.

Minimum work is one hash and parse per report plus linear accounting and 231 archive comparisons. Expect .02–.15 CPU-s floor and 25–100 MiB for interpreter and aggregate objects. Allow .1–1 CPU-s per schema and final check with under .25 GiB RSS including imports. Synthetic file tests should take .5–5 CPU-s with under .5 GiB RSS. Use cpujob 1 CPU 1 GiB 14 s for reads and 2 GiB 23 s for fixtures including startup. Zero GPU.

## 2026-12-11 · Signed aggregate check

Run `scripts/host/cpujob --mem 1G --threads 1 --time-limit 14s --name board-evidence-scope -- .venv/bin/python -m scripts.discovery.evidence_scope`. Add `--json` for all nine digests, the library companion and denominators. [Operator](../../scripts/discovery/evidence_scope.py) contains fixed byte pins. [31 synthetic tests](../../tests/test_discovery_evidence_scope.py) passed in 37592 (.207 CPU-s, .039 GiB peak RSS). 37568 received no stdin via the queue wrapper. Schema, linked accounting and partial checks 37569, 37572, 37573 and 37581 each used .05–.08 CPU-s and .023 GiB RSS. Full card 37591 and JSON round trip 37593 used .21/.20 CPU-s, .078/.077 GiB RSS including the public condition registry. Zero GPU.

The 845-owner accounts agree for all 15 comparisons at .85/.15 weights and both component panels. Direct support costs .061126, ordering .151665. The mixture displaced 8,404 of 21,125 slots (39.78%, 7.96 times the 5% posterior share, which sets no slot quota). It added zero hits, dropped five for .000300 and demoted 33 for .001205. Assembly scored 60,183 owner–graph pairs. After 80 top-slot key aliases, all 27 answers were among 226 shared owner–keys and none among 20,769 outside retained. Graph overlap with Direct remains unidentified. The fit reports two fresh masks serving 502 owners. [Custody](2026-12-11_discovery_assembly-custody-audit.md), [full consolidated depth](2026-12-11_discovery_system-reach.md), decision exposure and separate fit-pool independence remain inherited claims without row re-verification.

Legacy held-lineage RMSE .05286 on 22 public releases. The exact local mix agrees in direction on 20 of 35 same-lineage, same-condition pairs. Eighteen three-coordinate dominance reversals across the archive include v30 over v7-fix locally with .112 lower public score. Any coordinatewise nondecreasing map of those categories must miss one by at least .056 here. The comparison crosses replay conditions. No public estimate or selection follows.
