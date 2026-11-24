---
date: 2026-10-09
line: legacy
arm: v10-w0-leaderboard-probe-outcome
status: completed
result: W0 novel-first probe LB 0.074 (pre-registered 0.135, 5-95% .03-.26): neither trigger fires; W1 guided submission 0.484 vs pre-registered 0.467
topics: board-probes, c3-absent-truth, kaggle-serving
moved_from: ABLATIONS.md line 1149 at b2b89c7b
---
### v10 W0 leaderboard probe outcome (2026-10-09)

Original submission 56972386 (novel candidates first) completed with public score **0.074**;
read-only API confirmation is retained in `data/tmp/v10_submit/submissions-final-20261009.csv`.
The preregistered prediction was 0.135, with 5–95% range [0.03, 0.26]; below 0.07 would defer
learned generation, above 0.20 would prioritize it. This result is just above the lower threshold,
so neither preregistered trigger fires. It provides little positive evidence for prioritizing an
expensive learned generator, and does not prove that novel identification is unreachable. W1's
guided submission 56972319 scored 0.484, versus preregistered 0.467 [0.401, 0.529], and was first
on the public leaderboard at the 01:34 UTC check. No duplicate submissions were made. Neither
new score was assimilated into the frozen candidate-prior comparison's calibration posterior.

