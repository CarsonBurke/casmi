---
date: 2026-11-19
line: legacy
arm: full-rival-denominators-and-popularity-for-the-four-graph
status: legacy
result: 99.30% of 1,838,470 same-formula rival occurrences on 685 clean z queries have no library spectrum; poststratified np-like full-bucket MRR@25 tree .113, joint .170, PMI .585; one-bit routing rejected
topics: toy, popularity, library-matching
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11274 at b2b89c7b
---
### 2026-11-19 · full rival denominators and popularity for the four graph-question and relational toys

A read of frozen results under the corrected toy protocol. Of 1,838,470 full same-formula DB rival occurrences on 685 primary clean z queries, 17,882 have a registered library spectrum. The missing share is 99.30% weighting each query equally, or 99.03% pooling rivals. Even restricting to the 284 eligible for the measured-rival experiment leaves 98.77% of rivals unmeasured on an equal-query average. Reference top-1 .961 covers only the acquisition-compatible measured-rival contests. On the 328 paired-spectrum endpoints (26 true large-core endpoints) the respective missing shares are 98.62% (98.50%), with width-eight empirical reference top-1 .902 on 51 endpoints (.833 on 12). Of 229 compared rival occurrences on the 51, 210 are distinct rivals in the endpoint's full formula group.

Domain definitions use graph features and measured relations. Ring-bearing/acyclic primary truths number 624/61 with median 914/27 rivals, and give joint MRR@25 .147/.302, tree .097/.165 and writer PMI .654/.670. Poststratifying to library spectrum counts of the 170 primary NP-like truths gives full-bucket tree/joint/Bernoulli-sum/PMI MRR@25 .113/.170/.229/.585 (effective n=472). The reference contests cover 27.1% of the target mass because 124/170 target truths have a single spectrum. In the 114 paired NP examples the same read has six positive-weight endpoints and effective n=1.45. Popularity-matched hidden performance remains unknown. Same-day decisions stand: reject the one-bit routing rule, retain all-question pooling as a comparator, and decline the paired co-support and exact-core scorers for identification. T-U owns the never-listed composition. Corresponding per-query and weighted reads, predictions and costs are in `data/tmp/toys_20261119/astra/{REPORT.md,NOTES.md,panel_support.parquet,popularity_standardized.parquet,panel_coverage_usage.json}`, built with `scripts/toys/panel_coverage.py`.

