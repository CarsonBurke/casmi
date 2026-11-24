---
date: 2026-11-20
line: legacy
arm: ideation-probe-8-gems-coverage-and-organism-tags
status: legacy
result: GeMS spectral hits at cosine .80 cover 107/250 NP (42.8%) and 234/1,500 pub; species AUC vs same-formula rivals NP .691, pub .555 misses the .80 gate (genus .742); no taxonomy prior built
topics: data-sources, np-chemistry, catalogue-prior
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 16211 at b2b89c7b
---
### Ideation probe 8 · GeMS coverage and organism tags (2026-11-20, CPU)

Gate: at least 25% coverage on the 250 NP eval bags and species AUC at least .80 against same-formula
rivals. Screened precursors for all 20,122,333 local C.0 and 500,000 A1 spectra. A sorted precursor index
locates windows before decoding native HDF5 slices. A hit requires 10 ppm precursor agreement, compatible known charge,
four or more matches within .01 Da, and sqrt-intensity cosine of the strongest 16 fragment peaks.
GeMS retains positive ionization. The hit read uses positive acquisitions and reports both all-query and
positive-eligible denominators. [GeMS methods](https://doi.org/10.1038/s41587-025-02663-3)

Withhold unattributed datasets, disallowed source mentions and recognizable evaluation-source provenance
from the metadata. Search for copied spectra across all 6,759 frozen evaluation acquisitions of both
polarities. Withhold the entire dataset on a detected raw or processed copy. Before the spectral copy
screen, .80 coverage was 107 NP and 248 pub. The screen removed 14 datasets
(3 equal-length and 11 additional top-16 copy groups, 41 scan pairs). The evaluation sources lack a MassIVE
accession crosswalk, so unobserved overlaps remain possible. This is a spectrum-match rate with detected
overlaps excluded. Each match may still be another identity or adduct.

| Cosine floor | NP, all 250 | NP, positive eligible 218 | Pub, all 1,500 | Pub, positive eligible 1,279 |
|---|---:|---:|---:|---:|
| .80 | 107 (42.8%) | 107 (49.1%) | 234 (15.6%) | 234 (18.3%) |
| .90 | 51 (20.4%) | 51 (23.4%) | 146 (9.73%) | 146 (11.4%) |

At .80, count each retained dataset once per query. Match its binomial tags to LOTUS/COCONUT species on
the exact catalogue aliases and collapse rivals by competition key. Each matching dataset contributes
the inverse of its species count. Report macro within-query truth-versus-rival AUC with ties worth
one half. A hit without usable species scores contributes ties.

| Source | Hit queries with rivals | Rival pairs | Species AUC | Species AUC on tagged hits | Genus AUC |
|---|---:|---:|---:|---:|---:|
| NP | 107 | 43,774 | .691 | .738 (86 queries) | .742 |
| Pub | 234 | 94,764 | .555 | .573 (177 queries) | .586 |

Species matches score the truth above zero on 41 NP and 26 pub queries. NP coverage passes at .80 cosine.
Species separation misses the gate, including on tagged hits. The genus sensitivity reaches .782 on 92 tagged
NP hits. The combined gate gives no basis for building the taxonomy prior under this matching rule.

Predicted .050 CPU-h, 0 GPU-s and .72 GiB process RSS after a 644,458-row native-slab profile
(analytic CPU floor .027 CPU-h). Full scan and first taxonomy pass used 78.85 scoped CPU-s. The first join
peaked at 5.46 GiB anon and 5.71 GiB RSS by exploding alias lists across all 1,750 targets. Filter to retained
hit queries, project scalar aliases, and stream label unions across their sorted keys. The saved-hit replay
preserves coverage and per-query AUC, uses 1.52 scoped CPU-s, .375 GiB anon and .555 GiB RSS, and reads no HDF5
peaks. The scan-only profile peaked at .268 GiB anon. No GPU ran.
[Protocol and reproduction](data/tmp/probes_20261120/gems-plan.md) ·
[Scan and exclusions](data/tmp/probes_20261120/gems.json) ·
[Optimized taxonomy replay](data/tmp/probes_20261120/gems-rescore.json) ·
[Replay parity](data/tmp/probes_20261120/gems-parity.json) ·
[Builder](scripts/probes/gems.py)
