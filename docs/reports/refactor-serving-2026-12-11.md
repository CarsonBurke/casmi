# V34 serving and input review · 2026-12-11

The active reader now plans acquisition and candidate blocks independently of file I/O and authentication. The [runtime](../../src/casmi/v34/serving.py) allocates complete scans across at most four admitted CPUs for large projections. It restores graph-major rows before one shared matrix readout. The [entry point](../../scripts/v34/raw_reader.py) preserves CLI arguments, the packed API, Forward chunking, absent measurements, repeated slots and result columns. It authenticates and parses the same manifest bytes. [Staging](../../scripts/v34/raw_reader_stage.py) checks that the runtime is in the source closure. All original asset and projection pins remain mandatory.

## Review coverage

Read all 3,914 lines across the 21 assigned files. The starting checkout at 15cdc22cf included concurrent work, including the reader from 9cd915eae. Counts below use that working copy. Rechecked the changed files and the new 161-line runtime. The resulting scope at e392b9c9f is 22 files, 4,042 lines.

| Path under src/casmi/v34 or scripts/v34 | Original lines by file | Decision |
|---|---|---|
| __init__, physical_grid, receipt, response | 1, 419, 267, 120 | Preserve exact grid and model sources, receipt reconstruction and parameter names. |
| raw_reader, raw_reader_check, raw_reader_stage | 284, 210, 71 | Extract scoring, strengthen key restoration, stage the runtime. Keep independent scalar verification intact. |
| slate_physics, _check, _domains, _export | 194, 65, 205, 272 | Preserve archived scorer, measured-domain patch, compatibility proof and independent slot checks. |
| slate_inputs, _ancestry, _fill, _power, _selection | 251, 203, 24, 150, 136 | Keep inference and judge inputs separate. Preserve source attestations and concurrent ancestry edits. |
| slate_model, _domains, _issue | 308, 148, 121 | Reuse the original complete-graph basis and arithmetic. Keep both domain releases reproducible. |
| nomination_grid, _export | 196, 269 | Held issuer checks the exact training loader hash. Keep the independent paired readback separate. |

The initial V33 review stopped at the priority change. The raw reader stages its V33 backbone from 12ab76b29. Changes to today's V33 files would have no effect on this package.

## Verification

* [37259 and 37278](../experiments/2026-12-11_v34_reader-refactor.md) passed 101 synthetic tests. The [new cases](../../tests/test_v34_serving_runtime.py) cover disjoint parallel work, exact restoration, a single ordered readout, corrupted inputs, serial fallback and a key collision where an out-of-range scan previously aliased the next molecule.
* 37261 alternated old and new projectors on identical synthetic evidence. Four-CPU mean projection time fell from 146.9 to 67.1 ms on 129,024 edges and from 96.7 to 44.8 ms on 108,848 mixed edges. All three score arrays were byte-identical in every run. This timing excludes parsing, Forward and I/O.
* [Independent CLI checks](../experiments/2026-12-11_v35_raw-equivalence.md) compared the original 817be55c package and 4d873f23 candidate on 197 and 485 synthetic slots. Both retained every score and rank, including the parallel branch. The original package remains intact.
* No GPU, competition or reserved data, leaderboard evaluation or deployment. A single scan remains indivisible and wide scans still cost quadratically in the number of distinct candidates.
