---
date: 2026-12-11
line: discovery
arm: density-evidence
status: completed
result: Main reproduced all 13,488 native donor nominations and exact V5 evidence bytes on 845 opaque inputs plus three repeated-owner synthetic probes. Repaired evidence changes only 11,217 scan responses on the roster. No scores.
topics: writer, likelihood-q, analogs
code: scripts/discovery/density_evidence.py
---

## 2026-12-11: density-evidence (discovery)

### 2026-12-11 · Before any real read

Can the [paired issuer](2026-12-11_discovery_free-writer.md) be used
for conditional sequence likelihood from the main tree? The [live
writer](2026-12-11_discovery_live-writer.md) uses a different release
format. Bind the 54727b31 blind projection in original 845 order, original
16 nominations and the four fitting spelling slots at width 128. Preserve
the exact checkpoint at source precision. Build a CPU issuer sharing
owner evidence and context across candidate formulas. The [breakdown
repair](2026-12-11_discovery_writer-breakdown.md) modifies only the zero
entries of p_sw. Context-free scoring will mask the four context fields.
No labels, formula answers or adjudication, protected data or GPU.

Generate an independent signature on synthetic formulas over every
question with the frozen bc677c7d numerical implementation. Compare
donor IDs, scores and each actual conditioned tensor with main. Require
13,488 admitted positions, unchanged acquisition order, exact original
evidence and +11,217 response cells on the one-per-owner subset. Expect
repeated calls for the second arm to need no annotation or retrieval.
Use the recorded synthetic probes to check formula and ownership changes.
No prediction of accuracy from these conditions.

CPUjob with 4G and 4 CPUs, 69 s each for the frozen evidence signature
and the matched main replay. Estimate 10–34 CPU-s (.0095 CPU-h) per read,
1.9 GiB RSS. Minimum one import and digest pass, four-thread query search
and one annotation per selected pair, ~9 CPU-s and 1.4 GiB mapped RSS
from 37614. Fixtures 2G and 1 CPU, 29 s, 3–8 CPU-s and .9 GiB RSS vs
the 2 CPU-s/.45 GB anonymous import floor in 37658. Keep only signatures
in this record and code. No persistent outputs.

### 2026-12-11 · Paired evidence check

37700 ran the 37620 acquisition loader, analog search, donor qualification
and context filler under bc677c7d with the signed 54727b31 projection.
All 13,488 donor positions reproduced the expected occupancy. The padded
845 × 16 ID and two-similarity arrays hashed to
`c8a80f5ab820ec8c0d8404a49dd01776bb37c3041ecec0cb5c615fabb1329a71`.
It also produced four evidence plus context hashes for synthetic formula
probes in 256/256/256/80 batches on 845 opaque acquisitions and three
repeated owners. The read took 10.69 CPU-s, 1.76 GiB process RSS and
.76 GiB anonymous under cpujob.

37714 matched every hash on main using the shared analog kernels, V5
annotation under the presented formula, four admitted donor spellings
and exact peak-shift features. The corrected arm differed from the
original in 11,217 `p_sw` positions across 845 owners and 11,247 across
the 848 probe rows. Every other returned field matched byte for byte.
Preparation took 4.10 s plus 3.81 s for the first call including Numba
specialization. Subsequent 256-row batches on these simple synthetic
formulas took .018–.019 s, paired repair calls .00036–.00044 s.
Annotation work depends on the composition, especially the heavy atom
count combinations. Total 14.79 CPU-s, 1.60 GiB RSS and .88 GiB anonymous.
37720 passed seven [fixtures](../../tests/test_discovery_density_evidence.py)
with Numba disabled, including invalid slots, deduplication, skipped long
donors, original order, and isolation after the caller zeros the context.
The fixture process used .35 GB anonymous. Ruff passed.

Run `python -m scripts.discovery.density_evidence` under cpujob to
repeat the signed CPU checks. The four reference hashes are in
[the module](../../scripts/discovery/density_evidence.py). To derive
them, use the 37620 tree and Python environment and invoke the file
with `--reference`. The final source digest after ordering two legacy
imports is `645ab038440d25657cd8a8653530602b63960fa264cc274a8204f0a06e581e94`.

`load()` supplies the CPU evaluation model, vocabulary, original ID
order and `rows(owner, formula, repaired=...)`. Owner is a zero-based
int64 vector indexing that order. Formula is a nonnegative int16 matrix
in the 16-element CASMI order. Request consecutive native/repair views
of the same batch to reuse annotations. The free control must set
`c_tok` to the pad ID and zero `c_formula`, `c_feat` and `p_analog`.
The returned arrays are independent. Call `close()` after export.
`load_model()` verifies and loads only the original model and vocabulary
for separate scoring. No production assets, candidate scores, formulas
from an answer file or labels entered this check. This development
projection inherits the recorded fit exposure limits of 37620.
