---
date: 2026-11-21
line: omni-scale
arm: spectrum-quality-is-not-chemistry-neutral-on-m1-s
status: legacy
result: explained_share spectrum quality tracks NP-likeness on m1's training spectra: below .6 share .048 (least NP-like quintile) to .266 (most); Spearman -.12 per structure; a .6 filter would drop ~27% of NP-like
topics: omni, spectrum-density, np-chemistry
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
moved_from: ABLATIONS.md line 22981 at b2b89c7b
---
### 2026-11-21 · omni-scale: spectrum quality is not chemistry-neutral on m1's training spectra · CPU measurement (round-2 input)

**Question (lead).** omni-full's spectrum quality, explained_share
(`data/corpus/explained_share.parquet`: the share of sqrt intensity below
the precursor that subformulas of the truth formula explain), predicts
unrelated losses. It was shown chemistry-neutral on S1 queries only.
Before any round-2 quality weight: does it track NP-likeness on the
spectra m1 trains on?

**Scope.** kmine's members' spectra (m1's training groups before the
series guard): 1,895,548 spectra of 262,318 structures. Every member's
store row matches its corpus molecule. NP-likeness is RDKit's NP_Score
of the member's structure. Script `data/tmp/omniscale_20261120/quality_np.py`,
output `quality_np.json`. 4 workers at nice 19, a few CPU-min.

**Result.** Overall, .113 of training spectra fall below .6. The share
rises steeply with NP-likeness. Spearman correlation is -.10 per
spectrum and -.12 per structure.

| NP_Score quintile | median NP_Score | median explained | below .6 |
|---|---|---|---|
| q1 (least NP-like) | -2.11 | .910 | .048 |
| q2 | -1.60 | .898 | .057 |
| q3 | -1.14 | .883 | .071 |
| q4 | -0.42 | .875 | .123 |
| q5 (most NP-like) | 1.77 | .852 | .266 |

The library mix alone does not explain it. The correlation is negative
within every library with at least 2,000 spectra: from -.05 (pluskal_ms2)
to -.44 (mona), enveda-180 -.18, riken -.16, gnps -.24. Below .6 by
library: riken .33, mona .28, msdial .25, gnps .19, enveda-180 .07,
pluskal_ms2 .04.

**Consequence for round 2.** A plain filter or weight at .6 would drop
about 27% of the most NP-like fifth of training spectra, against 5% of
the least. That works against the NP stratum, the hard one on the board.
Any quality weight has to be judged on the NP-member stratum separately.
It should also be built so that it does not shift the NP-likeness mix:
for example, quality ranked within NP-likeness and library bins. The
remaining open question is whether low quality predicts unrelated losses
within an NP-likeness bin, or only through it. If only through it, the
weight would just be removing NP chemistry.

