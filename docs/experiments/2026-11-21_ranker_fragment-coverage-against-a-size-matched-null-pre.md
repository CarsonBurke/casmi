---
date: 2026-11-21
line: ranker
arm: fragment-coverage-against-a-size-matched-null-pre
status: legacy
result: unknown
parent: 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)
moved_from: ABLATIONS.md line 31134 at b2b89c7b
---
### 2026-11-21 · ranker: fragment coverage against a size-matched null (covnull) · pre-registration

Lead, from npchem's rearrangement study (0ebc6cbc). On the NP queries the truth's k3 fragments cover the explained
peaks barely better than as many random subformulas, and the isomers that beat it carry 1.18× more fragment formulas.
So a feature that rewards raw coverage pays fragment-rich isomers for their basis size.

- **Where the ranker rewards coverage.**
  - fwd_explained (and its five contexts) is the forward model's posterior share of the explained weight given to
    fragment items rather than noise. It grows with the item set.
  - The omni channels are emissions over the same k3 basis.
  - No native column is scored against a null.
- **The feature** (`scripts/ranker/covnull.py`, every shortlist row):
  - cov_k3 is npchem's k3 coverage (H −3..+3, the record's carriers, max(20 ppm, 2 mDa), sqrt-intensity weight
    over the peaks a subformula of the row's formula explains, the mean over the query's spectra).
  - cov_null is the coverage expected of as many random admissible subformulas of the row's formula. It is exact, not
    sampled: a peak that r of the N admissible subformulas reach is missed by n random draws with probability
    C(N − r, n) / C(N, n). The test checks it against 4,000 draws.
  - cov_excess = cov_k3 − cov_null.
- **Check on 6 random queries.**
  - Truths' excess is .18–.44 against rivals' mean of −.03 to .30, with the same or fewer formulas.
  - CPU cost is 2.7 ms a row, about 16 min at 4 workers.
- **Arms.** Variant `covnull` with cov_excess and cov_null as extra columns, each with its six contexts.
  - cov_null is the basis-richness term on its own. With it, the trees can discount fwd_explained and the omni
    channels by basis size, not just read the excess.
  - Arms are g-m1:covnull and g-m1-noguide:covnull, against g-m1 and g-m1-noguide.
- **Predictions** (+2q):
  - np/C2 and np/C3 +.000 to +.015 each. P(either ≥ +.01) ≈ .35.
  - On npchem's shared-loss queries the beaters' excess still exceeds the truth's (.136 against .105), so the null
    cannot rescue those. The gain, if any, is on the controls-like queries, where the truth's excess is .40 against
    random rivals' .27, and where the forward channels already carry much of that.
  - pub within ±.01, e180 within ±.005, members within ±.005.
- **Reading.** Judged on np/C2 and np/C3 against both controls. If the gain is null, I'll check whether the trees use
  the columns (gain share) and whether truth-minus-rival excess separates more than fwd_explained does within formula.
  That tells "already carried" apart from "not carried".

