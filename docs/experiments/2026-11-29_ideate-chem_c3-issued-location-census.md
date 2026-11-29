---
date: 2026-11-29
line: ideate-chem
arm: c3-issued-location-census
status: planned
result: unknown
---

## 2026-11-29: c3-issued-location-census (ideate-chem)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

### Prediction before opening the C3 outcomes

On 1,146 C3 owners predict 305 at issued rank 1, 345
at issued ranks 2–25, 180 in the remainder of the
500-row reader shelf, 95 upstream but off-shelf, and
221 with no exact witness in archived pools. The rough
rank-1 and top-25 counts imply .355 MRR if the weighted
mean RR among ranks 2–25 is .296. Predict at least half
of currently missed truths are reachable on the shelf
or upstream (P=.55). Predict the 23 independently
certified PubChem-absent members have at least twice the
outside-pool rate of the PubChem-present masked members
(P=.65). Predict the plurality of reached masked truths
has a V5 witness and a majority of issued rank 2–25
losses have a same-formula leading rival (P=.60 each).

Use the seven exact v2 v7-fix comparator lanes, independently
certified unmasked membership by competition key and the
signed v2 reader labels. Test ordered issued RR against the
archive. Shelf means the exact ordered 500 slot-fill inputs
before final placement, with one position per physical row.
Honor first eligible occurrence if a key has aliases. An
unissued shelf key at a raw shelf position ≤25 is a placement
miss. Report it separately from shelf positions 26–500 rather
than classifying it as absent or claiming literal position 26.
Keep all upstream truth matches by metric key, and distinguish
V5 writer outputs from guided or edited PubChem molecules
and direct lookup. Preserve multiple source witnesses and
show unresolved flags. A frozen v7 list and its score order
can differ after placement. Report issued leader and all
above-truth rival sources, same-formula flags, and native
top-two and leader-to-truth score gaps with their exact
score stage and coverage.

Size nominal board headroom as .39 × sum of lost
reciprocal-rank credit in a bin / 1,146. No external scale
or transport claim. Also show the .20–.27 genuine
PubChem-absence sensitivity under the separate assumption
that all genuine absence lies in board C3. Use conditional
means in the two unmasked strata, never simulate extra
absent owners. Count an unissued owner at zero RR.

CPU floor one exact issued projection and one narrow streamed
read of wide candidates surviving skeleton prefilter. Expect
15–115 CPU-s and <2.8 GiB anon once candidate coordinate
joins run in bounded batches. Use two CPUs and a 4 GiB cap.
C3 priority does not change the scheduler's priority-2 CPU
admission. No GPU, fits, H2, new inference or board read.
[Present-class census](2026-11-29_retrieval-tail_incumbent-locations.md) ·
[Certified membership](2026-11-28_ideate-chem_unmasked-catalogue-transfer.md)
