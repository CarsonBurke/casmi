---
date: 2026-11-28
line: ideate-order
arm: fragment-family-evidence
status: completed
result: 'Grouped Forward-v2 support changed 16 W1 top pairs with no rescues and 7 harms, −.00271 [−.00564,−.00075]; H1 one action, zero rank changes. Shifted-link control zero net.'
topics: forward-model, np-chemistry, eval-protocol
---

## 2026-11-28: fragment-family-evidence (ideate-order)

### Cycle 22 · Predictions before the read

A root cleavage can give rise to a short product-loss
ladder. False rival support could come from several
satellites sharing this one chance to discriminate.
The prior nested-fragment locality assay asked whether
the graph identifies the right atom origin. Here the
assignment is shared across candidates and only changes
the strength of redundant evidence. The scoring data
are signed native v7-fix Forward-v2 observed-peak tapes,
and the finalists are those from exact W1 OOF and H1 native.

For singly charged monomer [M+H]+, [M−H]−, [M+Na]+ and
[M+NH4]+ acquisitions, align retained raw m/z with native
Forward peak offsets. Build an undirected peak graph using
exact differences 17.026549, 18.010565, 27.994915 and
43.989829 Da within .015 Da. Components are candidate-agnostic.
Link only product peaks below the precursor by .015 Da. Keep
precursor and other measured peaks as singleton evidence.
Let a member retain its relative contribution within the
component, but rescale component mass from summed to
maximum member weight. Normalize within acquisition and
average equally across eligible scans. Use the archived
finite-support contrast for the same-formula runner-up
versus winner. Define a new grouped witness as contrast
>.03 when the plain mean is ≤.03. The protected action is
a first/second swap only on a new witness. Use +.37 Da
added to all link offsets as a fixed negative control.
Ignore metric top ties since this action needs exact slots.

Predict P=.85 the primary policy gross W1 improvement is
below +.01, P=.60 that W1 has nonpositive net, and P=.55
that mass-linked groups create at least as many new W1
rescues as the shifted graph. Kill if W1 gross upper is
below +.01 or if the W1 point net is nonpositive with
nonpositive H1 replication. Report synthetic and hidden
absence sensitivity. Expected 15–60 CPU-s, 0.8–2 GiB
anon, floor ~8 CPU-s for signed gathers and sorted
peak-pair links. Use priority 2 and no fits or GPU.
[Neutral-loss formula graph](2026-11-25_c3-iterate_formula-loss-graph.md) ·
[Nested-fragment origin probe](2026-11-28_ideate-reach_nested-fragment-localization.md) ·
[Original common-support read](2026-11-28_ideate-order_shelf-audit.md)

### Result

Signed native evidence covered 1,609 W1 owners over 3,897
scans and 123 H1 owners over 1,627 scans. At least one
neutral-loss link occurred for 1,502 W1 and 121 H1
owners. The .37-Da graph linked peaks for 573 W1 and
81 H1 owners. The component contraction counts, called
edge_count in the receipt, were 174,873 vs 3,806 on
W1 and 31,925 vs 342 on H1. Those are successful merges,
not counts of all feasible edges. The shifted graph is
much sparser and cannot isolate causal neutral-loss families
from the mass-defect structure of fragment peaks.

The real graph introduced 16 strict top-two swap proposals
on W1, of which seven harmed and zero rescued. Class-mixed
Δ is −.00271 [−.00564,−.00075]. Its gross is zero, and
zero transfer in the genuinely absent stratum leaves
net −.00235 to −.00244 at hidden weight .27–.20. H1 has
one new witness with no change in truth rank. The shifted
graph has one neutral action on W1 and zero on H1. Plain
contrast on the same restricted W1 scans loses −.01014
with three rescues and 40 harms. All three registered
predictions hit, including the rescue-count noninferiority
which holds only by equality at zero.

Failure locus: objective and inputs

Grouping measured peaks by neutral-loss mass changes the
evidence tally. The changes produce no recoverable gain
at the declared threshold. Candidate-agnostic grouping
cannot validate whether a putative neutral-loss link has
one compatible origin under a candidate graph. Kill this
readout. A candidate-specific consistent explanation would
need an atom or formula witness and an equal-occupancy
control. CPU job 29942 took seven wall seconds and peaked
at .33 GB anon.
[Reproducer](../../data/tmp/ideate_order_20261128/fragment-family.py) ·
[Outcome receipt](../../data/tmp/ideate_order_20261128/fragment-family.json)
