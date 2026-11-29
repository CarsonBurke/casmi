---
date: 2026-11-28
line: ideate-order
arm: cross-query-key-collisions
status: completed
result: "Repeated native winner keys cover 10/1,713 W1 and 8/154 H1 owners; W1 adjusted all-rank oracle +.00732–.00751, top-two +.00119. Raw-margin auction W1 .00000 (four actions), H1 −.00325 (three actions). Zero colliding NP500 issued winners."
topics: eval-protocol, decision-layer-2q, analogs
---

## 2026-11-28: cross-query-key-collisions (ideate-order)

### Cycle 4 · Predictions before the read

Molecular networks previously found few usable query-to-query analogues
in e180. Exact competitor collisions pose a narrower question. Two
queries in the same formula grouping can share a highest-ranked key
while their spectra favor different structures. A unique-key auction
could remove one wrong repeat if it correctly retains the owner with
stronger claim. It can also demote real replicate truths, so both harm
and coverage count.

Group W1 and H1 native owners by equal winner metric key and formula.
Report rank-2 and all-rank perfect-recovery oracles for collision owners.
On W1 and H1 only, apply a fixed diagnostic for exactly two colliding
owners, each with a distinct same-formula runner-up. Keep the owner
with the larger native top-two raw margin and swap the weaker owner's
first two. Use qid to break ties. No truth or library metadata in the
action. Raw differences across fold ensembles may be uncalibrated.
Run actual NP500 issued collision coverage as a separate population.
This is an optimistic group eligibility test because we don't have a
board-wide independent distinct-molecule certificate.

Register 75% probability that the W1 collision top-two oracle is below
+.01 after zero hidden-absence transfer, and 70% that an uncalibrated
cross-query margin auction has nonpositive W1 delta. A broad variant
needs >=+.01 adjusted even before harms. A true cross-query
constraint would require acquisition evidence when equality is
physically ambiguous. Predict ≤5 CPU-s and .5 GiB RSS, floor .25 CPU-s
for the read-only key groups and projected score rows.
[Query-network prior](../ideas/query-networks.md)

### Result

Both registered predictions hold. There are five W1 pair groups
with the same winner metric key and formula. All ten owners have
different truth keys from their respective partner. Eight are
reached ordering misses, but only one has a true same-formula
runner-up. Perfect repair across ranks is +.00803 or +.00732–.00751
after the zero-transfer adjustment. Same-formula top-two repair
is capped at +.00119. The raw-margin rule swaps four owners with
zero gains and zero harms in W1. In H1 it swaps three and demotes
one, −.00325. NP500's actual 500 issued winners contain no repeated
key. H1 has .01569 all-rank coverage across eight owners but is
too sparse to establish a general mechanism.

Failure locus: data

Even with perfect certification of incompatible owners, exact
winner collisions are too rare to carry +.01 on W1. W1/NP500 can
have diverse query selection and underrepresent physical
replicates. A separate occupancy mechanism over motif features
or soft structural families would need its own matched negative
controls, and a candidate-key exclusivity constraint would be
unsafe for studies with genuine repeat queries.
[Reproducer](../../data/tmp/ideate_order_20261128/key-collisions.py) ·
[Digest receipt](../../data/tmp/ideate_order_20261128/key-collisions.json)
