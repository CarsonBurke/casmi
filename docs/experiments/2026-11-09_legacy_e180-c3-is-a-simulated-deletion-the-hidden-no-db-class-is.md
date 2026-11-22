---
date: 2026-11-09
line: legacy
arm: e180-c3-is-a-simulated-deletion-the-hidden-no-db-class-is
status: completed
result: e180 C3 is a simulated deletion of PubChem rows: 443/464 C3 (.955) and 519/536 C2 (.968) e180 truths are in PubChem; the hidden no-DB class is not e180-like; recombined-row chain stopped
topics: c3-absent-truth, e180, data-sources
moved_from: ABLATIONS.md line 9506 at b2b89c7b
---
## 2026-11-09: e180 C3 is a simulated deletion; the hidden no-DB class is not e180-like (completed, CPU only)

Lead takeover check of the premise behind part coupling and `partspec` ("464 of 1,000 e180 eval molecules are in no DB").

- Lookup of every e180 eval truth's InChIKey first block in the raw dump `data/raw/pubchem/CID-InChI-Key.gz`: C3 443 of 464 (.955), C2 519 of 536 (.968) are PubChem compounds; median CID 1.2e8. Table: `data/tmp/lead_20261109/{e180_ik14.parquet,e180_pc_hits.tsv}`. Confirmed independently by session 755914b0.
- So e180 C3 is the split's deletion of PubChem rows. A hidden e180-like truth is served from PubChem (host class 2), and about 4% of e180 truths are outside PubChem in either class.
- Consequences: the recombined-row admission chain is stopped (no GPU spent). e180 C3 numbers in "part-coupling reachability", "two-part generator" and "`casmi.generate.partspec`" measure regeneration of withheld vendor compounds. Kept: the part-spectrum score as a feature on served database rows (e180 C2 .83 with no parameters), to be measured paired against W1.
- Not established: what the hidden class 3 is. The host's definition is "not in PubChem"; public notebooks estimate its share near .39 without showing a derivation.

