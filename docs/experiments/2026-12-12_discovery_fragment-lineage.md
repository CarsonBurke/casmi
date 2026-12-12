---
date: 2026-12-12
line: discovery
arm: fragment-lineage
status: running
result: unknown
topics: inverse, architecture, training-recipe, dev-panels
code: scripts/discovery/fragment_lineage*.py, src/casmi/inverse/fragment_lineage.py
scratch: data/tmp/discovery_fragment_lineage_20261212/
---

## 2026-12-12 · Does retaining measured ancestry resolve identical product support?

Records searches for parent-child, conditional-cleavage, fragment DAG, path sharing, lineage and neutral transition found [withheld-ion](2026-12-12_discovery_withheld-ion.md), [conditional-cleavage](2026-12-12_discovery_conditional-cleavage.md), [mass alternatives](2026-12-12_discovery_path-isotope.md) and the v26 tree bias. [Conserved subtree retrieval](../ideas/conserved-subtree-retrieval.md) also relies on shared structure. 40077's marginal alone achieved .73053/.51193 raw and .74727/.78430 supplied. Reversing direction cost .00049 on supplied, with 45 vs 44 first switches on equal supports. The prior shared-endpoint exchange kept moments across scans and did not require that the child fit inside the charged parent. [Fragment lineage](../ideas/fragment-lineage.md) asks which measured events can actually sit on the same path.

Use only signed TRAIN FIT 39845 physical products (paths 971f9dc664767c0bea35b77e91b8ba53fbfe617e365905ff03b6b1096c67368f) for the diagnostic. Sample owners with physical index divisible by 16, including all their alternative carrier projections. Compare the physical graph of each pair of nonempty same-composition offers with exactly equal K1, K2-chain and K2-ring peak membership. Count whether the directed measured peak edges differ, without labels or multiplicity. No holdout, no test assignment, no protected role. Paired support comparison measures room for discrimination and cannot value the learned ranking by itself.

For each same-scan pair retain strictly decreasing measured m/z, same carrier and retained isotope count, and containment of the child's exact atom mask in the parent. One additional cut must produce the child. For a K1 daughter its one boundary is new. For a K2 chain daughter one of its two boundaries must be inherited with unchanged direction. Limit H transfer to the new bond's valence, enforcing positive or zero lost H inventory. Ring channels and changes of carrier or isotope count are left to the independent ion model. Count support in all four K1 and K2 ancestry classes. Predict 0.1–0.5 K1 to K2 edges per chain assignment and >10% of tied supported offer pairs differing in binary edge membership across classes. I expect a substantial fraction to rely on K2 parents. Fit choice follows this read.

Projection cost from 39838. Four CPUs .024 CPU-h vs .012 authentication and physical labels, 1.9 GiB anonymous vs 1.4 GiB values and imports, 10–14 GiB RSS due to shared mappings. Start with the first block for real replay profile, stream per-owner masks with bounded work queues and retain aggregate statistics only. Unit fixtures .004 CPU-h vs .0015 imports and Numba, .8 GiB anonymous vs .5. Reader training and evaluation costs follow the census.
