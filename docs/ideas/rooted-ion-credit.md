---
idea: rooted-ion-credit
title: Keep the molecular site of each structural prediction through writing and ordering
status: open
since: 2026-12-12
pitch: Bind each ion to a distribution over specific rooted subgraphs and attachment sites, then infer which graph best explains the scans and what to change when it does not.
---

# Keep the molecular site of each structural prediction through writing and ordering

## Claim

Keep atom identities and their incidence in every candidate feature throughout retrieval, inference and writing. Let each measured ion allocate credit over a latent set of connected explanations, including a background event. Tie the atom sets for complementary ions and chemically equivalent attachments across acquisitions. Let these relations update what each peak, bond and site means before emitting the next edit. A complete graph and a partially assembled graph should be two views of the same learned energy, with the partial graph integrating over unfilled sites. Reward assignments that explain the measurements and improve the final key posterior against competing complete structures. Marginalize equivalent drawings and enforce invariance to duplicating any record.

## Attempts

### 2026-12-12: Is the lost information in candidate identity or in the already priced evidence?

[38456 and 38474](../experiments/2026-12-12_discovery_structure-envelope.md) isolate a deficit in the two issued responses. No exact full-vector collisions affected the supplied-formula catalogue answers. On 845 exposed historical lists the best query-dependent internal coefficient cannot reach the archived Morgan-2 likelihood, which wins 110 cases impossible for those two components. These results do not test the site model. [Design and control](../reports/opt-structure-2026-12-12.md).

Failure locus: review

### 2026-12-12: Learn explanations at shared rooted sites on real competing graphs

[The conditional reader](../experiments/2026-12-12_discovery_rel-reader.md) allocates observations to sites through nested neighborhood codes, preserving a background event. Fixed-menu contrasts misalign the radius codes within the same candidate and the acquisition labels within the same spectrum bag. The retrieval projection remains frozen. This attempt tests the additional decision after retrieval.

Failure locus: pending

### 2026-12-12: Preserve the observed ion assignments before allocating evidence to sites

[38498 and 38507](../experiments/2026-12-12_discovery_rel-ions.md) retain 105,827 of 106,004 TRAIN receiver scans and .92094 of mean ion current in up to 96 intact measurement tuples. These distinguish two joint assignments lost to pooling. The projection keeps 9.76% of observed peaks, leaving weak evidence exposed to selection. This attempt covers the observation side only. The ranking test still needs actual site comparisons.

Failure locus: inputs

### 2026-12-12: Shared roots alter orders, with no demonstrated ion-specific gain

[38519](../experiments/2026-12-12_discovery_rel-pool.md) made the local site calculation 14.82× faster. [38570](../experiments/2026-12-12_discovery_rel-reader-grade.md) showed a .10732 held-family loss. [38590](../experiments/2026-12-12_discovery_rel-switch.md) measured a site effect even without the live ions. Local environment hashes alone do not encode physical fragment mass. [Collision evidence](../experiments/2026-12-12_discovery_rel-collision.md) and [larger graphs](../experiments/2026-12-12_discovery_rel-sites-wide.md) limit a representation-only explanation of the loss.

Failure locus: unexplained
