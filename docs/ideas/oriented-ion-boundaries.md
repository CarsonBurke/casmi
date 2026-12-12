---
idea: oriented-ion-boundaries
title: Infer ion direction from mutually supporting cleavage boundaries
status: open
since: 2026-12-11
pitch: Recover where a group was attached by jointly explaining observed ions as compatible products of a particular oriented bond cleavage.
topics: forward-model, neural-ranker, training-recipe
---

# Infer ion direction from mutually supporting cleavage boundaries

## Claim

An attachment move can leave all one-cut formulas unchanged, even though it changes which charge-bearing boundary, second cut or complementary product is possible. Marginalize over retained sides, cuts and emission channels. For each directed cut, infer whether the other measured ions independently support the fragment retaining that side, explain its complement, or support an alternative path. Predict the direction of each observed difference under paired supervision. Learn the likelihood of these joint observations as a function of collision energy and charge, then discriminate nearby structures and direct proposed edits using a single query. This gives explicit evidence for the attachment location even on ions whose elemental formulas alone encode none.

## Attempts

### 2026-12-11: Measured exclusive directions and shared cleavage support

The [signed direction study](../experiments/2026-12-11_v33_ion-direction.md) retained three cut-depth groups and distinguished the retained side. Adding directed co-support between ions reduced conditional near log loss by .01803 but decreased single-query ranking by .03544 against the local alternative. Continuing both with whole-query supervision recovered .03448 near on the linked variant. Local direction plus query supervision gained .05077 over the prior teacher on 261 near pairs, 25 of 26.5 credited net directions outside the one-end subgroup. The 94 one-end pairs with equal one-cut supports remain near chance. These outcomes concern pooled counts and bond co-support under equal path allocation. Joint likelihood over alternative cleavage paths and charge retention is untested.

Failure locus: implementation

### 2026-12-11: Transfer at the incumbent decision

[Finalist replay](../experiments/2026-12-11_discovery_ion-transfer.md) corrected 5/12 errors but overturned 83/198 correct assignments. The same gain rate on experimental pairs can cost far more on survivors of strong selection. Learn the marginal evidence conditioned on what survived and which observations the first judge already used.

Failure locus: comparison

### 2026-12-11: Broaden the physical projection and test the reader

The [edit projection](../experiments/2026-12-11_v33_response-edit.md) distinguishes the candidate sides on 79.85% of 1.475M training peaks and 58.23% of 355,434 real finalist peaks. [Removing the edit inputs](../experiments/2026-12-11_v34_response.md) gave .83621 single accuracy on close measurements vs .81513 with them.

Failure locus: training-signal. Nonidentical descriptors do not guarantee acquisition-specific evidence. Common structural offsets competed with signed response.
