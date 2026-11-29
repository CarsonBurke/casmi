---
idea: charge-partition-iminium
title: Infer the connection between complementary charge-retaining fragments
status: open
since: 2026-11-28
pitch: use competing charge-retention channels at one graph partition to distinguish isomers and derive two connected pieces for open completion
topics: forward-model, np-chemistry, c3-absent-truth
---

# Infer the connection between complementary charge-retaining fragments

## Claim

Infer bonds from the exact compositions of products that retain different charge sites in separate fragmentation events. The joint spectrum constrains the two connected subgraphs and the connection between their reactive centers. Learn this over all ion chemistries and share it between a graph writer and a likelihood model. Protonated alpha cleavage at amines is one physically specified way to test whether an observed pair of ions carries connection information beyond ordinary peak coverage.

## Attempts

### 2026-11-28: exact iminium and complementary cation screen

The fully observed charge-partition rule found no native same-formula
loss rescue on W1, H1 or NP500 and no joint witness on 193 clean
V5 K48 z_np misses. The W1 joint coverage oracle was +.00395
weighted RR. The result bounds this path grammar on the available
observations. [Record](../experiments/2026-11-28_ideate-chem_iminium-partition.md)

Failure locus: inputs
