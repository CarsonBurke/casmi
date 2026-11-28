---
idea: peaks-as-subproblems
title: Every spectrum is a library of sub-problems
status: open
since: 2026-11-09
pitch: every peak is a checkable sub-problem: which atoms form a fragment of formula F; supervision per example goes from one label to hundreds
topics: forward-model, architecture
---

# Every spectrum is a library of sub-problems

## Claim

**Every spectrum is a library of sub-problems**. A peak with formula F says "some connected piece of the
molecule has formula F (give or take hydrogens)". For a candidate that is checkable exactly. Train the
model to predict, per peak, which atoms form the fragment (targets from exact enumeration on the truth),
and give the judge the per-peak "no such piece exists in this candidate" evidence as input. Supervision
per example goes from one label to hundreds.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts

### 2026-11-12: notepad status tag (migrated)

The notepad marked it `[building: spectrum readout, Revision 4; per-peak library lookup, Revision 5]`. No result was recorded.

Failure locus: pending
