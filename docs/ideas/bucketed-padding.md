---
idea: bucketed-padding
title: Stop paying N^2 for padding
status: open
since: 2026-11-09
pitch: length buckets with one compiled graph each, so no molecule pays N^2 for padding
topics: speed
---

# Stop paying N^2 for padding

## Claim

**Stop paying N^2 for padding.** Buckets of 32 and 64 atoms: a 33-atom molecule costs 4x in pairs and 8x
in the triangle sum. Buckets at 16/24/32/40/48/64 with one compiled graph each.

Source: [notepad](../history/ideas-notepad-2026-11-23.md), verbatim.

## Attempts
