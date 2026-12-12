---
idea: future-isolation
title: Learn which isomer will be reported next from dated isolation events
status: open
since: 2026-12-12
pitch: Forecast first reports and independent rediscoveries in successive historical catalogues to guide both molecular search and isomer choice.
---

# Learn which isomer will be reported next from dated isolation events

## Claim

A natural product paper names a small subset of the chemical possibilities that were available before its appearance. At successive historical cutoffs, predict the identity of each later reported structure conditional on formula and the earlier chemical record. Learn distinct rates of first report and independent rediscovery, with shared structure and family evidence. A PubChem-only isomer can become a reported natural product, an earlier natural product can recur in a different isolation, and a new structure can precede its own catalogue entry.

Learn where to search by propagating future discovery probability back through the partial structures that could produce each identity. Allocate a fixed search budget by the probability of finding at least one distinct new answer. Train the final identity choice over the union of old entries and proposed structures. Independent publications provide supervision even for chemical series without measured spectra. Conditioning the learned rates on spectral evidence should help when several structures explain the observed ions equally well.

## Attempts

### 2026-12-12: Audit historical report dates

[42064](../experiments/2026-12-12_discovery_isolation-dating.md) dated 27,056 of 91,377 LOTUS papers with calibrated DOI rules and explicit NPAtlas years. The retained 2020–24 period has 688 repeat keys against 2017 knowledge, only seven string intersections with FIT. 3,859–4,503 keys have possible first reports under pessimistic and optimistic handling of missing dates.

Failure locus: data. Coverage is highly dependent on source and year and the records cannot identify independent isolations. Restricted report forecasting remains testable.

### 2026-12-12: Calendar-corrected posterior rates

[42083, 42086–89](../experiments/2026-12-12_discovery_isolation-forecast.md) predicted later isomer reports from Gamma-Poisson repeat rates at two timescales. The mixture lost .01111/.01361/.00817 RR to static counts in successive windows and .00140 RR on W1. Search reached 97/264 distinct novel targets at 8/64 expansions against frozen counts 109/258.

Failure locus: objective. Recurrence of the seed itself is an indirect target for proposing a distinct derivative. Conditioning on its first observed identity also discards useful evidence of established frequency. Dated-to-dated v13 support was small even for a perfect rule.
