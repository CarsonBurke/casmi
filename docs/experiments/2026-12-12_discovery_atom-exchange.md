---
date: 2026-12-12
line: discovery
arm: atom-exchange
status: completed
result: "41470 internal .77634, history .33868 prospective .59527. Opposite half costs .00051 [−.00418,.00521] vs .12102 [.10142,.14062] removing the entire update prospective."
topics: inverse, architecture, forward-model
code: scripts/discovery/atom_exchange.py
scratch: data/tmp/discovery_atom_exchange_20261212/
---

## 2026-12-12: atom-exchange (discovery)

Search atom-recurrence and atom-segment found [41445](2026-12-12_discovery_atom-recurrence.md) and [41434](2026-12-12_discovery_atom-segment.md). Test the combined design with controls distinguishing reliance on an ion's own feedback from effects across other peaks. Same 61,952 FIT training, 4,008 internal. Split the 128 positions even and odd during issuance, apply twice the aggregate of just the same half or just the opposite half to each ion. Match total expected message scale. The spectral encoder already mixes peaks, repeated identical measurements can occur across both halves, and opposite halves share graph priors. This tests the additional explicit feedback only.

Predict internal .78, historical .331 prospective .597 W1 member-only conditional .44. Added .25 −.002/+.008/−.003. Expect same half .018 ahead of opposite half prospective and opposite .021 ahead of removing updates. Require positive W1 and both raw panels for promotion. 64-step plus extreme widths profile ~13 GPU-s .004 CPU-h 2.9 GiB RSS vs ~6s loading 2 GiB anon, 4G 2 CPUs 15 GiB device 45s.

### 2026-12-12 · 41468

9.26s elapsed 9.79 CPU-s, 2.65 GiB RSS 2.01 anon, 10.29 device reserved, concurrent 17.30/20.66ms per step at widths 24/32. Full 11,616 updates expected 132 GPU-s alone or 249 overlapped .04–.07 CPU-h 2.8 GiB RSS vs ~30s dense, ~6s loading and 2 GiB anon. 4G 2 CPUs 14 GiB device 280s. Issuance 21 GPU-s .006 CPU-h 2.7 GiB RSS vs .5 GiB model plus tables 1.6 anon 4s setup, 4G host 8 GiB device 48s. Each read 4G 2 CPUs 42s ~.006 CPU-h 2.5 GiB RSS vs .95 anon.

### 2026-12-12 · 41470 and 41495/98

Fit c8fda730de153628a5e3be122a314224b8eb06263a4a66560eefcb16c2bfc3c3 145.46s 140.64 CPU-s 2.71 GiB RSS 2.01 anon 10.37 device reserved. e24 .77634, NLL 1.06063. [41495](../../data/tmp/discovery_atom_menu_20261212/exchange/grade.json) primary b51c1fce656ab6b0dc56951cfe671df75a4fa4e48a89aad1a42d0bd32ac7fa89, .33868 historical .59527 prospective .09338 W1 and .44397 member conditional. .25 addition −.00343 [−.01345,.00659], +.00614 [−.00159,.01386], −.00189 [−.00832,.00453]. No promotion.

[41498](../../data/tmp/discovery_atom_menu_20261212/exchange_controls/grade.json) controls 6f0577be8df4ddc6babedeeab5b3835aec5a87990655887ed55a0d9eebb3721f. 14s .96 GB anon. Removing the update costs .11324 [.08371,.14277], .12102 [.10142,.14062] and .03583 [.01997,.05168]. Using only messages from the opposite half costs .00042 [−.00595,.00679], .00051 [−.00418,.00521], .00021 [−.00591,.00634]. Same half costs +.00089/−.00081/−.00064. Either half recovers almost all the effect. Strong evidence that the peak's own explicit return message is unnecessary given the other half and shared encoding. This still permits repeated peaks, context already encoded before assignment and a largely site-dependent, peak-independent key transform.
