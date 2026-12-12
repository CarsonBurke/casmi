---
date: 2026-12-11
line: discovery
arm: system-incumbent
status: completed
result: "All 34,615 retained slots on 845 development queries matched both signed candidate axes. Both Direct control vectors preserved, with 19,687 generated drawings."
topics: eval-protocol, shortlist, shortcut-leakage
code: scripts/discovery/system_incumbent.py
---

## 2026-12-11 · Direct opinion in the combined development packet

[The slate prior](2026-12-11_v34_slate-prior.md) authenticates two Direct coefficient routes on identical retained candidates. [The choice experiment](2026-12-11_discovery_choice.md) separately binds the order in choice_observations.npz. Both store digests of the ordered candidate keys. Restore those strings from the candidate-only producer used by choice_observations. Require the full ordered UID digest and UID/key digest against those immutable receipts. Verify the retained slots align exactly to their original owner indices. Return only the seven requested immutable arrays. No new feature generation, score transformation, fit, grade, exposure data or outcome lookup. The separate judge owns comparisons.

Expect exact reproduction for 845 owners and 34,615 rows. Channel 0 search-only, 1 shared and 2 writer-only should give 21,125 / 3,105 / 10,385 rows. Respect generated status from the winning representative independently of its channel, predicting 19,687 generated. Preserve panel and library Direct scores including the one empty-writer fallback.

Fixtures via cpujob 2 GiB, one CPU, 23s. Floor one interpreter and synthetic projection ~.5 CPU-s and .12 GiB. Expect 1–5 CPU-s, .4 GiB RSS. Full binding under cpujob 3 GiB, two CPUs, 24s. Floor one signed candidate-only union and prior packet read, ~.7 CPU-s and .35 GiB including imports. Expect 1.1–4 CPU-s (.0011 CPU-h), .65–1.2 GiB RSS. Zero GPU. No new disk cache. Record measured costs and the resulting axis and control digests.

### 2026-12-11 · Blind packet check

37331 passed all six [fixtures](../../tests/test_discovery_system_incumbent.py) in .42 s pytest. The short job ended before cpujob could sample a representative peak. 37334 ran [system_incumbent.load()](../../scripts/discovery/system_incumbent.py) in 1.12 process CPU-s, .853 GiB RSS and .683 GiB peak anonymous under Scope. Source SHA256 6c7711bf34deef1c9b35de0ecdbcdb638370b3e79eb89549af399cf72969b79c. The observation producer, observation archive and retained UID/key order all verified against prior e1b477c9. Channel counts 21,125 / 3,105 / 10,385, including 8,032 / 1,270 / 10,385 generated. Direct scores are higher-is-better and unchanged. No outcomes or policy comparisons.

SHA256 fingerprints of the read-only output buffers in C order on this host follow.

| Array | Type and size | Digest |
| --- | --- | --- |
| uid | U12 × 845 | e167072bdf282fbc195240084973e150e8e88217d6ae5ca67953a840659110db |
| mk | U14 × 34,615 | 52f1019ce9b62746f1db3dd6a7f6681106e5246999039d0ef44294c173df1045 |
| start | int64 × 845 | 5a59128579a85b599b75bfdd119452fc8eac0f5c7e3a6addd15c3ce881607e8c |
| direct | float64 × 34,615 | 83230991631d71b0cdb182879ad6a608d83dfd19e0f3f424318d0fa2546be3a2 |
| direct_library | float64 × 34,615 | 37b3d4e2f186d7bdb63f64c60c25decd277dead24e1ac1671d8f60d7885a0c2b |
| generated | bool × 34,615 | 445a613ac3f2a499f1d22085ca801ee0db3c153bb53d491407fd3a2de7e6664f |
| channel | uint8 × 34,615 | 7f7e199a64129098af93aec7e8e83d8e0e628d468955204bb3aff528ab6585b4 |
