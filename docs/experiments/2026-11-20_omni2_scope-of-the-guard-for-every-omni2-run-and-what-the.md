---
date: 2026-11-20
line: omni2
arm: scope-of-the-guard-for-every-omni2-run-and-what-the
status: legacy
result: note: omni2 runs train under series-guard-v2 and answer only within that scope; kin2 admits 15,206 same-formula Zenodo scans so they cannot serve WFSR/Zenodo confirmation; omni-kin2 S1 sel +.028 over kin2 (SE .009, n 882)
topics: omni, eval-protocol, shortcut-leakage
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 21614 at b2b89c7b
---
### 2026-11-20 · omni2: scope of the guard for every omni2 run, and what the confirmation needs · note

**What these runs can be used for.**
- kin2, omni-kin2, omni-inv-kin2 and omni-p512 all train under `series-guard-v2` (`casmi.data.held_panels`):
  - guard v2;
  - the Enveda and NP processed-guard-v2 overlays;
  - the 51-key supplement;
  - no formula veto, by the lead's 2026-11-20 rule.
- Their reads are labelled **series-guard-v2 scope**. They answer questions inside that scope: omni against kin2,
  omni-inv against omni, and 128 against 512 peaks.
- They are not usable for the WFSR/Tübingen or Zenodo confirmation. An independent audit (d28921d2) found that
  kin2 admits 15,206 same-formula Zenodo scans. Under v2 that is by design, not a leak.

**The plan (the lead, 2026-11-20).** omni-p512 trains under v2, so the 128-vs-512 contrast shares omni-kin2's
scope. When bench publishes the wider guard on main, the winning omni recipe is retrained under it for the clean
stack, fusion and confirmation. The v2 checkpoints are not reused for those. The wider guard holds out, as well:
- WFSR/Tübingen by exact key;
- measured direct Morgan >= .70;
- physical copies;
- the formula veto, for Zenodo only.

**omni-kin2's final read** (series-guard-v2 scope): step 2822, full S1 read against kin2, sel +.028 (SE .009,
n 882, z 3.2). Its W1 and panel scores are queued (22394, 22396).

