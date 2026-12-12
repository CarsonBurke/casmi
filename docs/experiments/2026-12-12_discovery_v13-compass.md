---
date: 2026-12-12
line: discovery
arm: v13-compass
status: completed
result: "41898 Compass H1 live8 exactly matched independent ordering across 4,166 native slots. 77/120 positions changed on 8/8 lists, zero firsts. All guards passed."
topics: catalogue-prior, kaggle-serving, neural-ranker
code: scripts/discovery/v13_compass*.py
scratch: data/tmp/discovery_v13_compass_20261212/
---

## 2026-12-12: v13-compass (discovery)

[41848](2026-12-12_discovery_origin-frontier.md) displaces 25 leaders. [Portfolio treatment](2026-12-12_discovery_portfolio-treatment.md) and [response](2026-12-12_discovery_portfolio-response.md) inspect exposed priors. The target 41885 recipe comes from `portfolio_treatment.replay`, receipt 6342920b98b1398dfa06d933bc74bc98a9cdb7efe0dbe9699a5894cea943e835. This deployment of the [native reader](../ideas/v13-portable-ion.md) retains the private [41750 guard](2026-12-12_discovery_v13-portable-guard.md), existing seven engines, Triad weights, private offline image and all input sources.

One representative per distinct native metric key, first 15. Form a single FP64 energy by adding .5 times member and not written to its original score, then .25 times the conditional weak update. Stable permutation of original scores, earlier aliases receive the same shift and nothing enters from below. No policy when the owner explicitly abstains, including missing physical support or flags. A valid zero update is distinguishable and can still receive the listing preference. This distinction matters when interpreting 41885, which assigned listing to all 11 complete rows with a zero update without checking for guard abstentions. No labels, additional model, outside data, or remote action.

Predict archived H1 eight owners and 4,166 slots retain original multiset, all eight eligible, more than ten positions displaced, 0–2 firsts changed. Check exact per-query order against an independent calculation over the original candidate rows. Exercise opposing origins of aliases, missing/invalid flags and abstentions on synthetic rows. Fixture costs <.001 CPU-h and .15 GiB RSS at Python+NumPy startup. Staging .001 CPU-h .15 GiB RSS against signed weight read and compressed source. Full 8q assisted diagnostic 4 CPUs 4 GiB host, 2 GiB device, priority 2 59 s, .009 CPU-h 13–40 GPU-s 3 GiB RSS, 2.1 anonymous and .2 reserved vs 41750 10.06 CPU-s and .14 reserved minimum with warm code + one reference permutation. No second GPU read. Hosted audit is a separate action.

### 2026-12-12: Joint inference and isolated replay

[release.json](../../data/tmp/discovery_v13_compass_20261212/release.json) 85bc3f071273510f8675daa9c01b73cd08b3e68692f212903dbbeef6cdc88d71.
Private script SHA 57dfca8a8f9dab78118b3f3177a5a7642213f316ee866f4ebf6fcde34bd52747,
98,521 bytes. Metadata differs from 41750 only in slug and title. Same seven input datasets,
model version, image and competition. New binding changes only the guarded acceptance mask
return, selection, joint policy and telemetry. The weak-only diagnostic reads the unmodified
anchors and applies no price replacement. The single simultaneous order exchanges the native
leader scores, then moves earlier aliases by their leader's shift. First-occurrence source
flags are Boolean and available at the hook. The live slate has 373 members, 3,393 other
unwritten candidates and 400 written candidates. Only members not written receive .5.

[41898 integration.json](../../data/tmp/discovery_v13_compass_20261212/integration.json)
b562559b3f80adf7c4794a90669867696e0084fc481c83cc6cb9247eadfc8872.
All 8 active. 69/120 listed, 8 mixed menus. Against original 77 positions differing across
8 lists, 0 firsts. Against weak-only 77 positions and 0 firsts. No changed tail or new keys.
An observer retained only the guard return in memory while the original merger and staged
policy ran. Independently joined native origins by qid and spelling to the frozen top 25.
Python stable sorting of these representatives reproduced all 120 assigned ranks and all
4,166 prices at 1e−12. Total 6.53 s merger, 5.546 s ion reader, 9.27 CPU-s, 2.65 GiB RSS,
1.74 anonymous, .141 GiB reserved on local 5090 with warmed dependencies. This is a code
and policy check on H1, with no claim about score transfer, T4, or omitted candidates.

Nine synthetic and validator tests passed (.19 s) on earlier aliases, writing vs membership,
joint cancellation, tie handling, no eligible prefixes, guard abstention, nullable or absent
origins, source pins, and count reconciliation. Independent review verified the staged
module and representative choice. [41900](2026-12-12_discovery_portfolio-treatment.md)
found 0/11 W1 zero-update owners changed truth rank under +.5, so suppressing any subset
leaves the measured exposed aggregate unchanged.

### 2026-12-12: Private verification interface

`.venv/bin/python -m scripts.kaggle.v13_compass_check --local` verified the offline bundle.
The CLI expects a metadata pull into `remote/` next to the release. Then `--source-only` and
`--status` verify the pulled source and latest private version identity. Once v1 is complete,
the separate hosted audit can use `scripts/host/cpujob --mem 5G --threads 4 --time-limit 168s --name compass-check -- .venv/bin/python -m scripts.kaggle.v13_compass_check --fetch`.
If output files are already present omit `--fetch`. It verifies the two device receipts, original
and Compass changed ranks, count of mixed origins, agreement of active policy with the ion guard,
all 10,000 metric keys, and published submission digest. Forecast when invoked .025 CPU-h
and 2 GiB RSS, 1.25 anonymous at 4 s imports plus cache lookups and exact spelling misses,
same as [the Triad audit](2026-12-12_kaggle_v13-triad.md). No external action in this experiment.
