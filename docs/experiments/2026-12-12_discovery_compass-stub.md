---
date: 2026-12-12
line: discovery
arm: compass-stub
status: running
result: unknown
topics: kaggle-serving, release
code: scripts/kaggle/v13_compass_stub*.py
scratch: data/tmp/discovery_compass_stub_20261212/
---

## 2026-12-12: compass-stub (discovery)

Search stub kaggle, 41898, 41709 and 37902 found [the original v13 stub](2026-12-11_discovery_release-features.md), [Compass](2026-12-12_discovery_v13-compass.md), [ion port](2026-12-12_discovery_v13-portable-ion.md) and [historical refit](2026-12-11_kaggle_v13-ko-refit.md). Test a cheaper quota guard for [portable inference](../ideas/v13-portable-ion.md). Local-only new script. No remote calls, scoring, training, hidden queries or uploads. Preserve the complete Compass scoring dispatcher, mounted image, all declared sources, and exact final issue code. Wrap only the entry point. A scoring rerun always enters the original Compass main. Unknown modes and wrong visible hashes must fail closed. A non-rerun uses the previous authenticated manifest/CLI and device preflight, then runs the exact new plugin on small synthetic slates paired with real visible acquisitions. Publish the original one-answer-per-row visible stub only after plugin success. This checks mounted weights, metric deduplication, actual guarded inference and a no-op control. It does not replay the expensive search, engines or hidden distribution. No scoring fallback and no replacement of the existing private release.

Prediction. Two eligible mixed-source visible acquisition slates and one short control. At least one list changes with neither a tail nor membership change. All 400 sample rows retained in the visible stub. On the local 5090 expect 20–55 s integration after cold extraction, plus 7–18 s unpacking the 5.63 GB signed runtime and wheel files. Private base image gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461 absent on local Docker image inspection. Use isolated Python 3.12 with the mounted Torch/Triton site archive and scientific wheels loaded ahead of local packages. Record CPU, OS and accelerator scope without claiming hosted image or T4 parity.

Cost. Staging and pure fixtures .002 CPU-h 0 GPU, .25 GiB peak at .08 imports plus 100 kB script and metadata. Local extraction via CPU job, 2 CPUs 3 GiB 81s, .008 CPU-h 1 GiB RSS and .4 anonymous vs reading and hashing 5.63 GB with 16 MiB buffers, verifying wheels and unpacking archives. GPU fixture via priority 2 mlq and gpuscope 3 CPUs 4 GiB host, 2 GiB device 90s. Forecast .012 CPU-h 18–44 GPU-s, 2.9 RSS 1.9 anonymous and .25 GiB device vs 41898 9.27 CPU-s, .141 device, 1.74 anonymous plus cold Numba and Triton specializations from 41709. Full visible wrapper has a separate 300s ceiling for GCS-mounted runtime installation, GPU compilation and the 60s original metadata check.

### 2026-12-12 · Local split preflight and timing correction

[42117 stage](../../data/tmp/discovery_compass_stub_20261212/stage.json) extracted signed files in 33s, 7.42 CPU-s at .047 GiB anonymous and .057 process RSS. [42121 issue](../../data/tmp/discovery_compass_stub_20261212/test.json) checked all 632/315/2 v13, writer and runtime files under the incumbent preflight, 5 checkpoints and 22 flags, then applied 2/3, 1 short, 30 positions, 2 firsts, 60 distinct within-list slots retained. 35.86 s preflight and plugin excluding staging. 34.16 scope CPU-s 1.90 GiB anonymous .066 GiB VRAM reserved. Parent process RSS in this first harness excludes the model child. The non-rerun stub issued SHA 210bb8de. 42125 ten tests passed. Initial kernel 8baae99b preserves Compass source up to its entry point. Independent review found no scoring change, but the old nested 60s preflight timer could restore its 300s parent without deducting elapsed time.

Final revision uses the time remaining after the 60s inherited preflight instead of nested timers. Add model process usage. Verify entry-point selection, all temporary extraction and cleanup, the same 400-owner CSV digest and presence of just CSV and receipt by running the final generated file from the command line. This needs one uninterrupted invocation. 3 CPUs 4 GiB host / 2 GiB GPU, priority 2, 121s. .014 CPU-h and 43–90 GPU lease seconds with 2.1 GiB anonymous 3 RSS and .15 reserved vs 40–44 CPU-s and 69s local total for the two parts. The device idles during initial archive extraction, specifically to exercise script startup and both deadlines as issued. Retain the local fixture and signed receipts for inspection. No hosted involvement.

### 2026-12-12 · Offline receipt audit plan

Check the local integration stamp and reject drift in downloaded source, fixture, receipt, runtime or placeholders before using a future rehearsal as evidence. No network or predictions. Budget .002 CPU-h, .25 GiB peak for one pytest file, one thread 2 GiB 29s cap, no GPU. Minimum work is one receipt and a few hundred KiB of local source plus synthetic mutations.
