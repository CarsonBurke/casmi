---
date: 2026-12-12
line: discovery
arm: series-site
status: completed
result: "41949–52 self-excluded common site prior W1 +.003035 simultaneous [−.00286,+.00893], H1 −.00327, NP500 +.00100. All three listed-only points negative. Mixed .25 positive in all, inconclusive."
topics: generation, catalogue-prior, dev-panels, np-chemistry
code: scripts/discovery/series_site*.py
scratch: data/tmp/discovery_series_20261212/
---

## 2026-12-12: series-site (discovery)

[41938](2026-12-12_discovery_series-prior.md) predicted exact masked natural structures from their rooted substitution series, +.06219 uncensored, but ordinary controls −.003986. A records search for leave-one-drawing and H1/NP500 exclusion found no identical trial. Is the asymmetry explained by indexing only missing edges? Unlike predicted masked status, the number of other compounds sharing any rooted site of a drawing is available uniformly at serving.

Use the exact same 41912 permitted historical donor graph, scoring every slot as if its exact drawing were deleted. Exclude all contributions of matching full drawing identity on every core. Permit a single vote per distinct rooted cut even under symmetry. Primary feature log1p of the number of supported sites where inserted group is globally common, with 24 frozen from blindly measured marginal density. Check the 24/25 gap against removal of any one molecule. Controls include all groups, unique parent counts, source-restricted and listed-only placements, and standalone score. No use of self status as a feature. Unavailable or refused drawings receive zero support. No addresses or candidate identities from grade. Use only signed W1 845 with 238 global removals, exposed H1 and NP500 corrected literal axes as in 41475. H1 and NP500 results describe existing incumbent slates only. Signed 41912 graph always excludes the whole historical mask. Public COCONUT/LOTUS only, no FIT or role-specific donor molecules from the exposed panels added. No fresh or reserve use.

Predict +.0025 exact with fixed .75 log bonus across sources and a sign reversal on pooled historical listed controls. Require positive exact movement and nonnegative H1 and NP500 at identical coefficient to suggest use, retaining each panel's ordinary, sparse and listed-only results. Diagnostics .25 and 1.5, generic site counts, count distinct donor support, uncensored and source-limited. Preserve explicit mixed and listed-only baselines and simultaneous uncertainty.

Index CPUjob 2 threads 6 GiB 82s .011 CPU-h 2.8 GiB RSS 1.7 anonymous expected vs .003 CPU-h .9 GiB for signed incidence sorting, sparse known identities and column compression. Full projection CPUjob 4 threads 6 GiB 251s .139 CPU-h 2.7 GiB RSS 1.7 anonymous expected vs .060 CPU-h .9 GiB for ≤744k distinct drawings at measured 41912 rate, deduplicated sites, efficient sorted digest probes. Corrected grade CPUjob separately per panel 2 threads 6 GiB 93s .011 CPU-h 2.9 GiB RSS 1.7 anonymous expected vs .003 CPU-h .85 GiB for frozen slot replay, label attachment and owner-family bootstrap. No GPU.
### 2026-12-12 results

41943 [historical indexing](../../data/tmp/discovery_series_20261212/site.json) gap 4167 between frequencies of groups 24 and 25 vs 156 cuts maximum per donor. A single donor removal cannot change the common set. No missing full parent digest. 4.50 scope CPU-s, 1.83 GiB RSS .80 anonymous. 41947 [release](../../data/tmp/discovery_series_20261212/site_scores.json) computed each of 736555 unique literals once, 336.71 CPU-s 1.75 GiB RSS 1.27 anonymous. In W1/H1/NP500 order, 74827/20180/36541 positions with common site support, 5/2/5 refusals, 1108617/228433/441102 self incidences removed without revealing their count as an input. 41951 three fixtures passed including symmetric self-exclusion and assembly round trips, .67 GiB anonymous.

| Exposed | Mixed .75 and simultaneous 95% | Listed-only .75 | Mixed .25 | Mixed 1.5 | All groups .75 | Parent count .75 |
|---|---|---|---|---|---|---|
| [41949 exact W1](../../data/tmp/discovery_series_20261212/site_grade_w1.json) | +.003035 [−.00286,+.00893] | −.00104 | +.00066 | +.00262 | +.00084 | −.00978 |
| [41950 H1](../../data/tmp/discovery_series_20261212/site_grade_h1.json) | −.00327 [−.02042,+.01388] | −.00968 | +.00115 | −.02052 | +.00078 | −.00709 |
| [41952 NP500](../../data/tmp/discovery_series_20261212/site_grade_np500.json) | +.00100 [−.00826,+.01027] | −.00168 | +.00138 | −.01537 | −.00612 | −.03256 |

W1 ordinary +.00137 and masked NP +.03058. Primary H1 criterion failed. A weak positive sign on all mixed .25 arms remains exploratory. No promotion. Fractions from exposure-specific v13 slates, with historical public exclusions on all and no deployed alteration. Exact slot geometry represented by native graphs without isotope/stereo, matching drawing digests as in 39128. The sorted support index is digest-based, with a negligible but nonzero accidental collision risk.

Grade jobs W1/H1/NP500 respectively 3.96/3.98/9.39 scope CPU-s, 1.46/2.45/2.78 GiB RSS and .92/.93/1.37 anonymous.

### 2026-12-12 implementation notes

The signed assembly issuer for the earlier 41924 bank has a Ruff F821 finding in its blocking pool map. Its closure references a local deleted after all tasks complete. The signed source stays unchanged for receipt verification. 41924 and the independent 41960 replay verified every assembly required for the global arm. The staged runtime has no such closure.
