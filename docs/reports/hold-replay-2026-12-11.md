# Historical V35 held grades after the winner-tie correction

## Scope and preflight

The [37246 uniform grade](../experiments/2026-12-11_v35_hold.md) and [37336 hard-choice grade](../experiments/2026-12-11_v35_hold-hard.md) shared the V34 comparison implementation. The [37405 integration fixtures](../experiments/2026-12-11_v33_joint-forward-pairformer-factorial.md) concerned a different evaluator stamp. They do not establish compatibility with this correction. The [nested grade](../experiments/2026-12-11_v35_nested-grade.md) reads the teacher's issued predictions via a separate path.

Check public receipt headers and source bytes only. No outcome read, tape read or empirical regrade. Predict that the present V34 judge rejects both historical grading paths when their original headers are supplied. A valid synthetic teacher issue should still open through the nested comparison. A one-ULP switch in the teacher should be rejected even if maximum absolute drift stays within tolerance. Synthetic CPU fixtures and existing adjacent regressions via cpujob 2 CPUs, 3G, 32s, no GPU. Imports and small arrays floor ~.7 CPU-s and .18 GiB. Expected 2–7 CPU-s (<.002 CPU-h), .65 GiB RSS.

## What remains reproducible

The earlier reports remain available for inspection under their published digests. **Do not grade their sealed predictions again with the current comparison code.** The historical releases used the source with SHA-256 `ecf14fcabacc3260cef80d9a8367eaa8bbb7d2a57be725cc7358461109a5372a`. Commit `3352fb889` changed one comparison in [measure](../../scripts/v34/nomination_hold_judge.py). Current SHA-256 is `e0841d56219e3e8865d1aeb92cd53e1788faa644dc5c5411c8135a410751e04c`.

| Historical grade | Signed dependency | Current behavior on replay |
|---|---|---|
| [37097 V34](../experiments/2026-12-11_v34_nomination-hold.md) · `90ede042` | Historical judge SHA, issue `14ff3106`, audit `b67a3ab1` | Preserve as the comparison reference. Its header records the older implementation. |
| [37246 V35](../experiments/2026-12-11_v35_hold.md) · `a2ff922e` | Issue `7f73562f`, uniform controls `a89468ed`, V34 reference `90ede042` | [hold_judge.grade](../../scripts/v35/hold_judge.py) verifies the reference digest and rejects the comparison with `changed V34 judge` before reading the V34 prediction tape. |
| [37336 hard](../experiments/2026-12-11_v35_hold-hard.md) · `55dde38e` | [37333 issued header](../../data/tmp/v35_hold_hard_20261211/issued.json) · `f357dc5c` | [hold_hard.grade](../../scripts/v35/hold_hard.py) rejects the source map with `wrong prediction lineage` before reading the hard tape. Only the V34 judge differs among its ten pinned sources. |
| [37558 nested](../experiments/2026-12-11_v35_nested-grade.md) · `8475f2a3` | Issue `526efbb8`, teacher issue `7f73562f` | [compare_teacher](../../scripts/v35/nested_grade.py) reads the authenticated teacher issue directly. It requires matching teacher fit, grid, logits within tolerance and exact weak ordering. Neither historical grade is an input. |

The existing-output guards also prohibit replacing the published reports. The table describes what the dependency checks would do in an isolated replay with no grade output present. I checked the four signed issue or control header digests, the grade lineage fields preceding the result sections, and the source files. The grade digests above come from the linked records. This review did not load outcomes, score tapes or held examples, and makes no assertion of equality of historical and corrected numerical results.

With a true logit of −4, the ordered rival values 1 and the next representable binary64 number above 1 both round to 5 after subtracting the true logit. The old winner comparison would report a tie. Comparing raw logits selects the larger rival, affecting winner transitions, tie diagnostics and partner attribution. The computation of relative differences for RR and NLL did not change. No inference about the incidence of such inputs in earlier runs follows.

## Source-only authentication

One checkout of `aa65b041f` lacks the eventual hard predictor. A checkout of `df01f4978` already includes the winner correction. The following read-only check verifies the source combination actually bound to 37333. It uses only the published issue and control headers plus repository objects, never a grade or a prediction array. Run from the repository root.

```sh
.venv/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess

def check_header(path, sha):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(path)
    return json.loads(raw)

issue = check_header("data/tmp/v35_hold_hard_20261211/issued.json",
    "f357dc5c6410cdcef24239a1f44c28ca77b0b3af6289255287c28d29c35c1b17")
control = check_header("data/tmp/v35_hold_controls_20261211/receipt.json",
    "a89468edd1aba3c098e38358feccab5c002212e90c24c6388f89f35212d84f8f")
if issue["sources"]["hold.py"] != control["reader"]:
    raise ValueError("reader changed")
sources = {**issue["sources"], "hold_controls.py": control["script"]}
for name, digest in sources.items():
    version = "v34" if name.startswith("nomination_") else "v35"
    if name == "physical_correction_judge.py":
        version = "v33"
    rev = "df01f4978ea151a47cdea9b1c80888dd9f90435d"
    if name == "nomination_hold_judge.py":
        rev = "aa65b041f63262a58110fc6e74e979eb9ebcbe77"
    blob = subprocess.check_output(["git", "cat-file", "blob", f"{rev}:scripts/{version}/{name}"])
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(name)
print(len(sources), "source digests matched")
PY
```

Any independently authorized forensic replay must run from an isolated historical source tree matching those bytes, recheck all other frozen inputs, retain the original implementation checks and send output to a fresh location. Stop on any mismatch. Changing the SHA in a receipt, accepting both versions in one checker or calling a corrected implementation under the historical version would lose the meaning of the source binding. A new comparison with the corrected rule needs separate issuances, grades and explicit version labels.

## Synthetic verification

37566 passed 12 tests in .53s pytest with [historical receipt fixtures](../../tests/test_v35_held_history.py), [winner semantics](../../tests/test_v35_replay_stress.py) and [hard-choice controls](../../tests/test_v35_hold_hard.py). Both expected source mismatches failed closed. The nested teacher read accepted a valid synthetic issue and rejected a one-ULP order reversal as well as a changed score file. Queue sampling reported .01 GiB anonymous for the one-second job, too short for a reliable process peak. No production code, pins or archived files changed.

```sh
scripts/host/cpujob --threads 2 --mem 3G --name v35-held-history --time-limit 32s -- env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=2 .venv/bin/python -m pytest -q tests/test_v35_held_history.py tests/test_v35_replay_stress.py tests/test_v35_hold_hard.py
```
