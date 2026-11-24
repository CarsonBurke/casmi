"""Experiment records (`casmi.records`): the split moves ABLATIONS.md's text verbatim, a branch's ABLATIONS.md changes
become records when it merges the cutover, and the repository's records stay well-formed (`check`)."""

import re
import subprocess

import pytest

from casmi import records

LOG = """# Ablations

Intro.

## Validation protocol

Protocol text.

### The headline

How it is read.

## Completed ablations

### Old study (2026-10-05)

<a id="record-old"></a>
Old result.

```bash
## not a heading inside a fence
```

~~~
```
## nor inside a tilde fence holding a backtick one
~~~

### Speed | memory (2026-10-06)

A title with a pipe.

## Queued

| ablation | jobs |

## Planned, in order

1. Next thing.

### Plan: a shared model (2026-10-03)

Plan text.

## 2026-11-20: omni-full, a readout (agent omni-full; scratch `x/`)

Journal intro.

### 2026-11-20 · omni-full: decision layer · results

Decision result.

Its table.

Its caveat.

### Notes without a date

#### Old study (2026-10-05)

Notes.

## Undated tail entry

Tail text.

## Undated tail entry

A repeated title.
"""

NOTES = """See [the study](../ABLATIONS.md#old-study-2026-10-05), [its record](../ABLATIONS.md#record-old),
[the protocol](../ABLATIONS.md#validation-protocol), [the queue](../ABLATIONS.md#queued),
[the repeat](../ABLATIONS.md#undated-tail-entry-1) and [a sub-heading](../ABLATIONS.md#old-study-2026-10-05-1).
"""
TYPO = "[A typo](../ABLATIONS.md#no-such-entry).\n"


def git(root, *args):
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    (root / "ABLATIONS.md").write_text(LOG)
    (root / "docs/validation.md").write_text("# Evaluation contract\n\nPrinciples.\n")
    (root / "docs/notes.md").write_text(NOTES)
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "t@example.com")
    git(root, "config", "user.name", "t")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "base")
    monkeypatch.setattr(records, "ROOT", root)
    return root


def cut(root):
    records.split("HEAD")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "cutover")


def test_the_split_moves_every_line_verbatim_and_keeps_the_queue_and_plan(repo):
    with open(repo / "docs/notes.md", "a") as f:
        f.write(TYPO)
    git(repo, "commit", "-qam", "a typo")
    cut(repo)
    recs = records.records()
    names = sorted(recs)
    committed = git(repo, "log", "-1", "--format=%cs", "HEAD~2").strip()
    # dated by their title, else by the commit that wrote their heading; the line by an agent tag, a line name
    # opening the title (stripped from the arm), else the parent entry's
    assert names == ["2026-10-03_legacy_plan-a-shared-model.md", "2026-10-05_legacy_old-study.md",
                     "2026-10-06_legacy_speed-memory.md",
                     "2026-11-20_omni-full_a-readout.md", "2026-11-20_omni-full_decision-layer-results.md",
                     f"{committed}_legacy_undated-tail-entry-2.md", f"{committed}_legacy_undated-tail-entry.md",
                     f"{committed}_omni-full_notes-without-a-date.md"]
    assert recs["2026-10-05_legacy_old-study.md"][1].startswith("### Old study (2026-10-05)\n\n<a id=\"record-old\"></a>\nOld result.\n\n```bash")
    assert recs["2026-11-20_omni-full_decision-layer-results.md"][0]["parent"].startswith("2026-11-20: omni-full")
    # every line of the old file is in exactly one place, rebuilt from what the split wrote: the records (each at
    # the line its header says it moved from), the sections ABLATIONS.md keeps, and the protocol docs/validation.md
    # took; only the preamble and the container headings are new
    log = (repo / "ABLATIONS.md").read_text()
    assert log.startswith(records.PREAMBLE) and "## Queued\n\n| ablation | jobs |" in log
    assert "## Planned, in order\n\n1. Next thing.\n" in log and "Plan text" not in log
    old = {e.key: e for e in records.split_log(LOG)}
    pieces = {int(f["moved_from"].split()[2]) - 1: body for f, body in recs.values()}
    pieces |= {old[e.key].start: e.text for e in records.split_log(log) if e.kind == "stay"}
    validation = (repo / "docs/validation.md").read_text()
    assert validation.startswith("# Evaluation contract\n\nPrinciples.\n\n" + records.VALIDATION_HEADING + "\n")
    protocol = old[(2, "Validation protocol", 1)]
    pieces[protocol.start] = protocol.lines[0] + validation.split(records.VALIDATION_HEADING + "\n", 1)[1]
    pieces |= {e.start: e.text for e in old.values() if e.kind in ("preamble", "container")}
    assert "".join(pieces[i] for i in sorted(pieces)) == LOG
    # links into moved anchors follow them; one to an anchor that never existed is left for check to report
    assert (repo / "docs/notes.md").read_text() == (
        NOTES.replace("../ABLATIONS.md#old-study-2026-10-05-1", f"experiments/{committed}_omni-full_notes-without-a-date.md")
        .replace("../ABLATIONS.md#old-study-2026-10-05", "experiments/2026-10-05_legacy_old-study.md")
        .replace("../ABLATIONS.md#record-old", "experiments/2026-10-05_legacy_old-study.md")
        .replace("../ABLATIONS.md#validation-protocol",
                 "validation.md#historical-validation-protocol-moved-from-ablationsmd-2026-11-21")
        .replace("../ABLATIONS.md#undated-tail-entry-1", f"experiments/{committed}_legacy_undated-tail-entry-2.md")
        + TYPO)
    assert records.problems(repo) == ["docs/notes.md links ABLATIONS.md#no-such-entry, which is no heading there: "
                                      "link the record"]


def test_a_branch_converts_its_hunks_into_records_and_merges_main(repo):
    git(repo, "checkout", "-qb", "npchem")
    text = (LOG.replace("Decision result.\n", "Decision result.\n\nA branch amendment.\n")
            .replace("| ablation | jobs |\n", "| ablation | jobs |\n| npchem arm | 22900 |\n")
            + "\n## 2026-11-21: npchem, an NP fine-tune\n\nIts result.\n")
    (repo / "ABLATIONS.md").write_text(text)
    git(repo, "commit", "-qam", "npchem work")
    git(repo, "checkout", "-q", "main")
    cut(repo)
    notes = repo / "docs/experiments/2026-11-20_omni-full_decision-layer-results.md"
    notes.write_text(notes.read_text() + "Main's later note.\n\n")
    git(repo, "commit", "-qam", "main appends")
    git(repo, "checkout", "-q", "npchem")
    assert records.convert("main") == 0
    merged = notes.read_text()
    assert "A branch amendment.\n" in merged and "Main's later note.\n" in merged and "<<<<<<<" not in merged
    new = repo / "docs/experiments/2026-11-21_npchem_an-np-fine-tune.md"
    assert records.parse(new.read_text()) == ({"date": "2026-11-21", "line": "npchem", "arm": "an-np-fine-tune",
                                               "status": "unknown", "result": "unknown"},
                                              "## 2026-11-21: npchem, an NP fine-tune\n\nIts result.\n")
    assert "| npchem arm | 22900 |" in (repo / "ABLATIONS.md").read_text()
    git(repo, "commit", "-qm", "merge main")
    assert records.problems(repo) == []


def test_both_sides_appending_to_one_record_is_a_conflict_left_for_the_line(repo):
    git(repo, "checkout", "-qb", "npchem")
    (repo / "ABLATIONS.md").write_text(LOG.replace("Its caveat.\n", "Its caveat.\n\nThe branch's note.\n"))
    git(repo, "commit", "-qam", "npchem note")
    git(repo, "checkout", "-q", "main")
    cut(repo)
    notes = repo / "docs/experiments/2026-11-20_omni-full_decision-layer-results.md"
    notes.write_text(notes.read_text().replace("Its caveat.\n", "Its caveat.\n\nMain's note.\n"))
    git(repo, "commit", "-qam", "main note")
    git(repo, "checkout", "-q", "npchem")
    assert records.convert("main") == 1
    merged = notes.read_text()
    assert records.parse(merged)[0]["line"] == "omni-full"
    assert "<<<<<<< branch\n" in merged and "The branch's note." in merged and "Main's note." in merged


def test_check_reports_a_stale_index_a_bad_header_a_log_entry_and_a_missing_citation(repo):
    cut(repo)
    path = repo / "docs/experiments/2026-10-05_legacy_old-study.md"
    path.write_text(path.read_text().replace("status: legacy", "status: done"))
    with open(repo / "ABLATIONS.md", "a") as f:
        f.write("\n## 2026-11-22: a new entry here\n\nsee docs/experiments/2026-11-22_x_missing.md\n")
    found = records.problems(repo)
    assert any("status 'done'" in p for p in found) and any("README.md is stale" in p for p in found)
    assert any("'## 2026-11-22: a new entry here' is an experiment" in p for p in found)
    assert any("cites docs/experiments/2026-11-22_x_missing.md" in p for p in found)
    records.index()
    assert not any("stale" in p for p in records.problems(repo))


def test_the_repository_records_are_well_formed():
    if not records.at(records.INDEX).exists():
        pytest.skip("before the cutover")
    assert records.problems() == []


def branch_then_cut(repo, edit, main_edit=None):
    """A branch `npchem` forked before the cutover with `edit` applied to its ABLATIONS.md, then the cutover on main
    (and `main_edit` to main's records after it); left on the branch."""
    git(repo, "checkout", "-qb", "npchem")
    (repo / "ABLATIONS.md").write_text(edit((repo / "ABLATIONS.md").read_text()))
    git(repo, "commit", "-qam", "npchem work")
    git(repo, "checkout", "-q", "main")
    cut(repo)
    if main_edit:
        main_edit(repo / "docs/experiments")
        git(repo, "commit", "-qam", "main after the cutover")
    git(repo, "checkout", "-q", "npchem")


def converted(repo, rc=0):
    assert records.convert("main") == rc
    return sorted(p.name for p in (repo / "docs/experiments").glob("20*.md"))


def test_an_entry_the_branch_has_from_main_is_not_a_new_record(repo):
    git(repo, "checkout", "-qb", "npchem")
    git(repo, "checkout", "-q", "main")
    (repo / "ABLATIONS.md").write_text(LOG + "\n## 2026-11-19: side, a shared entry\n\nShared.\n")
    git(repo, "commit", "-qam", "main's entry")
    git(repo, "checkout", "-q", "npchem")
    git(repo, "cherry-pick", "-x", "main")  # the branch has main's entry; its merge base with main does not
    git(repo, "checkout", "-q", "main")
    cut(repo)
    git(repo, "checkout", "-q", "npchem")
    names = converted(repo)
    assert sum("shared-entry" in n for n in names) == 1, names


def test_an_amendment_to_an_entry_whose_title_holds_a_pipe_lands_in_its_record(repo):
    branch_then_cut(repo, lambda t: t.replace("A title with a pipe.\n", "A title with a pipe.\n\nAmended.\n"))
    names = converted(repo)
    assert "Amended." in (repo / "docs/experiments/2026-10-06_legacy_speed-memory.md").read_text()
    assert not any(n.startswith("2026-10-06_npchem") for n in names)


def test_appending_an_entry_after_the_last_does_not_conflict_with_main_appending_to_it(repo):
    tail = lambda d: next(d.glob("*_legacy_undated-tail-entry-2.md"))  # noqa: E731
    branch_then_cut(repo, lambda t: t + "\n## 2026-11-21: npchem, after the tail\n\nNew.\n",
                    lambda d: tail(d).write_text(tail(d).read_text() + "Main's addendum.\n"))
    converted(repo)
    assert "Main's addendum." in tail(repo / "docs/experiments").read_text()


@pytest.mark.parametrize(("gone", "until", "record"), [
    ("### Old study", "### Speed | memory", "2026-10-05_legacy_old-study.md"),
    ("### Speed | memory", "## Queued", "2026-10-06_legacy_speed-memory.md"),  # short: alike only in blank lines
])
def test_a_deletion_beside_an_addition_is_not_a_retitle(repo, gone, until, record):
    def swap(text):
        entry = text[text.index(gone):text.index(until)]
        return text.replace(entry, "### Unrelated work (2026-11-21)\n\nNothing like it.\n\n")

    branch_then_cut(repo, swap)
    old = git(repo, "show", f"main:docs/experiments/{record}")
    names = converted(repo)
    assert (repo / "docs/experiments" / record).read_text() == old
    assert "2026-11-21_npchem_unrelated-work.md" in names


def test_an_entry_the_branch_moved_is_still_its_record(repo):
    def reorder(text):
        old = text[text.index("### Old study"):text.index("### Speed | memory")]
        speed = text[text.index("### Speed | memory"):text.index("## Queued")]
        return text.replace(old + speed, "### Mine (2026-11-21)\n\nMine.\n\n" + speed
                            + "### Mine too (2026-11-21)\n\nAlso mine.\n\n" + old)

    branch_then_cut(repo, reorder)
    before = set(git(repo, "ls-tree", "-r", "--name-only", "main", "docs/experiments").split())
    names = converted(repo)
    assert {n for n in names if f"docs/experiments/{n}" not in before} == {"2026-11-21_npchem_mine.md",
                                                                           "2026-11-21_npchem_mine-too.md"}


def test_a_title_reused_elsewhere_is_a_new_entry_not_a_move(repo):
    notes = "### Notes without a date\n\n#### Old study (2026-10-05)\n\nNotes.\n\n"
    branch_then_cut(repo, lambda t: t.replace(notes, "") + "\n## 2026-11-21: npchem, another readout\n\nIntro.\n\n"
                    "### Notes without a date\n\nIts own notes, unlike the others.\n")
    record = next(n for n in git(repo, "ls-tree", "-r", "--name-only", "main").split()
                  if n.endswith("_omni-full_notes-without-a-date.md"))
    old = git(repo, "show", f"main:{record}")
    names = converted(repo)
    assert (repo / record).read_text() == old
    assert any("Its own notes" in (repo / "docs/experiments" / n).read_text() for n in names if "_npchem_" in n)


def test_links_in_files_the_branch_brings_follow_the_entries_to_their_records(repo):
    plan = ("[old](../ABLATIONS.md#old-study-2026-10-05), [mine](../ABLATIONS.md#2026-11-21-npchem-new-entry), "
            "[queue](../ABLATIONS.md#queued)\n")
    git(repo, "checkout", "-qb", "npchem")
    (repo / "docs/plan.md").write_text(plan)
    (repo / "ABLATIONS.md").write_text(LOG + "\n## 2026-11-21: npchem, new entry\n\nNew.\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "npchem plan")
    git(repo, "checkout", "-q", "main")
    cut(repo)
    git(repo, "checkout", "-q", "npchem")
    converted(repo)
    assert (repo / "docs/plan.md").read_text() == (
        "[old](experiments/2026-10-05_legacy_old-study.md), [mine](experiments/2026-11-21_npchem_new-entry.md), "
        "[queue](../ABLATIONS.md#queued)\n")
    git(repo, "commit", "-qm", "merge main")
    assert records.problems(repo) == []


def test_a_merge_that_does_not_start_changes_nothing(repo):
    branch_then_cut(repo, lambda t: t + "\n## 2026-11-21: npchem, new\n\nNew.\n")
    git(repo, "checkout", "-q", "main~1")  # before the cutover, MOVED.md is untracked here and in the merge's way
    git(repo, "checkout", "-q", "npchem")
    (repo / "docs/experiments").mkdir(exist_ok=True)
    (repo / "docs/experiments/MOVED.md").write_text("in the way\n")
    log = (repo / "ABLATIONS.md").read_text()
    with pytest.raises(SystemExit, match="did not start"):
        records.convert("main")
    assert (repo / "ABLATIONS.md").read_text() == log and not git(repo, "diff", "--cached", "--name-only")


def test_a_preamble_edit_is_reported_and_a_header_field_main_added_survives(repo, capsys):
    name = "2026-11-20_omni-full_decision-layer-results.md"
    def main_edit(d):
        (d / name).write_text((d / name).read_text().replace("result: unknown\n", "result: unknown\njobs: 22900\n"))
    branch_then_cut(repo, lambda t: t.replace("Intro.\n", "Intro, amended.\n").replace("Its caveat.\n",
                                                                                       "Its caveat, amended.\n"),
                    main_edit)
    converted(repo, rc=1)
    fields, body = records.parse((repo / "docs/experiments" / name).read_text())
    assert fields["jobs"] == "22900" and "Its caveat, amended." in body
    command = re.search(r"`(git diff [^`]+)`", capsys.readouterr().out)[1]  # the way it says to see the change
    assert "+Intro, amended." in git(repo, *command.split()[1:])


def test_past_the_cutover_a_conflicted_record_is_left_unmerged_and_check_names_it(repo):
    cut(repo)
    name = "docs/experiments/2026-10-05_legacy_old-study.md"
    git(repo, "checkout", "-qb", "npchem")
    path = repo / name
    path.write_text(path.read_text().replace("result: unknown", "result: the branch's"))
    git(repo, "commit", "-qam", "branch result")
    git(repo, "checkout", "-q", "main")
    path.write_text(path.read_text().replace("result: unknown", "result: main's"))
    git(repo, "commit", "-qam", "main result")
    git(repo, "checkout", "-q", "npchem")
    assert records.convert("main") == 1
    assert name in git(repo, "diff", "--name-only", "--diff-filter=U").split()
    assert any(name.split("/")[-1] in p and "merge conflict" in p for p in records.problems(repo))


def test_past_the_cutover_an_edit_to_the_kept_preamble_merges(repo):
    cut(repo)
    git(repo, "checkout", "-qb", "npchem")
    log = repo / "ABLATIONS.md"
    log.write_text(log.read_text().replace("This file\nkeeps what", "This file\nstill keeps what"))
    git(repo, "commit", "-qam", "branch preamble")
    git(repo, "checkout", "-q", "main")
    log.write_text(log.read_text().replace("| ablation | jobs |\n", "| ablation | jobs |\n| main's arm | 7 |\n"))
    git(repo, "commit", "-qam", "main queues")
    git(repo, "checkout", "-q", "npchem")
    git(repo, "merge", "-q", "main")  # main is in the branch now: convert merges nothing
    converted(repo)
    text = log.read_text()
    assert "This file\nstill keeps what" in text and "| main's arm | 7 |" in text


def test_check_flags_an_entry_left_in_the_kept_log(repo):
    cut(repo)
    with open(repo / "ABLATIONS.md", "a") as f:
        f.write("\n### 2026-11-22 · npchem: under the plan\n\nText.\n")
    assert any("'### 2026-11-22 · npchem: under the plan' is an experiment" in p for p in records.problems(repo))


def merge_resolving(repo, branch_text):
    """Merge main into the checked-out branch, taking `branch_text` as ABLATIONS.md where the tails conflict."""
    subprocess.run(["git", "merge", "-q", "main"], cwd=repo, capture_output=True)
    (repo / "ABLATIONS.md").write_text(branch_text)
    git(repo, "add", "ABLATIONS.md")
    git(repo, "commit", "-qm", "merge main")


ARM = "\n## 2026-11-21: npchem, an arm\n\nArm result.\n"


def test_an_addendum_written_under_another_lines_entry_goes_to_the_lines_own(repo):
    # every line appends to the tail: after a merge of main, the branch's next addendum follows main's entry
    git(repo, "branch", "ranker")
    git(repo, "checkout", "-qb", "npchem")
    (repo / "ABLATIONS.md").write_text(LOG + ARM)
    git(repo, "commit", "-qam", "npchem's arm")
    git(repo, "checkout", "-q", "main")
    ranker = "\n### 2026-11-21 · ranker: a read\n\nRanker text.\n"
    (repo / "ABLATIONS.md").write_text(LOG + ranker)
    git(repo, "commit", "-qam", "ranker's read")
    git(repo, "checkout", "-q", "npchem")
    merge_resolving(repo, LOG + ARM + ranker)
    (repo / "ABLATIONS.md").write_text(LOG + ARM + ranker + "\nAddendum: the arm's second read.\n")
    git(repo, "commit", "-qam", "npchem's addendum")
    git(repo, "checkout", "-q", "main")
    cut(repo)
    read = git(repo, "show", "main:docs/experiments/2026-11-21_ranker_a-read.md")
    git(repo, "checkout", "-q", "npchem")
    converted(repo)
    arm = (repo / "docs/experiments/2026-11-21_npchem_an-arm.md").read_text()
    assert "Arm result.\n" in arm and "Addendum: the arm's second read.\n" in arm
    assert (repo / "docs/experiments/2026-11-21_ranker_a-read.md").read_text() == read


def test_mains_addendum_a_merge_put_after_the_branchs_heading_stays_in_mains_record(repo):
    git(repo, "checkout", "-qb", "npchem")
    (repo / "ABLATIONS.md").write_text(LOG + ARM)
    git(repo, "commit", "-qam", "npchem's arm")
    git(repo, "checkout", "-q", "main")
    decision = "\nThe lead's decision on the tail entry.\n"
    (repo / "ABLATIONS.md").write_text(LOG + decision)
    git(repo, "commit", "-qam", "the lead's decision")
    git(repo, "checkout", "-q", "npchem")
    merge_resolving(repo, LOG + ARM + decision)
    git(repo, "checkout", "-q", "main")
    cut(repo)
    tail = next(n for n in git(repo, "ls-tree", "--name-only", "main:docs/experiments").split()
                if n.endswith("_legacy_undated-tail-entry-2.md"))
    kept = git(repo, "show", f"main:docs/experiments/{tail}")
    git(repo, "checkout", "-q", "npchem")
    converted(repo)
    assert (repo / "docs/experiments" / tail).read_text() == kept and "The lead's decision" in kept
    assert "The lead's decision" not in (repo / "docs/experiments/2026-11-21_npchem_an-arm.md").read_text()


def test_a_sub_entry_naming_another_line_is_that_lines():
    lines = {"omni-full", "omni-scale", "ranker", "one"}
    text = ("## 2026-11-20: omni-scale, is omni under-trained? (agent omni-scale)\n\nIntro.\n\n"
            "## 2026-11-20: omni-full, a readout (agent omni-full)\n\nIntro.\n\n"
            "### 2026-11-21 · omni-full: its own result\n\nx\n\n"
            "### 2026-11-21 · omni-scale m1 diagnosis: rival composition\n\nx\n\n"
            "### 2026-11-21 · ranker: a read\n\nx\n\n"
            "### Notes without a line\n\nx\n")
    entries = records.split_log(text)
    records.reparent(entries, lines)
    parents = {e.title: e.parent for e in entries if e.level == 3}
    assert parents == {"2026-11-21 · omni-full: its own result": "2026-11-20: omni-full, a readout (agent omni-full)",
                       "2026-11-21 · omni-scale m1 diagnosis: rival composition":
                           "2026-11-20: omni-scale, is omni under-trained? (agent omni-scale)",
                       "2026-11-21 · ranker: a read": None,
                       "Notes without a line": "2026-11-20: omni-full, a readout (agent omni-full)"}
    # a line name opens a title before a colon in any case, before a space only as its branch spells it
    assert [records.named_line(t, lines) for t in ("Omni-full: x", "omni-scale step 0: x", "One model (v5)",
                                                   "2026-11-19: one writer w0, x", "Ranker results")] == \
        ["omni-full", "omni-scale", None, "one", None]


def holding(repo, needle):
    return sorted(p.name for p in (repo / "docs/experiments").glob("20*.md") if needle in p.read_text())


OMNI_FULL = "2026-11-20_omni-full_decision-layer-results.md"


@pytest.mark.parametrize(("old", "new"), [
    ("Its caveat.\n", "Its caveat.\n\nnpchem's cross-line note.\n"),  # an insertion
    ("Decision result.\n", "Decision result (npchem's correction).\n"),  # an edit
])
def test_a_branch_writing_inside_another_lines_entry_meant_it_there(repo, old, new):
    git(repo, "branch", "omni-full")
    branch_then_cut(repo, lambda t: t.replace(old, new))
    converted(repo)
    assert holding(repo, new) == [OMNI_FULL]
    if old not in new:
        assert holding(repo, old) == []


def test_another_lines_commits_the_branch_holds_stay_in_that_lines_entry(repo):
    """A line branched from another holds its commits: their text is the other line's, even at the tail (servefast
    holds kaggle's, whose headings main has and whose later text it does not)."""
    later = "\n## 2026-11-21: omni-full, a later read\n\nIts first result.\n"
    git(repo, "checkout", "-qb", "omni-full")
    (repo / "ABLATIONS.md").write_text(LOG + later)
    git(repo, "commit", "-qam", "omni-full's read")
    git(repo, "checkout", "-q", "main")
    git(repo, "merge", "-q", "--ff-only", "omni-full")
    git(repo, "checkout", "-q", "omni-full")
    (repo / "ABLATIONS.md").write_text(LOG + later + "\nomni-full's later note.\n")
    git(repo, "commit", "-qam", "omni-full's note")
    git(repo, "checkout", "-qb", "npchem")
    (repo / "ABLATIONS.md").write_text(LOG + later + "\nomni-full's later note.\n" + ARM)
    git(repo, "commit", "-qam", "npchem's arm")
    git(repo, "checkout", "-q", "main")
    cut(repo)
    git(repo, "checkout", "-q", "npchem")
    converted(repo)
    assert holding(repo, "omni-full's later note.") == holding(repo, "Its first result.") == \
        ["2026-11-21_omni-full_a-later-read.md"]


def test_a_heading_the_line_later_put_over_its_own_text_keeps_it(repo):
    git(repo, "checkout", "-qb", "npchem")
    (repo / "ABLATIONS.md").write_text(LOG + ARM + "\nA second finding.\n")
    git(repo, "commit", "-qam", "npchem's arm")
    (repo / "ABLATIONS.md").write_text(LOG + ARM + "\n### 2026-11-21 · npchem: the second finding\n\nA second finding.\n")
    git(repo, "commit", "-qam", "npchem gives the finding its own entry")
    git(repo, "checkout", "-q", "main")
    cut(repo)
    git(repo, "checkout", "-q", "npchem")
    converted(repo)
    assert holding(repo, "A second finding.") == ["2026-11-21_npchem_the-second-finding.md"]


def test_an_addendum_follows_its_entry_through_a_retitle(repo):
    git(repo, "branch", "ranker")
    git(repo, "checkout", "-qb", "npchem")
    (repo / "ABLATIONS.md").write_text(LOG + ARM)
    git(repo, "commit", "-qam", "npchem's arm")
    git(repo, "checkout", "-q", "main")
    ranker = "\n### 2026-11-21 · ranker: a read\n\nRanker text.\n"
    (repo / "ABLATIONS.md").write_text(LOG + ranker)
    git(repo, "commit", "-qam", "ranker's read")
    git(repo, "checkout", "-q", "npchem")
    merge_resolving(repo, LOG + ARM + ranker)
    addendum = "\nAddendum: the arm's second read.\n"
    (repo / "ABLATIONS.md").write_text(LOG + ARM + ranker + addendum)
    git(repo, "commit", "-qam", "npchem's addendum")
    (repo / "ABLATIONS.md").write_text(LOG + ARM.replace("an arm", "an arm (closed)") + ranker + addendum)
    git(repo, "commit", "-qam", "npchem closes its arm")
    git(repo, "checkout", "-q", "main")
    cut(repo)
    git(repo, "checkout", "-q", "npchem")
    converted(repo)
    closed = holding(repo, "## 2026-11-21: npchem, an arm (closed)\n")
    assert len(closed) == 1 and holding(repo, "Addendum: the arm's second read.") == closed


def test_a_title_both_sides_wrote_keeps_each_sides_text(repo):
    git(repo, "checkout", "-qb", "npchem")
    ours, theirs = "\n## Notes\n\nnpchem note.\n", "\n## Notes\n\nmain note.\n"
    (repo / "ABLATIONS.md").write_text(LOG + ours)
    git(repo, "commit", "-qam", "npchem notes")
    git(repo, "checkout", "-q", "main")
    (repo / "ABLATIONS.md").write_text(LOG + theirs)
    git(repo, "commit", "-qam", "main notes")
    git(repo, "checkout", "-q", "npchem")
    merge_resolving(repo, LOG + theirs + ours)  # the resolution puts main's first: occurrence 1 is now main's
    git(repo, "checkout", "-q", "main")
    cut(repo)
    mains = {p.name: p.read_text() for p in (repo / "docs/experiments").glob("20*.md")}
    git(repo, "checkout", "-q", "npchem")
    records.convert("main")
    assert {n: (repo / "docs/experiments" / n).read_text() for n in mains} == mains


def test_rehome_of_a_file_opening_with_a_section_keeps_every_line_once(tmp_path, monkeypatch):
    root = tmp_path / "r"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "t@example.com")
    git(root, "config", "user.name", "t")
    monkeypatch.setattr(records, "ROOT", root)
    text = "## 2026-11-20: a, x\n\nA.\n"
    (root / "ABLATIONS.md").write_text(text)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "a")
    (root / "ABLATIONS.md").write_text(text + "\nmore\n")
    git(root, "commit", "-qam", "b")
    assert records.rehome(git(root, "rev-parse", "HEAD~").strip(), records.split_log(text), "a", set())[0] == \
        text + "\nmore\n"


def test_an_archived_line_is_named_only_as_its_branch_spells_it_before_a_colon():
    lines = {"one": True, "make-fast": True, "ranker": False}
    assert [records.named_line(t, lines) for t in ("2026-10-19: one cast-preserving policy", "Make-fast: x",
                                                   "2026-10-19 · make-fast: x", "Ranker: x", "one: x")] == \
        [None, None, "make-fast", "ranker", "one"]


RANKER = "\n### 2026-11-21 · ranker: a read\n\nRanker text.\n"
REC_ARM = "2026-11-21_npchem_an-arm.md"
REC_RANKER = "2026-11-21_ranker_a-read.md"


def arm_then_main(repo, main_tail=RANKER, resolution=None):
    """npchem appends ARM; main appends `main_tail`; npchem merges main (ARM first)."""
    git(repo, "branch", "ranker")
    git(repo, "checkout", "-qb", "npchem")
    (repo / "ABLATIONS.md").write_text(LOG + ARM)
    git(repo, "commit", "-qam", "npchem's arm")
    git(repo, "checkout", "-q", "main")
    (repo / "ABLATIONS.md").write_text(LOG + main_tail)
    git(repo, "commit", "-qam", "main's tail")
    git(repo, "checkout", "-q", "npchem")
    merge_resolving(repo, resolution if resolution is not None else LOG + ARM + main_tail)


def commit(repo, text, msg):
    (repo / "ABLATIONS.md").write_text(text)
    git(repo, "commit", "-qam", msg)


def finish(repo):
    git(repo, "checkout", "-q", "main")
    cut(repo)
    git(repo, "checkout", "-q", "npchem")
    rc = records.convert("main")
    print("rc", rc)


# A ref of another name holding the line's commits (a backup, a sub-branch merged back, a merge branch)
def test_a_backup_ref_of_the_lines_commits_leaves_them_the_lines(repo):
    arm_then_main(repo)
    commit(repo, LOG + ARM + RANKER + "\nAddendum: the arm's second read.\n", "npchem's addendum")
    git(repo, "branch", "npchem-merge")  # cf. servefast-merge, gpu-threads, admission-c
    finish(repo)
    assert holding(repo, "Addendum: the arm's second read.") == [REC_ARM]


# an edit of the last line of the file in the commit that appends
def test_an_edit_of_the_files_last_line_in_an_appending_commit_stays_where_it_was(repo):
    arm_then_main(repo)
    commit(repo, LOG + ARM + RANKER.replace("Ranker text.", "Ranker text (npchem's correction).")
           + "\nAddendum: the arm's second read.\n", "npchem corrects ranker and adds its addendum")
    finish(repo)
    assert holding(repo, "Addendum: the arm's second read.") == [REC_ARM]
    assert holding(repo, "Ranker text (npchem's correction).") == [REC_RANKER]


# a file without a trailing newline: the append rewrites main's last line
def test_mains_last_line_without_a_newline_stays_mains(repo):
    tail = RANKER.rstrip("\n")
    arm_then_main(repo, main_tail=tail)
    commit(repo, LOG + ARM + tail + "\n\nAddendum: the arm's second read.\n", "npchem's addendum")
    finish(repo)
    assert holding(repo, "Addendum: the arm's second read.") == [REC_ARM]
    assert holding(repo, "Ranker text.") == [REC_RANKER]


# the line later edits its own addendum (a typo): the edited line is no tail append
def test_an_addendum_the_line_later_corrected_moves_whole(repo):
    arm_then_main(repo)
    add = "\nAddendum: the arm's second read.\nIts second line.\n"
    commit(repo, LOG + ARM + RANKER + add, "npchem's addendum")
    commit(repo, LOG + ARM + RANKER + add.replace("second read", "second reading"), "npchem fixes a typo")
    finish(repo)
    assert holding(repo, "Its second line.") == holding(repo, "Addendum: the arm's second reading.") == [REC_ARM]


# the line later inserts a line into its own addendum
def test_a_line_inserted_into_the_lines_own_addendum_moves_with_it(repo):
    arm_then_main(repo)
    add = "\nAddendum: the arm's second read.\n\nIts last line.\n"
    commit(repo, LOG + ARM + RANKER + add, "npchem's addendum")
    commit(repo, LOG + ARM + RANKER + add.replace("\nIts last", "\nAn inserted line.\n\nIts last"), "insert")
    finish(repo)
    assert holding(repo, "An inserted line.") == holding(repo, "Its last line.") == [REC_ARM]


# main's entry naming no line: the addendum after it is never "foreign", so it stays
def test_an_addendum_after_mains_unnamed_entry_goes_to_the_lines_own(repo):
    lead = "\n## 2026-11-21: Lead's queue decision\n\nThe lead's text.\n"
    arm_then_main(repo, main_tail=lead)
    commit(repo, LOG + ARM + lead + "\nAddendum: the arm's second read.\n", "npchem's addendum")
    finish(repo)
    assert holding(repo, "Addendum: the arm's second read.") == [REC_ARM]


# the walk-up stops at main's unnamed entry above the foreign one
def test_the_walk_up_passes_mains_unnamed_entry(repo):
    lead = "\n## 2026-11-21: Lead's queue decision\n\nThe lead's text.\n"
    arm_then_main(repo, main_tail=lead + RANKER)
    commit(repo, LOG + ARM + lead + RANKER + "\nAddendum: the arm's second read.\n", "npchem's addendum")
    finish(repo)
    assert holding(repo, "Addendum: the arm's second read.") == [REC_ARM]


# a trailing blank line: where does the diff put the append?
def test_append_after_a_trailing_blank_line(repo):
    tail = RANKER + "\n"
    arm_then_main(repo, main_tail=tail)
    commit(repo, LOG + ARM + tail + "Addendum: the arm's second read.\n\n", "npchem's addendum")
    finish(repo)
    assert holding(repo, "Addendum: the arm's second read.") == [REC_ARM]


# a "---" separator the line appends, repeated in main's text
def test_a_separator_repeated_in_mains_text(repo):
    tail = RANKER + "\n---\n"
    arm_then_main(repo, main_tail=tail)
    commit(repo, LOG + ARM + tail + "\nAddendum: the arm's second read.\n\n---\n", "npchem's addendum")
    finish(repo)
    assert holding(repo, "Addendum: the arm's second read.") == [REC_ARM]
    assert holding(repo, "Ranker text.") == [REC_RANKER]


# the addendum written in the merge commit itself (resolving the tail conflict)
def test_an_addendum_written_in_the_merge_resolution(repo):
    arm_then_main(repo, resolution=LOG + ARM + RANKER + "\nAddendum: the arm's second read.\n")
    finish(repo)
    assert holding(repo, "Addendum: the arm's second read.") == [REC_ARM]


# judge's shape: an addendum under main's unnamed entry, a second merge puts main's next entry after it, and
# the line keeps writing right after its own addendum (an insertion, not a tail append). Real: judge's J1/J2 text,
# 442 lines, merges into main's 2026-11-20_legacy_development-panel-...-bench.md.
def test_the_lines_text_continued_above_a_later_merged_entry(repo):
    bench = "\n### 2026-11-20 · Development panel audit · planned\n\nBench text.\n"
    arm_then_main(repo, main_tail=bench)
    add = "\nJ1: the arm's first read.\n"
    commit(repo, LOG + ARM + bench + add, "npchem's addendum")
    git(repo, "checkout", "-q", "main")
    dc2 = "\n## 2026-11-20: dc2, another line (agent dc2)\n\nDc2 text.\n"
    commit(repo, LOG + bench + dc2, "dc2")
    git(repo, "checkout", "-q", "npchem")
    merge_resolving(repo, LOG + ARM + bench + add + dc2)
    commit(repo, LOG + ARM + bench + add + "\nJ2: the arm's second read.\n" + dc2, "npchem continues")
    finish(repo)
    assert holding(repo, "J1: the arm's first read.") == holding(repo, "J2: the arm's second read.") == [REC_ARM]


# the origin line, whose commits a line branched from it holds (gpufast and judge-served hold judge's;
# refs/archive/kaggle-qualfix holds all 46 of gpufast's)
def test_a_line_branched_from_this_one_leaves_its_commits_this_lines(repo):
    arm_then_main(repo)
    commit(repo, LOG + ARM + RANKER + "\nAddendum: the arm's second read.\n", "npchem's addendum")
    git(repo, "branch", "npfast")  # another line forks from npchem here
    finish(repo)
    assert holding(repo, "Addendum: the arm's second read.") == [REC_ARM]


def test_an_agent_tag_in_backticks_names_its_line():
    assert records.named_line("Judge — a ranker (agent `judge`, 2026-11-20)", {"judge": False}) == "judge"

def test_a_line_forked_from_another_places_the_origins_text_as_the_origin_does(repo):
    # gpufast forked from judge: judge's addendum after main's entry was made on judge, so converting the fork puts
    # it in judge's entry, where judge's own convert does, not in the fork's (nor left in main's, a duplicate).
    lead = "\n## 2026-11-21: Lead's queue decision\n\nThe lead's text.\n"
    git(repo, "checkout", "-qb", "ranker")
    commit(repo, LOG + RANKER, "ranker's read")
    git(repo, "checkout", "-q", "main")
    commit(repo, LOG + lead, "main's tail")
    git(repo, "checkout", "-q", "ranker")
    merge_resolving(repo, LOG + RANKER + lead)
    commit(repo, LOG + RANKER + lead + "\nRanker's addendum.\n", "ranker's addendum")
    git(repo, "checkout", "-qb", "npchem")
    commit(repo, LOG + RANKER + lead + "\nRanker's addendum.\n" + ARM, "npchem's arm")
    finish(repo)
    assert holding(repo, "Ranker's addendum.") == [REC_RANKER]


def test_a_line_the_merge_wrote_inside_the_merged_entry_stays_there(repo):
    # After the branch's last line, but before main's: an insertion into ranker's entry, not an append.
    arm_then_main(repo, resolution=LOG + ARM + RANKER.replace("\nRanker text.", "\nA merge note.\nRanker text."))
    finish(repo)
    assert holding(repo, "A merge note.") == [REC_RANKER]


BENCH = "\n### 2026-11-20 · Development panel audit · planned\n\nBench text.\n"
DC2 = "\n## 2026-11-20: dc2, another line (agent dc2)\n\nDc2 text.\n"
REC_BENCH = "2026-11-20_legacy_development-panel-audit-planned.md"


@pytest.mark.parametrize(("where", "home"), [
    (lambda t, add: t.replace(DC2, add + DC2), REC_ARM),  # at the end of main's entry: the line's own, continued
    (lambda t, add: t.replace("\nBench text.", add + "\nBench text."), REC_BENCH),  # inside it: meant there
])
def test_the_line_writing_at_the_end_of_an_entry_a_merge_put_after_its_own_continues_its_own(repo, where, home):
    # judge's J1 text: a merge put main's entry and the next line's after judge's, and judge went on writing
    # at the end of its section, which was now main's entry, before the next heading
    arm_then_main(repo, main_tail=BENCH + DC2)
    commit(repo, where(LOG + ARM + BENCH + DC2, "\nJ1: the arm's first read.\n"), "npchem's read")
    finish(repo)
    assert holding(repo, "J1: the arm's first read.") == [home]


LEAD = "\n## 2026-11-21: Lead's queue decision\n\nThe lead's text.\n"


# A merge resolution that edits main's last line (a conflict on a shared line) is a merge commit: `version` computes
# `others` only for one-parent commits, so the edited line counts as the line's own (`mine`), joins the run of the
# addendum right after it (rule e), and goes with it into npchem's record. Ranker's record loses its last line.
# that parent another line wrote is an edit of others' text.
def test_a_merge_resolution_editing_mains_last_line_keeps_it_in_mains_entry(repo):
    arm_then_main(repo, resolution=LOG + ARM + RANKER.replace("Ranker text.", "Ranker text (both sides)."))
    commit(repo, LOG + ARM + RANKER.replace("Ranker text.", "Ranker text (both sides).")
           + "\nAddendum: the arm's second read.\n", "npchem's addendum")
    finish(repo)
    assert holding(repo, "Addendum: the arm's second read.") == [REC_ARM]
    assert holding(repo, "Ranker text (both sides).") == [REC_RANKER]


# entry, which judge's own rehome moves to "J1 profile". Base left them under the bench entry on all three branches.
# A line forked from another leaves the origin's text where it sits (it is the origin's, `own_commits`); the
# origin's own convert moves that text to the origin's entry. Converting both puts it in both records: the fork's
# 3-way merge adds it to main's entry (its base and main's record lack it), and the origin's puts it in its own.
# to the line that made it (its reflog, `made_on` of each line's ref), so the fork places the origin's text
# exactly where the origin's convert does.
def test_a_fork_and_its_origin_converted_place_the_origins_addendum_once(repo):
    git(repo, "checkout", "-qb", "ranker")
    commit(repo, LOG + RANKER, "ranker's read")
    git(repo, "checkout", "-q", "main")
    git(repo, "merge", "-q", "--ff-only", "ranker")  # ranker's read is main's at the cutover
    commit(repo, LOG + RANKER + LEAD, "main's tail")
    git(repo, "checkout", "-q", "ranker")
    git(repo, "merge", "-q", "--ff-only", "main")
    commit(repo, LOG + RANKER + LEAD + "\nRanker's addendum.\n", "ranker's addendum")
    git(repo, "checkout", "-qb", "npchem")
    commit(repo, LOG + RANKER + LEAD + "\nRanker's addendum.\n" + ARM, "npchem's arm")
    git(repo, "checkout", "-q", "main")
    cut(repo)
    git(repo, "checkout", "-q", "ranker")
    records.convert("main")
    git(repo, "commit", "-qm", "ranker converts")
    git(repo, "checkout", "-q", "main")
    git(repo, "merge", "-q", "--no-ff", "-m", "ranker lands", "ranker")
    git(repo, "checkout", "-q", "npchem")
    records.convert("main")
    assert len(holding(repo, "Ranker's addendum.")) == 1


# A cherry-pick of another line's tail addendum is "cherry-pick:" in this branch's reflog, so `made_on` counts it as
# made here; at the tail under ranker's entry, it walks up to npchem's arm. c2-rank's and perf-integrate's reflogs
# hold 8 cherry-picks touching ABLATIONS.md (none of whose text sits under a foreign entry today: latent).
# (`git cherry` / `git patch-id`), or read the "(cherry picked from commit X)" trailer when present.
def test_a_cherry_picked_addendum_of_another_line_stays_that_lines(repo):
    git(repo, "checkout", "-qb", "npchem")
    commit(repo, LOG + ARM, "npchem's arm")
    git(repo, "checkout", "-qb", "ranker", "main")
    commit(repo, LOG + RANKER, "ranker's read")
    git(repo, "checkout", "-q", "main")
    git(repo, "merge", "-q", "--ff-only", "ranker")
    git(repo, "checkout", "-q", "ranker")
    commit(repo, LOG + RANKER + "\nRanker's addendum.\n", "ranker's addendum")
    git(repo, "checkout", "-q", "npchem")
    merge_resolving(repo, LOG + ARM + RANKER)
    git(repo, "cherry-pick", "ranker")
    finish(repo)
    assert holding(repo, "Ranker's addendum.") == [REC_RANKER]


# A typo npchem fixes in ranker's heading blames the heading to npchem's commit, but an entry is its heading's
# first writer's (an edit of another's text is followed back to it): the addendum still goes to npchem's arm.
def test_a_typo_fixed_in_another_lines_heading_does_not_make_its_entry_this_lines(repo):
    arm_then_main(repo, main_tail=RANKER + LEAD)
    add = "\nAddendum: the arm's second read.\n"
    commit(repo, LOG + ARM + RANKER + LEAD + add, "npchem's addendum")
    fixed = RANKER.replace("a read", "a reading")
    commit(repo, LOG + ARM + fixed + LEAD + add, "npchem fixes a typo in ranker's title")
    finish(repo)
    assert holding(repo, "Addendum: the arm's second read.") == [REC_ARM]


# Rule (d): an insertion followed only by blank lines up to the next heading counts as an append. Judge's real case
# is a "###" that a merge put inside judge's own "##" section, closed by the next "##" (dc2). Here the entry
# ending in the note is another line's own "##" section (omni-full's), merged in after npchem's arm: a note to
# omni-full, not npchem's section continued; (d) still sends it to npchem's arm.
# lower level than its entry's is this line's, and the next heading is of that level or lower (or the file ends).
def test_a_note_at_the_end_of_another_lines_section_stays_there(repo):
    omni = "\n## 2026-11-21: omni-full, a later read (agent omni-full)\n\nIts first result.\n"
    arm_then_main(repo, main_tail=omni + DC2)
    note = "\nnpchem: our arm reproduces this on the NP panel.\n"
    commit(repo, LOG + ARM + omni + note + DC2, "npchem's note to omni-full")
    finish(repo)
    assert holding(repo, "npchem: our arm reproduces") == holding(repo, "Its first result.")


# A note the line inserted at the end of ranker's text, right above the line's own addendum (both in ranker's entry
# after a merge), is contiguous with the addendum, so the run takes it to npchem's arm.
# them (a fix or insertion inside an addendum, or text after it, not text before it).
def test_a_note_inserted_above_the_lines_own_addendum_stays_in_the_entry_it_ends(repo):
    arm_then_main(repo)
    add = "\nAddendum: the arm's second read.\n"
    commit(repo, LOG + ARM + RANKER + add, "npchem's addendum")
    commit(repo, LOG + ARM + RANKER + "\nnpchem's note on ranker's read.\n" + add, "npchem's note to ranker")
    finish(repo)
    assert holding(repo, "Addendum: the arm's second read.") == [REC_ARM]
    assert holding(repo, "npchem's note on ranker's read.") == [REC_RANKER]


# Rule (c) pushes the tail past as many lines as the commit took off the parent's end. A commit that deletes main's
# trailing note (maint's "merging main into this branch (... delete this section in the merge)", real on judge)
# and appends its addendum in the same commit: the addendum's first lines pair with the deleted ones as "edits",
# are in `others` (they rewrite maint's lines), stay, and the rest moves.
# difflib, as `similarity` does for entries); a deletion beside an insertion is a deletion and an append.
def test_an_addendum_written_where_the_line_deleted_mains_trailing_note_moves_whole(repo):
    note = "\nA note from maint: delete this paragraph in the merge.\nIts second line.\n"
    arm_then_main(repo, main_tail=RANKER + note)
    add = "\nAddendum: the arm's second read.\nIts own second line.\nIts third line.\n"
    commit(repo, LOG + ARM + RANKER + add, "npchem drops the note and adds its addendum")
    finish(repo)
    assert holding(repo, "Addendum: the arm's second read.") == holding(repo, "Its third line.") == [REC_ARM]


# A commit made detached and attached by a fast-forward
# (`merge <sha>: Fast-forward`, not counted by `made_on`) while a scratch branch still holds it: not made here, and
# another ref holds it, so it is not own. `git pull --rebase` ("pull --rebase (finish): ...") and a non-ff
# `git pull` ("pull: Merge made by ...") are missed the same way.
# branch later fast-forwarded to, and match "pull" / "pull --rebase (finish)" like "merge" / "rebase (finish)".
def test_an_addendum_committed_detached_then_fast_forwarded_is_the_lines(repo):
    arm_then_main(repo)
    git(repo, "checkout", "-q", "--detach")
    commit(repo, LOG + ARM + RANKER + "\nAddendum: the arm's second read.\n", "npchem's addendum, detached")
    git(repo, "branch", "scratch")
    git(repo, "checkout", "-q", "npchem")
    git(repo, "merge", "-q", "--ff-only", "scratch")
    finish(repo)
    assert holding(repo, "Addendum: the arm's second read.") == [REC_ARM]


def test_a_pull_rebase_is_made_on_the_branch(repo):
    origin = repo.parent / "origin.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(repo), str(origin)], check=True, capture_output=True)
    git(repo, "remote", "add", "origin", str(origin))
    git(repo, "checkout", "-qb", "npchem")
    commit(repo, LOG + ARM, "npchem's arm")
    git(repo, "push", "-q", "-u", "origin", "npchem")
    git(repo, "checkout", "-q", "--detach")
    commit(repo, LOG + ARM + "\nA push from elsewhere.\n", "elsewhere")
    git(repo, "push", "-q", "origin", "HEAD:npchem")
    git(repo, "checkout", "-q", "npchem")
    (repo / "docs/notes.md").write_text("npchem's notes.\n")
    git(repo, "commit", "-qam", "npchem's local commit")
    git(repo, "pull", "-q", "--rebase")
    assert git(repo, "rev-parse", "HEAD").strip() in records.made_on("refs/heads/npchem").made


# omni-scale ran librival and recall, and headed librival's entries itself: an entry the line headed is its own,
# whatever line its title names, so nothing moves to the line's entry above it.
def test_a_heading_the_line_wrote_naming_another_line_keeps_the_lines_text(repo):
    git(repo, "branch", "ranker")
    git(repo, "checkout", "-qb", "npchem")
    ran = "\n## 2026-11-21: ranker, a read npchem ran\n\nThe read npchem ran.\n"
    commit(repo, LOG + ARM + ran, "npchem's arm and the ranker read it ran")
    commit(repo, LOG + ARM + ran + "\nIts addendum.\n", "npchem's addendum to the read")
    finish(repo)
    assert holding(repo, "Its addendum.") == holding(repo, "The read npchem ran.") != [REC_ARM]


# perf-generate's snapshot headed an entry; a later snapshot by perf-integrate rewrote the heading's status: the
# entry is still the first writer's, so its text written under it stays.
def test_another_lines_edit_of_the_lines_heading_leaves_the_entry_the_lines(repo):
    first = "\n## 2026-11-20: A first arm\n\nFirst arm.\n"
    arm = "\n## 2026-11-21: A second arm\n\nArm result.\n"
    git(repo, "checkout", "-qb", "npchem")
    commit(repo, LOG + first + arm, "npchem's arms")
    git(repo, "checkout", "-qb", "ranker")
    done = arm.replace("A second arm", "A second arm (done)")
    commit(repo, LOG + first + done, "ranker marks npchem's arm done")
    git(repo, "checkout", "-q", "npchem")
    git(repo, "merge", "-q", "--no-ff", "ranker", "-m", "merge ranker")
    commit(repo, LOG + first + done + "\nThe arm's addendum.\n", "npchem's addendum")
    finish(repo)
    assert holding(repo, "The arm's addendum.") == holding(repo, "Arm result.") != holding(repo, "First arm.")


# A heading written where another line's text was deleted pairs with it in the diff, as an edit; unlike it, it is
# the writer's own: main's trailing note dropped, or main's placeholder entry overwritten.
@pytest.mark.parametrize(("main_tail", "kept"), [
    (RANKER + "\nA note from maint: delete this paragraph in the merge.\n", RANKER),
    ("\n## Next: placeholder\n\nTBD.\n", ""),
], ids=["main's-note-dropped", "main's-placeholder-overwritten"])
def test_a_heading_written_over_another_lines_deleted_text_is_the_writers(repo, main_tail, kept):
    arm_then_main(repo, main_tail=main_tail)
    third = "\n## 2026-11-22: A third arm\n\nThird result.\n"
    commit(repo, LOG + ARM + kept + third, "npchem writes its third arm where main's text was")
    commit(repo, LOG + ARM + kept + third + "\nThird addendum.\n", "npchem's third addendum")
    finish(repo)
    assert holding(repo, "Third addendum.") == holding(repo, "Third result.") == holding(repo, "A third arm") != [REC_ARM]


def test_find_ranks_a_header_match_first_filters_by_topic_and_searches_the_notes(tmp_path):
    d = tmp_path / records.DIR
    d.mkdir(parents=True)

    def rec(name, result, topics, body):
        date, line, arm = records.NAME.match(name).groups()
        (d / name).write_text(records.header({"date": date, "line": line, "arm": arm, "status": "completed",
                                              "result": result, "topics": topics}) + body)

    rec("2026-11-20_a_token.md", "timstof token is an e180 prior", "domain-token", "## token\n\nqtof +.138\n")
    rec("2026-11-21_b_other.md", "ranker read", "ranker-gbdt", "## other\n\nmentions the timstof token once\n")
    (tmp_path / "docs").mkdir(exist_ok=True)
    (tmp_path / "docs/lead.md").write_text("# Lead\n\n## Crux\n\nthe timstof token is settled\n")
    hits = records.find(["timstof", "token"], root=tmp_path)
    assert [h.path for h in hits][0] == f"{records.DIR}/2026-11-20_a_token.md"
    assert {h.path for h in hits} == {f"{records.DIR}/2026-11-20_a_token.md", f"{records.DIR}/2026-11-21_b_other.md",
                                      "docs/lead.md"}
    assert next(h for h in hits if h.path == "docs/lead.md").head == "(note) Crux"
    assert [h.path for h in records.find([], topic="ranker-gbdt", root=tmp_path)] == [
        f"{records.DIR}/2026-11-21_b_other.md"]


def test_check_rejects_a_topic_outside_the_vocabulary(repo):
    cut(repo)
    name = next(n for n in records.records(repo))
    path = repo / records.DIR / name
    path.write_text(path.read_text().replace("result:", "topics: no-such-tag\nresult:", 1))
    records.index()
    assert any("no-such-tag" in p for p in records.problems(repo))
