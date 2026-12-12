"""Ideas (`casmi.ideas`): an idea's committed text and frozen fields cannot change, attempts append, and nothing is
marked dead or parked without an explained cause."""

import subprocess

import pytest

from casmi import ideas


def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "t@t")
    git(tmp_path, "config", "user.name", "t")
    (tmp_path / ideas.DIR).mkdir(parents=True)
    path = ideas.new("lattice", "Shared lattice", since="2026-11-27", root=tmp_path)
    path.write_text(path.read_text().replace("(one line: the idea at full strength)", "the strong form")
                    .replace("The idea at full strength:", "Structure is the only path into the logits:"))
    ideas.index(tmp_path)
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "idea")
    return tmp_path, path


def test_new_idea_is_clean(repo):
    root, _ = repo
    assert ideas.problems(root) == []


def test_appending_an_attempt_is_allowed(repo):
    root, path = repo
    path.write_text(path.read_text() + "\n### 2026-11-28: v1\n\nLost .02.\n\nFailure locus: unexplained\n")
    ideas.index(root)
    assert ideas.problems(root) == []
    assert ideas.attempts(ideas.ideas(root)["lattice.md"][1]) == [("2026-11-28", "unexplained")]


def test_editing_the_claim_is_reported(repo):
    root, path = repo
    path.write_text(path.read_text().replace("Structure is the only path into the logits:", "Maybe structure helps:"))
    assert any("edited or removed" in p for p in ideas.problems(root))


def test_a_committed_edit_is_caught_in_history(repo):
    root, path = repo
    path.write_text(path.read_text().replace("Structure is the only path", "Structure is one path"))
    git(root, "commit", "-qam", "desaturate")
    assert any(".md in " in p and "edited or removed" in p for p in ideas.problems(root))


def test_frozen_pitch(repo):
    root, path = repo
    path.write_text(path.read_text().replace("pitch: the strong form", "pitch: a weaker form"))
    ideas.index(root)
    assert any("frozen `pitch` changed" in p for p in ideas.problems(root))


def test_status_vocabulary_and_parking(repo):
    root, path = repo
    text = path.read_text()
    path.write_text(text.replace("status: open", "status: dead"))
    ideas.index(root)
    assert any("there is no `dead`" in p for p in ideas.problems(root))
    path.write_text(text.replace("status: open", "status: parked\nparked: unexplained: it lost"))
    ideas.index(root)
    assert any("parked needs" in p for p in ideas.problems(root))
    path.write_text(text.replace("status: open", "status: parked\nparked: data: the host strips the signal"))
    ideas.index(root)
    assert any("no attempt's `Failure locus:` is data" in p for p in ideas.problems(root))
    path.write_text(text.replace("status: open", "status: parked\nparked: data: the host strips the signal")
                    + "\n### 2026-11-28: v1\n\nThe host strips it.\n\nFailure locus: data\n")
    ideas.index(root)
    assert ideas.problems(root) == []


def test_attempt_needs_a_locus(repo):
    root, path = repo
    path.write_text(path.read_text() + "\n### 2026-11-28: v1\n\nLost.\n")
    ideas.index(root)
    assert any("Failure locus" in p for p in ideas.problems(root))


def test_deleting_an_idea_and_a_stale_index_are_reported(repo):
    root, path = repo
    path.unlink()
    found = ideas.problems(root)
    assert any("was deleted" in p for p in found) and any("stale" in p for p in found)


def test_a_header_field_twice_is_reported(repo):
    root, path = repo
    path.write_text(path.read_text().replace("status: open\n", "status: open\nstatus: building\n"))
    ideas.index(root)
    assert any("header repeats status" in p for p in ideas.problems(root))


def test_an_attempt_edited_after_its_own_commit_is_caught(repo):
    root, path = repo
    path.write_text(path.read_text() + "\n### 2026-11-28: v1\n\nLost .02, cause unknown.\n\nFailure locus: unexplained\n")
    ideas.index(root)
    git(root, "commit", "-qam", "attempt")
    path.write_text(path.read_text().replace("cause unknown", "the idea is wrong"))
    git(root, "commit", "-qam", "desaturate")
    assert any(".md in " in p and "edited or removed" in p for p in ideas.problems(root))


def test_an_edit_can_be_excused_by_a_trailer(repo):
    root, path = repo
    path.write_text(path.read_text().replace("Structure is the only path", "Structure is the sole path"))
    git(root, "commit", "-qam", "typo", "-m", "Idea-edit: lattice: wording")
    assert ideas.problems(root) == []


def test_a_slip_can_be_excused_later(repo):
    root, path = repo
    path.write_text(path.read_text().replace("Structure is the only path", "Structure is the sole path"))
    git(root, "commit", "-qam", "slip")
    assert ideas.problems(root)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout[:10]
    path.write_text(path.read_text() + "\nThe claim's wording changed in a slip.\n")
    git(root, "commit", "-qam", "excuse", "-m", f"Idea-edit: lattice@{sha}: a slip, meaning unchanged")
    assert ideas.problems(root) == []


def test_whitespace_is_not_an_edit_but_a_word_is():
    assert ideas.removed("a  b\nc\n", "a b\n\nnew\nc\n") == []
    assert ideas.removed("a\nb\nc\n", "a\nc\nb\n") == ["c"] or ideas.removed("a\nb\nc\n", "a\nc\nb\n") == ["b"]
    assert ideas.removed("a\nb\n", "a\nB\n") == ["b"]


def test_the_skeleton_is_rejected_and_its_pitch_not_frozen(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "t@t")
    git(tmp_path, "config", "user.name", "t")
    (tmp_path / ideas.DIR).mkdir(parents=True)
    path = ideas.new("x", "X", since="2026-11-27", root=tmp_path)
    assert any("placeholder" in p for p in ideas.problems(tmp_path))
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-qm", "skeleton")
    path.write_text(path.read_text().replace(ideas.PITCH, "the real pitch").replace(ideas.SKELETON, "The real claim."))
    ideas.index(tmp_path)
    assert ideas.problems(tmp_path) == []


def test_frozen_title(repo):
    root, path = repo
    path.write_text(path.read_text().replace("title: Shared lattice", "title: Lattice, maybe"))
    ideas.index(root)
    assert any("frozen `title` changed" in p for p in ideas.problems(root))


def test_headings_under_attempts(repo):
    root, path = repo
    text = path.read_text()
    path.write_text(text + "\n### v1 lost\n\nFailure locus: unexplained\n")
    ideas.index(root)
    assert any("neither" in p for p in ideas.problems(root))
    path.write_text(text + "\n### 2026-11-28: v1\n\nFailure locus: pending\n\n## Revision 2026-11-29\n\nWider.\n")
    ideas.index(root)
    assert ideas.problems(root) == []
    assert ideas.attempts(ideas.ideas(root)["lattice.md"][1]) == [("2026-11-28", "pending")]


def test_pending_cannot_park(repo):
    root, path = repo
    path.write_text(path.read_text().replace("status: open", "status: parked\nparked: pending: waiting")
                    + "\n### 2026-11-28: v1\n\nFailure locus: pending\n")
    ideas.index(root)
    assert any("parked needs" in p for p in ideas.problems(root))


def test_a_merge_does_not_reanswer_for_an_edit_its_branch_excused(repo):
    root, path = repo
    git(root, "config", "log.diffMerges", "first-parent")  # the check must not depend on the user's config
    git(root, "checkout", "-qb", "side")
    path.write_text(path.read_text().replace("Structure is the only path", "Structure is the sole path"))
    git(root, "commit", "-qam", "typo", "-m", "Idea-edit: lattice: wording")
    git(root, "checkout", "-q", "-")
    (root / "other.txt").write_text("x\n")
    git(root, "add", "other.txt")
    git(root, "commit", "-qm", "unrelated")
    git(root, "merge", "-q", "--no-edit", "side")
    assert ideas.problems(root) == []


def test_an_edit_made_in_a_merge_is_caught(repo):
    root, path = repo
    git(root, "checkout", "-qb", "side")
    (root / "a.txt").write_text("a\n")
    git(root, "add", "a.txt")
    git(root, "commit", "-qm", "side")
    git(root, "checkout", "-q", "-")
    (root / "b.txt").write_text("b\n")
    git(root, "add", "b.txt")
    git(root, "commit", "-qm", "main")
    git(root, "merge", "-q", "--no-commit", "side")
    path.write_text(path.read_text().replace("Structure is the only path", "Structure is one path"))
    git(root, "commit", "-qam", "merge")
    assert any(".md in " in p and "edited or removed" in p for p in ideas.problems(root))


def test_non_idea_files_and_short_excuses_are_ignored(repo):
    root, path = repo
    (root / ideas.DIR / "fig.png").write_bytes(b"\x89PNG\xff\xfe")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "figure")
    assert ideas.problems(root) == []
    path.write_text(path.read_text().replace("Structure is the only path", "Structure is the sole path"))
    git(root, "commit", "-qam", "slip")
    path.write_text(path.read_text() + "\nA note.\n")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout
    git(root, "commit", "-qam", "excuse", "-m", f"Idea-edit: lattice@{sha[:3]}: too short to name a commit")
    assert ideas.problems(root)


def test_a_git_failure_raises_rather_than_passing(repo, monkeypatch):
    root, _ = repo
    monkeypatch.setattr(ideas, "_has_head", lambda r: True)
    (root / ".git" / "HEAD").write_text("garbage\n")
    with pytest.raises(RuntimeError):
        ideas.revisions(root)


def test_dated_ideation_report_does_not_enter_registry(repo):
    root, path = repo
    path.with_name("2026-11-28_ideation_system.md").write_text("# Ranked research directions\n")
    assert list(ideas.ideas(root)) == [path.name]
    assert ideas.problems(root) == []


def test_later_waiver_survives_merge_listed_against_both_parents(repo):
    root, path = repo
    original_branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=root, text=True).strip()
    path.write_text(path.read_text().replace("Structure is the only path", "Structure is one path"))
    git(root, "commit", "-qam", "edit")
    edited = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    path.write_text(path.read_text() + "\nA follow-up observation.\n")
    git(root, "commit", "-qam", "excuse", "-m", f"Idea-edit: lattice@{edited}: clarify the observation")

    git(root, "switch", "-qc", "side")
    path.with_name("2026-11-28_ideation_next.md").write_text("# Research choices\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "add report")
    git(root, "switch", "-q", original_branch)
    path.write_text(path.read_text() + "\nThe observation applies to the measured panel.\n")
    git(root, "commit", "-qam", "extend observation")
    git(root, "merge", "--no-ff", "-m", "merge report", "side")

    assert ideas.problems(root) == []
