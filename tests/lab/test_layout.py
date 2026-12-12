"""The layer layout (`casmi.lab.layout`) and the former names that keep moved modules importable (`casmi._moved`)."""

import importlib
import os
import pickle
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from casmi import _moved
from casmi.lab import layout

TREE = Path(__file__).resolve().parents[2]


# --- former names ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("former", "current"), [
    ("casmi.chem", "casmi.core.chem"),
    ("casmi.inverse.score", "casmi.models.inverse.score"),
    ("casmi.inverse.data.build_fp_store", "casmi.models.inverse.data.build_fp_store"),
    ("scripts.discovery.atom_council", "scripts.discovery.atom.atom_council"),
    ("scripts.discovery.v13_domain_data", "scripts.discovery.v13.v13_domain_data"),
])
def test_former_names_resolve_to_current_ones(former, current):
    assert _moved.target(former) == current
    assert _moved.canonical(former) == current
    assert _moved.canonical(current) == current


@pytest.mark.parametrize("name", [
    "casmi", "casmi.core.chem", "casmi._moved", "casmiextra.chem",
    "scripts.discovery", "scripts.discovery.lineage",  # a script named its prefix is its group's __init__.py
    "scripts.discovery.atom.atom_council", "scripts.discovery._private", "scripts.other.atom_council",
])
def test_names_that_never_moved_have_no_target(name):
    assert _moved.target(name) is None


def test_every_moved_package_maps_to_its_layer():
    for former, current in _moved.MOVED.items():
        top = former.split(".")[1]
        assert current == f"casmi.{layout.OWNER[top]}.{top}", former
    new = {"layout"}  # written after the move, in place
    assert set(_moved.MOVED) == {f"casmi.{name}" for name in layout.OWNER if name not in new}


def test_a_former_name_imports_the_same_module_object():
    import casmi.chem
    import casmi.core.chem
    import casmi.inverse.score
    import casmi.models.inverse.score

    assert casmi.chem is casmi.core.chem
    assert casmi.inverse.score is casmi.models.inverse.score
    assert casmi.chem.__name__ == "casmi.core.chem"  # the module keeps its current name, spec and file
    assert sys.modules["casmi.chem"] is casmi.core.chem


def test_a_discovery_former_name_imports_its_group_module():
    from scripts.discovery.lineage import lineage_core

    assert importlib.import_module("scripts.discovery.lineage_core") is lineage_core


def test_patching_a_former_name_patches_the_module():
    import casmi.core.chem

    marker = object()
    with mock.patch("casmi.chem.parse_formula", marker):
        assert casmi.core.chem.parse_formula is marker
    assert casmi.core.chem.parse_formula is not marker


def test_a_pickle_naming_a_former_module_loads():
    from casmi.core.chem import parse_formula

    assert pickle.loads(b"ccasmi.chem\nparse_formula\n.") is parse_formula
    assert pickle.loads(pickle.dumps(parse_formula, protocol=0)) is parse_formula


def test_a_former_import_leaves_the_module_its_own_spec():
    import casmi.core.metric as current
    from casmi import metric as former  # noqa: F401  (imports the former name)

    assert former is current and current.__spec__.name == "casmi.core.metric"
    assert not isinstance(importlib.util.find_spec("casmi.core.metric").loader, _moved.Alias)


def test_python_m_by_a_former_name_runs_the_current_file():
    import casmi.pipeline.forest

    code = _moved.Alias().get_code("casmi.forest")  # what runpy runs for `python -m casmi.forest`
    assert Path(code.co_filename) == Path(casmi.pipeline.forest.__file__)
    assert _moved.Alias().is_package("casmi.inverse")
    assert not _moved.Alias().is_package("casmi.chem")


@pytest.mark.parametrize(("path", "former"), [
    ("src/casmi/core/chem.py", ["src/casmi/chem.py"]),
    ("src/casmi/models/inverse/score.py", ["src/casmi/inverse/score.py"]),
    ("src/casmi/models/inverse/__init__.py", ["src/casmi/inverse/__init__.py"]),
    ("scripts/discovery/atom/atom_council.py", ["scripts/discovery/atom_council.py"]),
    ("scripts/discovery/lineage/__init__.py", ["scripts/discovery/lineage.py"]),
    ("tests/core/test_chem.py", ["tests/test_chem.py"]),
    ("docs/history/notes-2026-11-21.md", ["docs/notes-2026-11-21.md"]),
    ("src/casmi/_moved.py", []),
    ("README.md", []),
])
def test_former_paths(path, former):
    assert _moved.former_paths(path) == former


def test_module_file_finds_a_module_by_either_name(tmp_path):
    (tmp_path / "casmi/core").mkdir(parents=True)
    (tmp_path / "casmi/core/chem.py").write_text("")
    (tmp_path / "casmi/models/inverse").mkdir(parents=True)
    (tmp_path / "casmi/models/inverse/__init__.py").write_text("")
    assert _moved.module_file("casmi.chem", tmp_path) == tmp_path / "casmi/core/chem.py"
    assert _moved.module_file("casmi.core.chem", tmp_path) == tmp_path / "casmi/core/chem.py"
    assert _moved.module_file("casmi.inverse", tmp_path) == tmp_path / "casmi/models/inverse/__init__.py"
    assert _moved.module_file("casmi.forest", tmp_path) is None
    (tmp_path / "casmi/chem.py").write_text("")  # a tree from before the move: the name as given comes first
    assert _moved.module_file("casmi.chem", tmp_path) == tmp_path / "casmi/chem.py"


# --- placement ---------------------------------------------------------------------------------------------------------

def test_placement():
    assert layout.place_src("src/casmi/chem.py") == "src/casmi/core/chem.py"
    assert layout.place_src("src/casmi/inverse/score.py") == "src/casmi/models/inverse/score.py"
    assert layout.place_src("src/casmi/core/chem.py") is None
    assert layout.place_src("src/casmi/_moved.py") is None
    assert layout.place_discovery("scripts/discovery/atom_council.py") == "scripts/discovery/atom/atom_council.py"
    assert layout.place_discovery("scripts/discovery/lineage.py") == "scripts/discovery/lineage/__init__.py"
    assert layout.place_discovery("scripts/discovery/__init__.py") is None
    assert layout.place_discovery("scripts/discovery/atom/atom_council.py") is None


def test_test_area_follows_what_a_test_imports():
    assert layout.test_area("tests/test_x.py", "from scripts.discovery import atom_council") == "discovery"
    assert layout.test_area("tests/test_x.py", "import casmi.chem\nimport casmi.inverse") == "models"
    assert layout.test_area("tests/test_x.py", "from casmi import chem, metric") == "core"
    assert layout.test_area("tests/test_x.py", "import numpy") == "core"


def test_the_tree_is_in_its_layout():
    """Nothing misplaced, no import above its layer beyond the recorded ones (`layout_allowed.json`), none of those
    since fixed, no discovery import of another group's script by its own group's path, and every MOVED target
    present. A new module goes in its layer (`LAYERS`), a new discovery script in its group."""
    assert layout.check() == []


# --- paths in moved files ----------------------------------------------------------------------------------------------

def test_file_chains_reach_the_same_directory_after_a_move():
    source = (
        "import os\nfrom pathlib import Path\n"
        "ROOT = Path(__file__).resolve().parents[2]\n"
        "UP = Path(__file__).parent.parent\n"
        "DIR = os.path.dirname(os.path.dirname(__file__))\n"
    )
    out, todo = layout.fix_file_chains(source, "src/casmi/forest.py", "src/casmi/pipeline/forest.py")
    assert "parents[3]" in out
    assert "Path(__file__).parent.parent.parent\n" in out
    assert "os.path.dirname(os.path.dirname(os.path.dirname(__file__)))" in out
    assert todo == []


def test_file_chains_inside_a_moved_package_are_kept():
    source = "from pathlib import Path\nHERE = Path(__file__).parent\nPKG = Path(__file__).parents[1]\n"
    out, _ = layout.fix_file_chains(source, "src/casmi/inverse/sub/x.py", "src/casmi/models/inverse/sub/x.py")
    assert out == source


def test_a_discovery_script_finds_a_sibling_in_another_group_by_path():
    source = (
        "from pathlib import Path\n\n"
        "COHORT = Path(__file__).with_name('atom_cohort.py')\n"
        "BANK = Path(__file__).parent / 'atom_bank.py'\n"
        "OTHER = Path(__file__).with_name('free_draw.py')\n"
        "FAR = Path(__file__).resolve().parent / 'observed_bank.py'\n"
        "WHOLE = Path(__file__).with_name('density.py')\n"
        "PAYLOAD = Path(__file__).parent / 'atom_payload'\n"
        "NAMED = Path(__file__).with_name(name)\n"
    )
    out, todo = layout.fix_file_chains(source, "scripts/discovery/atom_x.py", "scripts/discovery/atom/atom_x.py")
    assert out == (
        "from pathlib import Path\n\n"
        "COHORT = Path(__file__).with_name('atom_cohort.py')\n"  # moved into its group too: bytes unchanged
        "BANK = Path(__file__).parent / 'atom_bank.py'\n"
        'OTHER = Path(__file__).parents[1].joinpath("free/free_draw.py")\n'
        'FAR = Path(__file__).resolve().parent.parent / "observed/observed_bank.py"\n'
        'WHOLE = Path(__file__).parents[1].joinpath("density/__init__.py")\n'  # a group's own script
        "PAYLOAD = Path(__file__).parent / 'atom_payload'\n"  # no moved file: what it writes beside itself
        "NAMED = Path(__file__).with_name(name)\n"
    )
    assert todo == ["scripts/discovery/atom/atom_x.py:9: a computed name beside a discovery script: check its group"]


def test_drop_unused():
    assert layout.drop_unused("from pathlib import Path, PurePath\nx = PurePath()\n", "Path", "pathlib") == (
        "from pathlib import PurePath\nx = PurePath()\n")
    kept = "from pathlib import Path\nx = Path()\n"
    assert layout.drop_unused(kept, "Path", "pathlib") == kept


def test_relocate():
    moves = {"src/casmi/chem.py": "src/casmi/core/chem.py", "tests/test_isoformer.py": "tests/models/test_isoformer.py"}
    assert layout.relocate("src/casmi/chem.py", moves) == "src/casmi/core/chem.py"
    assert layout.relocate("src/casmi/inverse/", moves) == "src/casmi/models/inverse/"
    assert layout.relocate("src/casmi/inverse/*.py", moves) == "src/casmi/models/inverse/*.py"
    assert layout.relocate("scripts/discovery/atom_council.py", moves) == "scripts/discovery/atom/atom_council.py"
    assert layout.relocate("scripts/discovery/lineage.py", moves) is None  # not by rule; by the move map only
    assert layout.relocate("src/casmi/core/chem.py", moves) is None
    text = "see src/casmi/chem.py. And scripts/discovery/atom_council.py; from tests.test_isoformer import x"
    assert layout.relocate_text(text, moves) == (
        "see src/casmi/core/chem.py. And scripts/discovery/atom/atom_council.py; "
        "from tests.models.test_isoformer import x")
    assert layout.relocate_text(text, moves, bundle=True).startswith(
        "see src/casmi/core/chem.py. And scripts/discovery/atom_council.py;")  # a bundle's name for a script


def test_source_path_reads_a_bundle_name_from_either_layout():
    assert layout.source_path("casmi/chem.py") == TREE / "src/casmi/core/chem.py"
    assert layout.source_path("casmi.inverse.score") == TREE / "src/casmi/models/inverse/score.py"
    assert layout.source_path("scripts/discovery/atom_council.py") == (
        TREE / "scripts/discovery/atom/atom_council.py")


def test_rewrite_imports_names_current_modules():
    source = "from casmi import chem, inverse as inv\nimport casmi.forest\nx = casmi.forest.fit\n"
    assert layout.rewrite_imports(source) == (
        "from casmi.core import chem\nfrom casmi.models import inverse as inv\n"
        "import casmi.pipeline.forest\nx = casmi.pipeline.forest.fit\n")


# --- discovery groups --------------------------------------------------------------------------------------------------

def test_a_group_script_runs_under_python_m(tmp_path):
    group = tmp_path / "scripts/discovery/solo"
    group.mkdir(parents=True)
    (tmp_path / "scripts/discovery/__init__.py").write_text("")  # a regular package: this one, not the tree's
    (group / "__init__.py").write_text(
        "from .solo_part import VALUE\n"
        "def twice():\n    return 2 * VALUE\n"
        "if __name__ == '__main__':\n"
        "    import __main__, sys\n"
        "    print(__package__, twice(), __main__.twice is twice, sys.modules['__main__'].VALUE)\n")
    (group / "solo_part.py").write_text("VALUE = 21\n")
    (tmp_path / "scripts/discovery/other").mkdir()
    (tmp_path / "scripts/discovery/other/__init__.py").write_text("X = 1\n")  # no main block: no __main__.py
    assert layout.group_mains(tmp_path) == [group / "__main__.py"]
    assert layout.group_mains(tmp_path) == []  # already there
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    run = subprocess.run([sys.executable, "-m", "scripts.discovery.solo"], cwd=tmp_path, env=env,
                         capture_output=True, text=True, check=True)
    assert run.stdout.split() == ["scripts.discovery.solo", "42", "True", "21"]


def test_strays_finds_imports_of_another_groups_script_by_its_own_path(tmp_path):
    base = tmp_path / "scripts/discovery"
    for group, name, text in [
        ("issue", "issue_blind.py", "X = 1\n"),
        ("free", "free_ok.py", "from scripts.discovery import issue_blind\nfrom . import free_other\nimport free_other\n"),
        ("free", "free_other.py", "from .geometry import build  # a staged bundle's own module\n"),
        ("free", "free_bad.py", "from . import issue_blind\nfrom .issue_blind import X\nimport issue_blind\n"),
        ("free", "free_beside.py", (
            "import sys\nfrom pathlib import Path\n\nif __package__:\n    from ..issue import issue_blind\nelse:\n"
            "    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / \"issue\"))\n    import issue_blind\n")),
    ]:
        (base / group).mkdir(parents=True, exist_ok=True)
        (base / group / name).write_text(text)
    found = list(layout.strays(tmp_path))
    assert [line.split(":")[:2] for line in found] == [["scripts/discovery/free/free_bad.py", str(n)] for n in (1, 2, 3)]


def test_retarget_points_a_symlink_at_the_moved_file(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "src/core").mkdir(parents=True)
    (tmp_path / "src/core/a.py").write_text("A = 1\n")  # moved here from src/a.py
    (tmp_path / "overlay").mkdir()
    (tmp_path / "overlay/a.py").symlink_to("../src/a.py")
    git("add", "-A")
    assert layout.retarget(tmp_path, {"src/a.py": "src/core/a.py"}) == ["overlay/a.py"]
    assert os.readlink(tmp_path / "overlay/a.py") == "../src/core/a.py"
    assert (tmp_path / "overlay/a.py").read_text() == "A = 1\n"


def test_a_payload_a_discovery_script_writes_beside_itself_stays_there():
    source = "from pathlib import Path\n\nPATH = Path(__file__).parent / 'discovery_triad'\n"
    moves = {"scripts/discovery/free_draw.py": "scripts/discovery/free/free_draw.py"}
    out, todo = layout.fix_file_chains(source, "scripts/discovery/v13_x.py", "scripts/discovery/v13/v13_x.py", moves)
    assert out == source and todo == []
