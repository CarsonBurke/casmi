"""Fixtures use in-memory sources, never importing a model or accessing datasets."""

import ast
from pathlib import Path

from scripts.host.audit_replay_imports import PINS, WRITER, Source, audit


def check(current, writer=None):
    def index(files):
        return {
            name.removesuffix(".__init__"): Source(code, name.endswith(".__init__"))
            for name, code in files.items()
        }

    return audit(index(current), {WRITER: index(writer or {})}, str.encode)


def test_pinned_tree_has_to_supply_its_own_transitive_dependencies():
    current = {
        "scripts.discovery.issue_blind": "def issue(): import scripts.aligned.writer",
        "scripts.discovery.resolve_blind": "from .issue_blind import issue\ncomposition = 1",
        "scripts.discovery.lineage_core": "",
        "scripts.discovery.lineage_donors": "import issue_blind, lineage_core",
        "scripts.discovery.writer_uniform": "from scripts.discovery.resolve_blind import composition",
        "casmi.decoder": "",
    }
    historical = {"scripts.aligned.writer": "from casmi.decoder import decode"}
    report = check(current, historical)
    assert report["missing"] == [f"{WRITER[:9]} scripts.aligned.writer:1 -> casmi.decoder"]
    historical["casmi.decoder"] = "def decode(): pass"
    assert check(current, historical)["missing"] == []


def test_missing_deferred_relative_import_in_a_dependency_and_package_init():
    report = check(
        {
            "scripts.v33.main": "from casmi.tools import helper",
            "casmi.tools.__init__": "import casmi.absent",
            "casmi.tools.helper": "def run():\n    try: pass\n    except Exception: from . import missing",
        }
    )
    assert report["missing"] == [
        "current casmi.tools.helper:3 -> casmi.tools.missing",
        "current casmi.tools:1 -> casmi.absent",
    ]


def test_module_missing_from_namespace_and_package_but_symbols_can_be_exported():
    report = check(
        {
            "scripts.v33.root": "from scripts.v33 import missing\nfrom casmi import useful, unknown",
            "casmi.__init__": "from .helper import example as useful",
            "casmi.helper": "example = 1",
        }
    )
    assert report["missing"] == [
        "current scripts.v33.root:1 -> scripts.v33.missing",
        "current scripts.v33.root:2 -> casmi.unknown",
    ]


def test_motifs_optional_only_when_unused_and_in_original_module():
    current = {
        "scripts.v33.check": "from casmi.forward.peak_comparative import compute_spec2fp_bit_agreement",
        "casmi.forward.peak_comparative": (
            "def compute_spec2fp_bit_agreement(): pass\n"
            "def load_frozen_mol_encoder(): import casmi.molencoder"
        ),
    }
    report = check(current)
    assert report["missing"] == []
    assert len(report["optional_motifs"]) == 1
    current["scripts.v33.check"] += ", load_frozen_mol_encoder"
    assert check(current)["missing"] == report["optional_motifs"]
    current["scripts.v33.check"] = "def load_frozen_mol_encoder(): import casmi.molencoder"
    assert check(current)["missing"] == ["current scripts.v33.check:1 -> casmi.molencoder"]


def test_writer_checkout_matches_runtime_check():
    source = Path(__file__).resolve().parents[2] / "scripts/discovery/issue/issue_blind.py"
    (revision,) = [
        ast.literal_eval(stmt.value)
        for stmt in ast.parse(source.read_bytes()).body
        if isinstance(stmt, ast.Assign) and any(getattr(t, "id", None) == "REVISION" for t in stmt.targets)
    ]
    assert PINS["scripts.discovery.issue_blind"] == revision
