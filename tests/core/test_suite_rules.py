"""Rules of the suite that a test file breaks silently (each one bit us):

- A test module imports no other test module. Its fixtures and helpers then belong to that module's tests: when a
  concluded study's tests go, the tests that borrowed from them break (test_aligned_synth did), and pytest's fixture
  lookup by import hides where a fixture comes from. Shared fixtures go in conftest.py, shared helpers in a module of
  their own under tests/ (one not named test_*) or in src.
- A test reads no scratch (`data/tmp/`) and no absolute path. Scratch is perishable and per line: a test reading it
  passes for its author, skips for everyone else, and fails once the scratch is cleaned (test_inverse_atom_masks'
  frozen snapshot did). An absolute path reads the main checkout from every worktree, not the tree under test.

The files that broke a rule when it was written are listed with it; the lists only shrink (a listed file that now
keeps the rule fails, so it comes off). Docstrings and comments may name anything.
"""

import ast
import re
from pathlib import Path

TESTS = Path(__file__).resolve().parent.parent
TEST_MODULE = re.compile(r"^(tests\.)?(test_\w+|conftest)$")
SCRATCH = re.compile(r"data/tmp/|^/home/|^/Users/")

# Each moves its borrowed fixtures and helpers (to conftest.py or a helper module) when its owner next works on it.
IMPORTS_TEST_MODULES = {
    "test_aligned_holdout.py", "test_aligned_protocol.py", "test_aligned_serve.py", "test_e2s_kpack.py",
    "test_e2s_ktrain.py", "test_e2s_pack.py", "test_editprior.py", "test_forward_loader.py", "test_forward_local.py",
    "test_forward_peak_noise.py", "test_forward_pooling.py", "test_forward_rag.py", "test_fragpart.py",
    "test_hmdb.py", "test_inverse_alternatives.py", "test_inverse_atom_masks.py", "test_inverse_lists.py",
    "test_inverse_scoring_context.py", "test_library.py", "test_omni.py", "test_omni_data.py",
    "test_omni_emission.py", "test_omni_evaluate.py", "test_omni_inverse.py", "test_omni_lattice_norm.py",
    "test_omni_mine.py", "test_omni_readout.py", "test_omni_readout_list.py", "test_omni_structure.py",
    "test_omni_train.py", "test_one_fsynth.py", "test_one_fworld.py",
}
READS_SCRATCH = {
    "test_fcp_transfer.py": "an archived W1 source, skipped where absent",
    "test_forward_readout.py": "a W2 model asset, in a GPU test",
    "test_inverse_atom_masks.py": "a frozen fast_v3 snapshot that has drifted (invfast's: the case goes)",
}


def _files() -> list[Path]:
    """Every test module and conftest.py, but this one (its patterns name what they forbid)."""
    return [p for p in sorted(TESTS.glob("test_*.py")) if p.name != Path(__file__).name] + [TESTS / "conftest.py"]


def _strings(tree: ast.AST) -> list[str]:
    """The string constants of a module that are not docstrings."""
    docs = {id(node.body[0].value) for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body
            and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs]


def _test_imports(tree: ast.AST) -> list[str]:
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and TEST_MODULE.match(node.module):
            out.append(node.module)
        elif isinstance(node, ast.Import):
            out += [a.name for a in node.names if TEST_MODULE.match(a.name)]
    return out


def test_no_test_module_imports_another_and_none_reads_scratch():
    imports, scratch = {}, {}
    for path in _files():
        tree = ast.parse(path.read_text(), str(path))
        if found := _test_imports(tree):
            imports[path.name] = sorted(set(found))
        if found := [s for s in _strings(tree) if SCRATCH.search(s)]:
            scratch[path.name] = found
    new = {f: m for f, m in imports.items() if f not in IMPORTS_TEST_MODULES}
    assert not new, f"test modules importing other test modules (move what they share to conftest.py): {new}"
    assert not (gone := IMPORTS_TEST_MODULES - set(imports)), f"these keep the rule now: drop them from the list: {gone}"
    new = {f: s for f, s in scratch.items() if f not in READS_SCRATCH}
    assert not new, f"tests reading scratch or an absolute path (use a fixture or tmp_path): {new}"
    assert not (gone := set(READS_SCRATCH) - set(scratch)), f"these keep the rule now: drop them from the list: {gone}"
