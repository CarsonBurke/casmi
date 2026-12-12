"""Deployment-only closure of measured C, excluding all replay and grading modules."""

from scripts.discovery import observed_bundle_stage as base


def modules():
    names = {
        "casmi/inverse/": """completion_raw completion_raw_rank completion_calibration completion_density
                           completion_rewire completion_search analog_memory_portable_search""",
        base.DISCOVERY: """analog_memory_portable_bank analog_memory_portable_plan
                           observed_writer_c observed_writer_c_graph""",
    }
    files = {
        prefix + k + ".py": base.source_file(prefix + k).read_bytes()
        for prefix, group in names.items()
        for k in group.split()
    }
    for name, definitions, imports in (
        (
            "inverse_writer_bits",
            "WIDTH unpack stitch unique",
            """from numba import njit
from casmi.structure.certify import BOND_LABELS
from casmi.inverse import completion as grammar""",
        ),
        (
            "rel_completion_raw_edits",
            "inputs candidates",
            """from numba import njit
from casmi.inverse import completion
from casmi.structure import pickled
from casmi.structure.certify import certificate, csr_of""",
        ),
    ):
        path = base.DISCOVERY + name
        files[path + ".py"] = base.selected(base.source_file(path), definitions, imports)
    return files
