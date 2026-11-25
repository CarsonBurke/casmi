"""Bindings for the fresh measured-only C3 PMI writer."""

from __future__ import annotations

from pathlib import Path

from casmi import receipt
from casmi.aligned.feedback_contract import read_json, require_digest

PURPOSE = "c3-pmi-recipient-complement-v1"
FORMAT = "c3-pmi-retriever-release-v1"
PACK_ARRAYS = tuple(name + ".npy" for name in (
    "peak_off", "p_mz", "p_w", "p_n", "p_alt", "p_err", "p_kind", "s_adduct", "s_domain", "s_charge",
    "s_ce", "s_pmz", "s_mol", "adduct_deltas", "m_formula", "sp_tok", "sp_off", "m_sp",
)) + ("vocab.json", "build.json")
FORBIDDEN_RECIPE = ("init", "branch", "synth", "analog_store", "context", "lists", "np_share", "holdout",
                    "parent_store", "parent_store_sha256", "parent_arm", "parent_initializer")


def checked_guard(path: Path) -> dict:
    from casmi.omni.startup import file_identity

    guard = read_json(path)
    cfg = guard["config"]
    if (guard.get("purpose") != PURPOSE or cfg.get("role") != PURPOSE
            or any(cfg.get(name) is not True for name in ("no_synthetic", "measured_formula_only", "fixed_final"))
            or not guard["counts"]["train_scans"] or not guard["counts"]["recipients"]):
        raise ValueError("fit view lacks a certified measured recipient complement")
    if set(guard["physical_arrays"]) != set(PACK_ARRAYS):
        raise ValueError("retriever fit view is missing physical evidence arrays")
    for name, identity in guard["physical_arrays"].items():
        if file_identity(path.parent / name) != identity:
            raise ValueError(f"retriever fit evidence changed: {name}")
    for name in ("molecules.parquet", "queries.parquet", "s_role.npy", "prior_held.npy",
                 "prior_tok.npy", "prior_formula.npy", "prior_off.npy", "prior_np.npy"):
        require_digest(path.parent / name, guard["overlays"][name])
    return guard


def binding(guard_path: Path, guard: dict, steps: int) -> dict:
    if steps < 1:
        raise ValueError("retriever requires a positive fixed final update")
    return {"guard_sha256": receipt.file_digest(guard_path)["sha256"],
            "fit_recipients_sha256": guard["inputs"]["fit_recipients"]["sha256"],
            "copy_closure_sha256": guard["inputs"]["copy_closure"]["v3_proof"]["sha256"],
            "selection": "fixed-final-update", "expected_steps": steps}


def admit_recipe(recipe: dict) -> None:
    if not recipe.get("lossless") or any(recipe.get(name) for name in FORBIDDEN_RECIPE):
        raise ValueError("C3 PMI must start from scratch and fit only measured lossless targets and matching formula priors")


def check_checkpoint(state: dict, fit: dict, cohort: str) -> None:
    cfg = state["config"]
    if (state.get("pmi_retriever") != fit or state.get("holdout") != cohort
            or state.get("step") != fit["expected_steps"] or cfg.get("lossless") is not True
            or cfg.get("sources") != 1 or any(cfg.get(name) for name in ("parent_context", "context", "board"))):
        raise ValueError("checkpoint lacks the fixed final EMA of this measured retriever fit")


def seal_release(pack: Path, run: Path, out: Path) -> None:
    import torch

    if out.exists():
        raise FileExistsError(out)
    paths = {k: p.resolve(strict=True) for k, p in {
        "checkpoint": run / "final.pt", "last": run / "last.pt", "status": run / "status.json",
        "fit_guard": pack / "fit_guard.json",
    }.items()}
    guard = checked_guard(paths["fit_guard"])
    status = read_json(paths["status"])
    fit = binding(paths["fit_guard"], guard, status["steps"])
    if status["done"] is not True or status["culled"] is not False or status["step"] != status["steps"]:
        raise ValueError("cannot release an incomplete or culled PMI fit")
    last = torch.load(paths["last"], map_location="cpu", weights_only=False, mmap=True)
    admit_recipe(last["recipe"])
    check_checkpoint(last, fit, guard["cohort_sha256"])
    del last
    final = torch.load(paths["checkpoint"], map_location="cpu", weights_only=False, mmap=True)
    check_checkpoint(final, fit, guard["cohort_sha256"])
    proof = receipt.receipt(paths, {"cohort_sha256": guard["cohort_sha256"], "fit": fit,
                                    "no_synthetic": True, "from_scratch": True})
    proof.update(format=FORMAT, paths={k: str(p) for k, p in paths.items()})
    receipt.write(out, proof)


def verify_release(release: Path) -> dict:
    meta = read_json(release)
    config = meta["config"]
    if (meta.get("format") != FORMAT or config.get("no_synthetic") is not True or config.get("from_scratch") is not True):
        raise ValueError("PMI scoring requires a fresh measured-only retriever release")
    fit = config["fit"]
    paths = {k: require_digest(Path(meta["paths"][k]), meta["inputs"][k])
             for k in ("checkpoint", "fit_guard", "status")}
    guard = checked_guard(paths["fit_guard"])
    status = read_json(paths["status"])
    if (fit != binding(paths["fit_guard"], guard, status["steps"]) or config["cohort_sha256"] != guard["cohort_sha256"]
            or status["done"] is not True or status["culled"] is not False or status["step"] != status["steps"]):
        raise ValueError("PMI release, guard and completed fit disagree")
    return paths | {"manifest": meta, "binding": fit, "fit_recipients_sha256": fit["fit_recipients_sha256"],
                    "stamp": receipt.file_digest(release)}
