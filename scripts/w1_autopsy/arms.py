"""Define feature-family interventions from the released boosters' own feature headers."""

from __future__ import annotations

import json
from pathlib import Path

ARM_NAMES = {"full": "e-m1:mk", "nopop": "e-m1-nopop-r300:mk", "noprov": "e-m1-noprov:mk"}
FAMILIES = ("exact_library", "neighbor_analog", "omni", "inverse", "forward", "popularity", "structure_slate")
OMNI_SUBFAMILIES = ("kinetic_ll", "comparative_r")


def feature_names(path: Path) -> list[str]:
    with path.open() as src:
        for line in src:
            if line.startswith("feature_names="):
                return line.removeprefix("feature_names=").split()
            if line.startswith("Tree="):
                break
    raise ValueError(f"booster feature header is absent: {path}")


def family_plan(lab: Path) -> tuple[dict, dict[str, Path | list[Path]]]:
    prep = lab / "variants/mk/prep.json"
    prepared = json.loads(prep.read_text())["names"]
    archives, sources = {}, {"mk_prep": prep}
    for name, arm in ARM_NAMES.items():
        path = lab / "arms" / arm
        folds = [path / f"fold{i}.txt" for i in range(5)]
        fields = feature_names(folds[0])
        if any(feature_names(p) != fields for p in folds[1:]):
            raise ValueError(f"{name} archived folds disagree on the feature contract")
        archives[name] = fields
        sources[f"{name}_archive_fit"] = path / "fit.json"
        sources[f"{name}_archive_oof"] = path / "oof.npy"
        sources[f"{name}_archive_boosters"] = folds

    full, nopop, noprov = (archives[a] for a in ARM_NAMES)
    if full != prepared or len(full) != 184 or len(nopop) != 156 or len(noprov) != 139:
        raise ValueError("archive columns do not match the 184/156/139 release contracts")
    if (nopop != [x for x in full if x in nopop]
            or noprov != [x for x in nopop if x in noprov]):
        raise ValueError("historical masks are not nested feature subsets in release order")

    prefixes = {"exact_library": ("lib_",), "neighbor_analog": ("anb_",), "omni": ("omni_",),
                "inverse": ("inv_", "xe_", "joint_"), "forward": ("fwd_",)}
    groups = {group: [c for c in full if c.startswith(p)] for group, p in prefixes.items()}
    groups["popularity"] = [c for c in full if c not in nopop]
    groups["structure_slate"] = [c for c in nopop if c not in noprov]
    assigned = [c for group in groups.values() for c in group]
    if len(set(assigned)) != len(full) or sorted(assigned) != sorted(full):
        raise ValueError("an active archived ranker column has no unique feature-family assignment")

    omni = groups["omni"]
    groups["kinetic_ll"] = [c for c in omni if c.startswith(("omni_ll", "omni_spec_"))]
    groups["comparative_r"] = [c for c in omni if c.startswith(("omni_r_cell", "omni_r_list"))]
    aliases = [c for c in omni if c.startswith("omni_total")]
    if sum(map(len, [groups[g] for g in OMNI_SUBFAMILIES])) + len(aliases) != len(omni):
        raise ValueError("Omni LL/R/total channel classification changed")

    subsets = {name: cols for name, cols in archives.items()}
    logical = {}
    for group in (*FAMILIES, *OMNI_SUBFAMILIES):
        subset = groups[group]
        only = f"only-{group}"
        subsets[only] = subset
        removed = {*subset, *(aliases if group in OMNI_SUBFAMILIES else ())}
        logical[group] = {"standalone_full": only, "standalone_nopop": only if group != "popularity" else None}
        for arm in ("full", "nopop"):
            mask = [c for c in archives[arm] if c not in removed]
            current = next((k for k, v in subsets.items() if v == mask), None)
            ident = current or f"{arm}-without-{group}"
            subsets[ident] = mask
            logical[group][f"drop_{arm}"] = ident
    return {
        "subsets": subsets, "feature_groups": groups, "logical": logical,
        "omni_total_aliases": aliases, "archived": list(archives),
        "absent_from_models": ["DreaMS", "Spec2FP", "writer +2q"],
    }, sources
