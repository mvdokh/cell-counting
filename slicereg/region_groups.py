"""Group Allen atlas regions into major divisions and sensory / motor classes."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .export import NOT_REGIONS

# Major divisions matched by deepest Allen parent id on a structure's path.
# Brainstem here means hindbrain (pons + medulla), separate from midbrain.
# Thalamus and cerebellum are left in Other.
MAJOR_DIVISIONS = (
    ("Cortex", ("CTX",)),
    ("Cerebral nuclei", ("STR", "PAL")),
    ("Hypothalamus", ("HY",)),
    ("Midbrain", ("MB",)),
    ("Brainstem", ("HB",)),
)
MAJOR_OTHER = "Other"
MAJOR_ORDER = [label for label, _ in MAJOR_DIVISIONS] + [MAJOR_OTHER]
TOP_REGIONS_IN_FIGURE = 30

# Parent acronyms whose descendants count as sensory or motor. Overlaps are rare;
# if both match, sensory wins. Everything else is Other (including IRt/PCRt).
SENSORY_PARENTS = (
    "SS", "SSp", "SSs", "VIS", "AUD", "OLF", "GU", "VISC",
    "PSV", "SPVC", "SPVI", "SPVO", "NTS", "CU", "GR",
    "DC", "VCO", "DCO", "PB",
    "VPM", "VPL", "LGd", "MG", "LP", "PO",
)
MOTOR_PARENTS = (
    "MO", "MOp", "MOs",
    "III", "IV", "V", "VI", "VII", "XII", "AMB",
    "RN", "SNr", "SNc", "GRN", "PGRNd", "PGRNl",
    "CBX", "CBN", "FN", "IP", "DN",
    "STR", "PAL",
)
FUNCTION_ORDER = ("Sensory", "Motor", "Other")
FUNCTION_COLORS = {"Sensory": "#4c72b0", "Motor": "#dd8452", "Other": "#999999"}
MAJOR_COLORS = {
    "Cortex": "#e41a1c",
    "Cerebral nuclei": "#ff7f00",
    "Hypothalamus": "#f781bf",
    "Midbrain": "#377eb8",
    "Brainstem": "#4daf4a",
    "Other": "#999999",
}


def _by_acronym(structures: list[dict]) -> dict[str, dict]:
    return {str(s["acronym"]): s for s in structures if s.get("acronym")}


def _by_id(structures: list[dict]) -> dict[int, dict]:
    return {int(s["id"]): s for s in structures if "id" in s}


def _descendant_ids(parent_ids: set[int], structures: list[dict]) -> set[int]:
    """Every structure whose path includes any parent id (parents included)."""
    out: set[int] = set()
    for s in structures:
        path = s.get("structure_id_path") or [s["id"]]
        if any(pid in parent_ids for pid in path):
            out.add(int(s["id"]))
    return out


@lru_cache(maxsize=8)
def group_maps(atlas_name: str) -> dict:
    """Cached id→division / id→function maps for one BrainGlobe atlas name."""
    from .atlas import atlas_structures

    structures = atlas_structures(atlas_name)
    by_acr = _by_acronym(structures)
    major_by_id: dict[int, str] = {}
    for label, acronyms in MAJOR_DIVISIONS:
        for acr in acronyms:
            s = by_acr.get(acr)
            if s is not None:
                major_by_id[int(s["id"])] = label

    def expand(acronyms: tuple[str, ...]) -> set[int]:
        parents = {int(by_acr[a]["id"]) for a in acronyms if a in by_acr}
        return _descendant_ids(parents, structures)

    return {
        "by_id": _by_id(structures),
        "by_acronym": by_acr,
        "major_by_id": major_by_id,
        "sensory_ids": expand(SENSORY_PARENTS),
        "motor_ids": expand(MOTOR_PARENTS),
    }


def major_division_for(structure: dict | None, major_by_id: dict[int, str]) -> str:
    """Deepest matching major division on the structure path, or Other."""
    if not structure:
        return MAJOR_OTHER
    path = structure.get("structure_id_path") or [structure.get("id")]
    label = MAJOR_OTHER
    for pid in path:
        if pid in major_by_id:
            label = major_by_id[pid]
    return label


def function_class_for(region_id: int, sensory_ids: set[int], motor_ids: set[int]) -> str:
    rid = int(region_id)
    if rid in sensory_ids:
        return "Sensory"
    if rid in motor_ids:
        return "Motor"
    return "Other"


def annotate_region_groups(cells: pd.DataFrame, atlas_name: str) -> pd.DataFrame:
    """Copy of ``cells`` with ``major_division`` and ``function_class`` columns."""
    maps = group_maps(atlas_name)
    by_id, by_acr = maps["by_id"], maps["by_acronym"]
    major_by_id = maps["major_by_id"]
    sensory_ids, motor_ids = maps["sensory_ids"], maps["motor_ids"]

    out = cells.copy()
    majors, functions = [], []
    has_id = "region_id" in out.columns
    for row in out.itertuples(index=False):
        acr = str(getattr(row, "region_acronym", "") or "")
        if acr in NOT_REGIONS:
            majors.append(MAJOR_OTHER)
            functions.append("Other")
            continue
        rid = int(getattr(row, "region_id")) if has_id else None
        structure = by_id.get(rid) if rid else None
        if structure is None:
            structure = by_acr.get(acr)
            rid = int(structure["id"]) if structure else 0
        majors.append(major_division_for(structure, major_by_id))
        functions.append(function_class_for(rid or 0, sensory_ids, motor_ids))
    out["major_division"] = majors
    out["function_class"] = functions
    return out


def count_by_group(cells: pd.DataFrame, column: str, order: list[str] | tuple[str, ...]
                   ) -> pd.DataFrame:
    """Counts for ``column`` in fixed ``order`` (zeros for empty bins)."""
    inside = cells[~cells["region_acronym"].isin(NOT_REGIONS)] if "region_acronym" in cells else cells
    counts = inside[column].value_counts() if len(inside) else pd.Series(dtype=int)
    rows = [{"group": g, "cells": int(counts.get(g, 0))} for g in order]
    table = pd.DataFrame(rows)
    total = max(len(cells), 1)
    table["percent_of_cells"] = (100 * table["cells"] / total).round(2)
    return table


def top_regions_in_division(cells: pd.DataFrame, division: str, limit: int = 12
                            ) -> pd.DataFrame:
    """Top leaf regions (by count) inside one major division."""
    from .export import top_regions

    subset = cells[cells["major_division"] == division]
    if not len(subset):
        return top_regions(subset)
    return top_regions(subset).head(limit)


def draw_division_figure(fig, cells: pd.DataFrame, atlas_name: str) -> bool:
    """Draw divisions and top regions as percent of all counted cells.

    Left: major-division share. Right: top leaf regions, colored by division.
    Returns False when there are no cells in named atlas regions.
    """
    from matplotlib.patches import Patch

    from .export import top_regions

    annotated = annotate_region_groups(cells, atlas_name)
    inside = annotated[~annotated["region_acronym"].isin(NOT_REGIONS)]
    if not len(inside):
        ax = fig.subplots()
        ax.text(0.5, 0.5, "No cells in named regions yet.", ha="center", va="center")
        ax.set_axis_off()
        return False

    total = max(len(annotated), 1)
    major = count_by_group(annotated, "major_division", MAJOR_ORDER)
    top = top_regions(inside).head(TOP_REGIONS_IN_FIGURE)
    # Map each ranked region back to its major division (same acronym → same group).
    div_by_acr = (inside.drop_duplicates("region_acronym")
                  .set_index("region_acronym")["major_division"])
    top = top.copy()
    top["major_division"] = top["region_acronym"].map(div_by_acr).fillna(MAJOR_OTHER)
    top["percent_of_cells"] = (100.0 * top["cells"] / total).round(2)

    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 2.2])
    ax_div = fig.add_subplot(gs[0, 0])
    ax_reg = fig.add_subplot(gs[0, 1])

    # High → low so the largest division sits at the top.
    div = major.iloc[::-1]
    ax_div.barh(div["group"], div["percent_of_cells"],
                color=[MAJOR_COLORS.get(g, "#999999") for g in div["group"]])
    ax_div.set_xlabel("% of cells")
    ax_div.set_title("By division")
    ax_div.spines[["top", "right"]].set_visible(False)
    ax_div.margins(y=0.04)

    reg = top.iloc[::-1]
    colors = [MAJOR_COLORS.get(d, "#999999") for d in reg["major_division"]]
    ax_reg.barh(reg["region_acronym"].astype(str), reg["percent_of_cells"], color=colors)
    ax_reg.set_xlabel("% of cells")
    ax_reg.set_title(f"Top {len(top)} regions")
    ax_reg.tick_params(axis="y", labelsize=8)
    ax_reg.spines[["top", "right"]].set_visible(False)
    ax_reg.margins(y=0.01)
    present = [d for d in MAJOR_ORDER if d in set(top["major_division"])]
    ax_reg.legend(handles=[Patch(facecolor=MAJOR_COLORS[d], label=d) for d in present],
                  loc="lower right", fontsize=8, frameon=False)
    return True


def save_division_plots(cells: pd.DataFrame, atlas_name: str, path) -> None:
    """Write the major-division / top-region percent figure."""
    from pathlib import Path

    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.0, 6.0), layout="constrained")
    draw_division_figure(fig, cells, atlas_name)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    fig.clear()
