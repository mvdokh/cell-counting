#!/usr/bin/env python3
"""Fast QuickNII Alignment Checker GUI (Allen CCFv3 25 um overlay ON by default).

Designed for rapid visual QA of QuickNII brain series (including outputs from
``scripts/allen_to_quicknii.py`` or any folder containing QuickNII ``.json`` / ``.xml``
anchoring files).

Features:
  - Atlas region boundaries ON by default (toggleable fill, CCF template blend, blink)
  - Instant section stepping (Left/Right, A/D, mouse wheel, slider) with background prefetch
  - Quick brain switching across an entire multi-brain root folder (Up/Down, [ / ], dropdown)
  - Live region acronym, full name, and CCF coordinates under the mouse cursor
  - Optional contrast auto-stretch for dim fluorescent / S2P sections
  - Lightweight per-slice QA tagging (1=Good, 2=Check, 3=Bad, Backspace=Clear) saved to ``alignment_qa.csv``

Usage:
    python scripts/check_quicknii_alignment.py "E:\\allen_quicknii"
    python scripts/check_quicknii_alignment.py "E:\\allen_quicknii\\ihc\\100141805"
    python scripts/check_quicknii_alignment.py
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

# Ensure repo root is importable when invoked as `python scripts/check_quicknii_alignment.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from slicereg.atlas import Atlas

CCF_SHAPE_ASR = (528, 320, 456)  # (AP, DV, ML) in 25 um voxels
VOXEL_UM = 25.0
BREGMA_AP_MM = 5.40  # approximate Allen CCFv3 bregma AP position in mm
ANCHOR_KEYS = ("ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz")

# High-contrast outline color presets (RGB). Special sentinels: "auto" and "atlas".
OUTLINE_COLORS: dict[str, tuple[int, int, int] | str] = {
    "Auto (High Contrast)": "auto",
    "Yellow": (255, 240, 0),
    "Red": (235, 35, 35),
    "Cyan": (0, 245, 255),
    "Magenta": (255, 40, 220),
    "White": (255, 255, 255),
    "Black": (0, 0, 0),
    "Atlas Colors": "atlas",
}

ALIGNMENT_MODES: dict[str, str] = {
    "QuickNII (.json/.xml)": "quicknii",
    "Allen Original (2D+3D)": "allen",
    "Compare (QuickNII + Allen)": "compare",
}


@dataclass(frozen=True)
class AllenSectionMeta:
    """Raw Allen API alignment metadata loaded from ``<dataset_id>_info.json``."""

    section_id: int
    section_number: int
    section_thickness: float
    orig_width: int
    orig_height: int
    alignment2d: dict[str, Any]
    alignment3d: dict[str, Any]


@dataclass(frozen=True)
class QuickNIISlice:
    """One section entry parsed from a QuickNII JSON or XML file."""

    filename: str
    image_path: Path
    nr: int
    width: int
    height: int
    anchoring: tuple[float, float, float, float, float, float, float, float, float]
    allen: AllenSectionMeta | None = None


@dataclass
class QuickNIIBrain:
    """One brain series (folder + descriptor file + ordered slices)."""

    label: str
    experiment_type: str
    dataset_id: str
    descriptor_path: Path
    slices: list[QuickNIISlice]


def parse_quicknii_json(json_path: Path) -> list[QuickNIISlice]:
    """Parse a QUINT / QuickNII JSON file into ordered ``QuickNIISlice`` records."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "slices" not in data:
        raise ValueError(f"Not a QuickNII JSON file: {json_path}")
    out: list[QuickNIISlice] = []
    for idx, row in enumerate(data["slices"]):
        anc = row.get("anchoring")
        if not anc or len(anc) != 9:
            continue
        fname = str(row["filename"])
        out.append(
            QuickNIISlice(
                filename=fname,
                image_path=json_path.parent / fname,
                nr=int(row.get("nr", idx + 1)),
                width=int(row.get("width", 0)),
                height=int(row.get("height", 0)),
                anchoring=tuple(float(v) for v in anc),  # type: ignore[arg-type]
            )
        )
    out.sort(key=lambda s: (s.nr, s.filename))
    return out


def parse_quicknii_xml(xml_path: Path) -> list[QuickNIISlice]:
    """Parse a QuickNII XML file (tolerating both ``&amp;`` and bare ``&`` in anchoring)."""
    raw = xml_path.read_text(encoding="utf-8")
    raw = re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#)", "&amp;", raw)
    root = ET.fromstring(raw)
    if root.tag != "series":
        raise ValueError(f"Not a QuickNII XML file: {xml_path}")
    out: list[QuickNIISlice] = []
    for idx, elem in enumerate(root.findall("slice")):
        anc_str = elem.attrib.get("anchoring", "")
        kv: dict[str, float] = {}
        for part in anc_str.split("&"):
            if "=" in part:
                k, v = part.split("=", 1)
                kv[k.strip()] = float(v.strip())
        if not all(k in kv for k in ANCHOR_KEYS):
            continue
        fname = elem.attrib["filename"]
        out.append(
            QuickNIISlice(
                filename=fname,
                image_path=xml_path.parent / fname,
                nr=int(elem.attrib.get("nr", idx + 1)),
                width=int(float(elem.attrib.get("width", 0))),
                height=int(float(elem.attrib.get("height", 0))),
                anchoring=tuple(kv[k] for k in ANCHOR_KEYS),  # type: ignore[arg-type]
            )
        )
    out.sort(key=lambda s: (s.nr, s.filename))
    return out


def load_allen_info(folder: Path, dataset_id: str) -> tuple[dict[int, AllenSectionMeta], dict[int, AllenSectionMeta]]:
    """Load raw Allen ``Alignment2d + Alignment3d`` metadata from ``<dataset_id>_info.json``.

    Returns ``(by_section_id, by_section_number)`` lookup maps; both are empty if no
    matching ``*_info.json`` file exists or lacks 3D alignment.
    """
    candidates = [folder / f"{dataset_id}_info.json"]
    if not candidates[0].is_file():
        candidates = sorted(folder.glob("*_info.json"))
    if not candidates or not candidates[0].is_file():
        return {}, {}
    try:
        raw = json.loads(candidates[0].read_text(encoding="utf-8"))
    except Exception:
        return {}, {}

    # Support both raw SectionDataSet dict (our script) and Allen API wrapper {"msg": [ds]} (upstream allen2quicknii).
    if isinstance(raw, dict) and "msg" in raw and isinstance(raw["msg"], list) and raw["msg"]:
        ds = raw["msg"][0]
    elif isinstance(raw, dict):
        ds = raw
    else:
        return {}, {}

    a3d = ds.get("alignment3d")
    thickness = ds.get("section_thickness")
    if not a3d or thickness is None:
        return {}, {}

    by_id: dict[int, AllenSectionMeta] = {}
    by_nr: dict[int, AllenSectionMeta] = {}
    for sec in ds.get("section_images", []):
        a2d = sec.get("alignment2d")
        if not a2d or not sec.get("width") or not sec.get("height"):
            continue
        meta = AllenSectionMeta(
            section_id=int(sec["id"]),
            section_number=int(sec["section_number"]),
            section_thickness=float(thickness),
            orig_width=int(sec["width"]),
            orig_height=int(sec["height"]),
            alignment2d=a2d,
            alignment3d=a3d,
        )
        by_id[meta.section_id] = meta
        by_nr[meta.section_number] = meta
    return by_id, by_nr


def _attach_allen_meta(slices: list[QuickNIISlice], folder: Path, dataset_id: str) -> list[QuickNIISlice]:
    """Attach ``AllenSectionMeta`` to slices when ``*_info.json`` is present alongside QuickNII files."""
    by_id, by_nr = load_allen_info(folder, dataset_id)
    if not by_id and not by_nr:
        return slices
    attached: list[QuickNIISlice] = []
    for sl in slices:
        meta = None
        m = re.match(r"^(\d+)_s\d+", sl.filename)
        if m:
            meta = by_id.get(int(m.group(1)))
        if meta is None:
            meta = by_nr.get(sl.nr)
        if meta is not None:
            attached.append(
                QuickNIISlice(
                    filename=sl.filename,
                    image_path=sl.image_path,
                    nr=sl.nr,
                    width=sl.width,
                    height=sl.height,
                    anchoring=sl.anchoring,
                    allen=meta,
                )
            )
        else:
            attached.append(sl)
    return attached


def discover_brains(root_path: Path) -> list[QuickNIIBrain]:
    """Discover all QuickNII brains under a root folder, single brain folder, or descriptor file."""
    root_path = Path(root_path)
    candidates: list[Path] = []

    if root_path.is_file():
        candidates = [root_path]
        base_root = root_path.parent
    elif root_path.is_dir():
        base_root = root_path
        # Group descriptors by parent directory; prefer .json over .xml when both exist.
        by_dir: dict[Path, list[Path]] = {}
        for p in sorted(root_path.rglob("*")):
            if not p.is_file():
                continue
            low = p.name.lower()
            if low.endswith("_info.json") or low in ("summary.json", "project.json", "slicereg_experiment.json"):
                continue
            if p.suffix.lower() in (".json", ".xml"):
                by_dir.setdefault(p.parent, []).append(p)
        for folder in sorted(by_dir):
            files = by_dir[folder]
            jsons = [f for f in files if f.suffix.lower() == ".json"]
            xmls = [f for f in files if f.suffix.lower() == ".xml"]
            # Pick descriptor matching folder name first if available.
            chosen = None
            for group in (jsons, xmls):
                for f in group:
                    if f.stem == folder.name:
                        chosen = f
                        break
                if chosen is not None:
                    break
            if chosen is None:
                chosen = (jsons or xmls)[0]
            candidates.append(chosen)
    else:
        raise FileNotFoundError(f"Path not found: {root_path}")

    brains: list[QuickNIIBrain] = []
    for desc in candidates:
        try:
            slices = (
                parse_quicknii_json(desc)
                if desc.suffix.lower() == ".json"
                else parse_quicknii_xml(desc)
            )
        except Exception:
            continue
        if not slices:
            continue
        # Keep only descriptors whose slice images actually exist (at least one).
        existing = [s for s in slices if s.image_path.is_file()]
        if not existing:
            continue

        rel = desc.parent.relative_to(base_root) if desc.parent != base_root else Path(desc.stem)
        parts = rel.parts
        if len(parts) >= 2:
            exp_type, ds_id = parts[-2], parts[-1]
            label = f"{exp_type} / {ds_id}"
        else:
            exp_type = desc.parent.parent.name if desc.parent.parent != desc.parent else "series"
            ds_id = desc.stem
            label = ds_id

        existing = _attach_allen_meta(existing, desc.parent, ds_id)

        brains.append(
            QuickNIIBrain(
                label=label,
                experiment_type=exp_type,
                dataset_id=ds_id,
                descriptor_path=desc,
                slices=existing,
            )
        )
    return brains


def _sample_atlas_from_asr_voxels(
    atlas: Atlas,
    ap_f: np.ndarray,
    dv_f: np.ndarray,
    ml_f: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lookup ``(annotation, template, coords_um)`` in BrainGlobe ASR voxel space."""
    out_h, out_w = ap_f.shape
    n_ap, n_dv, n_ml = atlas.annotation.shape

    ap_i = np.floor(ap_f).astype(np.int32)
    dv_i = np.floor(dv_f).astype(np.int32)
    ml_i = np.floor(ml_f).astype(np.int32)

    valid = (
        (ap_i >= 0) & (ap_i < n_ap)
        & (dv_i >= 0) & (dv_i < n_dv)
        & (ml_i >= 0) & (ml_i < n_ml)
    )

    ann = np.zeros((out_h, out_w), dtype=atlas.annotation.dtype)
    tmpl = np.zeros((out_h, out_w), dtype=np.uint8)
    if valid.any():
        vi = ap_i[valid]
        vj = dv_i[valid]
        vk = ml_i[valid]
        ann[valid] = atlas.annotation[vi, vj, vk]
        t_vals = atlas.template[vi, vj, vk]
        t_max = float(atlas.template.max()) or 1.0
        tmpl[valid] = np.clip(t_vals * (255.0 / t_max), 0, 255).astype(np.uint8)

    coords_um = np.stack([ap_f * VOXEL_UM, dv_f * VOXEL_UM, ml_f * VOXEL_UM], axis=-1)
    return ann, tmpl, coords_um


def sample_quicknii_atlas(
    atlas: Atlas,
    anchoring: tuple[float, ...],
    out_w: int,
    out_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample CCFv3 ``(annotation, template, ap_dv_ml_um)`` directly on the QuickNII plane.

    QuickNII maps image pixel ``(x, y)`` of size ``(out_w, out_h)`` to RAS 25 um voxels:
        q = O + ((x + 0.5) / out_w) * U + ((y + 0.5) / out_h) * V
    and BrainGlobe ``allen_mouse_25um`` ASR ``[528, 320, 456]`` indices are:
        ap = 528 - q_y,  dv = 320 - q_z,  ml = 456 - q_x
    """
    a = np.asarray(anchoring, dtype=np.float32)
    o, u, v = a[:3], a[3:6], a[6:9]

    fx = (np.arange(out_w, dtype=np.float32) + 0.5) / float(out_w)
    fy = (np.arange(out_h, dtype=np.float32) + 0.5) / float(out_h)

    qx = o[0] + fx[None, :] * u[0] + fy[:, None] * v[0]
    qy = o[1] + fx[None, :] * u[1] + fy[:, None] * v[1]
    qz = o[2] + fx[None, :] * u[2] + fy[:, None] * v[2]

    n_ap, n_dv, n_ml = atlas.annotation.shape
    return _sample_atlas_from_asr_voxels(
        atlas,
        float(n_ap) - qy,
        float(n_dv) - qz,
        float(n_ml) - qx,
    )


def sample_allen_original_atlas(
    atlas: Atlas,
    allen: AllenSectionMeta,
    out_w: int,
    out_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample CCFv3 directly from raw Allen ``Alignment2d (tsv) + Alignment3d (tvr)`` metadata.

    Maps each pixel directly via Allen's native PIR micron transform (independent of QuickNII):
      1) (src_x, src_y) -> section volume (vx, vy, vz = section_number * thickness) via tsv
      2) (vx, vy, vz) -> Allen PIR microns (P, I, R) via tvr
      3) Allen PIR microns -> BrainGlobe ASR 25 um voxels: ap = P/25, dv = I/25, ml = 456 - R/25
    """
    a2d = allen.alignment2d
    a3d = allen.alignment3d

    sx = ((np.arange(out_w, dtype=np.float32) + 0.5) / float(out_w)) * float(allen.orig_width)
    sy = ((np.arange(out_h, dtype=np.float32) + 0.5) / float(out_h)) * float(allen.orig_height)

    vx = np.float32(a2d["tsv_00"]) * sx[None, :] + np.float32(a2d["tsv_01"]) * sy[:, None] + np.float32(a2d["tsv_04"])
    vy = np.float32(a2d["tsv_02"]) * sx[None, :] + np.float32(a2d["tsv_03"]) * sy[:, None] + np.float32(a2d["tsv_05"])
    vz = np.float32(float(allen.section_number) * float(allen.section_thickness))

    p_um = np.float32(a3d["tvr_00"]) * vx + np.float32(a3d["tvr_01"]) * vy + np.float32(a3d["tvr_02"]) * vz + np.float32(a3d["tvr_09"])
    i_um = np.float32(a3d["tvr_03"]) * vx + np.float32(a3d["tvr_04"]) * vy + np.float32(a3d["tvr_05"]) * vz + np.float32(a3d["tvr_10"])
    r_um = np.float32(a3d["tvr_06"]) * vx + np.float32(a3d["tvr_07"]) * vy + np.float32(a3d["tvr_08"]) * vz + np.float32(a3d["tvr_11"])

    n_ml = float(atlas.annotation.shape[2])
    inv_vox = np.float32(1.0 / VOXEL_UM)
    return _sample_atlas_from_asr_voxels(
        atlas,
        p_um * inv_vox,
        i_um * inv_vox,
        np.float32(n_ml) - r_um * inv_vox,
    )


def build_structure_color_lut(atlas: Atlas) -> dict[int, tuple[int, int, int]]:
    """Map Allen structure ID -> RGB uint8 triplet."""
    lut: dict[int, tuple[int, int, int]] = {0: (0, 0, 0)}
    for sid, info in atlas.structures.items():
        rgb = info.get("rgb_triplet") or [200, 200, 200]
        lut[int(sid)] = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
    return lut


def colorize_annotation(ann: np.ndarray, lut: dict[int, tuple[int, int, int]]) -> np.ndarray:
    """Fast unique-ID lookup from 2D annotation ID array to ``(H, W, 3)`` uint8 RGB."""
    uniq, inv = np.unique(ann, return_inverse=True)
    palette = np.array([lut.get(int(u), (220, 220, 220)) for u in uniq], dtype=np.uint8)
    return palette[inv].reshape(ann.shape[0], ann.shape[1], 3)


def annotation_edges(ann: np.ndarray, thickness: int = 1) -> np.ndarray:
    """Compute boolean region boundary mask from a 2D annotation label image."""
    edges = np.zeros(ann.shape, dtype=bool)
    edges[:, 1:] |= ann[:, 1:] != ann[:, :-1]
    edges[1:, :] |= ann[1:, :] != ann[:-1, :]
    if thickness > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness * 2 - 1, thickness * 2 - 1))
        edges = cv2.dilate(edges.astype(np.uint8), k) > 0
    return edges


def auto_stretch_rgb(rgb: np.ndarray) -> np.ndarray:
    """Gentle per-channel contrast stretch helpful for dim FISH/S2P slices."""
    out = np.empty_like(rgb)
    for c in range(3):
        ch = rgb[..., c]
        lo, hi = np.percentile(ch, (0.5, 99.7))
        if hi <= lo + 1.0:
            out[..., c] = ch
        else:
            out[..., c] = np.clip((ch.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    return out


def composite_slice(
    rgb: np.ndarray,
    ann: np.ndarray,
    tmpl: np.ndarray,
    ann_rgb: np.ndarray,
    *,
    show_atlas: bool = True,
    show_outlines: bool = True,
    outline_opacity: float = 0.9,
    outline_color: tuple[int, int, int] | str | None = "auto",
    outline_thickness: int = 1,
    fill_opacity: float = 0.0,
    template_opacity: float = 0.0,
    contrast_boost: bool = False,
) -> np.ndarray:
    """Composite histological RGB with optional CCFv3 outlines, region fill, and template."""
    base = auto_stretch_rgb(rgb) if contrast_boost else rgb
    if not show_atlas:
        return base

    out = base.astype(np.float32)

    if template_opacity > 0.0:
        t3 = np.repeat(tmpl[..., None].astype(np.float32), 3, axis=2)
        out = out * (1.0 - template_opacity) + t3 * template_opacity

    if fill_opacity > 0.0:
        inside = ann > 0
        if inside.any():
            out[inside] = out[inside] * (1.0 - fill_opacity) + ann_rgb[inside].astype(np.float32) * fill_opacity

    if show_outlines and outline_opacity > 0.0:
        edges = annotation_edges(ann, thickness=outline_thickness)
        if edges.any():
            if outline_color in (None, "atlas"):
                # Use bright atlas structure colors along boundaries.
                ec = np.maximum(ann_rgb[edges].astype(np.float32), 80.0)
            elif outline_color == "auto":
                # Brightfield (light background) -> crisp red; darkfield -> bright yellow.
                is_brightfield = float(np.median(base[::8, ::8])) > 140.0
                ec = np.asarray((235, 35, 35) if is_brightfield else (255, 240, 0), dtype=np.float32)
            else:
                ec = np.asarray(outline_color, dtype=np.float32)
            out[edges] = out[edges] * (1.0 - outline_opacity) + ec * outline_opacity

    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _segment_tissue_silhouette(rgb: np.ndarray) -> np.ndarray:
    """Fast outer brain tissue silhouette for live per-slice Dice/shift QA readout."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_med = float(np.median(border))
    if bg_med > 140.0:
        inv = np.clip(bg_med - gray.astype(np.float32), 0, 255).astype(np.uint8)
        blur = cv2.GaussianBlur(inv, (0, 0), 2.5)
        thr, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fg = (blur > max(float(thr) * 0.65, 10.0)).astype(np.uint8)
    else:
        mx = rgb.max(axis=2).astype(np.float32)
        bg_p90 = float(np.percentile(np.concatenate([mx[0, :], mx[-1, :], mx[:, 0], mx[:, -1]]), 90))
        sig = np.clip(mx - bg_p90, 0, 255).astype(np.uint8)
        blur = cv2.GaussianBlur(sig, (0, 0), 2.5)
        nz = blur[blur > 4]
        if nz.size < 100:
            return np.zeros((h, w), dtype=bool)
        fg = (blur > max(6.0, min(float(np.percentile(nz, 15)), 18.0))).astype(np.uint8)

    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 1:
        return np.zeros((h, w), dtype=bool)
    areas = [(int(stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, n)]
    max_area = max(a for a, _ in areas)
    keep = np.zeros((h, w), dtype=np.uint8)
    for a, i in areas:
        if a >= 0.05 * max_area:
            keep[labels == i] = 1
    _, l2, _, _ = cv2.connectedComponentsWithStats(1 - keep, connectivity=8)
    ext = set(np.unique(np.concatenate([l2[0, :], l2[-1, :], l2[:, 0], l2[:, -1]])))
    ext.discard(0)
    filled = np.ones((h, w), dtype=bool)
    for lbl in ext:
        filled[l2 == lbl] = False
    return filled


def compute_slice_alignment_metrics(rgb: np.ndarray, ann: np.ndarray) -> tuple[float, float]:
    """Compute per-slice ``(dice, shift)`` on a ~320 px downsample (takes <3 ms)."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 320.0 / float(max(w, h)))
    sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    rgb_s = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
    ann_s = cv2.resize((ann > 0).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) if scale < 1.0 else (ann > 0).astype(np.uint8)

    t_mask = _segment_tissue_silhouette(rgb_s)
    _, l2, _, _ = cv2.connectedComponentsWithStats(1 - ann_s, connectivity=8)
    ext = set(np.unique(np.concatenate([l2[0, :], l2[-1, :], l2[:, 0], l2[:, -1]])))
    ext.discard(0)
    a_mask = np.ones((sh, sw), dtype=bool)
    for lbl in ext:
        a_mask[l2 == lbl] = False

    inter = int(np.count_nonzero(t_mask & a_mask))
    denom = int(np.count_nonzero(t_mask)) + int(np.count_nonzero(a_mask))
    dice = (2.0 * inter / denom) if denom > 0 else 0.0
    shift = 1.0
    if t_mask.any() and a_mask.any():
        ty, tx = np.nonzero(t_mask)
        ay, ax = np.nonzero(a_mask)
        bw = max(float(ax.max() - ax.min()), 1.0)
        shift = float(np.hypot(tx.mean() - ax.mean(), ty.mean() - ay.mean()) / bw)
    return dice, shift


def load_slice_bundle(
    atlas: Atlas,
    color_lut: dict[int, tuple[int, int, int]],
    sl: QuickNIISlice,
    max_render_dim: int = 1600,
) -> dict[str, Any]:
    """Load JPEG, downsample to display size, and sample the exact CCFv3 plane."""
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(sl.image_path) as im:
        im_rgb = im.convert("RGB")
        orig_w, orig_h = im_rgb.size
        scale = min(1.0, float(max_render_dim) / float(max(orig_w, orig_h)))
        rw = max(1, int(round(orig_w * scale)))
        rh = max(1, int(round(orig_h * scale)))
        if (rw, rh) != (orig_w, orig_h):
            im_rgb = im_rgb.resize((rw, rh), Image.Resampling.BILINEAR)
        rgb = np.asarray(im_rgb, dtype=np.uint8)

    ann, tmpl, coords_um = sample_quicknii_atlas(atlas, sl.anchoring, rgb.shape[1], rgb.shape[0])
    ann_rgb = colorize_annotation(ann, color_lut)
    slice_dice, slice_shift = compute_slice_alignment_metrics(rgb, ann)

    allen_ann = None
    allen_tmpl = None
    allen_ann_rgb = None
    allen_coords_um = None
    max_diff_um = None
    if sl.allen is not None:
        allen_ann, allen_tmpl, allen_coords_um = sample_allen_original_atlas(
            atlas, sl.allen, rgb.shape[1], rgb.shape[0]
        )
        allen_ann_rgb = colorize_annotation(allen_ann, color_lut)
        max_diff_um = float(np.max(np.abs(coords_um - allen_coords_um)))

    # Center AP position (mm) for quick status display.
    cy, cx = rgb.shape[0] // 2, rgb.shape[1] // 2
    center_ap_mm = float(coords_um[cy, cx, 0]) / 1000.0
    return {
        "rgb": rgb,
        "ann": ann,
        "tmpl": tmpl,
        "ann_rgb": ann_rgb,
        "coords_um": coords_um,
        "slice_dice": slice_dice,
        "slice_shift": slice_shift,
        "allen_ann": allen_ann,
        "allen_tmpl": allen_tmpl,
        "allen_ann_rgb": allen_ann_rgb,
        "allen_coords_um": allen_coords_um,
        "max_diff_um": max_diff_um,
        "orig_size": (orig_w, orig_h),
        "center_ap_mm": center_ap_mm,
    }


def make_slice_qa_key(brain: QuickNIIBrain, sl: QuickNIISlice) -> str:
    """Stable per-slice key ``experiment_type/dataset_id/filename`` for ``alignment_qa.csv``."""
    return f"{brain.experiment_type}/{brain.dataset_id}/{sl.filename}"


def _load_qa_csv(qa_path: Path) -> dict[str, dict[str, Any]]:
    """Load saved per-slice QA statuses ``{slice_key: {"status": ..., "dice": ..., "shift": ...}}``."""
    out: dict[str, dict[str, Any]] = {}
    if not qa_path.is_file():
        return out
    try:
        with open(qa_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = row.get("slice_key")
                status = row.get("status")
                if key and status:
                    entry: dict[str, Any] = {"status": status}
                    if row.get("dice"):
                        try:
                            entry["dice"] = float(row["dice"])
                        except ValueError:
                            pass
                    if row.get("shift"):
                        try:
                            entry["shift"] = float(row["shift"])
                        except ValueError:
                            pass
                    out[key] = entry
    except Exception:
        pass
    return out


def _save_qa_csv(qa_path: Path, qa_map: dict[str, dict[str, Any]], brains: list[QuickNIIBrain]) -> None:
    """Persist per-slice QA statuses to ``alignment_qa.csv``."""
    meta_by_key: dict[str, tuple[QuickNIIBrain, QuickNIISlice]] = {}
    for b in brains:
        for sl in b.slices:
            meta_by_key[make_slice_qa_key(b, sl)] = (b, sl)

    tmp = qa_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "slice_key",
                "experiment_type",
                "dataset_id",
                "filename",
                "nr",
                "status",
                "dice",
                "shift",
                "descriptor",
            ],
        )
        writer.writeheader()
        for key in sorted(qa_map):
            entry = qa_map[key]
            pair = meta_by_key.get(key)
            if pair is not None:
                b, sl = pair
                exp_t, ds_id, fname, nr, desc = b.experiment_type, b.dataset_id, sl.filename, sl.nr, str(b.descriptor_path)
            else:
                parts = key.split("/")
                exp_t = parts[0] if len(parts) >= 3 else ""
                ds_id = parts[1] if len(parts) >= 3 else ""
                fname = parts[-1] if parts else ""
                nr, desc = "", ""
            writer.writerow(
                {
                    "slice_key": key,
                    "experiment_type": exp_t,
                    "dataset_id": ds_id,
                    "filename": fname,
                    "nr": nr,
                    "status": entry.get("status", ""),
                    "dice": f"{entry['dice']:.4f}" if "dice" in entry else "",
                    "shift": f"{entry['shift']:.4f}" if "shift" in entry else "",
                    "descriptor": desc,
                }
            )
    tmp.replace(qa_path)


def run_gui(
    initial_path: Path | None = None,
    atlas_name: str = "allen_mouse_25um",
    max_render_dim: int = 1600,
    initial_mode: str = "quicknii",
) -> int:
    """Launch the PyQt6 alignment QA viewer."""
    import webbrowser
    from PyQt6.QtCore import Qt, QPointF, pyqtSignal
    from PyQt6.QtGui import QAction, QImage, QKeySequence, QPainter, QPixmap, QShortcut, QWheelEvent
    from PyQt6.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QFileDialog,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QSlider,
        QStatusBar,
        QVBoxLayout,
        QWidget,
    )

    class ImageCanvas(QWidget):
        """Hardware-friendly image canvas with smooth pan, Ctrl+wheel zoom, wheel slice step, and hover coords."""

        wheel_step = pyqtSignal(int)
        hover_pixel = pyqtSignal(int, int)

        def __init__(self, parent: QWidget | None = None):
            super().__init__(parent)
            self.setMouseTracking(True)
            self.setMinimumSize(640, 480)
            self._pixmap: QPixmap | None = None
            self._zoom: float = 1.0
            self._fit: bool = True
            self._pan = QPointF(0.0, 0.0)
            self._drag_start: QPointF | None = None
            self._pan_start = QPointF(0.0, 0.0)

        def set_rgb(self, rgb: np.ndarray) -> None:
            rgb_c = np.ascontiguousarray(rgb)
            h, w, _ = rgb_c.shape
            qimg = QImage(rgb_c.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            self._pixmap = QPixmap.fromImage(qimg)
            self.update()

        def reset_view(self) -> None:
            self._fit = True
            self._zoom = 1.0
            self._pan = QPointF(0.0, 0.0)
            self.update()

        def zoom_by(self, factor: float) -> None:
            if self._pixmap is None:
                return
            if self._fit:
                self._zoom = self._fit_scale()
                self._fit = False
            self._zoom = max(0.1, min(12.0, self._zoom * factor))
            self.update()

        def _fit_scale(self) -> float:
            if self._pixmap is None or self._pixmap.isNull():
                return 1.0
            return min(self.width() / max(1, self._pixmap.width()), self.height() / max(1, self._pixmap.height()))

        def _current_scale(self) -> float:
            return self._fit_scale() if self._fit else self._zoom

        def _image_origin(self) -> tuple[float, float, float]:
            scale = self._current_scale()
            assert self._pixmap is not None
            dw = self._pixmap.width() * scale
            dh = self._pixmap.height() * scale
            ox = (self.width() - dw) * 0.5 + self._pan.x()
            oy = (self.height() - dh) * 0.5 + self._pan.y()
            return ox, oy, scale

        def paintEvent(self, event) -> None:  # noqa: N802
            p = QPainter(self)
            p.fillRect(self.rect(), Qt.GlobalColor.black)
            if self._pixmap is None or self._pixmap.isNull():
                p.setPen(Qt.GlobalColor.gray)
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Open a QuickNII folder to begin")
                return
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            ox, oy, scale = self._image_origin()
            dw = int(round(self._pixmap.width() * scale))
            dh = int(round(self._pixmap.height() * scale))
            p.drawPixmap(int(round(ox)), int(round(oy)), dw, dh, self._pixmap)

        def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
            delta = event.angleDelta().y()
            if delta == 0:
                return
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.zoom_by(1.18 if delta > 0 else 1.0 / 1.18)
            else:
                self.wheel_step.emit(1 if delta < 0 else -1)

        def mousePressEvent(self, event) -> None:  # noqa: N802
            if event.button() == Qt.MouseButton.LeftButton:
                self._drag_start = event.position()
                self._pan_start = QPointF(self._pan)
                self.setCursor(Qt.CursorShape.ClosedHandCursor)

        def mouseMoveEvent(self, event) -> None:  # noqa: N802
            if self._drag_start is not None:
                diff = event.position() - self._drag_start
                self._pan = self._pan_start + diff
                if self._fit:
                    self._zoom = self._fit_scale()
                    self._fit = False
                self.update()
            if self._pixmap is not None and not self._pixmap.isNull():
                ox, oy, scale = self._image_origin()
                ix = int((event.position().x() - ox) / scale)
                iy = int((event.position().y() - oy) / scale)
                if 0 <= ix < self._pixmap.width() and 0 <= iy < self._pixmap.height():
                    self.hover_pixel.emit(ix, iy)
                else:
                    self.hover_pixel.emit(-1, -1)

        def mouseReleaseEvent(self, event) -> None:  # noqa: N802
            if event.button() == Qt.MouseButton.LeftButton:
                self._drag_start = None
                self.unsetCursor()

        def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
            self.reset_view()

    class AlignmentCheckerWindow(QMainWindow):
        slice_loaded = pyqtSignal(object, object)  # (cache_key, bundle)

        def __init__(self, atlas: Atlas, brains: list[QuickNIIBrain], root_dir: Path | None):
            super().__init__()
            self.atlas = atlas
            self.color_lut = build_structure_color_lut(atlas)
            self.brains = brains
            self.root_dir = root_dir
            self.qa_path = (root_dir / "alignment_qa.csv") if root_dir and root_dir.is_dir() else None
            self.qa_map = _load_qa_csv(self.qa_path) if self.qa_path else {}

            self.brain_idx = 0
            self.slice_idx = 0
            self._cache: OrderedDict[tuple[int, int], dict[str, Any]] = OrderedDict()
            self._cache_limit = 24
            self._inflight: set[tuple[int, int]] = set()
            self._pool = ThreadPoolExecutor(max_workers=2)
            self._current_bundle: dict[str, Any] | None = None
            self._blink_hidden = False

            self.setWindowTitle("QuickNII Alignment Checker (Allen CCFv3 25 um)")
            self.resize(1380, 920)
            self.slice_loaded.connect(self._on_slice_loaded)

            self._build_ui()
            self._bind_shortcuts()
            self._populate_brains()

        def _build_ui(self) -> None:
            central = QWidget()
            self.setCentralWidget(central)
            vbox = QVBoxLayout(central)
            vbox.setContentsMargins(6, 6, 6, 4)
            vbox.setSpacing(6)

            # --- Top toolbar: Open, Brain selector, QA tags ---
            top = QHBoxLayout()
            btn_open = QPushButton("Open Folder...")
            btn_open.clicked.connect(self._open_folder_dialog)
            top.addWidget(btn_open)

            btn_prev_b = QPushButton("▲ Prev Brain")
            btn_prev_b.clicked.connect(lambda: self._step_brain(-1))
            top.addWidget(btn_prev_b)

            self.brain_combo = QComboBox()
            self.brain_combo.setMinimumWidth(280)
            self.brain_combo.currentIndexChanged.connect(self._on_brain_combo)
            top.addWidget(self.brain_combo, stretch=1)

            btn_next_b = QPushButton("▼ Next Brain")
            btn_next_b.clicked.connect(lambda: self._step_brain(1))
            top.addWidget(btn_next_b)

            top.addSpacing(8)
            top.addWidget(QLabel("Slice QA:"))
            self.btn_qa_good = QPushButton("1 Good")
            self.btn_qa_check = QPushButton("2 Check")
            self.btn_qa_bad = QPushButton("3 Bad")
            self.btn_qa_clear = QPushButton("Clear")
            self.btn_qa_good.clicked.connect(lambda: self._set_slice_qa("good"))
            self.btn_qa_check.clicked.connect(lambda: self._set_slice_qa("check"))
            self.btn_qa_bad.clicked.connect(lambda: self._set_slice_qa("bad"))
            self.btn_qa_clear.clicked.connect(self._clear_slice_qa)
            for b in (self.btn_qa_good, self.btn_qa_check, self.btn_qa_bad, self.btn_qa_clear):
                b.setMaximumWidth(68)
                top.addWidget(b)

            self.chk_auto_next = QCheckBox("Auto-next")
            self.chk_auto_next.setChecked(True)
            self.chk_auto_next.setToolTip("Automatically advance to the next slice after tagging 1/2/3")
            top.addWidget(self.chk_auto_next)

            btn_rest_good = QPushButton("Rest Good")
            btn_rest_good.setToolTip("Mark all untagged slices in this brain as Good")
            btn_rest_good.clicked.connect(self._mark_remaining_good)
            btn_rest_good.setMaximumWidth(78)
            top.addWidget(btn_rest_good)

            btn_portal = QPushButton("Allen Web")
            btn_portal.setToolTip("Open this dataset on the Allen Brain Map web portal")
            btn_portal.clicked.connect(self._open_allen_portal)
            btn_portal.setMaximumWidth(80)
            top.addWidget(btn_portal)
            vbox.addLayout(top)

            # --- Overlay controls bar (Atlas ON by default!) ---
            ctrl = QHBoxLayout()
            ctrl.addWidget(QLabel("Source (M):"))
            self.mode_combo = QComboBox()
            self.mode_combo.addItems(list(ALIGNMENT_MODES.keys()))
            mode_values = list(ALIGNMENT_MODES.values())
            if initial_mode in mode_values:
                self.mode_combo.setCurrentIndex(mode_values.index(initial_mode))
            self.mode_combo.currentIndexChanged.connect(self._render_current)
            ctrl.addWidget(self.mode_combo)

            self.chk_atlas = QCheckBox("Atlas (Space)")
            self.chk_atlas.setChecked(True)
            self.chk_atlas.toggled.connect(self._render_current)
            ctrl.addWidget(self.chk_atlas)

            self.chk_outlines = QCheckBox("Outlines (O)")
            self.chk_outlines.setChecked(True)
            self.chk_outlines.toggled.connect(self._render_current)
            ctrl.addWidget(self.chk_outlines)

            self.color_combo = QComboBox()
            self.color_combo.addItems(list(OUTLINE_COLORS.keys()))
            self.color_combo.currentIndexChanged.connect(self._render_current)
            ctrl.addWidget(self.color_combo)

            ctrl.addWidget(QLabel("Outline:"))
            self.sld_outline = QSlider(Qt.Orientation.Horizontal)
            self.sld_outline.setRange(0, 100)
            self.sld_outline.setValue(90)
            self.sld_outline.setMaximumWidth(95)
            self.sld_outline.valueChanged.connect(self._render_current)
            ctrl.addWidget(self.sld_outline)

            ctrl.addWidget(QLabel("Fill (F):"))
            self.sld_fill = QSlider(Qt.Orientation.Horizontal)
            self.sld_fill.setRange(0, 80)
            self.sld_fill.setValue(0)
            self.sld_fill.setMaximumWidth(95)
            self.sld_fill.valueChanged.connect(self._render_current)
            ctrl.addWidget(self.sld_fill)

            ctrl.addWidget(QLabel("Template (T):"))
            self.sld_tmpl = QSlider(Qt.Orientation.Horizontal)
            self.sld_tmpl.setRange(0, 100)
            self.sld_tmpl.setValue(0)
            self.sld_tmpl.setMaximumWidth(95)
            self.sld_tmpl.valueChanged.connect(self._render_current)
            ctrl.addWidget(self.sld_tmpl)

            self.chk_thick = QCheckBox("Thick")
            self.chk_thick.setChecked(False)
            self.chk_thick.toggled.connect(self._render_current)
            ctrl.addWidget(self.chk_thick)

            self.chk_boost = QCheckBox("Boost (B)")
            self.chk_boost.setChecked(False)
            self.chk_boost.toggled.connect(self._render_current)
            ctrl.addWidget(self.chk_boost)

            btn_fit = QPushButton("Reset Zoom (0)")
            btn_fit.clicked.connect(lambda: self.canvas.reset_view())
            ctrl.addWidget(btn_fit)
            ctrl.addStretch()
            vbox.addLayout(ctrl)

            # --- Main image canvas ---
            self.canvas = ImageCanvas()
            self.canvas.wheel_step.connect(self._step_slice)
            self.canvas.hover_pixel.connect(self._on_hover)
            vbox.addWidget(self.canvas, stretch=1)

            # --- Bottom section navigation bar ---
            nav = QHBoxLayout()
            btn_m5 = QPushButton("⟪ -5")
            btn_m1 = QPushButton("◀ Prev (A/←)")
            btn_p1 = QPushButton("Next (D/→) ▶")
            btn_p5 = QPushButton("+5 ⟫")
            btn_m5.clicked.connect(lambda: self._step_slice(-5))
            btn_m1.clicked.connect(lambda: self._step_slice(-1))
            btn_p1.clicked.connect(lambda: self._step_slice(1))
            btn_p5.clicked.connect(lambda: self._step_slice(5))
            nav.addWidget(btn_m5)
            nav.addWidget(btn_m1)

            self.slice_slider = QSlider(Qt.Orientation.Horizontal)
            self.slice_slider.setRange(0, 0)
            self.slice_slider.valueChanged.connect(self._on_slider)
            nav.addWidget(self.slice_slider, stretch=1)

            self.lbl_qa_badge = QLabel("UNTAGGED")
            self.lbl_qa_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.lbl_qa_badge.setMinimumWidth(84)
            nav.addWidget(self.lbl_qa_badge)

            self.lbl_slice = QLabel("0 / 0")
            self.lbl_slice.setMinimumWidth(340)
            nav.addWidget(self.lbl_slice)
            nav.addWidget(btn_p1)
            nav.addWidget(btn_p5)
            vbox.addLayout(nav)

            self.status = QStatusBar()
            self.setStatusBar(self.status)
            self.lbl_region = QLabel("Hover for CCF region | ←/→ or A/D slice, ↑/↓ brain, 1/2/3 tag slice, Backspace clear, N next untagged, Space atlas, M source")
            self.status.addPermanentWidget(self.lbl_region, stretch=1)

        def _bind_shortcuts(self) -> None:
            bindings = [
                (Qt.Key.Key_Right, lambda: self._step_slice(1)),
                (Qt.Key.Key_D, lambda: self._step_slice(1)),
                (Qt.Key.Key_Left, lambda: self._step_slice(-1)),
                (Qt.Key.Key_A, lambda: self._step_slice(-1)),
                (Qt.Key.Key_PageDown, lambda: self._step_slice(10)),
                (Qt.Key.Key_PageUp, lambda: self._step_slice(-10)),
                (QKeySequence("Shift+Right"), lambda: self._step_slice(5)),
                (QKeySequence("Shift+Left"), lambda: self._step_slice(-5)),
                (Qt.Key.Key_Down, lambda: self._step_brain(1)),
                (Qt.Key.Key_BracketRight, lambda: self._step_brain(1)),
                (Qt.Key.Key_Up, lambda: self._step_brain(-1)),
                (Qt.Key.Key_BracketLeft, lambda: self._step_brain(-1)),
                (Qt.Key.Key_Space, lambda: self.chk_atlas.setChecked(not self.chk_atlas.isChecked())),
                (Qt.Key.Key_M, self._cycle_alignment_mode),
                (Qt.Key.Key_O, lambda: self.chk_outlines.setChecked(not self.chk_outlines.isChecked())),
                (Qt.Key.Key_C, self._cycle_outline_color),
                (Qt.Key.Key_F, self._toggle_fill),
                (Qt.Key.Key_T, self._toggle_template),
                (Qt.Key.Key_B, lambda: self.chk_boost.setChecked(not self.chk_boost.isChecked())),
                (Qt.Key.Key_0, lambda: self.canvas.reset_view()),
                (Qt.Key.Key_Equal, lambda: self.canvas.zoom_by(1.25)),
                (Qt.Key.Key_Plus, lambda: self.canvas.zoom_by(1.25)),
                (Qt.Key.Key_Minus, lambda: self.canvas.zoom_by(0.8)),
                (Qt.Key.Key_1, lambda: self._set_slice_qa("good")),
                (Qt.Key.Key_2, lambda: self._set_slice_qa("check")),
                (Qt.Key.Key_3, lambda: self._set_slice_qa("bad")),
                (Qt.Key.Key_Backspace, self._clear_slice_qa),
                (Qt.Key.Key_N, self._jump_next_untagged),
            ]
            self._shortcuts: list[QShortcut] = []
            for key, fn in bindings:
                sc = QShortcut(QKeySequence(key), self)
                sc.activated.connect(fn)
                self._shortcuts.append(sc)

        def _cycle_alignment_mode(self) -> None:
            self.mode_combo.setCurrentIndex((self.mode_combo.currentIndex() + 1) % self.mode_combo.count())

        def _open_allen_portal(self) -> None:
            if not self.brains:
                return
            brain = self.brains[self.brain_idx]
            if not brain.dataset_id.isdigit():
                self.status.showMessage("Dataset ID is not numeric; cannot build Allen portal URL.", 3000)
                return
            if brain.experiment_type in ("connectivity", "s2p_other", "bda", "ihc", "fish"):
                url = f"https://connectivity.brain-map.org/projection/experiment/{brain.dataset_id}"
            else:
                url = f"https://mouse.brain-map.org/experiment/show/{brain.dataset_id}"
            webbrowser.open(url)
            self.status.showMessage(f"Opened {url}", 3000)

        def _cycle_outline_color(self) -> None:
            self.color_combo.setCurrentIndex((self.color_combo.currentIndex() + 1) % self.color_combo.count())

        def _toggle_fill(self) -> None:
            self.sld_fill.setValue(0 if self.sld_fill.value() > 0 else 28)

        def _toggle_template(self) -> None:
            self.sld_tmpl.setValue(0 if self.sld_tmpl.value() > 0 else 45)

        def _current_slice_key(self) -> str:
            b = self.brains[self.brain_idx]
            return make_slice_qa_key(b, b.slices[self.slice_idx])

        def _format_brain_item(self, idx: int) -> str:
            b = self.brains[idx]
            counts = {"good": 0, "check": 0, "bad": 0}
            for sl in b.slices:
                entry = self.qa_map.get(make_slice_qa_key(b, sl))
                if entry and entry.get("status") in counts:
                    counts[entry["status"]] += 1
            tagged = sum(counts.values())
            if tagged > 0:
                return f"{b.label}  [{counts['good']}G {counts['check']}? {counts['bad']}B / {len(b.slices)}]"
            return f"{b.label} ({len(b.slices)} slices)"

        def _update_qa_indicators(self) -> None:
            if not self.brains:
                return
            entry = self.qa_map.get(self._current_slice_key())
            status = entry.get("status", "") if entry else ""
            styles = {
                "good": ("GOOD", "background-color: #1f7a38; color: white; font-weight: bold; padding: 2px 6px; border-radius: 3px;"),
                "check": ("CHECK", "background-color: #b86e00; color: white; font-weight: bold; padding: 2px 6px; border-radius: 3px;"),
                "bad": ("BAD", "background-color: #b52424; color: white; font-weight: bold; padding: 2px 6px; border-radius: 3px;"),
                "": ("UNTAGGED", "background-color: #3a3a3a; color: #cccccc; padding: 2px 6px; border-radius: 3px;"),
            }
            txt, css = styles.get(status, styles[""])
            self.lbl_qa_badge.setText(txt)
            self.lbl_qa_badge.setStyleSheet(css)

            self.btn_qa_good.setStyleSheet("background-color: #1f7a38; color: white; font-weight: bold;" if status == "good" else "")
            self.btn_qa_check.setStyleSheet("background-color: #b86e00; color: white; font-weight: bold;" if status == "check" else "")
            self.btn_qa_bad.setStyleSheet("background-color: #b52424; color: white; font-weight: bold;" if status == "bad" else "")

        def _populate_brains(self) -> None:
            self.brain_combo.blockSignals(True)
            self.brain_combo.clear()
            for i in range(len(self.brains)):
                self.brain_combo.addItem(self._format_brain_item(i))
            self.brain_combo.blockSignals(False)
            self._cache.clear()
            self._inflight.clear()
            if self.brains:
                self.brain_idx = 0
                self.brain_combo.setCurrentIndex(0)
                self._select_brain(0)
            else:
                self.lbl_slice.setText("No QuickNII brains loaded")

        def _open_folder_dialog(self) -> None:
            start = str(self.root_dir) if self.root_dir else str(Path.cwd())
            chosen = QFileDialog.getExistingDirectory(self, "Select QuickNII Root or Brain Folder", start)
            if not chosen:
                return
            p = Path(chosen)
            found = discover_brains(p)
            if not found:
                QMessageBox.warning(self, "No QuickNII series found", f"No QuickNII .json/.xml series with images found under:\n{p}")
                return
            self.root_dir = p
            self.qa_path = p / "alignment_qa.csv"
            self.qa_map = _load_qa_csv(self.qa_path)
            self.brains = found
            self._populate_brains()

        def _on_brain_combo(self, idx: int) -> None:
            if 0 <= idx < len(self.brains):
                self._select_brain(idx)

        def _select_brain(self, idx: int) -> None:
            self.brain_idx = idx
            brain = self.brains[idx]
            self.slice_slider.blockSignals(True)
            self.slice_slider.setRange(0, max(0, len(brain.slices) - 1))
            # Start near the middle of the brain so hippocampal/thalamic anatomy is immediately visible.
            mid = len(brain.slices) // 2
            self.slice_slider.setValue(mid)
            self.slice_slider.blockSignals(False)
            self.canvas.reset_view()
            self._go_to_slice(mid)

        def _step_brain(self, delta: int) -> None:
            if not self.brains:
                return
            new_idx = (self.brain_idx + delta) % len(self.brains)
            self.brain_combo.setCurrentIndex(new_idx)

        def _step_slice(self, delta: int) -> None:
            if not self.brains:
                return
            n = len(self.brains[self.brain_idx].slices)
            new_idx = max(0, min(n - 1, self.slice_idx + delta))
            if new_idx != self.slice_idx:
                self.slice_slider.setValue(new_idx)

        def _on_slider(self, idx: int) -> None:
            self._go_to_slice(idx)

        def _set_slice_qa(self, status: str) -> None:
            if not self.brains:
                return
            key = self._current_slice_key()
            entry: dict[str, Any] = {"status": status}
            if self._current_bundle is not None:
                entry["dice"] = round(float(self._current_bundle["slice_dice"]), 4)
                entry["shift"] = round(float(self._current_bundle["slice_shift"]), 4)
            self.qa_map[key] = entry
            self.brain_combo.setItemText(self.brain_idx, self._format_brain_item(self.brain_idx))
            self._update_qa_indicators()
            if self.qa_path:
                _save_qa_csv(self.qa_path, self.qa_map, self.brains)
                self.status.showMessage(f"Slice {key} -> {status.upper()} (saved to {self.qa_path.name})", 2200)
            if self.chk_auto_next.isChecked():
                n = len(self.brains[self.brain_idx].slices)
                if self.slice_idx + 1 < n:
                    self._step_slice(1)

        def _clear_slice_qa(self) -> None:
            if not self.brains:
                return
            key = self._current_slice_key()
            if key in self.qa_map:
                del self.qa_map[key]
                self.brain_combo.setItemText(self.brain_idx, self._format_brain_item(self.brain_idx))
                self._update_qa_indicators()
                if self.qa_path:
                    _save_qa_csv(self.qa_path, self.qa_map, self.brains)
                    self.status.showMessage(f"Cleared QA tag for {key}", 2000)

        def _mark_remaining_good(self) -> None:
            if not self.brains:
                return
            b = self.brains[self.brain_idx]
            added = 0
            for sl in b.slices:
                key = make_slice_qa_key(b, sl)
                if key not in self.qa_map:
                    self.qa_map[key] = {"status": "good"}
                    added += 1
            self.brain_combo.setItemText(self.brain_idx, self._format_brain_item(self.brain_idx))
            self._update_qa_indicators()
            if self.qa_path and added > 0:
                _save_qa_csv(self.qa_path, self.qa_map, self.brains)
            self.status.showMessage(f"Marked {added} untagged slice(s) in {b.label} as GOOD", 3000)

        def _jump_next_untagged(self) -> None:
            if not self.brains:
                return
            b = self.brains[self.brain_idx]
            n = len(b.slices)
            for off in range(1, n + 1):
                cand = (self.slice_idx + off) % n
                if make_slice_qa_key(b, b.slices[cand]) not in self.qa_map:
                    self.slice_slider.setValue(cand)
                    return
            self.status.showMessage(f"All {n} slices in {b.label} are tagged!", 2500)

        def _request_load(self, b_idx: int, s_idx: int) -> None:
            key = (b_idx, s_idx)
            if key in self._cache or key in self._inflight:
                return
            brain = self.brains[b_idx]
            if not (0 <= s_idx < len(brain.slices)):
                return
            sl = brain.slices[s_idx]
            self._inflight.add(key)

            def _worker():
                try:
                    bundle = load_slice_bundle(self.atlas, self.color_lut, sl, max_render_dim=max_render_dim)
                except Exception as exc:
                    bundle = {"error": str(exc)}
                self.slice_loaded.emit(key, bundle)

            self._pool.submit(_worker)

        def _on_slice_loaded(self, key: tuple[int, int], bundle: dict[str, Any]) -> None:
            self._inflight.discard(key)
            if "error" in bundle:
                if key == (self.brain_idx, self.slice_idx):
                    self.status.showMessage(f"Error loading slice: {bundle['error']}", 5000)
                return
            self._cache[key] = bundle
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_limit:
                self._cache.popitem(last=False)
            if key == (self.brain_idx, self.slice_idx):
                self._current_bundle = bundle
                self._render_current()

        def _go_to_slice(self, s_idx: int) -> None:
            self.slice_idx = s_idx
            self._update_qa_indicators()
            brain = self.brains[self.brain_idx]
            sl = brain.slices[s_idx]
            key = (self.brain_idx, s_idx)
            if key in self._cache:
                self._cache.move_to_end(key)
                self._current_bundle = self._cache[key]
                self._render_current()
            else:
                self.lbl_slice.setText(f"{s_idx + 1} / {len(brain.slices)} | {sl.filename} (loading...)")
                self._request_load(self.brain_idx, s_idx)

            # Prefetch neighbors so subsequent arrows/wheel steps are instantaneous.
            for off in (1, -1, 2, -2, 3):
                self._request_load(self.brain_idx, s_idx + off)

        def _active_mode_bundle(self, b: dict[str, Any]) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            mode = ALIGNMENT_MODES[self.mode_combo.currentText()]
            if mode == "allen" and b["allen_ann"] is not None:
                return ("allen", b["allen_ann"], b["allen_tmpl"], b["allen_ann_rgb"], b["allen_coords_um"])
            if mode == "compare" and b["allen_ann"] is not None:
                return ("compare", b["ann"], b["tmpl"], b["ann_rgb"], b["coords_um"])
            return ("quicknii", b["ann"], b["tmpl"], b["ann_rgb"], b["coords_um"])

        def _render_current(self) -> None:
            if not self.brains or self._current_bundle is None:
                return
            brain = self.brains[self.brain_idx]
            sl = brain.slices[self.slice_idx]
            b = self._current_bundle
            req_mode = ALIGNMENT_MODES[self.mode_combo.currentText()]
            mode, ann, tmpl, ann_rgb, coords_um = self._active_mode_bundle(b)
            thick = 2 if self.chk_thick.isChecked() else 1
            color = OUTLINE_COLORS[self.color_combo.currentText()]

            if mode == "compare":
                # Draw QuickNII outlines in Yellow and Allen Original outlines in Cyan.
                comp = composite_slice(
                    b["rgb"],
                    b["ann"],
                    b["tmpl"],
                    b["ann_rgb"],
                    show_atlas=self.chk_atlas.isChecked(),
                    show_outlines=self.chk_outlines.isChecked(),
                    outline_opacity=self.sld_outline.value() / 100.0,
                    outline_color=(255, 240, 0),
                    outline_thickness=thick,
                    fill_opacity=self.sld_fill.value() / 100.0,
                    template_opacity=self.sld_tmpl.value() / 100.0,
                    contrast_boost=self.chk_boost.isChecked(),
                )
                if self.chk_atlas.isChecked() and self.chk_outlines.isChecked() and self.sld_outline.value() > 0:
                    edges_a = annotation_edges(b["allen_ann"], thickness=thick)
                    if edges_a.any():
                        op = self.sld_outline.value() / 100.0
                        cyan = np.asarray((0, 245, 255), dtype=np.float32)
                        out_f = comp.astype(np.float32)
                        out_f[edges_a] = out_f[edges_a] * (1.0 - op) + cyan * op
                        comp = np.clip(np.rint(out_f), 0, 255).astype(np.uint8)
            else:
                comp = composite_slice(
                    b["rgb"],
                    ann,
                    tmpl,
                    ann_rgb,
                    show_atlas=self.chk_atlas.isChecked(),
                    show_outlines=self.chk_outlines.isChecked(),
                    outline_opacity=self.sld_outline.value() / 100.0,
                    outline_color=color,
                    outline_thickness=thick,
                    fill_opacity=self.sld_fill.value() / 100.0,
                    template_opacity=self.sld_tmpl.value() / 100.0,
                    contrast_boost=self.chk_boost.isChecked(),
                )

            self.canvas.set_rgb(comp)
            cy, cx = coords_um.shape[0] // 2, coords_um.shape[1] // 2
            ap_bregma = BREGMA_AP_MM - float(coords_um[cy, cx, 0]) / 1000.0
            mode_tag = {
                "quicknii": "QuickNII",
                "allen": "Allen 2D+3D",
                "compare": f"QN(yel) vs Allen(cyn) Δ={b['max_diff_um']:.1f}um",
            }[mode]
            if req_mode in ("allen", "compare") and b["allen_ann"] is None:
                mode_tag = "QuickNII (no *_info.json)"
            self.lbl_slice.setText(
                f"{self.slice_idx + 1}/{len(brain.slices)} | nr={sl.nr} | AP≈{ap_bregma:+.2f}mm | "
                f"Dice={b['slice_dice']:.2f} | {mode_tag} | {sl.filename}"
            )
            self._update_qa_indicators()
            self.setWindowTitle(
                f"QuickNII Alignment Checker — {brain.label} [{mode_tag}] ({self.slice_idx + 1}/{len(brain.slices)})"
            )

        def _on_hover(self, ix: int, iy: int) -> None:
            if self._current_bundle is None or ix < 0 or iy < 0:
                return
            _, ann, _, _, coords_um = self._active_mode_bundle(self._current_bundle)
            if iy >= ann.shape[0] or ix >= ann.shape[1]:
                return
            sid = int(ann[iy, ix])
            info = self.atlas.structures.get(sid, {"acronym": "outside", "name": "Outside atlas"})
            ap_um, dv_um, ml_um = coords_um[iy, ix]
            ap_bregma = BREGMA_AP_MM - float(ap_um) / 1000.0
            ml_mid = float(ml_um) / 1000.0 - (CCF_SHAPE_ASR[2] * VOXEL_UM / 2000.0)
            self.lbl_region.setText(
                f"{info['acronym']} — {info['name']}  |  AP {ap_bregma:+.2f} mm, DV {dv_um/1000.0:.2f} mm, ML {ml_mid:+.2f} mm"
            )

        def closeEvent(self, event) -> None:  # noqa: N802
            self._pool.shutdown(wait=False, cancel_futures=True)
            super().closeEvent(event)

    app = QApplication.instance() or QApplication(sys.argv)
    print(f"Loading Allen atlas ({atlas_name})...", flush=True)
    atlas = Atlas(atlas_name)

    brains: list[QuickNIIBrain] = []
    root_dir: Path | None = None
    if initial_path is not None:
        brains = discover_brains(initial_path)
        root_dir = initial_path if initial_path.is_dir() else initial_path.parent
        print(f"Found {len(brains)} QuickNII brain series under {initial_path}", flush=True)

    win = AlignmentCheckerWindow(atlas, brains, root_dir)
    win.show()
    if not brains and initial_path is None:
        win._open_folder_dialog()
    return app.exec()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast QuickNII Alignment Checker GUI with Allen CCFv3 25 um atlas ON by default."
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=None,
        help="Root folder of QuickNII brains (e.g. E:\\allen_quicknii), a single brain folder, or a .json/.xml file",
    )
    parser.add_argument(
        "--atlas",
        default="allen_mouse_25um",
        help="BrainGlobe atlas name (default: allen_mouse_25um)",
    )
    parser.add_argument(
        "--max-render-dim",
        type=int,
        default=1600,
        help="Display resolution cap in pixels for fast flipping (default: 1600)",
    )
    parser.add_argument(
        "--mode",
        choices=("quicknii", "allen", "compare"),
        default="quicknii",
        help="Initial alignment source: quicknii, allen (raw Alignment2d+3d from *_info.json), or compare (default: quicknii)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return run_gui(args.path, atlas_name=args.atlas, max_render_dim=args.max_render_dim, initial_mode=args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
