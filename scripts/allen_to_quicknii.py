#!/usr/bin/env python3
"""Download pre-aligned coronal mouse brain datasets from the Allen Brain Map API
and convert their alignment metadata to QuickNII format (Oxyz, Uxyz, Vxyz).

Covers the coronal adult mouse (reference_space_id=9, P56 CCFv3 25 um) experiment
modalities from the Allen Brain Map API (http://api.brain-map.org):
  - ish          : Slide-mounted chromogenic in-situ hybridization (ISH)
  - ihc          : Slide-mounted immunohistochemistry (IHC)
  - fish         : Slide-mounted fluorescent in-situ hybridization (FISH)
  - bda          : Slide-mounted biotinylated dextran amine (BDA)
  - nissl        : Slide-mounted Nissl-stained sections
  - connectivity : Allen Mouse Brain Connectivity Atlas (S2P viral tracing)
  - s2p_other    : Other serial two-photon (S2P) tomography characterization data

Alignment conversion matches Neural-Systems-at-UIO/allen2quicknii:
  Allen API reference space is PIR in microns; QuickNII ABA_Mouse_CCFv3_2017_25um
  is [456, 528, 320] RAS in 25 um voxels:
    O = (o_r, 528 - o_p, 320 - o_i)
    U = (u_r - o_r, o_p - u_p, o_i - u_i)
    V = (v_r - o_r, o_p - v_p, o_i - v_i)

Example usage:
    python scripts/allen_to_quicknii.py --out data/allen_quicknii --per-type 2
    python scripts/allen_to_quicknii.py --out data/allen_quicknii --per-type 2 --dry-run
    python scripts/allen_to_quicknii.py --out data/allen_quicknii --types ish nissl connectivity --per-type 2
    python scripts/allen_to_quicknii.py --out data/allen_quicknii --dataset-ids 74658173 515198413
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ALLEN_API_BASE = "http://api.brain-map.org/api/v2"
ALLEN_QUERY_URL = f"{ALLEN_API_BASE}/data/query.json"
ALLEN_DATASET_URL = f"{ALLEN_API_BASE}/data/SectionDataSet/{{dataset_id}}.json"
ALLEN_IMAGE_DOWNLOAD_URL = f"{ALLEN_API_BASE}/image_download/{{section_id}}"
ALLEN_IMAGE_TO_REF_URL = f"{ALLEN_API_BASE}/image_to_reference/{{section_id}}.json"

# Adult P56 mouse coronal reference space & QuickNII CCFv3 25 um RAS volume [456, 528, 320].
CCF_REFERENCE_SPACE_ID = 9
CORONAL_PLANE_ID = 1
VOXEL_SIZE_UM = 25.0
CCF_SHAPE_RAS = (456.0, 528.0, 320.0)
QUICKNII_TARGET = "ABA_Mouse_CCFv3_2017_25um.cutlas"
QUICKNII_ALIGNER = "allen2quicknii"


@dataclass(frozen=True)
class ExperimentSpec:
    """Allen RMA filter specification for one coronal mouse experiment modality."""

    key: str
    label: str
    rma_filters: tuple[str, ...]
    description: str


# Each spec queries non-failed coronal adult mouse SectionDataSets (rsid=9) that
# carry a 3D alignment to CCFv3. Multiple rma_filters entries are interleaved in
# round-robin order so small samples (e.g. 2 brains) span distinct sub-products.
EXPERIMENT_SPECS: dict[str, ExperimentSpec] = {
    "ish": ExperimentSpec(
        key="ish",
        label="In-situ hybridization (ISH)",
        rma_filters=(
            "products[id$eq1],treatments[id$eq1]",
        ),
        description="Slide-mounted chromogenic ISH (Allen Mouse Brain Atlas, product 1).",
    ),
    "ihc": ExperimentSpec(
        key="ihc",
        label="Immunohistochemistry (IHC)",
        rma_filters=(
            "products[id$eq7],treatments[name$il'*IHC*']",
            "products[id$eq6],treatments[name$il'*IHC*']",
        ),
        description="Slide-mounted IHC (Mouse Connectivity Reference & BDA/AAV SMI-32 IHC).",
    ),
    "fish": ExperimentSpec(
        key="fish",
        label="Fluorescent in-situ hybridization (FISH)",
        rma_filters=(
            "treatments[id$eq2]",
        ),
        description="Slide-mounted fluorescent ISH (Mouse Connectivity Transgenic Characterization).",
    ),
    "bda": ExperimentSpec(
        key="bda",
        label="Biotinylated dextran amine (BDA)",
        rma_filters=(
            "products[id$eq6],treatments[id$eq14]",
        ),
        description="Slide-mounted BDA tract tracing (Mouse Connectivity BDA/AAV Comparison).",
    ),
    "nissl": ExperimentSpec(
        key="nissl",
        label="Nissl bodies (NISSL)",
        rma_filters=(
            "products[id$eq1],treatments[id$eq3]",
        ),
        description="Slide-mounted Nissl-stained sections (Allen Mouse Brain Atlas, product 1).",
    ),
    "connectivity": ExperimentSpec(
        key="connectivity",
        label="Allen Connectivity Atlas (S2P)",
        rma_filters=(
            "products[id$eq5],treatments[id$eq15]",
        ),
        description="Allen Mouse Brain Connectivity Atlas S2P viral tracing (product 5).",
    ),
    "s2p_other": ExperimentSpec(
        key="s2p_other",
        label="Other S2P-acquired data",
        rma_filters=(
            "products[id$eq49]",
            "products[id$eq43]",
        ),
        description="Other S2P tomography (Transgenic Characterization S2P product 49 & Visual Coding S2P product 43).",
    ),
}


def build_session(retries: int = 4, backoff_factor: float = 0.6) -> requests.Session:
    """Create a requests.Session with connection pooling and exponential retry."""
    session = requests.Session()
    retry = Retry(
        total=retries,
        connect=retries,
        read=retries,
        status=retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "allen-to-quicknii/1.0"})
    return session


def allen_get_json(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Perform a GET request against the Allen API and validate JSON ``success``."""
    resp = session.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    if not payload.get("success", False):
        raise RuntimeError(f"Allen API query unsuccessful for {resp.url}: {payload}")
    return payload


def rma_query(session: requests.Session, criteria: str, timeout: float = 60.0) -> list[dict[str, Any]]:
    """Run an Allen RMA query and return ``msg`` rows."""
    encoded = urllib.parse.quote(criteria, safe=":,[]()=$'*")
    url = f"{ALLEN_QUERY_URL}?criteria={encoded}"
    return allen_get_json(session, url, timeout=timeout)["msg"]


def list_candidate_datasets(
    session: requests.Session,
    spec: ExperimentSpec,
    limit_per_filter: int = 80,
) -> list[dict[str, Any]]:
    """Query Allen API for aligned coronal mouse SectionDataSets matching ``spec``."""
    per_filter: list[list[dict[str, Any]]] = []
    for extra_filter in spec.rma_filters:
        criteria = (
            f"model::SectionDataSet"
            f"[failed$eqfalse]"
            f"[plane_of_section_id$eq{CORONAL_PLANE_ID}]"
            f"[reference_space_id$eq{CCF_REFERENCE_SPACE_ID}],"
            f"{extra_filter},"
            f"alignment3d,"
            f"rma::include,products,treatments,"
            f"rma::options[num_rows$eq{limit_per_filter}][order$eq'data_sets.id']"
        )
        rows = rma_query(session, criteria)
        per_filter.append(rows)

    # Interleave across sub-filters (round-robin) while deduplicating by dataset id.
    seen_ids: set[int] = set()
    merged: list[dict[str, Any]] = []
    max_len = max((len(r) for r in per_filter), default=0)
    for idx in range(max_len):
        for rows in per_filter:
            if idx < len(rows):
                row = rows[idx]
                ds_id = int(row["id"])
                if ds_id not in seen_ids:
                    seen_ids.add(ds_id)
                    merged.append(row)
    return merged


def fetch_dataset_details(session: requests.Session, dataset_id: int) -> dict[str, Any]:
    """Fetch full SectionDataSet metadata including equalization, alignment3d, and section alignment2d."""
    url = ALLEN_DATASET_URL.format(dataset_id=dataset_id)
    payload = allen_get_json(
        session,
        url,
        params={"include": "equalization,alignment3d,products,treatments,section_images(alignment2d)"},
        timeout=60.0,
    )
    if not payload.get("msg"):
        raise ValueError(f"SectionDataSet {dataset_id} not found in Allen API")
    return payload["msg"][0]


def image_to_reference_local(
    x: float,
    y: float,
    section_number: int,
    section_thickness: float,
    alignment2d: dict[str, Any],
    alignment3d: dict[str, Any],
) -> tuple[float, float, float]:
    """Map 2D sub-image pixel ``(x, y)`` to Allen 3D PIR reference coordinates (microns).

    Matches ``/api/v2/image_to_reference/{section_id}.json`` exactly:
      1) Section pixel (x, y) -> 3D section volume (vx, vy, vz) via Alignment2d ``tsv``:
           vx = tsv_00 * x + tsv_01 * y + tsv_04
           vy = tsv_02 * x + tsv_03 * y + tsv_05
           vz = section_number * section_thickness
      2) Section volume -> CCF reference space (P, I, R in um) via Alignment3d ``tvr``:
           rx = tvr_00 * vx + tvr_01 * vy + tvr_02 * vz + tvr_09
           ry = tvr_03 * vx + tvr_04 * vy + tvr_05 * vz + tvr_10
           rz = tvr_06 * vx + tvr_07 * vy + tvr_08 * vz + tvr_11
    """
    vx = alignment2d["tsv_00"] * x + alignment2d["tsv_01"] * y + alignment2d["tsv_04"]
    vy = alignment2d["tsv_02"] * x + alignment2d["tsv_03"] * y + alignment2d["tsv_05"]
    vz = float(section_number) * float(section_thickness)
    rx = (
        alignment3d["tvr_00"] * vx
        + alignment3d["tvr_01"] * vy
        + alignment3d["tvr_02"] * vz
        + alignment3d["tvr_09"]
    )
    ry = (
        alignment3d["tvr_03"] * vx
        + alignment3d["tvr_04"] * vy
        + alignment3d["tvr_05"] * vz
        + alignment3d["tvr_10"]
    )
    rz = (
        alignment3d["tvr_06"] * vx
        + alignment3d["tvr_07"] * vy
        + alignment3d["tvr_08"] * vz
        + alignment3d["tvr_11"]
    )
    return (float(rx), float(ry), float(rz))


def image_to_reference_api(
    session: requests.Session,
    section_id: int,
    x: float,
    y: float,
) -> tuple[float, float, float]:
    """Query Allen's ``image_to_reference`` endpoint directly for pixel ``(x, y)``."""
    url = ALLEN_IMAGE_TO_REF_URL.format(section_id=section_id)
    res = allen_get_json(session, url, params={"x": x, "y": y})["msg"]["image_to_reference"]
    return (float(res["x"]), float(res["y"]), float(res["z"]))


def pir_corners_to_quicknii_anchoring(
    origin_pir_um: tuple[float, float, float],
    top_right_pir_um: tuple[float, float, float],
    bottom_left_pir_um: tuple[float, float, float],
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Convert Allen PIR corner coordinates (um) to QuickNII RAS anchoring vectors (25 um voxels).

    Follows ``Neural-Systems-at-UIO/allen2quicknii`` for CCFv3 25 um [456, 528, 320]:
      Allen PIR (x=P, y=I, z=R) -> QuickNII RAS (x=R, y=528-P, z=320-I).
    """
    _, ccf_ap, ccf_dv = CCF_SHAPE_RAS
    o_p, o_i, o_r = (c / VOXEL_SIZE_UM for c in origin_pir_um)
    u_p, u_i, u_r = (c / VOXEL_SIZE_UM for c in top_right_pir_um)
    v_p, v_i, v_r = (c / VOXEL_SIZE_UM for c in bottom_left_pir_um)

    ox, oy, oz = o_r, ccf_ap - o_p, ccf_dv - o_i
    ux, uy, uz = u_r - o_r, o_p - u_p, o_i - u_i
    vx, vy, vz = v_r - o_r, o_p - v_p, o_i - v_i
    return (ox, oy, oz, ux, uy, uz, vx, vy, vz)


def compute_section_anchoring(
    section: dict[str, Any],
    dataset: dict[str, Any],
    *,
    session: requests.Session | None = None,
    use_api_coords: bool = False,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Compute the 9 QuickNII anchoring values (ox..vz) for one Allen SectionImage."""
    width = float(section["width"])
    height = float(section["height"])
    a2d = section.get("alignment2d")
    a3d = dataset.get("alignment3d")

    if not use_api_coords and a2d is not None and a3d is not None:
        sec_num = int(section["section_number"])
        thickness = float(dataset["section_thickness"])
        o_pir = image_to_reference_local(0.0, 0.0, sec_num, thickness, a2d, a3d)
        u_pir = image_to_reference_local(width, 0.0, sec_num, thickness, a2d, a3d)
        v_pir = image_to_reference_local(0.0, height, sec_num, thickness, a2d, a3d)
    else:
        if session is None:
            raise ValueError("HTTP session is required when falling back to image_to_reference API")
        sec_id = int(section["id"])
        o_pir = image_to_reference_api(session, sec_id, 0.0, 0.0)
        u_pir = image_to_reference_api(session, sec_id, width, 0.0)
        v_pir = image_to_reference_api(session, sec_id, 0.0, height)

    return pir_corners_to_quicknii_anchoring(o_pir, u_pir, v_pir)


def compute_downsample(width: int, height: int, max_dim: int = 5500) -> int:
    """Choose the smallest Allen downsample tier whose width and height are <= ``max_dim``."""
    if max_dim <= 0:
        return 0
    ds = 0
    w, h = float(width), float(height)
    while w > max_dim or h > max_dim:
        ds += 1
        w /= 2.0
        h /= 2.0
    return ds


def build_image_download_url(
    section_id: int,
    downsample: int,
    equalization: dict[str, Any] | None = None,
    quality: int | None = 95,
) -> str:
    """Build an Allen ``image_download`` URL with optional equalization and JPEG quality."""
    base = ALLEN_IMAGE_DOWNLOAD_URL.format(section_id=section_id)
    params: list[str] = []
    if equalization:
        eq_vals = (
            equalization["red_lower"],
            equalization["red_upper"],
            equalization["green_lower"],
            equalization["green_upper"],
            equalization["blue_lower"],
            equalization["blue_upper"],
        )
        params.append("range=" + ",".join(str(v) for v in eq_vals))
    params.append(f"downsample={downsample}")
    if quality is not None:
        if not (1 <= int(quality) <= 100):
            raise ValueError(f"quality must be between 1 and 100, got {quality}")
        params.append(f"quality={int(quality)}")
    return f"{base}?{'&'.join(params)}"


def download_image(
    session: requests.Session,
    url: str,
    dest: Path,
    timeout: float = 180.0,
    overwrite: bool = False,
    attempts: int = 3,
) -> tuple[int, int]:
    """Download a JPEG image atomically (skipping if already valid) and return ``(width, height)``."""
    import time

    Image.MAX_IMAGE_PIXELS = None
    if not overwrite and dest.exists() and dest.stat().st_size > 0:
        try:
            with Image.open(dest) as im:
                return im.size
        except Exception:
            pass

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    last_err: Exception | None = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            with session.get(url, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
            with Image.open(tmp) as im:
                size = im.size
            tmp.replace(dest)
            return size
        except Exception as exc:
            last_err = exc
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            if attempt < attempts:
                time.sleep(1.0 * attempt)
    assert last_err is not None
    raise last_err


def format_anchoring_str(anchoring: tuple[float, ...]) -> str:
    """Format 9 anchoring values into QuickNII's ``ox=...&oy=...`` query string."""
    keys = ("ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz")
    return "&".join(f"{k}={v:.6f}" for k, v in zip(keys, anchoring))


def write_quicknii_xml(
    xml_path: Path,
    series_name: str,
    slices: list[dict[str, Any]],
) -> None:
    """Write a valid QuickNII XML file (properly escaping ``&`` as ``&amp;``)."""
    first_nr = slices[0]["nr"] if slices else 0
    last_nr = slices[-1]["nr"] if slices else 0
    root = ET.Element(
        "series",
        attrib={
            "name": str(series_name),
            "first": str(first_nr),
            "last": str(last_nr),
            "aligner": QUICKNII_ALIGNER,
        },
    )
    for sl in slices:
        ET.SubElement(
            root,
            "slice",
            attrib={
                "filename": sl["filename"],
                "nr": str(sl["nr"]),
                "width": str(sl["width"]),
                "height": str(sl["height"]),
                "anchoring": format_anchoring_str(tuple(sl["anchoring"])),
            },
        )
    ET.indent(root, space="  ")
    tree = ET.ElementTree(root)
    xml_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = xml_path.with_suffix(".xml.tmp")
    tree.write(tmp, encoding="UTF-8", xml_declaration=True)
    tmp.replace(xml_path)


def write_quicknii_json(
    json_path: Path,
    series_name: str,
    slices: list[dict[str, Any]],
) -> None:
    """Write a QUINT / QuickNII / VisuAlign compatible JSON file."""
    payload = {
        "name": str(series_name),
        "target": QUICKNII_TARGET,
        "aligner": QUICKNII_ALIGNER,
        "slices": [
            {
                "filename": sl["filename"],
                "nr": int(sl["nr"]),
                "width": int(sl["width"]),
                "height": int(sl["height"]),
                "anchoring": [round(float(v), 6) for v in sl["anchoring"]],
                "markers": [],
            }
            for sl in slices
        ],
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(json_path)


def find_existing_datasets(out_dir: Path) -> tuple[set[int], set[int]]:
    """Return ``(dataset_ids, specimen_ids)`` already present under ``out_dir``."""
    ds_ids: set[int] = set()
    spec_ids: set[int] = set()
    if not out_dir.exists():
        return ds_ids, spec_ids
    for info_path in out_dir.glob("*/*/*_info.json"):
        try:
            data = json.loads(info_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data.get("id") is not None:
            ds_ids.add(int(data["id"]))
        if data.get("specimen_id") is not None:
            spec_ids.add(int(data["specimen_id"]))
    return ds_ids, spec_ids


def dataset_passes_geometry_filter(
    dataset: dict[str, Any],
    *,
    max_tilt_vox: float = 45.0,
    min_det: float = 0.65,
    max_det: float = 1.55,
    require_qc_date: bool = False,
) -> tuple[bool, str]:
    """Fast zero-download sanity check on Allen Alignment3d / QuickNII anchoring geometry."""
    if require_qc_date and not dataset.get("qc_date"):
        return False, "missing qc_date"

    a3d = dataset.get("alignment3d")
    if not a3d:
        return False, "missing alignment3d"

    # Determinant of 3x3 volume->reference linear transform catches extreme scale distortion.
    t00, t01, t02 = float(a3d["tvr_00"]), float(a3d["tvr_01"]), float(a3d["tvr_02"])
    t10, t11, t12 = float(a3d["tvr_03"]), float(a3d["tvr_04"]), float(a3d["tvr_05"])
    t20, t21, t22 = float(a3d["tvr_06"]), float(a3d["tvr_07"]), float(a3d["tvr_08"])
    det = abs(
        t00 * (t11 * t22 - t12 * t21)
        - t01 * (t10 * t22 - t12 * t20)
        + t02 * (t10 * t21 - t11 * t20)
    )
    if not (min_det <= det <= max_det):
        return False, f"det(tvr)={det:.3f} outside [{min_det}, {max_det}]"

    secs = [
        s for s in dataset.get("section_images", [])
        if not s.get("failed") and s.get("alignment2d") is not None and s.get("width") and s.get("height")
    ]
    if not secs:
        return False, "no non-failed aligned sections"

    max_uy = 0.0
    max_vy = 0.0
    ap_vals: list[float] = []
    for s in secs:
        ox, oy, oz, ux, uy, uz, vx, vy, vz = compute_section_anchoring(s, dataset)
        max_uy = max(max_uy, abs(uy))
        max_vy = max(max_vy, abs(vy))
        # Center AP in QuickNII voxels (0..528)
        ap_vals.append(oy + 0.5 * uy + 0.5 * vy)

    if max_uy > max_tilt_vox or max_vy > max_tilt_vox:
        return False, f"extreme tilt |uy|={max_uy:.1f}, |vy|={max_vy:.1f} > {max_tilt_vox}"

    ap_span = max(ap_vals) - min(ap_vals)
    if ap_span < 250.0:  # require at least ~6.25 mm AP span (whole-brain series)
        return False, f"short AP span ({ap_span * VOXEL_SIZE_UM / 1000.0:.2f} mm)"

    return True, "ok"


def _load_ccf_mask_and_template(atlas_name: str = "allen_mouse_25um") -> tuple[Any, Any]:
    """Lazily load BrainGlobe CCFv3 25 um annotation & template volumes for alignment QA scoring."""
    import numpy as np
    from brainglobe_atlasapi import BrainGlobeAtlas

    bg = BrainGlobeAtlas(atlas_name, check_latest=False)
    ann = np.asarray(bg.annotation)
    tmpl = np.asarray(bg.template, dtype=np.float32)
    t_max = float(tmpl.max()) or 1.0
    tmpl = (tmpl * (255.0 / t_max)).astype(np.uint8)
    return ann, tmpl


def _segment_tissue_silhouette(rgb: Any) -> Any:
    """Segment filled outer brain tissue silhouette for brightfield (ISH/Nissl) & darkfield (FISH/IHC/BDA/S2P)."""
    import cv2
    import numpy as np

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_med = float(np.median(border))

    if bg_med > 140.0:
        inv = np.clip(bg_med - gray.astype(np.float32), 0, 255).astype(np.uint8)
        blur = cv2.GaussianBlur(inv, (0, 0), 2.5)
        thr, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = max(float(thr) * 0.65, 10.0)
        fg = (blur > thr).astype(np.uint8)
    else:
        mx = rgb.max(axis=2).astype(np.float32)
        bg_p90 = float(np.percentile(np.concatenate([mx[0, :], mx[-1, :], mx[:, 0], mx[:, -1]]), 90))
        sig = np.clip(mx - bg_p90, 0, 255).astype(np.uint8)
        blur = cv2.GaussianBlur(sig, (0, 0), 2.5)
        nz = blur[blur > 4]
        if nz.size < 100:
            return np.zeros((h, w), dtype=bool)
        thr = max(6.0, min(float(np.percentile(nz, 15)), 18.0))
        fg = (blur > thr).astype(np.uint8)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 1:
        return np.zeros((h, w), dtype=bool)
    areas = [(int(stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, n)]
    max_area = max(a for a, _ in areas)
    keep = np.zeros((h, w), dtype=np.uint8)
    for a, i in areas:
        if a >= 0.05 * max_area:
            keep[labels == i] = 1

    # Fill internal holes so ventricle/dark-tract gaps don't distort outer silhouette Dice.
    _, l2, _, _ = cv2.connectedComponentsWithStats(1 - keep, connectivity=8)
    ext = set(np.unique(np.concatenate([l2[0, :], l2[-1, :], l2[:, 0], l2[:, -1]])))
    ext.discard(0)
    filled = np.ones((h, w), dtype=bool)
    for lbl in ext:
        filled[l2 == lbl] = False
    return filled


def _sample_ccf_plane_fast(
    ann_vol: Any,
    tmpl_vol: Any,
    anchoring: tuple[float, ...],
    out_w: int,
    out_h: int,
) -> tuple[Any, Any]:
    """Sample filled CCFv3 brain mask and 2D template plane for one QuickNII anchoring."""
    import cv2
    import numpy as np

    a = np.asarray(anchoring, dtype=np.float32)
    o, u, v = a[:3], a[3:6], a[6:9]
    fx = (np.arange(out_w, dtype=np.float32) + 0.5) / float(out_w)
    fy = (np.arange(out_h, dtype=np.float32) + 0.5) / float(out_h)

    qx = o[0] + fx[None, :] * u[0] + fy[:, None] * v[0]
    qy = o[1] + fx[None, :] * u[1] + fy[:, None] * v[1]
    qz = o[2] + fx[None, :] * u[2] + fy[:, None] * v[2]

    n_ap, n_dv, n_ml = ann_vol.shape
    ap_i = np.floor(float(n_ap) - qy).astype(np.int32)
    dv_i = np.floor(float(n_dv) - qz).astype(np.int32)
    ml_i = np.floor(float(n_ml) - qx).astype(np.int32)

    valid = (ap_i >= 0) & (ap_i < n_ap) & (dv_i >= 0) & (dv_i < n_dv) & (ml_i >= 0) & (ml_i < n_ml)
    raw_mask = np.zeros((out_h, out_w), dtype=np.uint8)
    tmpl = np.zeros((out_h, out_w), dtype=np.uint8)
    if valid.any():
        vi, vj, vk = ap_i[valid], dv_i[valid], ml_i[valid]
        raw_mask[valid] = (ann_vol[vi, vj, vk] > 0).astype(np.uint8)
        tmpl[valid] = tmpl_vol[vi, vj, vk]

    _, l2, _, _ = cv2.connectedComponentsWithStats(1 - raw_mask, connectivity=8)
    ext = set(np.unique(np.concatenate([l2[0, :], l2[-1, :], l2[:, 0], l2[:, -1]])))
    ext.discard(0)
    filled = np.ones((out_h, out_w), dtype=bool)
    for lbl in ext:
        filled[l2 == lbl] = False
    return filled, tmpl


def score_dataset_alignment(
    session: requests.Session,
    dataset: dict[str, Any],
    ann_vol: Any,
    tmpl_vol: Any,
    *,
    sample_slices: int = 10,
    ap_range: tuple[float, float] = (0.12, 0.88),
    thumb_max_dim: int = 360,
) -> dict[str, float]:
    """Score brain-to-CCFv3 alignment quality across ``sample_slices`` evenly spaced AP sections.

    Samples across ``ap_range`` (default 10 sections from 12% to 88% of the series,
    covering rostral cortex through midbrain/cerebellum/medulla) and returns
    ``med_dice``, ``p10_dice``, ``min_dice``, ``mean_shift`` (fraction of brain width),
    ``grad_corr`` (internal edge agreement vs CCF template), ``n_scored``, and ``score``.
    """
    import cv2
    import numpy as np

    secs = sorted(
        (
            s for s in dataset.get("section_images", [])
            if not s.get("failed") and s.get("alignment2d") is not None and s.get("width") and s.get("height")
        ),
        key=lambda s: int(s["section_number"]),
    )
    n = len(secs)
    if n == 0:
        return {"med_dice": 0.0, "p10_dice": 0.0, "min_dice": 0.0, "mean_shift": 1.0, "grad_corr": 0.0, "n_scored": 0, "score": -1.0}

    k = max(1, min(int(sample_slices), n))
    if k == 1:
        fracs = [0.5]
    else:
        lo_f, hi_f = ap_range
        fracs = [lo_f + (hi_f - lo_f) * i / (k - 1) for i in range(k)]
    idxs = list(dict.fromkeys(int(round(f * (n - 1))) for f in fracs))
    eq = dataset.get("equalization")

    def _score_one(si: int) -> tuple[float, float, float]:
        sec = secs[si]
        w, h = int(sec["width"]), int(sec["height"])
        ds_lvl = compute_downsample(w, h, max_dim=thumb_max_dim)
        url = build_image_download_url(int(sec["id"]), ds_lvl, eq, quality=75)
        resp = session.get(url, timeout=45.0)
        resp.raise_for_status()
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(io.BytesIO(resp.content)) as im:
            im_rgb = im.convert("RGB")
            rw, rh = im_rgb.size
            if max(rw, rh) > thumb_max_dim:
                sc = thumb_max_dim / float(max(rw, rh))
                im_rgb = im_rgb.resize((max(1, int(round(rw * sc))), max(1, int(round(rh * sc)))), Image.Resampling.BILINEAR)
            rgb = np.asarray(im_rgb, dtype=np.uint8)

        anc = compute_section_anchoring(sec, dataset)
        t_mask = _segment_tissue_silhouette(rgb)
        a_mask, tmpl = _sample_ccf_plane_fast(ann_vol, tmpl_vol, anc, rgb.shape[1], rgb.shape[0])

        inter = int(np.count_nonzero(t_mask & a_mask))
        denom = int(np.count_nonzero(t_mask)) + int(np.count_nonzero(a_mask))
        dice = (2.0 * inter / denom) if denom > 0 else 0.0

        shift = 1.0
        if t_mask.any() and a_mask.any():
            ty, tx = np.nonzero(t_mask)
            ay, ax = np.nonzero(a_mask)
            bw = max(float(ax.max() - ax.min()), 1.0)
            shift = float(np.hypot(tx.mean() - ax.mean(), ty.mean() - ay.mean()) / bw)

        # Internal structural gradient cosine similarity inside the overlap region.
        grad_corr = 0.0
        overlap = t_mask & a_mask
        if int(np.count_nonzero(overlap)) > 200:
            eroded = cv2.erode(overlap.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
            if int(np.count_nonzero(eroded)) > 100:
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
                g_img = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
                g_tmp = cv2.magnitude(
                    cv2.Sobel(tmpl.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3),
                    cv2.Sobel(tmpl.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3),
                )
                v1 = g_img[eroded]
                v2 = g_tmp[eroded]
                v1 = v1 - v1.mean()
                v2 = v2 - v2.mean()
                nrm = float(np.linalg.norm(v1) * np.linalg.norm(v2))
                if nrm > 1e-6:
                    grad_corr = float(np.dot(v1, v2) / nrm)
        return dice, shift, grad_corr

    with ThreadPoolExecutor(max_workers=min(8, len(idxs))) as pool:
        results = list(pool.map(_score_one, idxs))

    dices = [r[0] for r in results]
    shifts = [r[1] for r in results]
    gcorrs = [r[2] for r in results]
    med_d = float(np.median(dices))
    p10_d = float(np.percentile(dices, 10))
    min_d = float(np.min(dices))
    mean_sh = float(np.mean(shifts))
    mean_gc = float(np.mean(gcorrs))
    # Weight median + lower-tail (p10 & min) so a single misaligned region drags down score.
    score = 0.45 * med_d + 0.25 * p10_d + 0.20 * min_d - 1.50 * mean_sh + 0.15 * max(0.0, mean_gc)
    return {
        "med_dice": round(med_d, 4),
        "p10_dice": round(p10_d, 4),
        "min_dice": round(min_d, 4),
        "mean_shift": round(mean_sh, 4),
        "grad_corr": round(mean_gc, 4),
        "n_scored": len(results),
        "score": round(score, 4),
    }


def select_brains_for_spec(
    session: requests.Session,
    spec: ExperimentSpec,
    n_brains: int,
    *,
    min_sections: int = 20,
    seed: int | None = None,
    shuffle: bool = False,
    used_specimen_ids: set[int] | None = None,
    exclude_dataset_ids: set[int] | None = None,
    filter_quality: bool = False,
    rank_candidates: int = 12,
    sample_slices: int = 10,
    min_dice: float = 0.90,
    min_slice_dice: float = 0.84,
    max_shift: float = 0.030,
    max_tilt_vox: float = 45.0,
    ccf_volumes: tuple[Any, Any] | None = None,
) -> list[dict[str, Any]]:
    """Select ``n_brains`` distinct aligned coronal mouse brains for ``spec``."""
    fetch_limit = max(80, n_brains * 20, rank_candidates * 5 if filter_quality else 0)
    candidates = list_candidate_datasets(session, spec, limit_per_filter=fetch_limit)
    if seed is not None:
        random.Random(seed).shuffle(candidates)
    elif shuffle:
        random.SystemRandom().shuffle(candidates)

    seen_specimens: set[int] = set(used_specimen_ids) if used_specimen_ids is not None else set()
    excluded_ds: set[int] = set(exclude_dataset_ids) if exclude_dataset_ids is not None else set()

    if not filter_quality:
        chosen: list[dict[str, Any]] = []
        for cand in candidates:
            if len(chosen) >= n_brains:
                break
            ds_id = int(cand["id"])
            if ds_id in excluded_ds:
                continue
            spec_id = cand.get("specimen_id")
            if spec_id is not None and int(spec_id) in seen_specimens:
                continue

            details = fetch_dataset_details(session, ds_id)
            if details.get("reference_space_id") != CCF_REFERENCE_SPACE_ID:
                continue
            if details.get("alignment3d") is None:
                continue
            aligned_secs = [
                s for s in details.get("section_images", [])
                if not s.get("failed") and s.get("alignment2d") is not None and s.get("width") and s.get("height")
            ]
            if len(aligned_secs) < min_sections:
                continue

            chosen.append(details)
            if spec_id is not None:
                seen_specimens.add(int(spec_id))
                if used_specimen_ids is not None:
                    used_specimen_ids.add(int(spec_id))
        if len(chosen) < n_brains:
            print(
                f"[WARN] {spec.key}: only found {len(chosen)}/{n_brains} brains "
                f"meeting min_sections={min_sections}",
                file=sys.stderr,
            )
        return chosen

    # Quality-filtered mode: screen up to `rank_candidates` geometrically valid unique specimens
    # against CCFv3 thumbnails and keep the top `n_brains` best-aligned brains.
    if ccf_volumes is None:
        ccf_volumes = _load_ccf_mask_and_template()
    ann_vol, tmpl_vol = ccf_volumes

    scored: list[tuple[bool, float, dict[str, Any], dict[str, float]]] = []
    candidate_specimens: set[int] = set(seen_specimens)
    n_screened = 0

    for cand in candidates:
        if n_screened >= rank_candidates:
            break
        ds_id = int(cand["id"])
        if ds_id in excluded_ds:
            continue
        spec_id = cand.get("specimen_id")
        if spec_id is not None and int(spec_id) in candidate_specimens:
            continue

        details = fetch_dataset_details(session, ds_id)
        if details.get("reference_space_id") != CCF_REFERENCE_SPACE_ID:
            continue
        aligned_secs = [
            s for s in details.get("section_images", [])
            if not s.get("failed") and s.get("alignment2d") is not None and s.get("width") and s.get("height")
        ]
        if len(aligned_secs) < min_sections:
            continue

        geom_ok, geom_reason = dataset_passes_geometry_filter(details, max_tilt_vox=max_tilt_vox)
        if not geom_ok:
            print(f"  [skip] {spec.key} ds={ds_id}: {geom_reason}")
            continue

        try:
            metrics = score_dataset_alignment(session, details, ann_vol, tmpl_vol, sample_slices=sample_slices)
        except Exception as exc:
            print(f"  [skip] {spec.key} ds={ds_id}: scoring failed ({exc})", flush=True)
            continue
        passed = (
            metrics["med_dice"] >= min_dice
            and metrics["p10_dice"] >= min_slice_dice
            and metrics["mean_shift"] <= max_shift
        )
        n_screened += 1
        if spec_id is not None:
            candidate_specimens.add(int(spec_id))
        tag = "PASS" if passed else "low "
        print(
            f"  [{tag}] {spec.key} ds={ds_id:9d} ({metrics['n_scored']}sl) | score={metrics['score']:.3f} "
            f"med={metrics['med_dice']:.3f} p10={metrics['p10_dice']:.3f} min={metrics['min_dice']:.3f} "
            f"shift={metrics['mean_shift']:.3f} grad={metrics['grad_corr']:+.3f}",
            flush=True,
        )
        details["_alignment_quality"] = metrics
        scored.append((passed, metrics["score"], details, metrics))

    # Rank passing brains first by composite quality score, then fallback by score if needed.
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    chosen = []
    for passed, _, details, metrics in scored:
        if len(chosen) >= n_brains:
            break
        if not passed:
            print(
                f"[WARN] {spec.key}: accepting best available ds={details['id']} below strict threshold "
                f"(med_dice={metrics['med_dice']:.3f}, min_dice={metrics['min_dice']:.3f})",
                file=sys.stderr,
            )
        chosen.append(details)
        spec_id = details.get("specimen_id")
        if spec_id is not None and used_specimen_ids is not None:
            used_specimen_ids.add(int(spec_id))
    return chosen


def verify_local_vs_api_anchoring(
    session: requests.Session,
    section: dict[str, Any],
    dataset: dict[str, Any],
    tol_voxels: float = 0.01,
) -> float:
    """Spot-check local Alignment2d+Alignment3d anchoring against Allen's image_to_reference API."""
    loc = compute_section_anchoring(section, dataset, use_api_coords=False)
    api = compute_section_anchoring(section, dataset, session=session, use_api_coords=True)
    max_diff = max(abs(a - b) for a, b in zip(loc, api))
    if max_diff > tol_voxels:
        raise RuntimeError(
            f"Anchoring mismatch for dataset {dataset['id']} section {section['id']}: "
            f"max_diff={max_diff:.6f} voxels > tol={tol_voxels}"
        )
    return max_diff


def export_dataset_to_quicknii(
    session: requests.Session,
    dataset: dict[str, Any],
    out_dir: Path,
    *,
    experiment_type: str,
    max_dim: int = 5500,
    downsample: int | None = None,
    quality: int = 95,
    get_orig: bool = False,
    overwrite: bool = False,
    use_api_coords: bool = False,
    verify_coords: bool = True,
    max_sections: int | None = None,
    workers: int = 4,
) -> dict[str, Any]:
    """Download one Allen SectionDataSet and write QuickNII XML + JSON + metadata."""
    ds_id = int(dataset["id"])
    series_dir = out_dir / experiment_type / str(ds_id)
    series_dir.mkdir(parents=True, exist_ok=True)

    # Save raw Allen API metadata snapshot (excluding internal QA scoring field).
    info_path = series_dir / f"{ds_id}_info.json"
    raw_meta = {k: v for k, v in dataset.items() if not k.startswith("_")}
    info_path.write_text(json.dumps(raw_meta, indent=2), encoding="utf-8")

    # Sort non-failed aligned coronal sections by section_number.
    sections = sorted(
        (
            s for s in dataset.get("section_images", [])
            if not s.get("failed")
            and (use_api_coords or s.get("alignment2d") is not None)
            and s.get("width")
            and s.get("height")
        ),
        key=lambda s: int(s["section_number"]),
    )
    if max_sections is not None and max_sections > 0 and len(sections) > max_sections:
        # Evenly sample across the AP range so short test runs cover the whole brain.
        if max_sections == 1:
            sections = [sections[len(sections) // 2]]
        else:
            idxs = [round(i * (len(sections) - 1) / (max_sections - 1)) for i in range(max_sections)]
            sections = [sections[i] for i in dict.fromkeys(idxs)]

    if not sections:
        raise RuntimeError(f"Dataset {ds_id} has no aligned sections")

    if verify_coords and not use_api_coords:
        mid = sections[len(sections) // 2]
        diff = verify_local_vs_api_anchoring(session, mid, dataset)
        print(f"  [verified] dataset {ds_id} mid-section {mid['id']} local vs API max_diff={diff:.6f} voxels")

    eq = dataset.get("equalization")
    orig_dir = series_dir / "originals"
    if get_orig:
        orig_dir.mkdir(exist_ok=True)

    def _process_one(sec: dict[str, Any]) -> dict[str, Any]:
        sec_id = int(sec["id"])
        sec_num = int(sec["section_number"])
        orig_w, orig_h = int(sec["width"]), int(sec["height"])
        fname = f"{sec_id}_s{sec_num:04d}.jpg"

        anchoring = compute_section_anchoring(
            sec, dataset, session=session, use_api_coords=use_api_coords
        )
        ds_lvl = int(downsample) if downsample is not None else compute_downsample(orig_w, orig_h, max_dim=max_dim)
        dl_url = build_image_download_url(sec_id, ds_lvl, eq, quality=quality)
        dl_w, dl_h = download_image(session, dl_url, series_dir / fname, overwrite=overwrite)

        if get_orig and ds_lvl > 0:
            orig_url = build_image_download_url(sec_id, 0, eq, quality=quality)
            download_image(session, orig_url, orig_dir / fname, overwrite=overwrite)

        return {
            "experiment_type": experiment_type,
            "dataset_id": ds_id,
            "specimen_id": dataset.get("specimen_id"),
            "section_id": sec_id,
            "filename": fname,
            "rel_path": f"{experiment_type}/{ds_id}/{fname}",
            "nr": sec_num,
            "width": dl_w,
            "height": dl_h,
            "orig_width": orig_w,
            "orig_height": orig_h,
            "downsample": ds_lvl,
            "anchoring": anchoring,
        }

    records: list[dict[str, Any]] = []
    if workers <= 1:
        for i, sec in enumerate(sections, 1):
            rec = _process_one(sec)
            records.append(rec)
            print(f"\r  [{experiment_type}/{ds_id}] {i}/{len(sections)} ({rec['filename']})", end="", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_process_one, sec) for sec in sections]
            for i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                records.append(rec)
                print(f"\r  [{experiment_type}/{ds_id}] {i}/{len(sections)} ({rec['filename']})", end="", flush=True)
    print()

    records.sort(key=lambda r: (r["nr"], r["section_id"]))

    xml_path = series_dir / f"{ds_id}.xml"
    json_path = series_dir / f"{ds_id}.json"
    write_quicknii_xml(xml_path, str(ds_id), records)
    write_quicknii_json(json_path, str(ds_id), records)

    return {
        "experiment_type": experiment_type,
        "dataset_id": ds_id,
        "specimen_id": dataset.get("specimen_id"),
        "products": [p.get("abbreviation") or p.get("name") for p in dataset.get("products", [])],
        "treatments": [t.get("name") for t in dataset.get("treatments", [])],
        "reference_space_id": dataset.get("reference_space_id"),
        "section_thickness_um": dataset.get("section_thickness"),
        "n_sections": len(records),
        "alignment_quality": dataset.get("_alignment_quality"),
        "xml": str(xml_path),
        "json": str(json_path),
        "slices": records,
    }


def write_manifest(out_dir: Path, summaries: list[dict[str, Any]]) -> None:
    """Write/update top-level ``manifest.csv`` (one row per slice) and ``summary.json`` (per brain).

    Existing rows for datasets not in ``summaries`` are preserved so incremental runs
    (e.g. adding one more brain to an existing folder) do not clobber earlier entries.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "manifest.csv"
    fieldnames = [
        "experiment_type",
        "dataset_id",
        "specimen_id",
        "section_id",
        "nr",
        "filename",
        "rel_path",
        "width",
        "height",
        "orig_width",
        "orig_height",
        "downsample",
        "ox",
        "oy",
        "oz",
        "ux",
        "uy",
        "uz",
        "vx",
        "vy",
        "vz",
    ]
    new_keys = {(str(b["experiment_type"]), str(b["dataset_id"])) for b in summaries}

    kept_rows: list[dict[str, Any]] = []
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if (row.get("experiment_type", ""), row.get("dataset_id", "")) not in new_keys:
                    kept_rows.append(row)

    new_rows: list[dict[str, Any]] = []
    for brain in summaries:
        for sl in brain["slices"]:
            ox, oy, oz, ux, uy, uz, vx, vy, vz = sl["anchoring"]
            new_rows.append(
                {
                    "experiment_type": sl["experiment_type"],
                    "dataset_id": sl["dataset_id"],
                    "specimen_id": sl["specimen_id"],
                    "section_id": sl["section_id"],
                    "nr": sl["nr"],
                    "filename": sl["filename"],
                    "rel_path": sl["rel_path"],
                    "width": sl["width"],
                    "height": sl["height"],
                    "orig_width": sl["orig_width"],
                    "orig_height": sl["orig_height"],
                    "downsample": sl["downsample"],
                    "ox": f"{ox:.6f}",
                    "oy": f"{oy:.6f}",
                    "oz": f"{oz:.6f}",
                    "ux": f"{ux:.6f}",
                    "uy": f"{uy:.6f}",
                    "uz": f"{uz:.6f}",
                    "vx": f"{vx:.6f}",
                    "vy": f"{vy:.6f}",
                    "vz": f"{vz:.6f}",
                }
            )

    tmp_csv = csv_path.with_suffix(".csv.tmp")
    with open(tmp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept_rows)
        writer.writerows(new_rows)
    tmp_csv.replace(csv_path)

    summary_path = out_dir / "summary.json"
    kept_summaries: list[dict[str, Any]] = []
    if summary_path.exists():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(prev, list):
                kept_summaries = [
                    b for b in prev
                    if (str(b.get("experiment_type", "")), str(b.get("dataset_id", ""))) not in new_keys
                ]
        except Exception:
            pass
    summary_clean = kept_summaries + [{k: v for k, v in b.items() if k != "slices"} for b in summaries]
    tmp_sum = summary_path.with_suffix(".json.tmp")
    tmp_sum.write_text(json.dumps(summary_clean, indent=2), encoding="utf-8")
    tmp_sum.replace(summary_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Query the Allen Brain Map API for pre-aligned coronal mouse brain datasets "
            "across histological & S2P experiment modalities and convert them to QuickNII "
            "format (XML + JSON + Oxyz/Uxyz/Vxyz anchoring vectors)."
        )
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("allen_quicknii"),
        help="Output root directory (default: ./allen_quicknii)",
    )
    parser.add_argument(
        "--per-type",
        type=int,
        default=2,
        help="Number of distinct mouse brains to download per experiment type (default: 2)",
    )
    parser.add_argument(
        "--types",
        nargs="+",
        choices=list(EXPERIMENT_SPECS.keys()),
        default=list(EXPERIMENT_SPECS.keys()),
        help=f"Experiment modalities to include (default: all: {', '.join(EXPERIMENT_SPECS.keys())})",
    )
    parser.add_argument(
        "--dataset-ids",
        nargs="+",
        type=int,
        default=None,
        help="Convert specific Allen SectionDataSet IDs instead of auto-discovering by type",
    )
    parser.add_argument(
        "--min-sections",
        type=int,
        default=20,
        help="Minimum number of aligned coronal sections required per brain (default: 20)",
    )
    parser.add_argument(
        "--max-sections",
        type=int,
        default=None,
        help="Optionally cap slices per brain (evenly sampled across AP; useful for quick tests)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed to randomly sample brains reproducibly instead of taking deterministic top IDs",
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help="Randomly sample brains using a fresh random order (use --seed N for reproducible sampling)",
    )
    parser.add_argument(
        "--exclude-existing",
        action="store_true",
        help="Skip datasets/specimens already present in --out (useful when adding more brains to an existing folder)",
    )
    parser.add_argument(
        "--filter-quality",
        action="store_true",
        help="Screen candidate brains for alignment quality (geometry + thumbnail CCFv3 Dice/shift/gradient ranking; requires brainglobe-atlasapi, opencv, numpy)",
    )
    parser.add_argument(
        "--rank-candidates",
        type=int,
        default=12,
        help="Number of candidate brains per type to score when --filter-quality is set (default: 12)",
    )
    parser.add_argument(
        "--sample-slices",
        type=int,
        default=10,
        help="Number of evenly spaced AP slices per candidate brain scored when --filter-quality is set (default: 10)",
    )
    parser.add_argument(
        "--min-dice",
        type=float,
        default=0.90,
        help="Minimum median tissue-vs-CCFv3 Dice score when --filter-quality is set (default: 0.90)",
    )
    parser.add_argument(
        "--min-slice-dice",
        type=float,
        default=0.84,
        help="Minimum single-slice tissue-vs-CCFv3 Dice score across sampled slices when --filter-quality is set (default: 0.84)",
    )
    parser.add_argument(
        "--max-shift",
        type=float,
        default=0.030,
        help="Maximum mean tissue-vs-CCFv3 centroid shift (fraction of brain width) when --filter-quality is set (default: 0.030)",
    )
    parser.add_argument(
        "--max-tilt-vox",
        type=float,
        default=45.0,
        help="Maximum |uy| or |vy| tilt in 25 um voxels when --filter-quality is set (default: 45.0)",
    )
    parser.add_argument(
        "--max-dim",
        type=int,
        default=5500,
        help="Target maximum image width/height in pixels for automatic downsampling (default: 5500; use 0 for native full resolution)",
    )
    parser.add_argument(
        "--downsample",
        type=int,
        default=None,
        help="Explicit Allen pyramid downsample tier (0=full native res, 1=1/2, 2=1/4, ...); overrides --max-dim",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=95,
        help="Allen API JPEG compression quality 1-100 (default: 95; Allen server default is ~80)",
    )
    parser.add_argument(
        "--get-orig",
        action="store_true",
        help="Also download full-resolution (downsample=0) JPEGs into each brain's originals/ folder",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download images even if they already exist (use when upgrading --quality or --max-dim/--downsample)",
    )
    parser.add_argument(
        "--use-api-coords",
        action="store_true",
        help="Query /image_to_reference for every corner (3 calls/slice) instead of computing locally from Alignment2d+Alignment3d",
    )
    parser.add_argument(
        "--no-verify-coords",
        action="store_true",
        help="Skip the 1-slice/brain spot check against /image_to_reference",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent image download threads per brain (default: 4)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Discover and print the selected Allen datasets without downloading images",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    session = build_session()
    selected: list[tuple[str, dict[str, Any]]] = []

    if args.dataset_ids:
        for ds_id in args.dataset_ids:
            details = fetch_dataset_details(session, ds_id)
            selected.append(("custom", details))
    else:
        used_specimens: set[int] = set()
        excluded_datasets: set[int] = set()
        if args.exclude_existing:
            excluded_datasets, existing_specimens = find_existing_datasets(args.out)
            used_specimens.update(existing_specimens)
        ccf_volumes = None
        if args.filter_quality:
            print("Loading Allen CCFv3 25 um atlas for alignment quality screening...", flush=True)
            ccf_volumes = _load_ccf_mask_and_template()
        for exp_key in args.types:
            spec = EXPERIMENT_SPECS[exp_key]
            print(f"Discovering {args.per_type} coronal mouse brain(s) for '{exp_key}' ({spec.label})...")
            brains = select_brains_for_spec(
                session,
                spec,
                args.per_type,
                min_sections=args.min_sections,
                seed=args.seed,
                shuffle=args.random,
                used_specimen_ids=used_specimens,
                exclude_dataset_ids=excluded_datasets,
                filter_quality=args.filter_quality,
                rank_candidates=args.rank_candidates,
                sample_slices=args.sample_slices,
                min_dice=args.min_dice,
                min_slice_dice=args.min_slice_dice,
                max_shift=args.max_shift,
                max_tilt_vox=args.max_tilt_vox,
                ccf_volumes=ccf_volumes,
            )
            for ds in brains:
                prods = [p.get("abbreviation") or p.get("name") for p in ds.get("products", [])]
                treats = [t.get("name") for t in ds.get("treatments", [])]
                n_sec = sum(1 for s in ds.get("section_images", []) if s.get("alignment2d") is not None)
                print(
                    f"  -> dataset={ds['id']} specimen={ds.get('specimen_id')} "
                    f"sections={n_sec} thickness={ds.get('section_thickness')}um "
                    f"products={prods} treatments={treats}"
                )
                selected.append((exp_key, ds))

    if args.dry_run:
        print(f"\nDry run complete: {len(selected)} brain(s) selected.")
        return 0

    summaries: list[dict[str, Any]] = []
    for exp_key, ds in selected:
        print(f"\nExporting {exp_key} dataset {ds['id']} -> {args.out / exp_key / str(ds['id'])}")
        summary = export_dataset_to_quicknii(
            session,
            ds,
            args.out,
            experiment_type=exp_key,
            max_dim=args.max_dim,
            downsample=args.downsample,
            quality=args.quality,
            get_orig=args.get_orig,
            overwrite=args.overwrite,
            use_api_coords=args.use_api_coords,
            verify_coords=not args.no_verify_coords,
            max_sections=args.max_sections,
            workers=args.workers,
        )
        summaries.append(summary)

    write_manifest(args.out, summaries)
    total_slices = sum(s["n_sections"] for s in summaries)
    print(
        f"\nDone! Exported {len(summaries)} brain(s) ({total_slices} slices) to {args.out.resolve()}\n"
        f"Manifest: {(args.out / 'manifest.csv').resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
