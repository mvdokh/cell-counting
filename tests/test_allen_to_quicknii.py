from __future__ import annotations

import csv
import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "allen_to_quicknii.py"
_SPEC = importlib.util.spec_from_file_location("allen_to_quicknii", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
a2q = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = a2q
_SPEC.loader.exec_module(a2q)


def test_pir_corners_to_quicknii_anchoring():
    # Identity coronal plane at AP=5000 um (P=200 vox), spanning R=[0..11400] um, I=[0..8000] um
    o_pir = (5000.0, 0.0, 0.0)
    u_pir = (5000.0, 0.0, 11400.0)
    v_pir = (5000.0, 8000.0, 0.0)
    anc = a2q.pir_corners_to_quicknii_anchoring(o_pir, u_pir, v_pir)
    # Expected QuickNII RAS [456, 528, 320]:
    # O = (0, 528 - 200, 320 - 0) = (0, 328, 320)
    # U = (456, 0, 0)
    # V = (0, 0, -320)
    np.testing.assert_allclose(anc, (0.0, 328.0, 320.0, 456.0, 0.0, 0.0, 0.0, 0.0, -320.0))


def test_compute_section_anchoring_local_matches_affine():
    # Construct a simple coronal dataset:
    # 1 pixel = 10 um; section (x, y) -> volume (vx=10*x, vy=10*y, vz=sec_num*100)
    # volume -> PIR: P = vz + 1000, I = vy + 200, R = vx + 300
    a2d = {
        "tsv_00": 10.0, "tsv_01": 0.0, "tsv_04": 0.0,
        "tsv_02": 0.0, "tsv_03": 10.0, "tsv_05": 0.0,
    }
    a3d = {
        "tvr_00": 0.0, "tvr_01": 0.0, "tvr_02": 1.0, "tvr_09": 1000.0,
        "tvr_03": 0.0, "tvr_04": 1.0, "tvr_05": 0.0, "tvr_10": 200.0,
        "tvr_06": 1.0, "tvr_07": 0.0, "tvr_08": 0.0, "tvr_11": 300.0,
    }
    dataset = {"section_thickness": 100.0, "alignment3d": a3d}
    section = {"id": 123, "section_number": 40, "width": 1000, "height": 700, "alignment2d": a2d}

    anc = a2q.compute_section_anchoring(section, dataset)
    # O_pir = (40*100+1000, 200, 300) = (5000, 200, 300) -> vox (200, 8, 12)
    # U_pir = (5000, 200, 10300) -> delta_r = 400 vox
    # V_pir = (5000, 7200, 300) -> delta_i = 280 vox
    np.testing.assert_allclose(anc, (12.0, 328.0, 312.0, 400.0, 0.0, 0.0, 0.0, 0.0, -280.0))


def test_compute_downsample_targets_max_dim():
    assert a2q.compute_downsample(1000, 800, max_dim=5500) == 0
    assert a2q.compute_downsample(10065, 7969, max_dim=5500) == 1  # 5032 x 3984
    assert a2q.compute_downsample(15456, 9904, max_dim=5500) == 2  # 3864 x 2476
    assert a2q.compute_downsample(39998, 29998, max_dim=5500) == 3  # 4999 x 3749
    assert a2q.compute_downsample(39998, 29998, max_dim=0) == 0  # native full res


def test_build_image_download_url():
    assert a2q.build_image_download_url(42, 3, None) == (
        "http://api.brain-map.org/api/v2/image_download/42?downsample=3&quality=95"
    )
    assert a2q.build_image_download_url(42, 3, None, quality=None) == (
        "http://api.brain-map.org/api/v2/image_download/42?downsample=3"
    )
    eq = {
        "red_lower": 10, "red_upper": 2000,
        "green_lower": 20, "green_upper": 3000,
        "blue_lower": 0, "blue_upper": 4095,
    }
    assert a2q.build_image_download_url(42, 2, eq, quality=100) == (
        "http://api.brain-map.org/api/v2/image_download/42?range=10,2000,20,3000,0,4095&downsample=2&quality=100"
    )
    with pytest.raises(ValueError):
        a2q.build_image_download_url(42, 0, None, quality=101)


def test_write_quicknii_xml_json_and_manifest(tmp_path: Path):
    slices = [
        {
            "experiment_type": "ish",
            "dataset_id": 74658173,
            "specimen_id": 999,
            "section_id": 1001,
            "filename": "1001_s0001.jpg",
            "rel_path": "ish/74658173/1001_s0001.jpg",
            "nr": 1,
            "width": 1258,
            "height": 996,
            "orig_width": 10065,
            "orig_height": 7969,
            "downsample": 3,
            "anchoring": (8.1, 230.1, 342.7, 444.6, -2.5, 18.9, 14.6, -1.0, -358.7),
        },
        {
            "experiment_type": "ish",
            "dataset_id": 74658173,
            "specimen_id": 999,
            "section_id": 1002,
            "filename": "1002_s0002.jpg",
            "rel_path": "ish/74658173/1002_s0002.jpg",
            "nr": 2,
            "width": 1258,
            "height": 996,
            "orig_width": 10065,
            "orig_height": 7969,
            "downsample": 3,
            "anchoring": (8.2, 226.1, 342.7, 444.6, -2.5, 18.9, 14.6, -1.0, -358.7),
        },
    ]

    xml_path = tmp_path / "74658173.xml"
    a2q.write_quicknii_xml(xml_path, "74658173", slices)
    raw_xml = xml_path.read_text(encoding="utf-8")
    assert "&amp;oy=" in raw_xml  # properly XML-escaped

    tree = ET.parse(xml_path)
    root = tree.getroot()
    assert root.tag == "series"
    assert root.attrib["name"] == "74658173"
    assert root.attrib["first"] == "1"
    assert root.attrib["last"] == "2"
    elems = list(root)
    assert len(elems) == 2
    assert elems[0].attrib["filename"] == "1001_s0001.jpg"
    assert elems[0].attrib["width"] == "1258"
    assert elems[0].attrib["anchoring"].startswith("ox=8.100000&oy=230.100000&oz=342.700000")

    json_path = tmp_path / "74658173.json"
    a2q.write_quicknii_json(json_path, "74658173", slices)
    jdata = json.loads(json_path.read_text(encoding="utf-8"))
    assert jdata["target"] == "ABA_Mouse_CCFv3_2017_25um.cutlas"
    assert len(jdata["slices"]) == 2
    assert jdata["slices"][0]["anchoring"] == pytest.approx(list(slices[0]["anchoring"]))
    assert jdata["slices"][0]["markers"] == []

    a2q.write_manifest(
        tmp_path,
        [{"experiment_type": "ish", "dataset_id": 74658173, "n_sections": 2, "slices": slices}],
    )
    with open(tmp_path / "manifest.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["dataset_id"] == "74658173"
    assert float(rows[0]["ox"]) == pytest.approx(8.1)
    assert float(rows[1]["vz"]) == pytest.approx(-358.7)

    # Incremental write_manifest preserves previously exported brains
    other_slice = dict(slices[0], experiment_type="ihc", dataset_id=100141262, section_id=2001)
    a2q.write_manifest(
        tmp_path,
        [{"experiment_type": "ihc", "dataset_id": 100141262, "n_sections": 1, "slices": [other_slice]}],
    )
    with open(tmp_path / "manifest.csv", newline="", encoding="utf-8") as f:
        merged_rows = list(csv.DictReader(f))
    assert len(merged_rows) == 3
    assert {r["dataset_id"] for r in merged_rows} == {"74658173", "100141262"}
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert {s["dataset_id"] for s in summary} == {74658173, 100141262}


def test_select_brains_enforces_unique_specimens_and_min_sections(monkeypatch):
    candidates = [
        {"id": 1, "specimen_id": 100},  # too few sections
        {"id": 2, "specimen_id": 200},  # valid
        {"id": 3, "specimen_id": 200},  # duplicate specimen_id -> skip
        {"id": 4, "specimen_id": 300},  # missing alignment3d -> skip
        {"id": 5, "specimen_id": 400},  # valid
    ]
    details_map = {
        1: {"id": 1, "specimen_id": 100, "reference_space_id": 9, "alignment3d": {}, "section_images": [{"alignment2d": {}, "width": 100, "height": 100}] * 5},
        2: {"id": 2, "specimen_id": 200, "reference_space_id": 9, "alignment3d": {}, "section_images": [{"alignment2d": {}, "width": 100, "height": 100}] * 25},
        3: {"id": 3, "specimen_id": 200, "reference_space_id": 9, "alignment3d": {}, "section_images": [{"alignment2d": {}, "width": 100, "height": 100}] * 30},
        4: {"id": 4, "specimen_id": 300, "reference_space_id": 9, "alignment3d": None, "section_images": [{"alignment2d": {}, "width": 100, "height": 100}] * 30},
        5: {"id": 5, "specimen_id": 400, "reference_space_id": 9, "alignment3d": {}, "section_images": [{"alignment2d": {}, "width": 100, "height": 100}] * 40},
    }

    monkeypatch.setattr(a2q, "list_candidate_datasets", lambda *args, **kwargs: candidates)
    monkeypatch.setattr(a2q, "fetch_dataset_details", lambda session, ds_id: details_map[ds_id])

    used = set()
    chosen = a2q.select_brains_for_spec(
        session=None,  # type: ignore[arg-type]
        spec=a2q.EXPERIMENT_SPECS["ish"],
        n_brains=2,
        min_sections=20,
        used_specimen_ids=used,
    )
    assert [c["id"] for c in chosen] == [2, 5]
    assert used == {200, 400}


def test_geometry_filter_and_quality_ranking(monkeypatch):
    # Construct two synthetic datasets: one well-behaved coronal, one with huge tilt |vy|=80
    def _make_ds(ds_id: int, spec_id: int, tilt_vy_um_per_px: float = 0.0) -> dict:
        a2d = {
            "tsv_00": 10.0, "tsv_01": 0.0, "tsv_04": 0.0,
            "tsv_02": 0.0, "tsv_03": 10.0, "tsv_05": 0.0,
        }
        a3d = {
            "tvr_00": 0.0, "tvr_01": tilt_vy_um_per_px, "tvr_02": 1.0, "tvr_09": 500.0,
            "tvr_03": 0.0, "tvr_04": 1.0, "tvr_05": 0.0, "tvr_10": 200.0,
            "tvr_06": 1.0, "tvr_07": 0.0, "tvr_08": 0.0, "tvr_11": 300.0,
        }
        secs = [
            {"id": ds_id * 1000 + i, "section_number": i * 20, "width": 1000, "height": 700, "failed": False, "alignment2d": a2d}
            for i in range(25)
        ]
        return {
            "id": ds_id, "specimen_id": spec_id, "reference_space_id": 9,
            "section_thickness": 25.0, "alignment3d": a3d, "section_images": secs,
        }

    good_a = _make_ds(10, 100, tilt_vy_um_per_px=0.0)
    bad_tilt = _make_ds(11, 101, tilt_vy_um_per_px=0.35)  # |vy| = 0.35 * 7000 / 25 = 98 vox > 45
    good_b = _make_ds(12, 102, tilt_vy_um_per_px=0.0)
    good_c = _make_ds(13, 103, tilt_vy_um_per_px=0.0)

    ok_a, _ = a2q.dataset_passes_geometry_filter(good_a, max_tilt_vox=45.0)
    ok_bad, reason = a2q.dataset_passes_geometry_filter(bad_tilt, max_tilt_vox=45.0)
    assert ok_a is True
    assert ok_bad is False and "tilt" in reason

    cands = [{"id": d["id"], "specimen_id": d["specimen_id"]} for d in (good_a, bad_tilt, good_b, good_c)]
    dmap = {d["id"]: d for d in (good_a, bad_tilt, good_b, good_c)}
    scores = {
        10: {"med_dice": 0.86, "p10_dice": 0.75, "min_dice": 0.70, "mean_shift": 0.04, "grad_corr": 0.1, "n_scored": 10, "score": 0.70},
        12: {"med_dice": 0.96, "p10_dice": 0.94, "min_dice": 0.92, "mean_shift": 0.01, "grad_corr": 0.3, "n_scored": 10, "score": 0.92},
        13: {"med_dice": 0.93, "p10_dice": 0.90, "min_dice": 0.88, "mean_shift": 0.015, "grad_corr": 0.2, "n_scored": 10, "score": 0.88},
    }
    monkeypatch.setattr(a2q, "list_candidate_datasets", lambda *args, **kwargs: cands)
    monkeypatch.setattr(a2q, "fetch_dataset_details", lambda session, ds_id: dmap[ds_id])
    monkeypatch.setattr(a2q, "score_dataset_alignment", lambda session, ds, ann, tmpl, **kw: scores[ds["id"]])

    chosen = a2q.select_brains_for_spec(
        session=None,  # type: ignore[arg-type]
        spec=a2q.EXPERIMENT_SPECS["ish"],
        n_brains=2,
        filter_quality=True,
        rank_candidates=10,
        ccf_volumes=(None, None),
    )
    # bad_tilt rejected by geometry; 12 & 13 pass and outrank 10
    assert [c["id"] for c in chosen] == [12, 13]

