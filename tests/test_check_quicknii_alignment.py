from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "check_quicknii_alignment.py"
_SPEC = importlib.util.spec_from_file_location("check_quicknii_alignment", _SCRIPT_PATH)
assert _SPEC and _SPEC.loader
cqa = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = cqa
_SPEC.loader.exec_module(cqa)


def _make_dummy_jpg(path: Path, size: tuple[int, int] = (64, 48)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), 80, dtype=np.uint8)
    Image.fromarray(arr).save(path, format="JPEG")


def test_parse_quicknii_json_and_xml_and_discover(tmp_path: Path):
    # Brain 1: JSON + XML + _info.json (should pick JSON and ignore _info.json)
    b1 = tmp_path / "ish" / "3"
    _make_dummy_jpg(b1 / "101_s0002.jpg")
    _make_dummy_jpg(b1 / "100_s0001.jpg")
    (b1 / "3_info.json").write_text('{"id": 3}', encoding="utf-8")
    (b1 / "3.json").write_text(
        json.dumps(
            {
                "name": "3",
                "target": "ABA_Mouse_CCFv3_2017_25um.cutlas",
                "slices": [
                    {"filename": "101_s0002.jpg", "nr": 2, "width": 64, "height": 48, "anchoring": [1, 2, 3, 4, 5, 6, 7, 8, 9]},
                    {"filename": "100_s0001.jpg", "nr": 1, "width": 64, "height": 48, "anchoring": [0, 1, 2, 3, 4, 5, 6, 7, 8]},
                ],
            }
        ),
        encoding="utf-8",
    )

    # Brain 2: Legacy XML with unescaped bare `&` (matching upstream allen2quicknii.py)
    b2 = tmp_path / "ihc" / "100141805"
    _make_dummy_jpg(b2 / "200_s0010.jpg")
    (b2 / "100141805.xml").write_text(
        "<?xml version='1.0' encoding='UTF-8'?>\n"
        "<series name='100141805' first='10' last='10'>\n"
        "  <slice filename='200_s0010.jpg' nr='10' width='64' height='48' "
        "anchoring='ox=10&oy=200&oz=300&ux=400&uy=0&uz=0&vx=0&vy=0&vz=-250'/>\n"
        "</series>\n",
        encoding="utf-8",
    )

    (tmp_path / "summary.json").write_text("[]", encoding="utf-8")

    brains = cqa.discover_brains(tmp_path)
    assert len(brains) == 2
    by_id = {b.dataset_id: b for b in brains}
    assert by_id["3"].experiment_type == "ish"
    assert by_id["3"].descriptor_path.suffix == ".json"
    assert [s.nr for s in by_id["3"].slices] == [1, 2]
    assert by_id["100141805"].experiment_type == "ihc"
    assert by_id["100141805"].slices[0].anchoring == (10.0, 200.0, 300.0, 400.0, 0.0, 0.0, 0.0, 0.0, -250.0)


def test_sample_quicknii_atlas_and_composite():
    # Minimal mock CCFv3-shaped small volume (AP=20, DV=16, ML=24)
    ann_vol = np.zeros((20, 16, 24), dtype=np.uint32)
    ann_vol[10, 4:12, 4:12] = 100
    ann_vol[10, 4:12, 12:20] = 200
    tmpl_vol = np.full((20, 16, 24), 128.0, dtype=np.float32)
    mock_atlas = SimpleNamespace(
        annotation=ann_vol,
        template=tmpl_vol,
        structures={
            0: {"acronym": "outside", "name": "Outside", "rgb_triplet": [0, 0, 0]},
            100: {"acronym": "R1", "name": "Region 1", "rgb_triplet": [255, 0, 0]},
            200: {"acronym": "R2", "name": "Region 2", "rgb_triplet": [0, 255, 0]},
        },
    )

    # Coronal plane at AP index 10 -> q_y = 20 - 10.5 = 9.5; span full ML [0..24] and DV [0..16]
    anchoring = (0.0, 9.5, 16.0, 24.0, 0.0, 0.0, 0.0, 0.0, -16.0)
    ann, tmpl, coords_um = cqa.sample_quicknii_atlas(mock_atlas, anchoring, out_w=24, out_h=16)

    # Note: ml = 24 - q_x, so left half of image (q_x < 12) maps to ml >= 12 (region 200)
    assert ann[8, 6] == 200
    assert ann[8, 18] == 100
    assert ann[0, 0] == 0
    assert tmpl[8, 6] == 255
    assert np.isclose(coords_um[8, 6, 0], 10.5 * 25.0)

    lut = cqa.build_structure_color_lut(mock_atlas)
    ann_rgb = cqa.colorize_annotation(ann, lut)
    base = np.full((16, 24, 3), 40, dtype=np.uint8)

    off = cqa.composite_slice(base, ann, tmpl, ann_rgb, show_atlas=False)
    np.testing.assert_array_equal(off, base)

    on = cqa.composite_slice(
        base, ann, tmpl, ann_rgb, show_atlas=True, show_outlines=True, outline_opacity=1.0, outline_color=(255, 240, 0)
    )
    # Boundary between region 200 and 100 at x=12 should be yellow
    assert tuple(on[8, 12]) == (255, 240, 0)
    # Interior of region 200 should still be base color when fill_opacity=0
    assert tuple(on[8, 6]) == (40, 40, 40)


def test_qa_csv_roundtrip(tmp_path: Path):
    qa_path = tmp_path / "alignment_qa.csv"
    sl1 = cqa.QuickNIISlice("100_s0001.jpg", tmp_path / "ish" / "3" / "100_s0001.jpg", 1, 64, 48, (0,) * 9)
    sl2 = cqa.QuickNIISlice("101_s0002.jpg", tmp_path / "ish" / "3" / "101_s0002.jpg", 2, 64, 48, (0,) * 9)
    sl3 = cqa.QuickNIISlice("200_s0010.jpg", tmp_path / "ihc" / "10" / "200_s0010.jpg", 10, 64, 48, (0,) * 9)
    brains = [
        cqa.QuickNIIBrain("ish / 3", "ish", "3", tmp_path / "ish" / "3" / "3.json", [sl1, sl2]),
        cqa.QuickNIIBrain("ihc / 10", "ihc", "10", tmp_path / "ihc" / "10" / "10.json", [sl3]),
    ]
    qa_map = {
        cqa.make_slice_qa_key(brains[0], sl1): {"status": "good", "dice": 0.945, "shift": 0.012},
        cqa.make_slice_qa_key(brains[0], sl2): {"status": "bad", "dice": 0.612, "shift": 0.085},
        cqa.make_slice_qa_key(brains[1], sl3): {"status": "check"},
    }
    cqa._save_qa_csv(qa_path, qa_map, brains)
    loaded = cqa._load_qa_csv(qa_path)
    assert loaded == qa_map


def test_sample_allen_original_matches_quicknii_and_loads_info(tmp_path: Path):
    # Minimal mock CCFv3-shaped small volume (AP=20, DV=16, ML=24)
    ann_vol = np.zeros((20, 16, 24), dtype=np.uint32)
    ann_vol[10, 4:12, 4:12] = 100
    ann_vol[10, 4:12, 12:20] = 200
    tmpl_vol = np.full((20, 16, 24), 128.0, dtype=np.float32)
    mock_atlas = SimpleNamespace(annotation=ann_vol, template=tmpl_vol, structures={})

    # Allen Alignment2d + Alignment3d for plane at AP_um = 10.5 * 25 = 262.5 um,
    # spanning R_um in [0..24*25=600] and I_um in [0..16*25=400].
    a2d = {
        "tsv_00": 600.0 / 24.0, "tsv_01": 0.0, "tsv_04": 0.0,
        "tsv_02": 0.0, "tsv_03": 400.0 / 16.0, "tsv_05": 0.0,
    }
    a3d = {
        "tvr_00": 0.0, "tvr_01": 0.0, "tvr_02": 1.0, "tvr_09": 12.5,
        "tvr_03": 0.0, "tvr_04": 1.0, "tvr_05": 0.0, "tvr_10": 0.0,
        "tvr_06": 1.0, "tvr_07": 0.0, "tvr_08": 0.0, "tvr_11": 0.0,
    }
    # Write *_info.json and verify loader attaches AllenSectionMeta
    info = {
        "id": 99,
        "section_thickness": 25.0,
        "alignment3d": a3d,
        "section_images": [
            {"id": 500, "section_number": 10, "width": 24, "height": 16, "alignment2d": a2d}
        ],
    }
    (tmp_path / "99_info.json").write_text(json.dumps(info), encoding="utf-8")
    by_id, by_nr = cqa.load_allen_info(tmp_path, "99")
    assert 500 in by_id and 10 in by_nr

    anchoring = (0.0, 20.0 - 10.5, 16.0, 24.0, 0.0, 0.0, 0.0, 0.0, -16.0)
    q_ann, q_tmpl, q_coords = cqa.sample_quicknii_atlas(mock_atlas, anchoring, 24, 16)
    a_ann, a_tmpl, a_coords = cqa.sample_allen_original_atlas(mock_atlas, by_id[500], 24, 16)

    np.testing.assert_array_equal(q_ann, a_ann)
    np.testing.assert_array_equal(q_tmpl, a_tmpl)
    np.testing.assert_allclose(q_coords, a_coords, atol=1e-4)

