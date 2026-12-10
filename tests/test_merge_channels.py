import numpy as np
import pytest
import tifffile

from slicereg.__main__ import main
from slicereg.folder import read_section
from slicereg.io import open_slide
from slicereg.merge_channels import find_channel_groups, merge_channels, merge_folder


def _write_rgb_tif(path, r=0, g=0, b=0, shape=(32, 48), dtype=np.uint8):
    arr = np.zeros((*shape, 3), dtype=dtype)
    arr[..., 0] = r
    arr[..., 1] = g
    arr[..., 2] = b
    tifffile.imwrite(str(path), arr, photometric="rgb",
                     resolution=(72, 72), resolutionunit="INCH")
    return path


def test_merge_keyence_rgb_exports_into_imagej_composite(tmp_path):
    r_plane = np.full((32, 48), 180, dtype=np.uint8)
    g_plane = np.full((32, 48), 110, dtype=np.uint8)
    b_plane = np.full((32, 48), 220, dtype=np.uint8)
    # Include slight cross-channel camera noise like Keyence exports.
    r_path = _write_rgb_tif(tmp_path / "1_red.tif", r=r_plane, g=3, b=2)
    g_path = _write_rgb_tif(tmp_path / "1_green.tif", r=4, g=g_plane, b=5)
    b_path = _write_rgb_tif(tmp_path / "1_nissl.tif", r=2, g=4, b=b_plane)

    out = merge_channels(red=r_path, green=g_path, blue=b_path)
    assert out == tmp_path / "1_merged.tif"

    with tifffile.TiffFile(str(out)) as tif:
        assert tif.is_imagej
        assert len(tif.pages) == 3
        assert tif.series[0].axes == "CYX"
        assert tif.series[0].shape == (3, 32, 48)
        md = tif.imagej_metadata
        assert md["mode"] == "composite"
        assert md["channels"] == 3
        assert len(md["LUTs"]) == 3
        assert tif.pages[0].tags["XResolution"].value == (72, 1)

    sec, _ = read_section(out)
    assert sec.shape == (32, 48, 3)
    assert np.array_equal(sec[..., 0], r_plane)
    assert np.array_equal(sec[..., 1], g_plane)
    assert np.array_equal(sec[..., 2], b_plane)

    sl = open_slide(out)
    assert sl.shape == (32, 48, 3)
    assert np.array_equal(sl, sec)
    del sl


def test_merge_grayscale_and_two_channel_subset(tmp_path):
    r = np.arange(24 * 30, dtype=np.uint16).reshape(24, 30)
    b = (r * 2).astype(np.uint16)
    r_path = tmp_path / "s2_rfp.tif"
    b_path = tmp_path / "s2_dapi.tif"
    tifffile.imwrite(str(r_path), r)
    tifffile.imwrite(str(b_path), b)

    out = merge_channels(red=r_path, blue=b_path, out=tmp_path / "custom.tif")
    with tifffile.TiffFile(str(out)) as tif:
        assert tif.is_imagej
        assert tif.series[0].shape == (2, 24, 30)
        assert tif.imagej_metadata["channels"] == 2
        data = tif.asarray()
    assert np.array_equal(data[0], r)
    assert np.array_equal(data[1], b)


def test_merge_trims_tiny_stitch_border_mismatch(tmp_path):
    a = _write_rgb_tif(tmp_path / "2_red.tif", r=80, shape=(202, 200))
    b = _write_rgb_tif(tmp_path / "2_green.tif", g=90, shape=(202, 200))
    c = _write_rgb_tif(tmp_path / "2_nissl.tif", b=100, shape=(200, 200))

    out = merge_channels(red=a, green=b, blue=c)
    with tifffile.TiffFile(str(out)) as tif:
        assert tif.series[0].shape == (3, 200, 200)
        data = tif.asarray()
    assert data[0].mean() == 80.0 and data[1].mean() == 90.0 and data[2].mean() == 100.0


def test_merge_default_name_preserves_common_suffix(tmp_path):
    r = _write_rgb_tif(tmp_path / "1_red_10x.tif", r=50)
    g = _write_rgb_tif(tmp_path / "1_green_10x.tif", g=60)
    b = _write_rgb_tif(tmp_path / "1_nissl_10x.tif", b=70)
    out = merge_channels(red=r, green=g, blue=b)
    assert out == tmp_path / "1_merged_10x.tif"

    # Shared channel-name letters without a separator (rfp/gfp) are not treated as a suffix.
    r2 = _write_rgb_tif(tmp_path / "s1_rfp.tif", r=50)
    g2 = _write_rgb_tif(tmp_path / "s1_gfp.tif", g=60)
    out2 = merge_channels(red=r2, green=g2)
    assert out2 == tmp_path / "s1_merged.tif"


def test_merge_rejects_mismatched_shapes_or_overwrite(tmp_path):
    a = _write_rgb_tif(tmp_path / "a_red.tif", r=50, shape=(20, 30))
    b = _write_rgb_tif(tmp_path / "a_green.tif", g=50, shape=(20, 32))
    with pytest.raises(ValueError, match="Shape mismatch"):
        merge_channels(red=a, green=b)
    with pytest.raises(ValueError, match="overwrite an input"):
        merge_channels(red=a, out=a)


def test_merge_folder_and_cli(tmp_path):
    _write_rgb_tif(tmp_path / "1_red.tif", r=100)
    _write_rgb_tif(tmp_path / "1_green.tif", g=150)
    _write_rgb_tif(tmp_path / "1_nissl.tif", b=200)
    _write_rgb_tif(tmp_path / "1_composite.tif", r=100, g=150, b=200)  # ignored

    groups = find_channel_groups(tmp_path)
    assert len(groups) == 1 and groups[0]["prefix"] == "1"

    # CLI folder mode
    main(["merge-channels", str(tmp_path)])
    merged = tmp_path / "1_merged.tif"
    assert merged.exists()

    # CLI 3-file positional shorthand + explicit output
    out2 = tmp_path / "pos_out.tif"
    main(["merge-channels",
          str(tmp_path / "1_red.tif"),
          str(tmp_path / "1_green.tif"),
          str(tmp_path / "1_nissl.tif"),
          "-o", str(out2)])
    assert out2.exists()
    with tifffile.TiffFile(str(out2)) as tif:
        assert tif.series[0].shape == (3, 32, 48)
        assert tif.asarray()[2].mean() == 200.0
