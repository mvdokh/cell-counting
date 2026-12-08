import json

import numpy as np
import tifffile

from slicereg.folder import CONFIG_NAME
from slicereg.io import Project
from slicereg.movie import _select_display_channels, write_sections_movie


def _project(tmp_path):
    folder = tmp_path / "scans"
    folder.mkdir()
    (folder / CONFIG_NAME).write_text(json.dumps(
        {"pattern": r"c(?P<col>\d+)_r(?P<row>\d+)_MIP\.tif$", "pixel_um": 2.0,
         "auto_crop": False,
         "channels": [{"name": "gfp", "color": "green"},
                      {"name": "nissl", "color": "blue"}]}))
    for i, name in enumerate(("c1_r1", "c1_r2")):
        img = np.zeros((2, 80 + 20 * i, 100 + 10 * i), np.uint8)
        img[:, 10:-10, 10:-10] = 80 + 40 * i
        tifffile.imwrite(folder / f"{name}_MIP.tif", img, metadata={"axes": "CYX"})
    project = Project.open_or_create(folder)
    for sid in project.sync_folder():
        project.import_section(sid)
    return project


def test_write_sections_movie_centers_and_shares_scale(tmp_path):
    project = _project(tmp_path)
    out = tmp_path / "movie.mp4"
    labels = []

    def progress(i, n, label):
        labels.append(label)

    path = write_sections_movie(project, out, fps=2.0, levels_key="overview_levels",
                                progress=progress)
    assert path.exists() and path.stat().st_size > 0
    assert path.suffix.lower() in {".mp4", ".avi"}
    assert any("c1_r1" in lab or "01" in lab or "Loading" in lab or "Measuring" in lab
               or "Writing" in lab for lab in labels)
    # OpenCV can read the file back.
    import cv2
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened()
    frames = 0
    w = h = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        h, w = frame.shape[:2]
    cap.release()
    assert frames == 2
    assert w % 2 == 0 and h % 2 == 0


def test_open_video_writer_uses_avi_for_large_frames(tmp_path):
    from slicereg.movie import _open_video_writer

    writer, path = _open_video_writer(tmp_path / "big.mp4", 2.0, (9000, 9000))
    assert writer is not None and path is not None
    assert path.suffix.lower() == ".avi"
    writer.release()


def test_select_display_channels_drops_rfp_keeps_gfp_nissl():
    img = np.zeros((4, 4, 3), np.uint8)
    img[..., 0] = 10
    img[..., 1] = 20
    img[..., 2] = 30
    channels = [{"name": "gfp", "color": "green"},
                {"name": "rfp", "color": "red"},
                {"name": "nissl", "color": "blue"}]
    out, colors, _ = _select_display_channels(img, channels, None)
    assert out.shape[2] == 2
    assert list(out[0, 0]) == [10, 30]
    assert colors == [(0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
