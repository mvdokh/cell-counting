"""Full-resolution section movie: cutting order, atlas-centered, shared scale."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .experiment import experiment_root, experiment_sections
from .io import Project

# Napari colormap names → RGB gains for additive blending to uint8.
_CMAP_RGB = {
    "gray": (1.0, 1.0, 1.0),
    "red": (1.0, 0.0, 0.0),
    "green": (0.0, 1.0, 0.0),
    "blue": (0.0, 0.0, 1.0),
    "magenta": (1.0, 0.0, 1.0),
    "cyan": (0.0, 1.0, 1.0),
    "yellow": (1.0, 1.0, 0.0),
    "orange": (1.0, 0.5, 0.0),
}

# MPEG-4 (mp4v) rejects frames larger than this on either side.
_MPEG4_MAX_SIDE = 8000


def _mask_full(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Upsample a preview mask to the full image and zero outside tissue."""
    if mask.shape[:2] != img.shape[:2]:
        mask = cv2.resize(mask.astype(np.uint8), (img.shape[1], img.shape[0]),
                          interpolation=cv2.INTER_NEAREST) > 0
    if not mask.any():
        mask = np.ones(img.shape[:2], bool)
    out = img.copy()
    out[~mask] = 0
    return out, mask


def _tissue_bbox(mask: np.ndarray, pad: float = 0.03
                 ) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    p = int(pad * max(int(np.ptp(xs)), int(np.ptp(ys)), 1))
    y0 = max(0, int(ys.min()) - p)
    y1 = min(mask.shape[0], int(ys.max()) + 1 + p)
    x0 = max(0, int(xs.min()) - p)
    x1 = min(mask.shape[1], int(xs.max()) + 1 + p)
    return x0, y0, x1, y1


def _atlas_center_xy(proj: Project, sid: int, shape_yx: tuple[int, int]
                     ) -> tuple[float, float]:
    """Image pixel ``(x, y)`` of the atlas plane centre, or the image centre."""
    h, w = shape_yx
    al = proj.load_alignment(sid)
    if not al:
        return w / 2.0, h / 2.0
    from .transform import Alignment, SliceTransform

    tf = SliceTransform(Alignment.from_dict(al))
    centre = np.asarray(al["plane_size_um"], dtype=float) / 2.0
    xy = tf.plane_to_image(centre.reshape(1, 2))[0]
    return float(xy[0]), float(xy[1])


def _select_display_channels(img: np.ndarray, channels: list[dict] | None,
                             *level_lists: list[dict] | None
                             ) -> tuple[np.ndarray, list[tuple[float, float, float]],
                                        list[list[dict] | None]]:
    """Keep GFP→green and Nissl→blue; drop RFP/red so 3-channel stacks aren't grey.

    Returns ``(img, colors, trimmed_level_lists)``.
    """
    img = np.asarray(img)
    if img.ndim == 2:
        img = img[..., None]
    n = img.shape[2]
    names = [str(c.get("name", "")).lower() for c in (channels or [])]
    cmaps = [str(c.get("color", "")).lower() for c in (channels or [])]

    def kind(i: int) -> str | None:
        name = names[i] if i < len(names) else ""
        color = cmaps[i] if i < len(cmaps) else ""
        if name in ("rfp", "red") or color == "red":
            return "drop"
        if name in ("gfp", "green") or color == "green":
            return "green"
        if name in ("nissl", "blue") or color == "blue":
            return "blue"
        return None

    keep: list[tuple[int, str]] = []
    for i in range(n):
        k = kind(i)
        if k == "drop":
            continue
        if k in ("green", "blue"):
            keep.append((i, k))
    if not keep:
        # No named GFP/Nissl: 2-channel → green+blue; otherwise skip red-like slots.
        if n == 2:
            keep = [(0, "green"), (1, "blue")]
        else:
            for i in range(n):
                if kind(i) != "drop":
                    keep.append((i, "green" if len(keep) == 0 else "blue"))
                    if len(keep) == 2:
                        break
    if not keep:
        keep = [(i, "gray") for i in range(n)]

    idxs = [i for i, _ in keep]
    colors = [_CMAP_RGB[k] for _, k in keep]
    out_img = np.ascontiguousarray(img[..., idxs])
    trimmed = []
    for levels in level_lists:
        if levels is None:
            trimmed.append(None)
        else:
            trimmed.append([levels[i] if i < len(levels) else levels[-1] for i in idxs])
    return out_img, colors, trimmed


def _to_rgb(img: np.ndarray, colors: list[tuple[float, float, float]]) -> np.ndarray:
    """Map a remapped multi-channel image to additive RGB uint8."""
    from .app.layers import full_range

    img = np.asarray(img)
    if img.ndim == 2:
        img = img[..., None]
    lo, hi = full_range(img.dtype)
    span = max(hi - lo, 1e-6)
    rgb = np.zeros(img.shape[:2] + (3,), dtype=np.float32)
    for c in range(img.shape[2]):
        t = np.clip((img[..., c].astype(np.float32) - lo) / span, 0.0, 1.0)
        r, g, b = colors[c] if c < len(colors) else (1.0, 1.0, 1.0)
        rgb[..., 0] += t * r
        rgb[..., 1] += t * g
        rgb[..., 2] += t * b
    return (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def _prepare_section(proj: Project, sid: int, *, levels_key: str,
                     shared_levels: list[dict] | None,
                     channels: list[dict] | None, um_per_px: float
                     ) -> dict:
    """Build a scaled RGB section and its atlas-centred placement in microns."""
    from .app.layers import get_levels, remap_levels

    s = proj.get_slice(sid)
    img = proj.load_image(sid)
    masked, mask = _mask_full(img, proj.load_mask(sid))
    px = float(s.get("pixel_um") or 1.0)
    cx, cy = _atlas_center_xy(proj, sid, masked.shape[:2])
    x0, y0, x1, y1 = _tissue_bbox(mask)

    levels = get_levels(proj, masked.shape[2], masked.dtype, sid, key=levels_key)
    painted = remap_levels(masked, levels)
    if shared_levels is not None:
        painted = remap_levels(painted, shared_levels)
    painted, colors, _ = _select_display_channels(painted, channels, None)
    rgb = _to_rgb(painted, colors)

    scale = px / um_per_px
    out_w = max(1, int(round(rgb.shape[1] * scale)))
    out_h = max(1, int(round(rgb.shape[0] * scale)))
    if (out_h, out_w) != rgb.shape[:2]:
        rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)

    # Extents of tissue relative to the atlas centre, in microns.
    return {
        "rgb": rgb,
        "cx_um": cx * px,
        "cy_um": cy * px,
        "left_um": (cx - x0) * px,
        "right_um": (x1 - cx) * px,
        "up_um": (cy - y0) * px,
        "down_um": (y1 - cy) * px,
        "scale": scale,
    }


def default_movie_path(project: Project) -> Path:
    root = experiment_root(project) or project.root
    out_dir = Path(root) / "renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / "sections_movie.mp4"


def _open_video_writer(path: Path, fps: float, size: tuple[int, int]
                       ) -> tuple[cv2.VideoWriter, Path] | tuple[None, None]:
    """Pick a codec that accepts ``size``; MPEG-4 fails on very large histology frames."""
    w, h = size
    stem = path.with_suffix("")
    candidates: list[tuple[Path, str]] = []
    if max(w, h) <= _MPEG4_MAX_SIDE:
        candidates.append((stem.with_suffix(".mp4"), "mp4v"))
    candidates.append((stem.with_suffix(".avi"), "MJPG"))
    for out, fourcc in candidates:
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*fourcc),
                                 float(fps), (w, h))
        if writer.isOpened():
            return writer, out
        writer.release()
    return None, None


def _place_on_canvas(rgb: np.ndarray, cx_um: float, cy_um: float,
                     um_per_px: float, canvas_h: int, canvas_w: int) -> np.ndarray:
    """Paste ``rgb`` so atlas centre ``(cx_um, cy_um)`` lands on the canvas centre."""
    frame = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    h, w = rgb.shape[:2]
    # Full-image RGB was scaled so 1 px = um_per_px; atlas centre is at
    # (cx_um / um_per_px, cy_um / um_per_px) in that scaled image.
    x0 = int(round(canvas_w / 2.0 - cx_um / um_per_px))
    y0 = int(round(canvas_h / 2.0 - cy_um / um_per_px))
    y1, x1 = y0 + h, x0 + w
    ys0, ys1 = max(0, y0), min(canvas_h, y1)
    xs0, xs1 = max(0, x0), min(canvas_w, x1)
    if ys1 > ys0 and xs1 > xs0:
        frame[ys0:ys1, xs0:xs1] = rgb[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0]
    return frame


def write_sections_movie(project: Project, path: Path | str | None = None, *,
                         fps: float = 2.0, levels_key: str = "overview_levels",
                         progress=None) -> Path:
    """Write a full-res movie of every cropped section in cutting order.

    Sections are tissue-masked, brightness-matched to slide-view levels, scaled to a
    common microns/pixel, and placed so each section's atlas-plane centre sits at the
    canvas centre (falls back to image centre if unaligned). GFP→green and Nissl→blue
    only (RFP/red dropped). Large frames use Motion-JPEG AVI.
    """
    sections = [sec for sec in experiment_sections(project)
                if sec["project"].status(sec["sid"])["cropped"]]
    if not sections:
        raise ValueError("No cropped sections to put in the movie")

    from .app.layers import get_levels
    from .io import imwrite_png

    um_per_px = min(float(sec["project"].get_slice(sec["sid"]).get("pixel_um") or 1.0)
                    for sec in sections)
    sample = sections[0]["project"].load_image(sections[0]["sid"])
    channels = project.data.get("channels")
    n_ch = max(sample.shape[2], len(channels) if channels else 0)
    shared = get_levels(project, n_ch, sample.dtype, key=levels_key)

    n = len(sections)
    # First pass: atlas-relative tissue extents for a shared canvas.
    max_left = max_right = max_up = max_down = 0.0
    for i, sec in enumerate(sections):
        if progress is not None:
            progress(i, n * 2, f"Measuring {sec['label']}")
        s = sec["project"].get_slice(sec["sid"])
        img = sec["project"].load_image(sec["sid"])
        _, mask = _mask_full(img, sec["project"].load_mask(sec["sid"]))
        px = float(s.get("pixel_um") or 1.0)
        cx, cy = _atlas_center_xy(sec["project"], sec["sid"], img.shape[:2])
        x0, y0, x1, y1 = _tissue_bbox(mask)
        max_left = max(max_left, (cx - x0) * px)
        max_right = max(max_right, (x1 - cx) * px)
        max_up = max(max_up, (cy - y0) * px)
        max_down = max(max_down, (y1 - cy) * px)
        del img, mask

    canvas_w = max(1, int(round((max_left + max_right) / um_per_px)))
    canvas_h = max(1, int(round((max_up + max_down) / um_per_px)))
    canvas_w += canvas_w % 2
    canvas_h += canvas_h % 2
    path = Path(path) if path is not None else default_movie_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer, out_path = _open_video_writer(path, fps, (canvas_w, canvas_h))
    png_dir: Path | None = None
    if writer is None:
        png_dir = path.with_suffix("").with_name(path.stem + "_frames")
        if png_dir.exists():
            for old in png_dir.glob("*.png"):
                old.unlink()
        else:
            png_dir.mkdir(parents=True, exist_ok=True)
        out_path = png_dir

    try:
        for i, sec in enumerate(sections):
            if progress is not None:
                progress(n + i, n * 2, f"Writing {sec['label']}")
            prep = _prepare_section(
                sec["project"], sec["sid"], levels_key=levels_key,
                shared_levels=shared, channels=channels, um_per_px=um_per_px)
            frame = _place_on_canvas(
                prep["rgb"], prep["cx_um"], prep["cy_um"],
                um_per_px, canvas_h, canvas_w)
            if writer is not None:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            else:
                assert png_dir is not None
                imwrite_png(png_dir / f"{i + 1:04d}_{sec['label'].replace('/', '-')}.png",
                            frame)
            del prep, frame
    finally:
        if writer is not None:
            writer.release()
    if progress is not None:
        progress(n * 2, n * 2, f"Saved {out_path.name}")
    return out_path
