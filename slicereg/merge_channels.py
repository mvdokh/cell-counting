"""Merge single-channel fluorescence TIFFs (e.g. Keyence exports) into one multi-channel TIFF.

Each input becomes its own separate plane in a ``CYX`` ImageJ composite hyperstack
(Red, Green, Blue LUTs) so Fiji/ImageJ shows independent channels with separate
brightness/contrast controls, and ``slicereg open`` memory-maps the file directly
with one napari layer per channel.

Keyence exports often save each single channel as a pseudo-coloured 3-channel RGB
TIFF; this module extracts the active monochrome plane automatically while also
accepting plain 2D grayscale images.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import tifffile

_IMAGE_SUFFIXES = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")
_CLASSIC_TIFF_LIMIT = 3_900_000_000  # bytes; stay safely below 4 GiB for ImageJ classic TIFF

# Channel filename token -> canonical channel name (order matches R, G, B).
_CHANNEL_ALIASES: dict[str, tuple[str, ...]] = {
    "red": ("red", "rfp", "mcherry", "txred", "tritc", "cy3", "ch1"),
    "green": ("green", "gfp", "yfp", "eyfp", "fitc", "alexa488", "ch2"),
    "blue": ("blue", "nissl", "dapi", "hoechst", "bfp", "ch3"),
}
_CHANNEL_ORDER = ("red", "green", "blue")
_TOKEN_TO_CHANNEL = {
    tok: ch for ch, tokens in _CHANNEL_ALIASES.items() for tok in tokens
}
_CHANNEL_SUFFIX_RX = re.compile(
    r"^(?P<prefix>.+?)[_\-\s]+(?P<tok>"
    + "|".join(re.escape(t) for t in sorted(_TOKEN_TO_CHANNEL, key=len, reverse=True))
    + r")$",
    re.IGNORECASE,
)


def _rgb_lut(rgb_index: int) -> np.ndarray:
    """ImageJ ``(3, 256)`` uint8 LUT for pure red (0), green (1), or blue (2)."""
    lut = np.zeros((3, 256), dtype=np.uint8)
    lut[rgb_index] = np.arange(256, dtype=np.uint8)
    return lut


def _read_resolution(path: Path) -> dict:
    """Read TIFF X/Y resolution tags if present so pixel spacing metadata survives."""
    if path.suffix.lower() not in (".tif", ".tiff"):
        return {}
    try:
        with tifffile.TiffFile(str(path)) as tif:
            p0 = tif.pages[0]
            xres = p0.tags.get("XResolution")
            yres = p0.tags.get("YResolution")
            unit = p0.tags.get("ResolutionUnit")
            if xres is None or yres is None:
                return {}
            out: dict = {"resolution": (xres.value, yres.value)}
            if unit is not None:
                out["resolutionunit"] = unit.value
            return out
    except Exception:
        return {}


def _pick_rgb_plane(arr: np.ndarray, expected_rgb_index: int, channel_axis: int) -> np.ndarray:
    """Extract one 2D monochrome plane from an RGB/RGBA image array."""
    step_y = max(1, arr.shape[1 if channel_axis == 0 else 0] // 512)
    step_x = max(1, arr.shape[2 if channel_axis == 0 else 1] // 512)
    if channel_axis == 0:
        sample = arr[:3, ::step_y, ::step_x]
        means = [float(sample[c].mean()) for c in range(3)]
    else:
        sample = arr[::step_y, ::step_x, :3]
        means = [float(sample[..., c].mean()) for c in range(3)]

    best = int(np.argmax(means))
    # Use the expected R/G/B plane when it carries the signal (or when grayscale-in-RGB
    # gives equal means); fall back to the dominant plane if another colour was passed.
    pick = expected_rgb_index if means[expected_rgb_index] >= 0.5 * means[best] else best
    plane = arr[pick] if channel_axis == 0 else arr[..., pick]
    return np.ascontiguousarray(plane)


def _extract_channel(path: Path, expected_rgb_index: int) -> tuple[np.ndarray, dict]:
    """Read ``path`` as a single contiguous 2D ``(H, W)`` array plus TIFF resolution kwargs."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Channel image not found: {path}")

    res_kwargs = _read_resolution(path)
    mm = None
    if path.suffix.lower() in (".tif", ".tiff"):
        try:
            mm = tifffile.memmap(str(path), mode="r")
            arr = mm
        except (ValueError, OSError):
            arr = tifffile.imread(str(path))
    else:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            arr = np.asarray(im)

    try:
        if arr.ndim == 2:
            plane = np.ascontiguousarray(arr)
        elif arr.ndim == 3 and arr.shape[-1] == 1:
            plane = np.ascontiguousarray(arr[..., 0])
        elif arr.ndim == 3 and arr.shape[0] == 1:
            plane = np.ascontiguousarray(arr[0])
        elif arr.ndim == 3 and arr.shape[-1] in (3, 4):
            plane = _pick_rgb_plane(arr, expected_rgb_index, channel_axis=-1)
        elif arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[1] > 4 and arr.shape[2] > 4:
            plane = _pick_rgb_plane(arr, expected_rgb_index, channel_axis=0)
        else:
            raise ValueError(f"{path.name}: unsupported image shape {arr.shape}")
    finally:
        if mm is not None:
            del mm
    return plane, res_kwargs


def _default_output_path(paths: list[Path]) -> Path:
    """``[1_red.tif, 1_green.tif, 1_nissl.tif]`` -> ``1_merged.tif`` next to them,
    keeping any shared trailing suffix (e.g. ``1_red_10x.tif`` -> ``1_merged_10x.tif``)."""
    stems = [p.stem for p in paths]
    raw_prefix = os.path.commonprefix(stems)
    prefix = raw_prefix.rstrip("_- ")
    rems = [s[len(raw_prefix):] for s in stems]
    raw_suffix = os.path.commonprefix([r[::-1] for r in rems])[::-1] if len(rems) > 1 else ""
    m = re.search(r"[_\-\s]+(.+)$", raw_suffix)
    suffix = m.group(1).strip("_- ") if m else ""
    parts = [p for p in (prefix, "merged", suffix) if p]
    return paths[0].parent / f"{'_'.join(parts)}.tif"


def merge_channels(*, red: Path | str | None = None,
                   green: Path | str | None = None,
                   blue: Path | str | None = None,
                   out: Path | str | None = None,
                   compression: str | None = None) -> Path:
    """Combine red / green / blue single-channel images into one multi-channel CYX TIFF.

    Each provided input becomes a separate channel (in R, G, B order) with its own
    pure colour LUT in an ImageJ composite hyperstack (classic TIFF when under 3.9 GB,
    BigTIFF otherwise). Uncompressed by default so ``slicereg open`` can memory-map it.
    """
    specs = [
        (name, idx, Path(p))
        for idx, (name, p) in enumerate((("red", red), ("green", green), ("blue", blue)))
        if p is not None
    ]
    if not specs:
        raise ValueError("Provide at least one channel (--red, --green, or --blue).")

    input_paths = [p for _, _, p in specs]
    out_path = Path(out) if out is not None else _default_output_path(input_paths)
    if out_path.suffix.lower() not in (".tif", ".tiff"):
        out_path = out_path.with_suffix(".tif")
    if any(out_path.resolve() == p.resolve() for p in input_paths):
        raise ValueError(f"Output path would overwrite an input file: {out_path}")

    planes: list[np.ndarray] = []
    luts: list[np.ndarray] = []
    res_kwargs: dict = {}
    dtype = None

    for name, idx, p in specs:
        plane, res = _extract_channel(p, idx)
        if dtype is None:
            dtype = plane.dtype
            res_kwargs = res
        elif plane.dtype != dtype:
            raise ValueError(
                f"Dtype mismatch: {p.name} is {plane.dtype}, expected {dtype}")
        planes.append(plane)
        luts.append(_rgb_lut(idx))

    shapes = [pl.shape for pl in planes]
    min_h = min(h for h, _ in shapes)
    min_w = min(w for _, w in shapes)
    if any(s != (min_h, min_w) for s in shapes):
        # Keyence tile stitches occasionally differ by a few empty border pixels between
        # channels; crop to the common top-left (min_h, min_w) when within 1%, otherwise fail.
        tol_h, tol_w = int(0.01 * min_h), int(0.01 * min_w)
        for (_, _, p), (h, w) in zip(specs, shapes):
            if (h - min_h) > tol_h or (w - min_w) > tol_w:
                raise ValueError(
                    f"Shape mismatch: {p.name} is {(h, w)}, expected {(min_h, min_w)}")
        print(f"Note: trimming small border mismatch {shapes} -> {(min_h, min_w)}")
        planes = [np.ascontiguousarray(pl[:min_h, :min_w]) for pl in planes]

    stack = np.stack(planes, axis=0)  # (C, H, W)
    del planes
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comp = None if compression in (None, "", "none") else compression

    imagej_ok = (stack.nbytes < _CLASSIC_TIFF_LIMIT
                 and stack.dtype in (np.uint8, np.uint16, np.float32))
    if imagej_ok:
        tifffile.imwrite(
            str(out_path),
            stack,
            imagej=True,
            compression=comp,
            metadata={"axes": "CYX", "mode": "composite", "LUTs": luts},
            **res_kwargs,
        )
    else:
        tifffile.imwrite(
            str(out_path),
            stack,
            bigtiff=True,
            photometric="minisblack",
            compression=comp,
            metadata={"axes": "CYX"},
            **res_kwargs,
        )
    return out_path


def _natural_key(text: str) -> list[int | str]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def find_channel_groups(folder: Path | str) -> list[dict]:
    """Pair ``<prefix>_(red|green|blue|nissl|gfp|rfp|dapi|...).tif`` files in ``folder``.

    Returns sorted ``[{"prefix": str, "red": Path|None, "green": Path|None, "blue": Path|None}]``
    for every prefix that has at least two distinct channels.
    """
    folder = Path(folder)
    groups: dict[str, dict[str, Path]] = {}
    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.suffix.lower() not in _IMAGE_SUFFIXES:
            continue
        m = _CHANNEL_SUFFIX_RX.match(p.stem)
        if not m:
            continue
        prefix = m.group("prefix").rstrip("_- ")
        channel = _TOKEN_TO_CHANNEL[m.group("tok").lower()]
        slot = groups.setdefault(prefix, {})
        if channel not in slot:
            slot[channel] = p
    out = []
    for prefix in sorted(groups, key=_natural_key):
        slot = groups[prefix]
        if len(slot) >= 2:
            out.append({
                "prefix": prefix,
                "red": slot.get("red"),
                "green": slot.get("green"),
                "blue": slot.get("blue"),
            })
    return out


def merge_folder(folder: Path | str, *, out_dir: Path | str | None = None,
                 compression: str | None = None) -> list[Path]:
    """Merge every matched multi-channel group in ``folder`` to ``<prefix>_merged.tif``."""
    folder = Path(folder)
    target = Path(out_dir) if out_dir is not None else folder
    groups = find_channel_groups(folder)
    if not groups:
        raise FileNotFoundError(
            f"No matching channel groups (e.g. 1_red.tif + 1_green.tif + 1_nissl.tif) "
            f"found in {folder}")
    written: list[Path] = []
    for g in groups:
        out_path = target / f"{g['prefix']}_merged.tif"
        written.append(merge_channels(
            red=g["red"], green=g["green"], blue=g["blue"],
            out=out_path, compression=compression,
        ))
    return written
