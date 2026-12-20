#!/usr/bin/env python3
"""Plot the AP distribution of QA-tagged ``good`` slices across Allen CCFv3.

Reads ``manifest.csv`` and ``alignment_qa.csv`` from a QuickNII dataset folder,
prints coverage & gap statistics, and writes ``good_slices_ap_distribution.png``.

Example:
    python scripts/plot_qa_ap_distribution.py "E:\\allen_quicknii_dataset"
    python scripts/plot_qa_ap_distribution.py "E:\\allen_quicknii_dataset" --bin-mm 0.10 --show
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

BREGMA_AP_MM = 5.40
CCF_AP_VOX = 528.0
VOX_MM = 0.025

MODALITY_COLORS = {
    "s2p_other": "#2b8cbe",
    "connectivity": "#e66101",
    "nissl": "#7b3294",
    "ish": "#1b9e77",
    "ihc": "#d95f02",
    "bda": "#e7298a",
    "fish": "#66a61e",
}


def plot_ap_distribution(
    dataset_dir: Path,
    out_png: Path | None = None,
    *,
    status: str = "good",
    bin_mm: float = 0.10,
    show: bool = False,
) -> Path:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dataset_dir = Path(dataset_dir)
    manifest_path = dataset_dir / "manifest.csv"
    qa_path = dataset_dir / "alignment_qa.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.csv not found in {dataset_dir}")
    if not qa_path.is_file():
        raise FileNotFoundError(f"alignment_qa.csv not found in {dataset_dir}")
    if out_png is None:
        out_png = dataset_dir / f"{status}_slices_ap_distribution.png"

    manifest: dict[tuple[str, str, str], dict] = {}
    all_ap_bregma: list[float] = []
    with open(manifest_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            oy, uy, vy = float(r["oy"]), float(r["uy"]), float(r["vy"])
            ap_vox = CCF_AP_VOX - (oy + 0.5 * uy + 0.5 * vy)
            ap_bregma = BREGMA_AP_MM - ap_vox * VOX_MM
            key = (r["experiment_type"], r["dataset_id"], r["filename"])
            manifest[key] = {"ap_vox": ap_vox, "ap_bregma": ap_bregma}
            all_ap_bregma.append(ap_bregma)

    by_mod: dict[str, list[float]] = defaultdict(list)
    sel_bregma: list[float] = []
    sel_vox: list[float] = []
    with open(qa_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("status") != status:
                continue
            key = (r["experiment_type"], r["dataset_id"], r["filename"])
            info = manifest.get(key)
            if info is None:
                continue
            by_mod[r["experiment_type"]].append(info["ap_bregma"])
            sel_bregma.append(info["ap_bregma"])
            sel_vox.append(info["ap_vox"])

    arr = np.sort(np.array(sel_bregma, dtype=float))
    vox_arr = np.sort(np.array(sel_vox, dtype=float))
    print(f"Total '{status}' slices matched: {len(arr)}")
    if len(arr) > 0:
        print(f"Bregma AP range: [{arr.min():+.2f} mm .. {arr.max():+.2f} mm]  (CCF vox [{vox_arr.min():.1f} .. {vox_arr.max():.1f}] / 528)")

    bins = np.arange(-7.8, 5.4 + 1e-6, bin_mm)
    counts_all, _ = np.histogram(arr, bins=bins)
    n_cov = int(np.count_nonzero(counts_all > 0))
    n_bins = len(counts_all)
    print(f"{bin_mm:.2f} mm AP bins covered: {n_cov}/{n_bins} ({100.0 * n_cov / max(1, n_bins):.1f}%)")

    # Report gaps larger than 2x bin_mm
    gap_thr = max(0.20, 2.0 * bin_mm)
    pts_ext = np.concatenate([[-7.8], arr, [5.4]])
    gaps = [(a, b, b - a) for a, b in zip(pts_ext[:-1], pts_ext[1:]) if b - a > gap_thr]
    if gaps:
        print(f"Gaps > {gap_thr:.2f} mm (caudal -> rostral):")
        for a, b, d in gaps:
            print(f"  [{a:+.2f} .. {b:+.2f} mm]  width={d:.2f} mm")
    else:
        print(f"No gaps > {gap_thr:.2f} mm across [-7.8 .. +5.4 mm]!")

    mod_order = sorted(by_mod.keys(), key=lambda m: -len(by_mod[m]))
    data_stack = [by_mod[m] for m in mod_order]
    labels = [f"{m} (n={len(by_mod[m])})" for m in mod_order]
    cols = [MODALITY_COLORS.get(m, "#666666") for m in mod_order]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 6.8), gridspec_kw={"height_ratios": [3.5, 1.25]}, sharex=True
    )
    fig.patch.set_facecolor("white")

    for i, c in enumerate(counts_all):
        if c == 0:
            ax1.axvspan(bins[i], bins[i + 1], color="#fde0dd", alpha=0.85, zorder=0)
            ax2.axvspan(bins[i], bins[i + 1], color="#fde0dd", alpha=0.65, zorder=0)

    if data_stack:
        ax1.hist(
            data_stack,
            bins=bins,
            stacked=True,
            color=cols,
            label=labels,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )
    ax1.axhline(1, color="#555555", linestyle="--", linewidth=0.9, alpha=0.75, zorder=4, label=f"≥1 slice / {bin_mm:.2f} mm bin")

    ax1.set_ylabel(f"'{status}' slices per {bin_mm:.2f} mm AP bin", fontsize=11, fontweight="bold")
    fig.suptitle(
        f"{status.capitalize()}-Labeled Slices Along AP Axis (n = {len(arr)}  |  "
        f"{n_cov}/{n_bins} [{int(round(bin_mm * 1000))} µm] bins covered, red = empty bins)",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.045),
        ncol=min(len(handles), 6),
        frameon=True,
        framealpha=0.95,
        fontsize=9.5,
    )
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=1)
    ax1.set_ylim(0, max(int(counts_all.max()) + 2, 5))

    ax_top = ax1.twiny()
    ax1.set_xlim(5.45, -7.85)
    ax_top.set_xlim(-0.05 / VOX_MM, CCF_AP_VOX + 0.05 / VOX_MM)
    ax_top.set_xticks([0, 60, 120, 180, 240, 300, 360, 420, 480, 528])
    ax_top.set_xlabel("Allen CCFv3 AP voxel index (25 µm, 0 = rostral tip → 528 = caudal tip)", fontsize=9.5, color="#444444")
    ax_top.tick_params(axis="x", labelsize=8.5, colors="#444444")

    landmarks = [
        (4.2, "OB"),
        (2.2, "PFC/MOs"),
        (0.5, "Striatum"),
        (-1.8, "Hipp/Thal"),
        (-3.8, "Midbrain"),
        (-5.5, "Pons/CB"),
        (-7.0, "Medulla"),
    ]
    ymax = ax1.get_ylim()[1]
    for lx, ltxt in landmarks:
        ax1.text(
            lx, ymax * 0.94, ltxt, ha="center", va="top", fontsize=8.5, color="#333333",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#cccccc", alpha=0.85),
        )

    ax2.scatter(all_ap_bregma, np.full(len(all_ap_bregma), 0.15), marker="|", s=140, color="#d0d0d0", alpha=0.35, linewidths=0.7)
    step_y = 0.22 if len(mod_order) <= 4 else 0.18
    y_offsets = {m: 0.42 + i * step_y for i, m in enumerate(mod_order)}
    for m in mod_order:
        xs = by_mod[m]
        ax2.scatter(xs, np.full(len(xs), y_offsets[m]), marker="|", s=220, color=MODALITY_COLORS.get(m, "#333333"), linewidths=1.4)

    ax2.set_yticks([0.15] + [y_offsets[m] for m in mod_order])
    ax2.set_yticklabels(["All in dataset"] + mod_order, fontsize=9)
    ax2.set_ylim(0.0, 0.42 + max(len(mod_order), 1) * step_y + 0.08)
    ax2.set_xlabel("AP position relative to Bregma (mm)   [Rostral ←  0 = Bregma  → Caudal]", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    print(f"Saved plot to {out_png}")
    if show:
        plt.show()
    plt.close(fig)
    return out_png


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot AP distribution of QA-tagged slices.")
    parser.add_argument("dataset_dir", type=Path, help="Folder containing manifest.csv and alignment_qa.csv")
    parser.add_argument("--out", type=Path, default=None, help="Output PNG path (default: <dataset_dir>/<status>_slices_ap_distribution.png)")
    parser.add_argument("--status", default="good", choices=("good", "check", "bad"), help="QA status to plot (default: good)")
    parser.add_argument("--bin-mm", type=float, default=0.10, help="AP histogram bin width in mm (default: 0.10)")
    parser.add_argument("--show", action="store_true", help="Also pop up the matplotlib window interactively")
    args = parser.parse_args(argv)
    plot_ap_distribution(args.dataset_dir, args.out, status=args.status, bin_mm=args.bin_mm, show=args.show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
