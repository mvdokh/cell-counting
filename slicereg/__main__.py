"""Command line entry point.

    python -m slicereg open  C:\\path\\to\\slide.tif     # detect, crop, align, count
    python -m slicereg open  C:\\path\\to\\image_folder  # one image file per section
    python -m slicereg export C:\\path\\to\\slide_project
    python -m slicereg render C:\\path\\to\\slide_project
    python -m slicereg split-mosaic mosaic.lsm --rows 3 --cols 2 --first-col 2
    python -m slicereg merge-channels 1_red.tif 1_green.tif 1_nissl.tif
    python -m slicereg deepslice-setup                  # one-off, for DeepSlice alignment
"""

from __future__ import annotations

import argparse


def main(argv=None) -> None:
    from .render import CELL_COLOR_BY, CELL_STYLES, STYLES, VIEWS

    parser = argparse.ArgumentParser(prog="slicereg", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_open = sub.add_parser("open", help="open a slide TIFF, a folder of section images "
                                         "(see slicereg_folder.json), or a project folder")
    p_open.add_argument("path")
    p_open.add_argument("--project", help="project folder (default: <slide>_project next to it)")
    p_open.add_argument("--atlas", help="BrainGlobe atlas for a new project, "
                                        "e.g. allen_mouse_10um (default allen_mouse_25um)")
    p_open.add_argument("--spacing", type=float,
                        help="section spacing in um used to guess the next slice's AP position")

    p_export = sub.add_parser("export", help="write cells_all.csv, region_counts.csv, top_regions.csv and bar plots")
    p_export.add_argument("project")

    p_render = sub.add_parser("render", help="show aligned slices and cells in brainrender")
    p_render.add_argument("project")
    p_render.add_argument("--structures", nargs="+", metavar="NAME",
                          help="brain structures to show, Allen or Paxinos acronyms, "
                               "optionally with a colour: e.g. IRt:red PCRt:#3080ff XII Mo5")
    p_render.add_argument("--regions", type=int, default=5,
                          help="also show the N regions with most cells (0 = none)")
    p_render.add_argument("--alpha", type=float, default=0.3, help="structure opacity (0-1)")
    p_render.add_argument("--hemisphere", choices=["both", "left", "right"], default="both",
                          help="which side of the structures to show")
    p_render.add_argument("--no-slices", action="store_true", help="hide section images")
    p_render.add_argument("--no-cells", action="store_true", help="hide counted cells")
    p_render.add_argument("--cell-types", nargs="+", metavar="TYPE",
                          help="only show these cell types")
    p_render.add_argument("--cell-style", choices=list(CELL_STYLES), default="spheres",
                          help="draw cells as spheres, a density heatmap, or both")
    p_render.add_argument("--cell-color", choices=list(CELL_COLOR_BY), default="type",
                          help="colour cell spheres by cell type or by atlas region")
    p_render.add_argument("--cell-regions", nargs="+", metavar="NAME",
                          help="when --cell-color region: only these regions get bright "
                               "colours (Allen or Paxinos); all other cells are grey")
    p_render.add_argument("--heatmap-radius", type=float, default=200.0,
                          help="density heatmap smoothing radius in um")
    p_render.add_argument("--no-brain", action="store_true",
                          help="hide the transparent whole brain")
    p_render.add_argument("--brain-alpha", type=float, default=0.3,
                          help="whole-brain opacity (0-1)")
    p_render.add_argument("--style", choices=list(STYLES), default="plastic",
                          help="surface shading of brain and structures")
    p_render.add_argument("--view", choices=list(VIEWS), default="three_quarter",
                          help="starting camera view")
    p_render.add_argument("--axes", action="store_true", help="show axes / scale bars")
    p_render.add_argument("--no-inset", action="store_true",
                          help="hide the small orientation brain in the corner")
    p_render.add_argument("--cell-size", type=float, default=25.0,
                          help="radius of the cell spheres in um")
    p_render.add_argument("--no-title", action="store_true",
                          help="hide the title at the top of the window")
    p_render.add_argument("--all-slides", action="store_true",
                          help="include every numbered sibling slide under the experiment "
                               "(default when the project is a numbered slide folder)")
    p_render.add_argument("--this-slide", action="store_true",
                          help="only this project, even if sibling slides exist")
    p_render.add_argument("--screenshot", help="save a PNG instead of opening a window")

    p_split = sub.add_parser("split-mosaic",
                             help="crop a regular-grid multi-section LSM into one "
                                  "LSM per section (source file is kept)")
    p_split.add_argument("path", help="mosaic .lsm (stack or MIP)")
    p_split.add_argument("--rows", type=int, required=True, help="number of section rows")
    p_split.add_argument("--cols", type=int, required=True, help="number of section columns")
    p_split.add_argument("--first-col", type=int, default=1,
                         help="column index of the top-left tile (default 1)")
    p_split.add_argument("--first-row", type=int, default=1,
                         help="row index of the top-left tile (default 1)")
    p_split.add_argument("--names", nargs="+",
                         help="output stems in row-major order, e.g. c2r1 c3r1 c2r2 ... "
                              "(default: c{col}r{row}[_mip])")
    p_split.add_argument("--out-dir", help="folder for the crops (default: next to the source)")

    p_merge = sub.add_parser("merge-channels",
                             help="merge separate red/green/blue TIFFs (e.g. Keyence exports) "
                                  "into one multi-channel ImageJ composite TIFF")
    p_merge.add_argument("inputs", nargs="*",
                         help="either 3 files in R G B order, or a folder of matching "
                              "<prefix>_red/_green/_nissl files")
    p_merge.add_argument("-r", "--red", help="red channel image")
    p_merge.add_argument("-g", "--green", help="green channel image")
    p_merge.add_argument("-b", "--blue", help="blue (e.g. nissl/DAPI) channel image")
    p_merge.add_argument("-o", "--out",
                         help="output TIFF path (default: <prefix>_merged.tif), or output "
                              "folder when merging a directory")
    p_merge.add_argument("--compression", choices=["none", "zlib"], default="none",
                         help="TIFF compression (default: none so slicereg can memory-map it)")

    sub.add_parser("deepslice-setup",
                   help="install DeepSlice (and TensorFlow) in its own environment, "
                        "for the 'Predict alignment with DeepSlice' button")

    args = parser.parse_args(argv)
    if args.cmd == "deepslice-setup":
        from .deepslice import ENV_DIR, setup

        setup()
        print(f"DeepSlice is ready ({ENV_DIR}).")
        return
    if args.cmd == "split-mosaic":
        from .split_mosaic import split_mosaic

        written = split_mosaic(args.path, args.rows, args.cols,
                               first_col=args.first_col, first_row=args.first_row,
                               names=args.names, out_dir=args.out_dir)
        print(f"Wrote {len(written)} files next to {args.path}"
              if args.out_dir is None else f"Wrote {len(written)} files in {args.out_dir}")
        return
    if args.cmd == "merge-channels":
        from pathlib import Path

        from .merge_channels import merge_channels, merge_folder

        comp = None if args.compression == "none" else args.compression
        if len(args.inputs) == 1 and Path(args.inputs[0]).is_dir():
            if any((args.red, args.green, args.blue)):
                parser.error("cannot combine a folder argument with --red/--green/--blue")
            written = merge_folder(args.inputs[0], out_dir=args.out, compression=comp)
            for p in written:
                print(f"Wrote {p}")
            return
        if args.inputs:
            if len(args.inputs) != 3 or any((args.red, args.green, args.blue)):
                parser.error("pass either 3 files (red green blue), 1 folder, or "
                             "--red/--green/--blue")
            red, green, blue = args.inputs
        else:
            red, green, blue = args.red, args.green, args.blue
            if not any((red, green, blue)):
                parser.error("provide 3 files (red green blue), a folder, or "
                             "--red/--green/--blue")
        out = merge_channels(red=red, green=green, blue=blue, out=args.out, compression=comp)
        print(f"Wrote {out}")
        return
    from .io import Project

    if args.cmd == "open":
        project = Project.open_or_create(args.path, args.project)
        changed = False
        if args.atlas and not any(project.status(s["id"])["aligned"] for s in project.slices):
            project.data["atlas"] = args.atlas
            changed = True
        if args.spacing is not None:
            project.data["section_spacing_um"] = args.spacing
            changed = True
        if changed:
            project.save()
        from .app import run

        run(str(project.root))
    elif args.cmd == "export":
        from .export import export_project

        print(export_project(Project.load(args.project)))
    elif args.cmd == "render":
        from .render import render, split_region_text

        structures = [t for s in args.structures or [] for t in split_region_text(s)]
        render(Project.load(args.project), screenshot=args.screenshot, view=args.view,
               show_slices=not args.no_slices, top_regions=args.regions,
               structures=structures, show_cells=not args.no_cells,
               cell_types=args.cell_types, show_brain=not args.no_brain,
               region_alpha=args.alpha, hemisphere=args.hemisphere,
               brain_alpha=args.brain_alpha, style=args.style, show_axes=args.axes,
               show_inset=not args.no_inset, radius=args.cell_size,
               show_title=not args.no_title,
               cell_style=args.cell_style, heatmap_radius=args.heatmap_radius,
               cell_color_by=args.cell_color, cell_color_regions=args.cell_regions,
               all_slides=args.all_slides, this_slide=args.this_slide)


if __name__ == "__main__":
    main()
