"""BENCHMARK ONLY: visualize the 2013 Volve Eclipse static model (the answer key; never an input).

Inputs (downloaded from the Volve volume, folder
"Reservoir_Model-Eclipse_model/Volve_sim_model_PPA-Eclipse Res Model") are expected in
input_data/reservoir_model/. These are the static files VOLVE_2016.DATA includes:
    GRID_postF1B_Nov2013_locupd_12112013.grdecl   COORD / ZCORN / ACTNUM / FAULTS
    ACTNUM_2013                                    active cells used by the 2016 deck
    FAULT_NW_NEG.GRDECL                            extra NW faults
    PHIF_NW (PORO)  KLOGH_NW (PERMX)  PERMZ_NW (PERMZ)  SWIRR_NW (SWL)  FIPNUM_2013
Note: these are the input properties *before* the deck's EDIT/MULTIPLY/EQUALS modifiers.
By default only cells with ACTNUM=1 and PORO>0 are drawn: ~170k active cells (edge strips)
have PORO=0, and the deck's MINPV 50 makes the simulator drop them. --all-active keeps them.

Outputs (PNG) go to output_data/reservoir_model/:
    3d_porosity.png, 3d_permx.png, 3d_cutaway_porosity.png 3-D views (pyvista, off-screen)
    map_top_structure.png                                  top-reservoir depth + faults + wells
    map_properties.png                                     column-averaged PORO / PERMX maps
    map_porosity_layers.png                                PORO in selected layers
    xsections_porosity.png                                 W-E and S-N sections in depth
    property_distributions.png                             histograms + poro-perm crossplot

Usage:
    uv run src/visualize_grdecl.py                 # all figures
    uv run src/visualize_grdecl.py --row 50 --col 60 --vexag 5
    uv run src/visualize_grdecl.py --vtu           # also write a .vtu for ParaView/ResInsight
    uv run src/visualize_grdecl.py --all-active    # include zero-porosity active cells
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
import matplotlib.patheffects as pe

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import *  # noqa: E402,F401,F403  (paths, styling and map helpers, shared with the build scripts)
from common import ROOT, CornerPointGrid  # noqa: E402

IN_DIR = ROOT / "input_data" / "reservoir_model"

GRID_FILE = "GRID_postF1B_Nov2013_locupd_12112013.grdecl"
PROP_FILES = ["PHIF_NW", "KLOGH_NW", "PERMZ_NW", "SWIRR_NW", "FIPNUM_2013"]

# ---------------------------------------------------------------- data helpers
def load_model() -> CornerPointGrid:
    missing = [f for f in [GRID_FILE, "ACTNUM_2013", *PROP_FILES] if not (IN_DIR / f).exists()]
    if missing:
        sys.exit(f"Missing input files in {IN_DIR}: {missing}\n"
                 "Download them from the Volve volume folder "
                 "'Reservoir_Model-Eclipse_model/Volve_sim_model_PPA-Eclipse Res Model'.")
    print("Reading grid ...")
    return CornerPointGrid.from_files(
        IN_DIR / GRID_FILE,
        props=[IN_DIR / f for f in PROP_FILES],
        actnum_file=IN_DIR / "ACTNUM_2013",
        fault_files=[IN_DIR / "FAULT_NW_NEG.GRDECL"],
    )


# ---------------------------------------------------------------- map figures
def fig_top_structure(g, segs, wells, out):
    first, _, has = top_k(g)
    jj, ii = np.indices(first.shape)
    top_map = np.ma.masked_where(~has, g.top_depth()[first, jj, ii])

    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    m = draw_cells(ax, g, top_map, first, has, cmap=CMAP_DEPTH)
    c = face_xy(g, first).mean(axis=2)
    cs = ax.contour(c[..., 0], c[..., 1], top_map, levels=np.arange(2750, 3600, 50),
                    colors=INK2, linewidths=0.4, alpha=0.8)
    ax.clabel(cs, levels=cs.levels[::2], fontsize=6, fmt="%d", colors=INK2)
    draw_faults(ax, segs)
    draw_wells(ax, wells)
    style_map(ax, g)
    ax.set_title("Volve: top of reservoir grid, depth (m TVD MSL)\n"
                 "faults from FAULTS keyword, well paths from trajectory survey", loc="left")
    add_colorbar(fig, m, ax, "Depth (m)").ax.invert_yaxis()
    fig.savefig(out / "map_top_structure.png")
    plt.close(fig)


def fig_property_maps(g, segs, wells, out, row, col):
    th = np.clip(g.thickness(), 0, None)
    poro, perm = g.props["PORO"], np.clip(g.props["PERMX"], PERM_FLOOR, None)
    res = g.mask & (poro > 0)
    phi_avg = column_average(poro, th, res)
    logk_avg = column_average(np.log10(perm), th, res)
    first, _, has = top_k(g)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    m0 = draw_cells(axes[0], g, phi_avg, first, has, cmap=CMAP_PORO, clim=PORO_RANGE)
    m1 = draw_cells(axes[1], g, logk_avg, first, has, cmap=CMAP_PERM, clim=(-2, 4))
    for ax in axes:
        draw_faults(ax, segs, lw=0.9)
        draw_wells(ax, wells, labels=False)
        style_map(ax, g)
    # section lines follow the actual row / column of cells at the top of the model
    c = face_xy(g, first).mean(axis=2)
    lr, lc = c[row][has[row]], c[:, col][has[:, col]]
    for ax in axes:
        ax.plot(lr[:, 0], lr[:, 1], ls="--", color=INK, lw=1, zorder=8)
        ax.plot(lc[:, 0], lc[:, 1], ls="--", color=INK, lw=1, zorder=8)
        ax.annotate(f"A (row J={row + 1})", lr[0], xytext=(-4, 6), textcoords="offset points",
                    ha="right", fontsize=7, path_effects=HALO)
        ax.annotate(f"B (col I={col + 1})", lc[-1], xytext=(4, 4), textcoords="offset points",
                    fontsize=7, path_effects=HALO)
    axes[0].set_title("Thickness-weighted mean porosity (PORO > 0 cells)", loc="left")
    axes[1].set_title("Thickness-weighted mean log10 PERMX", loc="left")
    add_colorbar(fig, m0, axes[0], "Porosity (fraction)")
    cb = add_colorbar(fig, m1, axes[1], "PERMX (mD, log scale)")
    cb.set_ticks(range(-2, 5))
    cb.set_ticklabels(["0.01", "0.1", "1", "10", "100", "1k", "10k"])
    fig.savefig(out / "map_properties.png")
    plt.close(fig)


def fig_layer_maps(g, segs, out, layers):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.0), sharex=True, sharey=True,
                             layout="constrained")
    for ax, k in zip(axes.ravel(), layers):
        m = draw_cells(ax, g, g.props["PORO"][k], np.full((g.ny, g.nx), k), g.mask[k],
                       cmap=CMAP_PORO, clim=PORO_RANGE)
        draw_faults(ax, segs, lw=0.7)
        style_map(ax, g)
        ax.set_title(f"Layer K = {k + 1}", loc="left")
        ax.label_outer()
    fig.suptitle(f"Porosity by layer ({g.nz} layers total; white = not shown / inactive)", x=0.01,
                 ha="left", fontweight="bold")
    add_colorbar(fig, m, axes, "Porosity (fraction)")
    fig.savefig(out / "map_porosity_layers.png")
    plt.close(fig)


# ---------------------------------------------------------------- cross-sections
def section_polys(g, X, Z, prop, axis, idx):
    """Cell polygons (horizontal distance, depth) for a W-E (axis='row') or S-N section."""
    polys, vals = [], []
    for k in range(g.nz):
        n = g.nx if axis == "row" else g.ny
        for c in range(n):
            if axis == "row":
                j, i = idx, c
                if not g.mask[k, j, i]:
                    continue
                h = X[k, :, j, :, i, :].mean(axis=1)            # (kz, ix)
                z = Z[k, :, j, :, i, :].mean(axis=1)
            else:
                j, i = c, idx
                if not g.mask[k, j, i]:
                    continue
                h = X[k, :, j, :, i, :].mean(axis=2)            # (kz, jy)
                z = Z[k, :, j, :, i, :].mean(axis=2)
            if np.all(z[1] - z[0] <= 0.01):
                continue                                        # pinched-out cell
            polys.append([(h[0, 0], z[0, 0]), (h[0, 1], z[0, 1]),
                          (h[1, 1], z[1, 1]), (h[1, 0], z[1, 0])])
            vals.append(prop[k, j, i])
    return polys, np.array(vals)


def fig_sections(g, out, row, col):
    X, Y, Z = g.corners(world=True)
    poro = g.props["PORO"]
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.5))
    for ax, (axis, idx, H, lab) in zip(axes, [("row", row, X, "Easting (m)"),
                                              ("col", col, Y, "Northing (m)")]):
        polys, vals = section_polys(g, H, Z, poro, axis, idx)
        pc = PolyCollection(polys, array=vals, cmap=CMAP_PORO, edgecolors="none",
                            rasterized=True)
        pc.set_clim(*PORO_RANGE)
        ax.add_collection(pc)
        ax.autoscale()
        ax.invert_yaxis()
        ax.set_xlabel(lab)
        ax.set_ylabel("Depth (m TVD MSL)")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.grid(color=GRIDLINE, lw=0.5)
        ax.set_axisbelow(True)
        name = f"A: W-E section along row J={row + 1}" if axis == "row" \
            else f"B: S-N section along column I={col + 1}"
        ax.set_title(f"{name}  (porosity; true depth, no vertical exaggeration on axis)",
                     loc="left")
        add_colorbar(fig, pc, ax, "Porosity (fraction)")
    fig.tight_layout()
    fig.savefig(out / "xsections_porosity.png")
    plt.close(fig)


# ---------------------------------------------------------------- distributions
def fig_distributions(g, out):
    a = g.actnum
    th = np.clip(g.thickness(), 0, None)
    poro, perm = g.props["PORO"][a], g.props["PERMX"][a]
    w = th[a]
    res = poro > 0
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].hist(poro[res], bins=60, weights=w[res], color=BLUE_RAMP[7], rwidth=0.9)
    axes[0].set_xlabel("Porosity (fraction)")
    axes[0].set_ylabel("Thickness-weighted count (m)")
    axes[0].set_title("Porosity, active cells with PORO > 0", loc="left")
    n_tiny = int((poro[res] <= 0.0011).sum())
    if n_tiny:
        axes[0].annotate(f"{n_tiny:,} cells at PORO = 0.001\n(placeholder value in PHIF_NW)",
                         (0.003, 0.5), xycoords=("data", "axes fraction"), fontsize=7,
                         color=INK2)
    lk = np.log10(np.clip(perm[res], PERM_FLOOR, None))
    axes[1].hist(lk, bins=60, weights=w[res], color=ORANGE_RAMP[4], rwidth=0.9)
    axes[1].set_xlabel("PERMX (mD)")
    axes[1].set_xticks(range(-2, 5))
    axes[1].set_xticklabels(["0.01", "0.1", "1", "10", "100", "1k", "10k"])
    axes[1].set_title("Horizontal permeability", loc="left")
    hb = axes[2].hexbin(poro[res], lk, gridsize=70, bins="log", cmap=CMAP_PORO, mincnt=1)
    axes[2].set_xlabel("Porosity (fraction)")
    axes[2].set_ylabel("PERMX (mD)")
    axes[2].set_yticks(range(-2, 5))
    axes[2].set_yticklabels(["0.01", "0.1", "1", "10", "100", "1k", "10k"])
    axes[2].set_title("Poro-perm crossplot (cell counts, log)", loc="left")
    add_colorbar(fig, hb, axes[2], "Cells")
    for ax in axes:
        ax.grid(color=GRIDLINE, lw=0.5)
        ax.set_axisbelow(True)
    n_act, n_res = int(a.sum()), int(res.sum())
    fig.suptitle(f"Volve static model property distributions  ({g.nx} x {g.ny} x {g.nz} grid, "
                 f"{n_act:,} active cells, {n_res:,} with PORO > 0)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "property_distributions.png")
    plt.close(fig)


# ---------------------------------------------------------------- 3-D views (pyvista)
SBAR = dict(color=INK, title_font_size=14, label_font_size=12, n_labels=5, vertical=True,
            position_x=0.9, position_y=0.25, height=0.5, width=0.03, fmt="%.2f")
CAM = dict(azimuth=-145, elevation=32, zoom=1.15)  # azimuth from north: looking NE from SW


def new_plotter():
    import pyvista as pv

    p = pv.Plotter(off_screen=True, window_size=(1800, 1100))
    p.set_background("white")
    return p


def well_tubes(wells, bounds, vexag, min_tvdss=2600):
    """Reservoir-level part of each well path inside the model footprint, as pyvista lines."""
    import pyvista as pv

    out = []
    for name, (e, n, tvdss) in wells.items():
        keep = ((tvdss > min_tvdss) & (e >= bounds[0]) & (e <= bounds[1])
                & (n >= bounds[2]) & (n <= bounds[3]))
        if keep.sum() > 1:
            out.append((name, pv.lines_from_points(np.c_[e, n, -tvdss * vexag][keep])))
    return out


def add_wells(p, well_lines):
    for name, line in well_lines:
        p.add_mesh(line.tube(radius=9), color="#3a3a3a")
        p.add_point_labels([line.points[0] + [0, 0, 60]], [name], font_size=10, text_color=INK,
                           shape=None, show_points=False, always_visible=True)


def frame(p, ref, cam=CAM):
    """Point the active renderer's camera at `ref` from cam azimuth (from north) / elevation."""
    c, b = np.array(ref.center), ref.bounds
    span = np.linalg.norm([b[1] - b[0], b[3] - b[2], b[5] - b[4]])
    az, el = np.radians(cam["azimuth"]), np.radians(cam["elevation"])
    direction = np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
    p.camera_position = [tuple(c + 1.5 * span * direction), tuple(c), (0, 0, 1)]
    p.camera.zoom(cam["zoom"])


def snapshot(p, ref, path, title, vexag, cam=CAM, note=None):
    """Frame `ref` (a mesh) from cam azimuth/elevation, add title + footnote, save PNG."""
    p.add_text(title, position="upper_left", font_size=12, color=INK)
    p.add_text(note or f"vertical exaggeration x{vexag:g}; view from SW", position="lower_left",
               font_size=9, color=INK2)
    frame(p, ref, cam)
    p.screenshot(path)
    p.close()
    print(f"  wrote {path}")


def render_3d(g, wells, out, vexag, row, col, vtu):
    import pyvista as pv

    pv.OFF_SCREEN = True
    print("Building 3-D grid ...")
    grid = g.to_pyvista(mask=g.mask, z_exaggeration=vexag)
    grid.cell_data["log10_PERMX"] = np.log10(np.clip(grid.cell_data["PERMX"], PERM_FLOOR, None))
    if vtu:
        path = out / "volve_static_model.vtu"
        g.to_pyvista().save(path)        # all active cells, true scale, for ParaView / ResInsight
        print(f"  wrote {path}")

    surf = grid.extract_surface(algorithm="dataset_surface")
    tubes = well_tubes(wells, surf.bounds, vexag)

    p = new_plotter()
    p.add_mesh(surf, scalars="PORO", cmap=CMAP_PORO, clim=PORO_RANGE,
               scalar_bar_args={**SBAR, "title": "Porosity"})
    add_wells(p, tubes)
    snapshot(p, surf, out / "3d_porosity.png",
             "Volve static model: porosity (outer surface of active cells)", vexag)

    p = new_plotter()
    p.add_mesh(surf, scalars="log10_PERMX", cmap=CMAP_PERM, clim=(-2, 4),
               scalar_bar_args={**SBAR, "title": "log10 PERMX (mD)", "fmt": "%.0f",
                                "n_labels": 7})
    add_wells(p, tubes)
    snapshot(p, surf, out / "3d_permx.png", "Volve static model: horizontal permeability", vexag)

    # cutaway: drop the quadrant facing the camera (west of column I, south of row J;
    # J increases northwards in this grid) so the layering shows on the two cut faces
    keep = ~((grid.cell_data["I"] < col + 1) & (grid.cell_data["J"] < row + 1))
    cut = grid.extract_cells(np.nonzero(keep)[0]).extract_surface(algorithm="dataset_surface")
    p = new_plotter()
    p.add_mesh(cut, scalars="PORO", cmap=CMAP_PORO, clim=PORO_RANGE,
               scalar_bar_args={**SBAR, "title": "Porosity"})
    add_wells(p, tubes)
    snapshot(p, surf, out / "3d_cutaway_porosity.png",
             f"Volve static model: porosity cutaway at row J={row + 1}, column I={col + 1}", vexag)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row", type=int, help="J index (1-based) of the W-E section")
    ap.add_argument("--col", type=int, help="I index (1-based) of the S-N section")
    ap.add_argument("--vexag", type=float, default=3.0, help="3-D vertical exaggeration")
    ap.add_argument("--layers", type=int, nargs=6, help="six 1-based layers for the layer maps")
    ap.add_argument("--no-3d", action="store_true", help="skip the pyvista renders")
    ap.add_argument("--vtu", action="store_true", help="also export a .vtu for ParaView")
    ap.add_argument("--all-active", action="store_true",
                    help="also draw active cells with PORO=0 (removed by MINPV in the deck)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g = load_model()
    a = g.actnum
    g.mask = a if args.all_active else (a & (g.props["PORO"] > 0))
    print(f"Grid {g.nx} x {g.ny} x {g.nz}, {int(a.sum()):,} active cells, "
          f"{int(g.mask.sum()):,} drawn, props {list(g.props)}")

    # default sections through the centre of the active area
    jj, ii = np.nonzero(g.mask.any(axis=0))
    row = (args.row - 1) if args.row else int(np.median(jj))
    col = (args.col - 1) if args.col else int(np.median(ii))
    layers = [k - 1 for k in args.layers] if args.layers else \
        list(np.linspace(0, g.nz - 1, 6).round().astype(int))

    segs = fault_segments(g)
    wells = load_wells()

    print("Maps and sections ...")
    fig_top_structure(g, segs, wells, OUT_DIR)
    fig_property_maps(g, segs, wells, OUT_DIR, row, col)
    fig_layer_maps(g, segs, OUT_DIR, layers)
    fig_sections(g, OUT_DIR, row, col)
    fig_distributions(g, OUT_DIR)
    if not args.no_3d:
        render_3d(g, wells, OUT_DIR, args.vexag, row, col, args.vtu)
    print(f"Done. Figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
