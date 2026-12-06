"""BENCHMARK ONLY (reads the 2013 grid): Overlay the Volve interpreted depth horizons on the Eclipse static model and check the fit.

Inputs
  input_data/reservoir_model/   grid + properties (see visualize_grdecl.py)
  input_data/horizons/          from the Volve volume:
      Geophysical_Interpretations/Horizons/Horizons_DEPTH/Official_Horizons/*.dat
          Ty Fm Top, SHETLAND GP Top, BCU, Hugin Fm Top, Hugin Fm Base (m TVD MSL)
      Geophysical_Interpretations/Wells/Well_picks_Volve_v1.dat   (formation tops)

Outputs (output_data/reservoir_model/)
  3d_horizons_hugin.png        grid + Hugin Fm Top horizon (with Hugin Top well picks), and a
                               cutaway showing the grid between the Hugin Top and Base horizons
  xsections_horizons.png       W-E and S-N sections: grid cells + all five horizons + picks
  map_horizon_misfit.png       grid top - Hugin Top horizon, grid base - Hugin Base horizon
  hugin_pick_misfit.csv        grid and horizon depth vs each Hugin well pick

Usage
  uv run src/overlay_horizons.py [--row J] [--col I] [--vexag 3]
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_well_picks  # noqa: E402
from resim.static.surfaces import read_ilxl_xyz  # noqa: E402
import visualize_grdecl as vg  # noqa: E402

HOR_DIR = vg.ROOT / "input_data" / "horizons"
PICKS_FILE = HOR_DIR / "Well_picks_Volve_v1.dat"

# Stratigraphic order, top to bottom. The three surfaces that touch the reservoir get the first
# three categorical slots (validated all-pairs); the two overburden tops stay in secondary ink.
HORIZONS = [
    ("Ty Fm Top", "Ty_Fm_Top*", vg.INK2, "--"),
    ("Shetland Gp Top", "SHETLAND_GP_Top*", vg.INK2, ":"),
    ("BCU", "BCU*", "#00b894", "-"),
    ("Hugin Fm Top", "Hugin_Fm_Top*", "#257de0", "-"),
    ("Hugin Fm Base", "Hugin_Fm_Base*", "#f47230", "-"),
]
COLOR = {name: c for name, _, c, _ in HORIZONS}
PICK_SURFACE = {"Hugin Fm. VOLVE Top": "Hugin Fm Top", "Hugin Fm. VOLVE Base": "Hugin Fm Base"}
GRID_GRAY = "#c8c8c8"
CMAP_DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0e3d7e", "#519ced", "#efefef", "#ec4647", "#8c1d1e"])


# ---------------------------------------------------------------- data
def load_horizons():
    out = {}
    for name, pattern, _, _ in HORIZONS:
        files = sorted(HOR_DIR.glob(pattern + ".dat"))
        if not files:
            sys.exit(f"Missing horizon {pattern}.dat in {HOR_DIR}")
        out[name] = read_ilxl_xyz(files[0], name=name)
    return out


def grid_surfaces(g):
    """Depth of the model top (first drawn cell) and base (last drawn cell) per column."""
    m = g.mask
    has = m.any(axis=0)
    jj, ii = np.indices(has.shape)
    top = g.zcorn[:, 0].mean(axis=(2, 4))[np.argmax(m, axis=0), jj, ii]
    base = g.zcorn[:, 1].mean(axis=(2, 4))[g.nz - 1 - np.argmax(m[::-1], axis=0), jj, ii]
    return np.where(has, top, np.nan), np.where(has, base, np.nan), has


def face_centers(g, kz=0):
    """True map xy of the model's top (kz=0) or base (kz=1) face centre in each column."""
    k_first, k_last, _ = vg.top_k(g)
    return vg.face_xy(g, k_first if kz == 0 else k_last, kz).mean(axis=2)


def column_of(g, e, n, kz=0, maxdist=40.0):
    """Drawn column (j, i) whose top (kz=0) or base (kz=1) face centre is nearest to map
    point(s) (e, n); ok=False beyond maxdist (cells are ~50 m). Pillars are inclined, so the
    lookup uses true face positions, not pillar tops."""
    _, _, has = vg.top_k(g)
    c = face_centers(g, kz)
    jj, ii = np.nonzero(has)
    cx, cy = c[jj, ii, 0], c[jj, ii, 1]
    e, n = np.atleast_1d(np.asarray(e, float)), np.atleast_1d(np.asarray(n, float))
    shape = e.shape
    e, n = e.ravel(), n.ravel()
    best = np.empty(e.size, int)
    dist = np.empty(e.size)
    for a in range(0, e.size, 2048):
        d2 = (e[a:a + 2048, None] - cx) ** 2 + (n[a:a + 2048, None] - cy) ** 2
        best[a:a + 2048] = np.argmin(d2, axis=1)
        dist[a:a + 2048] = np.sqrt(d2[np.arange(d2.shape[0]), best[a:a + 2048]])
    return jj[best].reshape(shape), ii[best].reshape(shape), (dist <= maxdist).reshape(shape)


def pick_table(g, hors, top, base, has):
    rows = []
    for p in read_well_picks(PICKS_FILE):
        surf = PICK_SURFACE.get(p["surface"])
        if surf is None or not np.isfinite(p["easting"]):
            continue
        is_top = surf.endswith("Top")
        j, i, ok = column_of(g, p["easting"], p["northing"], kz=0 if is_top else 1, maxdist=60)
        gz = (top if is_top else base)[j[0], i[0]] if ok[0] else np.nan
        hz = float(hors[surf].sample(p["easting"], p["northing"]))
        rows.append(dict(well=p["well"], surface=surf, obs=p["obs"], qlf=p["qlf"],
                         easting=p["easting"], northing=p["northing"], tvdss=p["tvdss"],
                         grid=gz, horizon=hz, grid_minus_pick=gz - p["tvdss"],
                         horizon_minus_pick=hz - p["tvdss"]))
    return rows


def summarize(rows):
    """Clean picks only: first observation, no qualifier (faulted / not reached excluded)."""
    print(f"\n{'':30s}{'n':>4s}{'median':>9s}{'mean |d|':>10s}{'max |d|':>9s}   (m, + = deeper)")
    for surf in ("Hugin Fm Top", "Hugin Fm Base"):
        for key, lab in (("grid_minus_pick", "Eclipse grid"), ("horizon_minus_pick", "seismic horizon")):
            d = np.array([r[key] for r in rows
                          if r["surface"] == surf and r["obs"] == 1 and not r["qlf"]])
            d = d[np.isfinite(d)]
            print(f"{surf + ' - ' + lab:30s}{len(d):4d}{np.median(d):9.1f}"
                  f"{np.mean(np.abs(d)):10.1f}{np.max(np.abs(d)):9.1f}")


# ---------------------------------------------------------------- 3-D
def horizon_mesh(g, h, has, vexag, step=2, cut=None):
    """Horizon as a pyvista surface, clipped to the grid's drawn footprint.

    cut=(row, col) also removes the quadrant west of column `col` and south of row `row`
    (0-based), matching the grid cutaway.
    """
    import pyvista as pv

    x, y, z = (a[::step, ::step] for a in h.lattice_xyz())
    j, i, inside = column_of(g, x, y)
    valid = np.isfinite(z) & inside
    if cut is not None:
        valid &= ~((i < cut[1]) & (j < cut[0]))
    zf = np.where(valid, z, np.nanmedian(z))
    sg = pv.StructuredGrid(x, y, -zf * vexag)
    sg.point_data["valid"] = valid.ravel(order="F").astype(float)
    return sg.threshold(0.5, scalars="valid", all_scalars=True).extract_surface(
        algorithm="dataset_surface")


def fig_3d(g, hors, rows, has, wells, out, vexag, row, col):
    import pyvista as pv

    pv.OFF_SCREEN = True
    print("Building 3-D scene ...")
    grid = g.to_pyvista(mask=g.mask, z_exaggeration=vexag)
    surf = grid.extract_surface(algorithm="dataset_surface")
    keep = ~((grid.cell_data["I"] < col + 1) & (grid.cell_data["J"] < row + 1))
    cut = grid.extract_cells(np.nonzero(keep)[0]).extract_surface(algorithm="dataset_surface")
    tubes = vg.well_tubes(wells, surf.bounds, vexag)
    cam = dict(azimuth=-145, elevation=32, zoom=1.3)

    def picks(name):
        pts = [(r["easting"], r["northing"], -r["tvdss"] * vexag) for r in rows
               if r["surface"] == name and np.isfinite(r["grid"])]
        return pv.PolyData(np.array(pts))

    p = pv.Plotter(off_screen=True, shape=(1, 2), window_size=(2600, 1100), border=False)

    # left: full grid + Hugin Top horizon. Blue where the horizon sits above the grid top,
    # gray where the grid pokes through it.
    p.subplot(0, 0)
    p.set_background("white")
    p.add_mesh(surf, color=GRID_GRAY)
    p.add_mesh(horizon_mesh(g, hors["Hugin Fm Top"], has, vexag),
               color=COLOR["Hugin Fm Top"], opacity=0.75)
    p.add_mesh(picks("Hugin Fm Top"), color=vg.INK, point_size=13, render_points_as_spheres=True)
    vg.add_wells(p, tubes)
    p.add_text("Eclipse grid (gray) under the Hugin Fm Top seismic horizon (blue); "
               "black dots = Hugin Top well picks",
               position="upper_left", font_size=11, color=vg.INK)
    p.add_text(f"vertical exaggeration x{vexag:g}; view from SW", position="lower_left",
               font_size=9, color=vg.INK2)
    vg.frame(p, surf, cam)

    # right: cutaway, grid cells between the Hugin Top and Base horizons
    p.subplot(0, 1)
    p.set_background("white")
    p.add_mesh(cut, color=GRID_GRAY)
    for name in ("Hugin Fm Top", "Hugin Fm Base"):
        p.add_mesh(horizon_mesh(g, hors[name], has, vexag, cut=(row, col)),
                   color=COLOR[name], opacity=0.55)
    vg.add_wells(p, tubes)
    p.add_text(f"Cutaway at row J={row + 1}, column I={col + 1}: grid (gray) between "
               "Hugin Fm Top (blue) and Hugin Fm Base (orange) horizons",
               position="upper_left", font_size=11, color=vg.INK)
    vg.frame(p, surf, cam)

    path = out / "3d_horizons_hugin.png"
    p.screenshot(path)
    p.close()
    print(f"  wrote {path}")


# ---------------------------------------------------------------- sections
def fig_sections(g, hors, rows, out, row, col):
    X, Y, Z = vg.corners_cached(g)
    px, py = vg.pillar_xy(g)
    poro = g.props["PORO"]
    c = face_centers(g)
    _, _, has = vg.top_k(g)
    fig, axes = plt.subplots(2, 1, figsize=(14, 11))
    for ax, axis in zip(axes, ("row", "col")):
        idx = row if axis == "row" else col
        H = X if axis == "row" else Y
        polys, _ = vg.section_polys(g, H, Z, poro, axis, idx)
        ax.add_collection(PolyCollection(polys, facecolors=GRID_GRAY, edgecolors="white",
                                         linewidths=0.1, rasterized=True))
        # horizons are sampled along the row / column as the cells actually run at reservoir
        # level (pillars are inclined), extended straight beyond the model
        if axis == "row":
            path = c[idx][has[idx]]
            s = np.linspace(px.min(), px.max(), 800)
            xs, ys = s, np.interp(s, path[:, 0], path[:, 1])
            pick_d = lambda r: abs(r["northing"] - np.interp(r["easting"], path[:, 0], path[:, 1]))  # noqa: E731
            pick_s = lambda r: r["easting"]  # noqa: E731
            title = f"A: W-E section along row J={idx + 1} (N about {np.median(path[:, 1]):.0f})"
            xlabel = "Easting (m)"
        else:
            path = c[:, idx][has[:, idx]]
            path = path[np.argsort(path[:, 1])]
            s = np.linspace(py.min(), py.max(), 800)
            xs, ys = np.interp(s, path[:, 1], path[:, 0]), s
            pick_d = lambda r: abs(r["easting"] - np.interp(r["northing"], path[:, 1], path[:, 0]))  # noqa: E731
            pick_s = lambda r: r["northing"]  # noqa: E731
            title = f"B: S-N section along column I={idx + 1} (E about {np.median(path[:, 0]):.0f})"
            xlabel = "Northing (m)"
        for name, _, color, ls in HORIZONS:
            z = hors[name].sample(xs, ys)
            ax.plot(s, z, color=color, ls=ls, lw=2 if color != vg.INK2 else 1.2, zorder=4)
            k = np.where(np.isfinite(z))[0]
            if len(k):
                ax.annotate(name, (s[k[-1]], z[k[-1]]), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=8, color=vg.INK, path_effects=vg.HALO)
        near = [r for r in rows if pick_d(r) < 150]
        for r in near:
            mk = "o" if r["surface"].endswith("Top") else "s"
            ax.plot(pick_s(r), r["tvdss"], mk, ms=6, mfc=COLOR[r["surface"]], mec=vg.INK,
                    mew=1, zorder=6)
        for w in sorted({r["well"] for r in near}):
            r = min((r for r in near if r["well"] == w), key=lambda r: r["tvdss"])
            ax.annotate(w.replace("15/9-", ""), (pick_s(r), r["tvdss"]), xytext=(0, -9),
                        textcoords="offset points", ha="center", fontsize=7, color=vg.INK,
                        path_effects=vg.HALO, zorder=7)
        ax.set_xlim(s.min(), s.max() + 0.09 * (s.max() - s.min()))
        ax.set_ylim(3600, 2350)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Depth (m TVD MSL)")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.grid(color=vg.GRIDLINE, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(title + " — picks within 150 m of the line", loc="left")
    handles = [Line2D([], [], color=c, ls=ls, lw=2 if c != vg.INK2 else 1.2, label=f"{n} (seismic)")
               for n, _, c, ls in HORIZONS]
    handles += [plt.Rectangle((0, 0), 1, 1, fc=GRID_GRAY, label="Eclipse grid cells"),
                Line2D([], [], marker="o", ls="", mfc=COLOR["Hugin Fm Top"], mec=vg.INK,
                       label="Hugin Top well pick"),
                Line2D([], [], marker="s", ls="", mfc=COLOR["Hugin Fm Base"], mec=vg.INK,
                       label="Hugin Base well pick")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.0), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out / "xsections_horizons.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")


# ---------------------------------------------------------------- misfit maps
def fig_misfit(g, hors, rows, top, base, segs, out):
    k_first, k_last, has = vg.top_k(g)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), layout="constrained")
    for kz, ax, (name, gz) in zip((0, 1), axes, (("Hugin Fm Top", top), ("Hugin Fm Base", base))):
        c = face_centers(g, kz)
        d = gz - hors[name].sample(c[..., 0], c[..., 1])
        m = vg.draw_cells(ax, g, d, k_first if kz == 0 else k_last, has, kz=kz, cmap=CMAP_DIV,
                          clim=(-150, 150))
        vg.draw_faults(ax, segs, lw=0.8)
        vg.style_map(ax, g)
        clean = [r for r in rows if r["surface"] == name and np.isfinite(r["grid"])
                 and r["obs"] == 1 and not r["qlf"]]
        for r in clean:
            ax.plot(r["easting"], r["northing"], "o", ms=5, mfc="white", mec=vg.INK, mew=1, zorder=6)
            ax.annotate(f"{r['well'].replace('15/9-', '')}: {r['horizon_minus_pick']:+.0f}",
                        (r["easting"], r["northing"]), xytext=(4, 3), textcoords="offset points",
                        fontsize=6.5, path_effects=vg.HALO, zorder=7)
        gd = np.array([r["grid_minus_pick"] for r in clean])
        hd = np.array([r["horizon_minus_pick"] for r in clean])
        ax.set_title(f"Grid {'top' if name.endswith('Top') else 'base'} minus {name} horizon\n"
                     f"at {len(clean)} {name} picks: grid mean |error| {np.nanmean(np.abs(gd)):.0f} m, "
                     f"horizon {np.nanmean(np.abs(hd)):.0f} m (labels: horizon - pick, m)",
                     loc="left")
        cb = vg.add_colorbar(fig, m, ax, "Depth difference (m); red = grid deeper", extend="both")
    path = out / "map_horizon_misfit.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row", type=int, help="J index (1-based) of the W-E section")
    ap.add_argument("--col", type=int, help="I index (1-based) of the S-N section")
    ap.add_argument("--vexag", type=float, default=3.0, help="3-D vertical exaggeration")
    ap.add_argument("--no-3d", action="store_true")
    args = ap.parse_args()

    vg.OUT_DIR.mkdir(parents=True, exist_ok=True)
    g = vg.load_model()
    g.mask = g.actnum & (g.props["PORO"] > 0)
    print("Reading horizons ...")
    hors = load_horizons()
    top, base, has = grid_surfaces(g)
    rows = pick_table(g, hors, top, base, has)
    summarize(rows)

    with open(vg.OUT_DIR / "hugin_pick_misfit.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    jj, ii = np.nonzero(has)
    row = (args.row - 1) if args.row else int(np.median(jj))
    col = (args.col - 1) if args.col else int(np.median(ii))
    segs = vg.fault_segments(g)
    fig_sections(g, hors, rows, vg.OUT_DIR, row, col)
    fig_misfit(g, hors, rows, top, base, segs, vg.OUT_DIR)
    if not args.no_3d:
        fig_3d(g, hors, rows, has, vg.load_wells(), vg.OUT_DIR, args.vexag, row, col)


if __name__ == "__main__":
    main()
