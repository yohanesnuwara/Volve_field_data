"""Step 1 of the Volve model build: the corner-point grid, from the 2014 Hugin horizons and fault
polygons only (seismic interpretation), with the model's extent set by the free-water level from logs.

Nothing comes from Volve's own reservoir or simulation models.

Method (tools in resim.static.gridding; values in input_data/case_inputs.yaml)
  1. Surfaces: Hugin Fm Top and Base depth horizons (2014). Inside each fault polygon the horizon is
     blanked and refilled from the gap's own sides, so a fault is a step, not a ramp.
  2. Orientation: the grid's j axis follows the mean strike of the Hugin Top fault polygons.
  3. Faults: a face between two columns is a fault face when the line between their centres crosses a
     Hugin Top fault polygon; FAULTS names F01... follow the polygon's order in the file.
  4. Extent: columns whose Hugin top is above fwl_tvdss + water_leg_margin and that connect, without
     crossing a fault, to a column with oil: a run of CPI net-sand samples with SW < oil_show_sw_max at least oil_show_min_run
     long, or a
     perforation of a well that produced oil. Areas above the contact that faults close off from every
     oil column are left out (no well shows oil there).
  5. Layers: nz proportional layers, nz = median Hugin thickness / target_layer_thickness.
  6. Fault blocks: the columns' blocks closed by faults, as FIPNUM (1 = largest).

Writes output_data/static_model/:
  GRID.grdecl              SPECGRID, COORD (vertical pillars, UTM), ZCORN, ACTNUM, FAULTS
  FIPNUM.grdecl            fault blocks
  grid_summary.json        sizes, orientation, extent, horizon-vs-pick check
  grid_qc.png              maps and sections

Usage: uv run src/build_grid.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import plt  # noqa: E402
from resim.static.grdecl import write_grdecl, write_property  # noqa: E402
from resim.static.gridding import (GridFrame, GridOptions, build_grid, connected_columns,  # noqa: E402
                                   fault_blocks, fault_faces)
from resim.static.polygons import read_polygons, strike_deg  # noqa: E402

PICK_NAMES = {"Hugin Fm. VOLVE Top": "top", "Hugin Fm. VOLVE Base": "base"}


def long_runs(mask, md, min_length):
    """mask kept only in runs of consecutive True samples spanning at least min_length of MD."""
    keep = np.zeros_like(mask)
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    for a, b in zip(edges[::2], edges[1::2]):           # runs [a, b)
        if md[b - 1] - md[a] >= min_length:
            keep[a:b] = True
    return keep


def oil_points(P, top, base):
    """Map points (x, y) of oil in the Hugin: CPI net-sand samples with SW < oil_show_sw_max, and the
    perforated intervals of wells that produced oil (whole Hugin section where no perforation record),
    each kept only where it lies between the Hugin top and base surfaces. Returns {well: (x, y)}."""
    paths, out = C.trajectories(), {}

    def hugin(md, w):
        tmd, e, n, z = paths[w]
        ok = (md >= tmd[0]) & (md <= tmd[-1])
        md = md[ok]
        ee, nn, zz = np.interp(md, tmd, e), np.interp(md, tmd, n), np.interp(md, tmd, z)
        inside = (zz >= top.sample(ee, nn)) & (zz <= base.sample(ee, nn))
        return ee[inside], nn[inside]

    for w, (md, phi, vsh, sw) in C.cpi_sw().items():
        if w not in paths:
            continue
        oil = (phi >= P["net_phif_min"]) & (vsh <= P["net_vsh_max"]) & (sw < P["oil_show_sw_max"])
        oil = long_runs(oil, md, P["oil_show_min_run"])
        x, y = hugin(md[oil], w)
        if x.size:
            out[f"{w} (CPI)"] = (x, y)
    perfs = C.read_perforations()
    for name, (path, perf) in C.PRODUCERS.items():
        if path not in paths:
            continue
        tmd = paths[path][0]
        ivals = perfs.get(perf, []) if perf else [(tmd[0], tmd[-1], "")]
        md = np.concatenate([np.arange(a, b, 1.0) for a, b, _ in ivals]) if ivals else np.array([])
        x, y = hugin(md, path)
        if x.size:
            out[f"{name} (perforated)"] = (x, y)
    return out


def seeds_in(frame, pts):
    """Columns (j, i) of the frame that hold any of the points, and per source the column list."""
    seeds, which = set(), {}
    for w, (x, y) in pts.items():
        fi, fj = frame.locate(x, y)
        cols = {(int(j), int(i)) for j, i in zip(np.floor(fj), np.floor(fi))
                if 0 <= j < frame.ny and 0 <= i < frame.nx}
        seeds |= cols
        which[w] = sorted(cols)
    return seeds, which


def pick_check(g, top, base):
    """Hugin top / base picks against the horizons and against the grid column at the pick."""
    from resim.static.gridding import GridFrame  # noqa: F401
    rows = []
    zt = g.zcorn[0, 0].mean(axis=(1, 3))
    zb = g.zcorn[-1, 1].mean(axis=(1, 3))
    for p in C.read_well_picks(C.PICKS_FILE):
        kind = PICK_NAMES.get(p["surface"])
        if kind is None or not np.isfinite(p["easting"]):
            continue
        hz = float((top if kind == "top" else base).sample(p["easting"], p["northing"]))
        fi, fj = g.frame.locate(p["easting"], p["northing"])
        i, j = int(np.floor(fi)), int(np.floor(fj))
        inside = 0 <= i < g.nx and 0 <= j < g.ny and g.actnum[:, j, i].any()
        gz = float((zt if kind == "top" else zb)[j, i]) if inside else np.nan
        rows.append(dict(well=p["well"].replace("15/9-", ""), surface=kind, pick=round(p["tvdss"], 1),
                         horizon_minus_pick=round(hz - p["tvdss"], 1),
                         grid_minus_pick=round(gz - p["tvdss"], 1) if inside else None))
    return rows


def fig_qc(g, frame, top, ok, foot, seeds_by_well, fx, fy, fip, polys, rows, limit, path):
    wells = C.load_wells()
    fig, axs = plt.subplots(2, 2, figsize=(17, 15))
    cx, cy = frame.centres()
    k0 = np.zeros((g.ny, g.nx), int)
    act = g.actnum[0]

    ax = axs[0, 0]
    zt = g.zcorn[0, 0].mean(axis=(1, 3))
    pc = C.draw_cells(ax, g, zt, k0, act, cmap=C.CMAP_DEPTH.reversed(), clim=(2750, limit))
    C.draw_faults(ax, C.fault_segments(g), lw=1.0)
    C.draw_wells(ax, wells, labels=True)
    C.style_map(ax, g)
    C.add_colorbar(fig, pc, ax, "Hugin top, grid (m TVDSS)")
    ax.set_title(f"Grid top: {g.nx} x {g.ny} columns of {frame.dx:.0f} m, azimuth {frame.azimuth_deg:.1f} deg; "
                 f"faults from the 2014 polygons", loc="left")

    ax = axs[0, 1]
    X, Y, Z = top.lattice_xyz()
    ax.pcolormesh(X, Y, Z, shading="auto", cmap=C.CMAP_DEPTH.reversed(), vmin=2750, vmax=limit + 100, rasterized=True)
    ax.contour(X, Y, Z, levels=[limit], colors="#ec4647", linewidths=1.2)
    for p in polys:
        ax.fill(p[:, 0], p[:, 1], color="white", alpha=0.85, lw=0.4, ec=C.INK2)
    edge = np.zeros_like(act, float)
    ax.contour(cx, cy, foot.astype(float), levels=[0.5], colors=C.INK, linewidths=2.0)
    for w, cols in seeds_by_well.items():
        j, i = np.array(cols).T
        ax.plot(cx[j, i], cy[j, i], "o", ms=2.5, color="#f2a600", zorder=6)
    ax.set_aspect("equal")
    ax.set_xlim(X[np.isfinite(Z)].min(), X[np.isfinite(Z)].max())
    ax.set_ylim(Y[np.isfinite(Z)].min(), Y[np.isfinite(Z)].max())
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.set_title(f"Extent: 2014 Hugin top (red = {limit:.0f} m), fault gaps (white), model outline (black), "
                 "oil seeds: CPI shows and producers' perforations (yellow)", loc="left")
    del edge

    ax = axs[1, 0]
    from matplotlib.colors import ListedColormap
    cat = ListedColormap(["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
                          "#a39e96"] * 4)
    pc = C.draw_cells(ax, g, np.where(act, fip[0], np.nan), k0, act, cmap=cat, clim=(0.5, 36.5))
    C.draw_faults(ax, C.fault_segments(g), lw=1.0)
    C.style_map(ax, g)
    C.draw_wells(ax, wells, labels=False)
    nb = int(fip.max())
    for b in range(1, nb + 1):
        jj, ii = np.nonzero(act & (fip[0] == b))
        if jj.size > 20:
            ax.annotate(str(b), (cx[jj, ii].mean(), cy[jj, ii].mean()), ha="center", fontsize=9,
                        fontweight="bold", path_effects=C.HALO)
    ax.set_title(f"Fault blocks (FIPNUM): {nb} blocks", loc="left")

    ax = axs[1, 1]
    j = int(np.median(np.nonzero(act)[0]))
    X3, Y3, Z3 = g.corners()
    fi = np.arange(g.nx)
    for k in range(g.nz):
        for i in fi[act[j]]:
            zz = Z3[k, :, j, 0, i, :]                       # (kz, ix)
            xs = np.array([i, i + 1, i + 1, i]) * frame.dx
            ax.fill(xs, [zz[0, 0], zz[0, 1], zz[1, 1], zz[1, 0]], color="#cce3fd" if k % 2 else "#9dc8f7",
                    ec="none")
    ax.plot(fi[act[j]] * frame.dx + frame.dx / 2, zt[j][act[j]], color="#257de0", lw=0.8)
    ax.axhline(limit - (limit - 3120.0), color="#ec4647", lw=1, ls="--", label="free-water level")
    ax.invert_yaxis()
    ax.set_xlabel("Distance along i (m)")
    ax.set_ylabel("Depth (m TVDSS)")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title(f"Section along row j = {j + 1}: {g.nz} proportional layers", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"  wrote {path}")


def main():
    P = C.case_inputs()
    opts = GridOptions(min_thickness=P["min_column_thickness"])
    out_dir = C.MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Reading the 2014 Hugin horizons and fault polygons ...")
    top_raw, base_raw = C.load_horizon("Hugin_Fm_Top"), C.load_horizon("Hugin_Fm_Base")
    polys = read_polygons(C.FAULT_POLYGON_FILES["Hugin Fm Top"])
    polys_base = read_polygons(C.FAULT_POLYGON_FILES["Hugin Fm Base"])
    top, base = top_raw.fill_gaps(polys), base_raw.fill_gaps(polys_base)
    azimuth = strike_deg(polys)
    limit = P["fwl_tvdss"] + P["water_leg_margin"]
    print(f"  {len(polys)} Hugin Top fault polygons, mean strike {azimuth:.1f} deg; extent limit {limit:.0f} m")

    # a frame over the whole interpretation above the limit, to find the extent
    X, Y, Z = top.lattice_xyz()
    up = np.isfinite(Z) & (Z < limit)
    big = GridFrame.covering(X[up], Y[up], azimuth, P["grid_dx"], P["grid_dy"], pad=2)
    fx, fy = fault_faces(big, polys, opts)
    cx, cy = big.centres()
    zt_c, zb_c = top.sample(cx, cy), base.sample(cx, cy)
    ok = np.isfinite(zt_c) & np.isfinite(zb_c) & (zt_c < limit) & (zb_c - zt_c >= opts.min_thickness)
    pts = oil_points(P, top, base)
    print(f"  oil in the Hugin from: {', '.join(sorted(pts))}")
    seeds, _ = seeds_in(big, pts)
    foot_big = connected_columns(ok, seeds, fx, fy)
    left_out = ok & ~foot_big
    print(f"  columns above {limit:.0f} m: {int(ok.sum()):,}; connected to an oil column: {int(foot_big.sum()):,} "
          f"({int(left_out.sum()):,} closed off by faults from every well)")

    frame, (sj, si) = big.crop(foot_big, pad=1)
    fx, fy = fx[sj, si][:, :-1], fy[sj, si][:-1, :]
    foot = foot_big[sj, si]
    seeds, seeds_by_well = seeds_in(frame, pts)
    thick = (zb_c - zt_c)[sj, si][foot]
    nz = max(1, int(round(float(np.median(thick)) / P["target_layer_thickness"])))
    print(f"  grid {frame.nx} x {frame.ny} columns of {frame.dx:.0f} m; median Hugin thickness {np.median(thick):.1f} m "
          f"-> {nz} layers")

    g = build_grid(frame, top, base, nz, fx, fy, active=foot, opts=opts)
    g.frame = frame
    g.mask = g.actnum
    act = g.actnum
    fip2 = fault_blocks(act[0], fx, fy)
    fip = np.where(act, fip2[None], 0)
    print(f"  {int(act.sum()):,} active cells in {int(act[0].sum()):,} columns; {len(g.faults)} fault faces "
          f"({len({f[0] for f in g.faults})} faults); {int(fip.max())} fault blocks")

    write_grdecl(g, out_dir / "GRID.grdecl", header=(
        "Volve Hugin Fm grid built from the 2014 Hugin Top / Base depth horizons and fault polygons\n"
        "(seismic interpretation) and the free-water level from the 15/9-19 A logs; no reservoir-model input.\n"
        "Written by Volve_field_data/src/build_grid.py with resim.static.gridding. COORD in UTM 31N."))
    write_property(out_dir / "FIPNUM.grdecl", "FIPNUM", fip, note="Fault blocks of GRID.grdecl, 1 = largest",
                   fmt="%d")

    rows = pick_check(g, top_raw, base_raw)
    hz = np.array([r["horizon_minus_pick"] for r in rows if np.isfinite(r["horizon_minus_pick"])])
    gz = np.array([r["grid_minus_pick"] for r in rows if r["grid_minus_pick"] is not None])
    print(f"  Hugin picks: horizon - pick median {np.median(hz):+.1f} m (|.| p90 {np.percentile(np.abs(hz), 90):.1f}); "
          f"grid - pick median {np.median(gz):+.1f} m (|.| p90 {np.percentile(np.abs(gz), 90):.1f}), {len(gz)} picks")
    vol = float(g.bulk_volume()[act].sum()) if hasattr(g, "bulk_volume") else None
    summary = dict(nx=g.nx, ny=g.ny, nz=g.nz, dx=frame.dx, dy=frame.dy, azimuth_deg=frame.azimuth_deg,
                   origin=[frame.x0, frame.y0], active_cells=int(act.sum()), active_columns=int(act[0].sum()),
                   fault_faces=len(g.faults), faults=len({f[0] for f in g.faults}), fault_blocks=int(fip.max()),
                   block_columns=np.bincount(fip2[fip2 > 0]).tolist()[1:],
                   extent_limit_tvdss=limit, columns_closed_off=int(left_out.sum()), bulk_volume=vol,
                   oil_seed_sources=sorted(seeds_by_well), picks=rows)
    (out_dir / "grid_summary.json").write_text(json.dumps(summary, indent=1))
    fig_qc(g, frame, top_raw, ok, foot, seeds_by_well, fx, fy, fip, polys, rows, limit, out_dir / "grid_qc.png")


if __name__ == "__main__":
    main()
