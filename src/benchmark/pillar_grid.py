"""BENCHMARK ONLY (re-hangs the 2013 grid; superseded by src/build_grid.py): Rebuild the Volve corner-point grid on the 2014 Hugin horizons (pillar gridding).

Method
  1. Pillars: the GRDECL's own COORD lines are kept, so the model's fault framework (inclined
     pillars, which faults exist where) and its lateral cell layout stay as they are.
  2. Top and base: on every pillar the new top is the Hugin Fm Top horizon and the new base the
     Hugin Fm Base horizon (2014, depth), found where the pillar meets the surface (the pillar is
     inclined, so xy is iterated with depth). Away from faults neighbours share one value per
     pillar and stay sealed.
     Faults: the 2014 horizons are gridded straight through the faults, so a throw appears as a
     steep ramp, not a step. The 2014 fault polygons (map-view fault gaps, same interpretation)
     plus a GAP_DILATE margin are blanked out of the horizon. At fault pillars (on a FAULTS face,
     with a throw in the old grid) each cell's corner takes the horizon depth on its own side: the cell
     centre decides the side, and the corner moves no further from the centre than the edge
     of the gap. The 2013 fault pillars and the 2014 gaps are often 25-75 m apart, so the
     side is never judged at the pillar itself. Unfaulted pillars that fall inside a gap take the
     mean of their cells' own-side depths, so they stay sealed but leave the horizon's ramp; on
     fault pillars, cells that met at one depth in the old grid also share one new depth.
  3. Layers: each corner keeps the old grid's relative position between its top and base,
         z_new = T1 + (z_old - T0) / (B0 - T0) * (B1 - T1)
     T0/B0 = old layer-1 top / layer-63 base, T1/B1 = new ones. On unfaulted pillars T0/B0 are
     the shallowest top and deepest base of the columns sharing the pillar, so the mapping is
     the same for all of them and the grid stays sealed where layers pinch out. Cell (i, j, k) is the same cell
     as before, so ACTNUM, PORO and PERMX carry over unchanged.
  Where the horizons cross (base above top) the column is pinched to zero thickness; where a
  horizon has no value the old depth is kept.

Outputs
  output_data/reservoir_model/GRID_hugin2014_pillars.grdecl   COORD, ZCORN, ACTNUM, FAULTS
  output_data/reservoir_model/xsections_rebuilt_grid.png      old vs rebuilt grid in section
  output_data/reservoir_model/rebuilt_tops.npz                T0, B0, T1, B1 (for the web export)

Usage: uv run src/pillar_grid.py
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

sys.path.insert(0, str(Path(__file__).resolve().parent))
import overlay_horizons as oh  # noqa: E402
import visualize_grdecl as vg  # noqa: E402
from resim.static import polygons as fp  # noqa: E402
from resim.static.grdecl import read_grdecl  # noqa: E402

OUT = vg.OUT_DIR
FAULT_TOL = 0.5       # m of throw a FAULTS pillar must carry in the old grid to be split
GAP_DILATE = 2        # lattice nodes (12.5 m each) added around each fault polygon
POLY_FILES = {"Hugin Fm Top": vg.ROOT / "input_data/horizons/2014_Volve_Hugin_Top.dat",
              "Hugin Fm Base": vg.ROOT / "input_data/horizons/2014_Volve_Hugin_Base.dat"}


def pillar_world(g):
    p = g.coord.copy()
    p[..., 0], p[..., 1] = g.to_world(p[..., 0], p[..., 1])
    p[..., 3], p[..., 4] = g.to_world(p[..., 3], p[..., 4])
    return p                                                      # (ny+1, nx+1, 6)


def corner_pillars(g):
    """Pillar (row, col) of every column corner, shape (ny, 2, nx, 2)."""
    jj = np.arange(g.ny)[:, None, None, None] + np.arange(2)[None, :, None, None]
    ii = np.arange(g.nx)[None, None, :, None] + np.arange(2)[None, None, None, :]
    return np.broadcast_to(jj, (g.ny, 2, g.nx, 2)), np.broadcast_to(ii, (g.ny, 2, g.nx, 2))


def xy_on_pillar(P, pj, pi, z):
    x1, y1, z1, x2, y2, z2 = (P[pj, pi, n] for n in range(6))
    dz = z2 - z1
    t = np.where(np.abs(dz) > 1e-6, (z - z1) / np.where(np.abs(dz) > 1e-6, dz, 1), 0.0)
    return x1 + t * (x2 - x1), y1 + t * (y2 - y1)


def faulted_corners(g, pj, pi, z_old):
    """True on pillars that lie on a FAULTS face and carry a throw in the old surface z_old.

    Pillars where the old top differs only because layers pinch out are not faults: splitting
    them would open cracks in the grid.
    """
    key = (pj * (g.nx + 1) + pi).ravel()
    n = (g.ny + 1) * (g.nx + 1)
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(lo, key, z_old.ravel())
    np.maximum.at(hi, key, z_old.ravel())
    on_fault = np.zeros(n, bool)
    edge = {"X": [(0, 1), (1, 1)], "X-": [(0, 0), (1, 0)], "Y": [(1, 0), (1, 1)], "Y-": [(0, 0), (0, 1)]}
    for _, i1, i2, j1, j2, _, _, face in g.faults:
        for fj in range(j1 - 1, j2):
            for fi in range(i1 - 1, i2):
                for a, b in edge[face]:
                    on_fault[(fj + a) * (g.nx + 1) + fi + b] = True
    return (on_fault & ((hi - lo) > FAULT_TOL))[key].reshape(z_old.shape)


def gap_mask(h, polys):
    """Horizon lattice nodes inside a fault gap, dilated by GAP_DILATE nodes."""
    x, y, _ = h.lattice_xyz()
    m = fp.in_polygons(polys, x, y)
    for _ in range(GAP_DILATE):
        d = m.copy()
        d[1:] |= m[:-1]; d[:-1] |= m[1:]; d[:, 1:] |= m[:, :-1]; d[:, :-1] |= m[:, 1:]
        m = d
    return m


def to_index(h, x, y):
    il = h.fwd[0, 0] * x + h.fwd[0, 1] * y + h.fwd[0, 2] - h.il0
    xl = h.fwd[1, 0] * x + h.fwd[1, 1] * y + h.fwd[1, 2] - h.xl0
    return il, xl


def gap_edge(gap, ci, cj, ti, tj, step=0.25, max_nodes=16):
    """Point on the cell's own side of a fault gap, as close to its corner as the gap allows.

    The cell centre (ci, cj) decides the side. If the centre is clear of the gap, walk from it
    towards the corner (ti, tj) and stop just before entering a gap (or at the corner). If the
    centre is inside a gap, walk away from the corner until clear. Lattice-index coordinates.
    """
    n0, n1 = gap.shape
    blocked = lambda a, b: gap[np.clip(np.rint(a).astype(int), 0, n0 - 1),  # noqa: E731
                               np.clip(np.rint(b).astype(int), 0, n1 - 1)]
    ri, rj = ci.copy(), cj.copy()
    out = blocked(ci, cj)
    # centre clear: march towards the corner
    live = ~out
    for t in np.linspace(0, 1, 41)[1:]:
        pi_, pj_ = ci + t * (ti - ci), cj + t * (tj - cj)
        live &= ~blocked(pi_, pj_)
        ri[live], rj[live] = pi_[live], pj_[live]
    # centre in a gap: march away from the corner
    di, dj = ci - ti, cj - tj
    norm = np.hypot(di, dj)
    norm[norm == 0] = 1
    todo = out.copy()
    for t in np.arange(step, max_nodes + step, step):
        pi_, pj_ = ci + t * di / norm, cj + t * dj / norm
        free = todo & ~blocked(pi_, pj_)
        ri[free], rj[free], todo = pi_[free], pj_[free], todo & ~free
    return ri, rj


def from_index(h, il, xl):
    il, xl = il + h.il0, xl + h.xl0
    return (h.inv[0, 0] * il + h.inv[0, 1] * xl + h.inv[0, 2],
            h.inv[1, 0] * il + h.inv[1, 1] * xl + h.inv[1, 2])


def drape(g, h, z_old, polys=None, fault=None, iters=3):
    """Depth of horizon h at every column corner, following the inclined pillars.

    With fault polygons, corners on fault pillars take the gap-edge depth on their own side.
    """
    P = pillar_world(g)
    pj, pi = corner_pillars(g)
    if fault is None:
        fault = faulted_corners(g, pj, pi, z_old)
    gap = gap_mask(h, polys) if polys else None
    _, _, has = vg.top_k(g)
    sel = fault & has[:, None, :, None] if polys else None
    z = z_old.copy()
    for _ in range(iters):
        x, y = xy_on_pillar(P, pj, pi, z)
        z_new = h.sample(x, y)
        if polys:
            cx = np.broadcast_to(x.mean(axis=(1, 3), keepdims=True), x.shape)
            cy = np.broadcast_to(y.mean(axis=(1, 3), keepdims=True), y.shape)
            ti, tj = to_index(h, x, y)
            n0, n1 = gap.shape
            in_gap = gap[np.clip(np.rint(ti).astype(int), 0, n0 - 1), np.clip(np.rint(tj).astype(int), 0, n1 - 1)]
            use = sel | (in_gap & has[:, None, :, None])
            ri, rj = gap_edge(gap, *to_index(h, cx[use], cy[use]), ti[use], tj[use])
            zs = np.full(z.shape, np.nan)
            zs[use] = h.sample(*from_index(h, ri, rj))
            # unfaulted pillars inside a gap: one value per pillar, the mean of its cells' sides
            key = (pj * (g.nx + 1) + pi)
            un = use & ~fault & np.isfinite(zs)
            tot = np.bincount(key[un], zs[un], minlength=(g.ny + 1) * (g.nx + 1))
            cnt = np.bincount(key[un], minlength=(g.ny + 1) * (g.nx + 1))
            zs[un] = (tot / np.maximum(cnt, 1))[key[un]]
            # fault pillars: cells that met at one depth in the old grid (same side of the fault)
            # share one new depth, so only the fault itself opens
            fk = use & fault & np.isfinite(zs)
            grp = np.unique(np.c_[key[fk], np.rint(z_old[fk] * 10)], axis=0, return_inverse=True)[1].ravel()
            zs[fk] = (np.bincount(grp, zs[fk]) / np.bincount(grp))[grp]
            z_new = np.where(use & np.isfinite(zs), zs, z_new)
        z = np.where(np.isfinite(z_new), z_new, z_old)
    return z, fault, np.isfinite(z_new)


def per_pillar(g, z, use, fn):
    """Reduce column-corner values z (ny,2,nx,2) per pillar with fn over the corners in use."""
    pj, pi = corner_pillars(g)
    key = (pj * (g.nx + 1) + pi)
    n = (g.ny + 1) * (g.nx + 1)
    out = np.full(n, np.inf if fn is np.minimum else -np.inf)
    fn.at(out, key[use], z[use])
    v = out[key]
    return np.where(np.isfinite(v), v, z)


def rebuild(g, hors, faults=True):
    zc = g.zcorn                                                  # (nz, 2, ny, 2, nx, 2)
    pj, pi = corner_pillars(g)
    _, _, has = vg.top_k(g)
    used = np.broadcast_to(has[:, None, :, None], (g.ny, 2, g.nx, 2))
    # one top/base per unfaulted pillar (min top, max base of the columns using it), so cells
    # sealed in the old grid stay sealed even where layers pinch out between columns
    fault = (faulted_corners(g, pj, pi, zc[0, 0]) | faulted_corners(g, pj, pi, zc[-1, 1]))
    T0 = np.where(fault, zc[0, 0], per_pillar(g, zc[0, 0], used & ~fault, np.minimum))
    B0 = np.where(fault, zc[-1, 1], per_pillar(g, zc[-1, 1], used & ~fault, np.maximum))
    polys = {n: fp.read_polygons(f) for n, f in POLY_FILES.items()} if faults else {}
    T1, ftop, okt = drape(g, hors["Hugin Fm Top"], T0, polys.get("Hugin Fm Top"), fault)
    B1, fbas, okb = drape(g, hors["Hugin Fm Base"], B0, polys.get("Hugin Fm Base"), fault)
    B1 = np.maximum(B1, T1)
    span = B0 - T0
    frac = np.where(span > 0.01, (zc - T0) / np.where(span > 0.01, span, 1), 0.0)
    znew = T1 + np.clip(frac, 0, 1) * (B1 - T1)
    info = dict(fault_frac=float(ftop.mean()), nan_top=int((~okt).sum()), nan_base=int((~okb).sum()))
    return znew, T0, B0, T1, B1, info


def write_grdecl(g, zcorn, path, src_grid):
    hdr = []
    with open(src_grid) as fh:                                    # copy MAPUNITS/MAPAXES/GRIDUNIT
        for line in fh:
            if line.startswith("COORD"):
                break
            if not line.startswith("--"):
                hdr.append(line)
    with open(path, "w") as fh:
        fh.write("-- Volve grid rebuilt on the 2014 Hugin Fm Top/Base depth horizons\n"
                 "-- pillars, ACTNUM and layer proportions from GRID_postF1B_Nov2013_locupd_12112013\n"
                 "-- written by src/pillar_grid.py\n")
        fh.writelines(hdr)
        fh.write("COORD\n")
        np.savetxt(fh, g.coord.reshape(-1, 6), fmt="%.3f")
        fh.write("/\n\nZCORN\n")
        np.savetxt(fh, zcorn.reshape(-1, 6), fmt="%.3f")
        fh.write("/\n\nACTNUM\n")
        np.savetxt(fh, g.actnum.astype(int).reshape(-1, 20), fmt="%d")
        fh.write("/\n\nFAULTS\n")
        for name, i1, i2, j1, j2, k1, k2, face in g.faults:
            fh.write(f"'{name}' {i1} {i2} {j1} {j2} {k1} {k2} '{face}' /\n")
        fh.write("/\n")


def fig_sections(g_old, g_new, hors, row, col, path):
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    for ax, axis in zip(axes, ("row", "col")):
        idx = row if axis == "row" else col
        for g, fc, lab in ((g_old, "#c8c8c8", "GRDECL 2013"), (g_new, "#257de0", "Rebuilt on 2014 horizons")):
            X, Y, Z = vg.corners_cached(g)
            polys, _ = vg.section_polys(g, X if axis == "row" else Y, Z, g.props["PORO"], axis, idx)
            ax.add_collection(PolyCollection(polys, facecolors=fc, edgecolors="none",
                                             alpha=0.55 if fc != "#c8c8c8" else 1, label=lab,
                                             rasterized=True))
        c = oh.face_centers(g_new)
        _, _, has = vg.top_k(g_new)
        path_xy = c[idx][has[idx]] if axis == "row" else c[:, idx][has[:, idx]]
        s = path_xy[:, 0] if axis == "row" else path_xy[:, 1]
        o = np.argsort(s)
        for name in ("Hugin Fm Top", "Hugin Fm Base"):
            ax.plot(s[o], hors[name].sample(path_xy[o, 0], path_xy[o, 1]), color=oh.COLOR[name],
                    lw=1.6, label=f"{name} horizon")
        ax.autoscale()
        ax.invert_yaxis()
        ax.set_xlabel("Easting (m)" if axis == "row" else "Northing (m)")
        ax.set_ylabel("Depth (m TVD MSL)")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.grid(color=vg.GRIDLINE, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(("A: W-E section along row J=" if axis == "row" else "B: S-N section along column I=")
                     + f"{idx + 1}: GRDECL grid (gray) and grid rebuilt on the 2014 horizons (blue)",
                     loc="left")
    axes[0].legend(loc="lower left", frameon=False, fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}")


def main():
    g = vg.load_model()
    g.mask = g.actnum & (g.props["PORO"] > 0)
    hors = oh.load_horizons()
    print("Draping the grid on the horizons ...")
    znew, T0, B0, T1, B1, info = rebuild(g, hors)
    g2 = copy.copy(g)
    g2.zcorn, g2._xyz = znew, None

    # checks
    k_first, k_last, has = vg.top_k(g)
    thick = g2.thickness()
    print(f"  fault corners {info['fault_frac']:.1%}; corners with no horizon value: "
          f"top {info['nan_top']}, base {info['nan_base']}")
    print(f"  drawn cells pinched to zero thickness: {int(((thick <= 0.01) & g.mask).sum()):,} "
          f"(was {int(((g.thickness() <= 0.01) & g.mask).sum()):,})")
    top2, base2, _ = oh.grid_surfaces(g2)
    rows = oh.pick_table(g2, hors, top2, base2, has)
    print("  rebuilt grid against the well picks:")
    oh.summarize(rows)
    eq = read_grdecl(vg.IN_DIR / "EQLNUM_2013")["EQLNUM"].reshape(g.nz, g.ny, g.nx)
    jj, ii = np.indices(has.shape)
    reg = eq[k_first, jj, ii]
    top1, base1, _ = oh.grid_surfaces(g)
    print(f"\n  {'EQLNUM':>6} {'top shift':>10} {'base shift':>11}   (m, rebuilt - GRDECL, median)")
    for r in np.unique(reg[has]):
        s = has & (reg == r)
        print(f"  {r:6d} {np.median(top2[s] - top1[s]):10.0f} {np.median(base2[s] - base1[s]):11.0f}")

    out = OUT / "GRID_hugin2014_pillars.grdecl"
    write_grdecl(g, znew, out, vg.IN_DIR / vg.GRID_FILE)
    print(f"  wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")
    np.savez_compressed(OUT / "rebuilt_tops.npz", T0=T0, B0=B0, T1=T1, B1=B1)
    jj_, ii_ = np.nonzero(has)
    fig_sections(g, g2, hors, int(np.median(jj_)), int(np.median(ii_)), OUT / "xsections_rebuilt_grid.png")


if __name__ == "__main__":
    main()
