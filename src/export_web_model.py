"""Export the Volve static model, Hugin horizons, wells and picks for the 3-D web viewer.

Writes output_data/web/model.json, read by src/web/index.html. Geometry stays exact: the page
rebuilds every cell from the pillar lines (COORD, world coordinates) and the cell's own corner
depths (ZCORN), so inclined pillars and fault throws are kept.

Encoding (all little-endian, base64):
  pillars    float32 (ny+1)*(nx+1)*6  x1 y1 z1 x2 y2 z2, x/y relative to meta.e0/n0
  cells      only drawn cells (the model footprint: ACTNUM=1 and PORO>0 in the 2013 grid files),
             ordered k, j, i
    col      uint16  j*nx + i
    top/bot  uint16  4 corner depths per cell, (z - zref) * 10, corners (jy,ix)=00,01,11,10
  layerStart int32 nz+1 offsets into the cell arrays
  faults     uint16 col*4 + side (0: I+, 1: J+, 2: I-, 3: J-), the FAULTS keyword faces
  rebuilt    the grid rebuilt on the 2014 Hugin horizons (src/pillar_grid.py), as uint16 depths
             per column corner (ny*nx*4, ring order): T0/B0 old top/base, T1/B1 new top/base.
             The page maps every corner z_old -> T1 + clip((z_old-T0)/(B0-T0)) * (B1-T1).
  kriged     properties from the well logs on the rebuilt grid (src/property_model.py, run it
             first), uint8 per drawn cell: poro, poroNet / 0.3 * 255; logk, logkz (log10 mD + 2)
             / 6.5 * 255; ntg, vsh, swl * 255; sd porosity kriging SD / 0.08 * 255; fipnum as is.
             wellCells uint32 indices of the cells that hold upscaled log data, wellOf uint8 index
             into wellNames; summary from property_model_summary.json
  horizons   uint16 lattice depths (z - zref) * 10, 65535 = no data; bit array "foot" marks
             lattice nodes over the model footprint

Usage: uv run src/export_web_model.py
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "benchmark"))   # the 2013 grid, shown as a comparison
import overlay_horizons as oh  # noqa: E402
import pillar_grid as pg  # noqa: E402
import visualize_grdecl as vg  # noqa: E402

OUT = vg.ROOT / "output_data" / "web" / "model.json"
ZREF = 2300.0
STEP = 3          # horizon lattice decimation (12.5 m -> 37.5 m)


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<")).tobytes()).decode()


def zenc(z):
    return np.clip(np.round((np.asarray(z) - ZREF) * 10), 0, 65534).astype(np.uint16)


def main():
    g = vg.load_model()
    g.mask = g.actnum & (g.props["PORO"] > 0)
    m = g.mask
    k_first, k_last, has = vg.top_k(g)

    # pillars in world coordinates, relative to the footprint centre
    c = vg.face_xy(g, k_first).mean(axis=2)
    e0, n0 = float(np.round(c[has][:, 0].mean())), float(np.round(c[has][:, 1].mean()))
    p = g.coord.copy()
    p[..., 0], p[..., 1] = g.to_world(p[..., 0], p[..., 1])
    p[..., 3], p[..., 4] = g.to_world(p[..., 3], p[..., 4])
    p[..., [0, 3]] -= e0
    p[..., [1, 4]] -= n0

    # cells, k-major
    kk, jj, ii = np.nonzero(m)
    zc = g.zcorn                                              # (nz, 2, ny, 2, nx, 2)
    ring = [(0, 0), (0, 1), (1, 1), (1, 0)]
    top = np.stack([zc[kk, 0, jj, a, ii, b] for a, b in ring], axis=1)
    bot = np.stack([zc[kk, 1, jj, a, ii, b] for a, b in ring], axis=1)
    layer_start = np.searchsorted(kk, np.arange(g.nz + 1)).astype(np.int32)

    # horizons, decimated lattice, with a footprint flag
    hors = oh.load_horizons()
    hout = []
    for name in ("Hugin Fm Top", "Hugin Fm Base", "BCU"):
        h = hors[name]
        x, y, z = (a[::STEP, ::STEP] for a in h.lattice_xyz())
        _, _, near = oh.column_of(g, x, y, maxdist=600)       # keep ~600 m of context
        _, _, foot = oh.column_of(g, x, y, maxdist=40)
        keep_rows = np.nonzero(near.any(axis=1))[0]
        keep_cols = np.nonzero(near.any(axis=0))[0]
        r0, r1, c0, c1 = keep_rows[0], keep_rows[-1] + 1, keep_cols[0], keep_cols[-1] + 1
        x, y, z, near, foot = (a[r0:r1, c0:c1] for a in (x, y, z, near, foot))
        zz = np.where(np.isfinite(z) & near, zenc(np.nan_to_num(z, nan=ZREF)), 65535).astype(np.uint16)
        hout.append(dict(
            name=name, ni=int(z.shape[0]), nj=int(z.shape[1]),
            origin=[float(x[0, 0] - e0), float(y[0, 0] - n0)],
            di=[float(x[1, 0] - x[0, 0]), float(y[1, 0] - y[0, 0])],
            dj=[float(x[0, 1] - x[0, 0]), float(y[0, 1] - y[0, 0])],
            z=b64(zz), foot=b64(np.packbits(foot.ravel()))))

    # wells: reservoir-level part near the model, thinned
    wells = []
    for name, (e, n, d) in vg.load_wells().items():
        _, _, ok = oh.column_of(g, e, n, maxdist=400)
        keep = ok & (d > 2600)
        if keep.sum() < 2:
            continue
        idx = np.nonzero(keep)[0]
        idx = idx[:: max(1, len(idx) // 60)]
        wells.append(dict(name=name, pts=np.round(np.c_[e[idx] - e0, n[idx] - n0, d[idx]], 1).tolist()))

    # grid rebuilt on the 2014 horizons: column-corner tops and bases
    import copy
    znew, T0, B0, T1, B1, _ = pg.rebuild(g, hors)
    colz = {n: b64(zenc(np.stack([a[:, ja, :, ib] for ja, ib in ring], axis=-1)).ravel())
            for n, a in (("T0", T0), ("B0", B0), ("T1", T1), ("B1", B1))}
    g2 = copy.copy(g)
    g2.zcorn, g2._xyz = znew, None
    t2, b2, _ = oh.grid_surfaces(g2)
    rows2 = oh.pick_table(g2, hors, t2, b2, has)

    # picks with misfits
    top_d, base_d, _ = oh.grid_surfaces(g)
    rows = oh.pick_table(g, hors, top_d, base_d, has)
    assert [(r["well"], r["surface"]) for r in rows] == [(r["well"], r["surface"]) for r in rows2]
    fin = lambda v: None if not np.isfinite(v) else round(float(v), 1)  # noqa: E731
    picks = [dict(well=r["well"], surface=r["surface"], obs=r["obs"], qlf=r["qlf"],
                  e=round(r["easting"] - e0, 1), n=round(r["northing"] - n0, 1),
                  tvdss=round(r["tvdss"], 1),
                  grid=None if not np.isfinite(r["grid_minus_pick"]) else round(r["grid_minus_pick"], 1),
                  hor=None if not np.isfinite(r["horizon_minus_pick"]) else round(r["horizon_minus_pick"], 1),
                  grid2=fin(r2["grid_minus_pick"]))
             for r, r2 in zip(rows, rows2)]

    # properties kriged from the well logs (src/property_model.py)
    kr = np.load(vg.OUT_DIR / "kriged_properties.npz")
    lookup = np.full(g.nz * g.ny * g.nx, -1, np.int64)
    lookup[np.flatnonzero(m)] = np.arange(m.sum())       # flat (k, j, i) -> drawn-cell index
    wc = lookup[kr["well_cells"]]
    assert (wc >= 0).all()
    wnames = sorted(set(kr["well_names"].tolist()))
    u8 = lambda a, lo, hi: b64(np.round(np.clip((a[m] - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8))  # noqa: E731
    kriged = dict(
        poro=u8(kr["poro"], 0, 0.3), poroNet=u8(kr["poro_net"], 0, 0.3),
        logk=u8(kr["logk"], -2, 4.5), logkz=u8(kr["logkz"], -2, 4.5),
        ntg=u8(kr["ntg"], 0, 1), vsh=u8(kr["vsh"], 0, 1), swl=u8(kr["swl"], 0, 1),
        sd=u8(kr["poro_sd"], 0, 0.08), fipnum=b64(kr["fipnum"][m].astype(np.uint8)),
        wellCells=b64(wc.astype(np.uint32)),
        wellOf=b64(np.array([wnames.index(w) for w in kr["well_names"]], np.uint8)),
        wellNames=wnames,
        summary=json.loads((vg.OUT_DIR / "property_model_summary.json").read_text()))

    # FAULTS keyword faces on drawn columns: col*4 + side (0: I+, 1: J+, 2: I-, 3: J-)
    side = {"X": (0, 1, 0), "Y": (1, 0, 1), "X-": (2, -1, 0), "Y-": (3, 0, -1)}
    ff = set()
    for _, i1, i2, j1, j2, _, _, face in g.faults:
        sd, di, dj = side[face]
        for fj in range(j1 - 1, j2):
            for fi in range(i1 - 1, i2):
                ni, nj = fi + di, fj + dj
                if has[fj, fi] or (0 <= ni < g.nx and 0 <= nj < g.ny and has[nj, ni]):
                    ff.add((fj * g.nx + fi) * 4 + sd)
    faults = np.array(sorted(ff), dtype=np.uint16)

    data = dict(
        meta=dict(nx=int(g.nx), ny=int(g.ny), nz=int(g.nz), e0=e0, n0=n0, zref=ZREF,
                  ncell=int(m.sum()), nactive=int(g.actnum.sum()),
                  row=int(np.median(np.nonzero(has)[0])), col=int(np.median(np.nonzero(has)[1])),
                  zmin=float(top.min()), zmax=float(bot.max())),
        rebuilt=colz, faults=b64(faults), kriged=kriged,
        pillars=b64(p.astype(np.float32).ravel()),
        col=b64((jj * g.nx + ii).astype(np.uint16)),
        top=b64(zenc(top).ravel()), bot=b64(zenc(bot).ravel()),
        layerStart=b64(layer_start),
        horizons=hout, wells=wells, picks=picks)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB), {m.sum():,} cells, "
          f"{len(wells)} wells, {len(picks)} picks, e0/n0 = {e0:.0f}/{n0:.0f}")


if __name__ == "__main__":
    main()
