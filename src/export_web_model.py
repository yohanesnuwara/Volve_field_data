"""Export the Volve static model built from raw data, the Hugin horizons, wells and picks for the 3-D viewer.

Writes output_data/web/model.json, read by src/web/index.html. The model is the grid of src/build_grid.py
(2014 horizons + 2014 fault polygons) filled by src/property_model.py (CPI logs); run both first.
The 2013 Eclipse grid appears only as a benchmark row in the pick table (its depths at the picks); none
of it is drawn or used.

Encoding (all little-endian, base64):
  pillars    float32 (ny+1)*(nx+1)*6  x1 y1 z1 x2 y2 z2, x/y relative to meta.e0/n0
  cells      active cells (ACTNUM = 1), ordered k, j, i
    col      uint16  j*nx + i
    top/bot  uint16  4 corner depths per cell, (z - zref) * 10, corners (jy,ix)=00,01,11,10
  layerStart int32 nz+1 offsets into the cell arrays
  colTop/colBot uint16 per column corner (ny*nx*4, ring order): depth of the column's top / base
  faults     uint16 col*4 + side (0: I+, 1: J+, 2: I-, 3: J-), the FAULTS keyword faces
  kriged     uint8 per cell: poro, poroNet / 0.3 * 255; logk, logkMed, logkz (log10 mD + 2) / 6.5 * 255;
             ntg, vsh, swl * 255; sd porosity kriging SD / 0.08 * 255; fipnum as is.
             wellCells uint32 indices of the cells that hold upscaled log data, wellOf uint8 index into
             wellNames; summary = property_summary.json, grid = grid_summary.json
  horizons   uint16 lattice depths (z - zref) * 10, 65535 = no data; bit array "foot" marks lattice nodes
             over the model footprint
  picks      Hugin top / base picks: horizon, our grid and (benchmark) the 2013 grid minus the pick

Usage: uv run src/export_web_model.py
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "benchmark"))   # the 2013 grid, for the benchmark row only
import common as C  # noqa: E402
import overlay_horizons as oh  # noqa: E402
from resim.static.grdecl import CornerPointGrid  # noqa: E402

OUT = C.WEB_DIR / "model.json"
ZREF = 2300.0
STEP = 3          # horizon lattice decimation (12.5 m -> 37.5 m)
RING = [(0, 0), (0, 1), (1, 1), (1, 0)]


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<")).tobytes()).decode()


def zenc(z):
    return np.clip(np.round((np.asarray(z) - ZREF) * 10), 0, 65534).astype(np.uint16)


def benchmark_picks(hors):
    """The 2013 Eclipse grid's top / base minus each pick (benchmark only), in pick_table order."""
    import visualize_grdecl as vg
    g0 = vg.load_model()
    g0.mask = g0.actnum & (g0.props["PORO"] > 0)
    t0, b0, has0 = oh.grid_surfaces(g0)
    return oh.pick_table(g0, hors, t0, b0, has0)


def main():
    D = C.MODEL_DIR
    g = CornerPointGrid.from_files(D / "GRID.grdecl")
    g.mask = m = g.actnum.astype(bool)
    _, _, has = C.top_k(g)

    # pillars in world coordinates, relative to the model centre
    p = g.coord.copy()
    p[..., 0], p[..., 1] = g.to_world(p[..., 0], p[..., 1])
    p[..., 3], p[..., 4] = g.to_world(p[..., 3], p[..., 4])
    cx, cy, _ = g.cell_centers()
    e0, n0 = float(np.round(cx[m].mean())), float(np.round(cy[m].mean()))
    p[..., [0, 3]] -= e0
    p[..., [1, 4]] -= n0

    kk, jj, ii = np.nonzero(m)
    zc = g.zcorn                                              # (nz, 2, ny, 2, nx, 2)
    top = np.stack([zc[kk, 0, jj, a, ii, b] for a, b in RING], axis=1)
    bot = np.stack([zc[kk, 1, jj, a, ii, b] for a, b in RING], axis=1)
    layer_start = np.searchsorted(kk, np.arange(g.nz + 1)).astype(np.int32)
    col_top = np.stack([zc[0, 0, :, a, :, b] for a, b in RING], axis=-1)
    col_bot = np.stack([zc[-1, 1, :, a, :, b] for a, b in RING], axis=-1)

    # horizons, decimated lattice, with a footprint flag
    hors = oh.load_horizons()
    hout = []
    for name in ("Hugin Fm Top", "Hugin Fm Base", "BCU"):
        h = hors[name]
        x, y, z = (a[::STEP, ::STEP] for a in h.lattice_xyz())
        _, _, near = oh.column_of(g, x, y, maxdist=600)       # keep ~600 m of context
        _, _, foot = oh.column_of(g, x, y, maxdist=40)
        rows_, cols_ = np.nonzero(near.any(axis=1))[0], np.nonzero(near.any(axis=0))[0]
        r0, r1, c0, c1 = rows_[0], rows_[-1] + 1, cols_[0], cols_[-1] + 1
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
    for name, (e, n, d) in C.load_wells().items():
        _, _, ok = oh.column_of(g, e, n, maxdist=400)
        keep = ok & (d > 2600)
        if keep.sum() < 2:
            continue
        idx = np.nonzero(keep)[0]
        idx = idx[:: max(1, len(idx) // 60)]
        wells.append(dict(name=name, pts=np.round(np.c_[e[idx] - e0, n[idx] - n0, d[idx]], 1).tolist()))

    # picks: horizon, our grid, and the 2013 grid as a benchmark
    t1, b1, _ = oh.grid_surfaces(g)
    rows = oh.pick_table(g, hors, t1, b1, has)
    rows0 = benchmark_picks(hors)
    assert [(r["well"], r["surface"]) for r in rows] == [(r["well"], r["surface"]) for r in rows0]
    fin = lambda v: None if not np.isfinite(v) else round(float(v), 1)  # noqa: E731
    picks = [dict(well=r["well"], surface=r["surface"], obs=r["obs"], qlf=r["qlf"],
                  e=round(r["easting"] - e0, 1), n=round(r["northing"] - n0, 1), tvdss=round(r["tvdss"], 1),
                  grid=fin(r["grid_minus_pick"]), hor=fin(r["horizon_minus_pick"]), bench=fin(r0["grid_minus_pick"]))
             for r, r0 in zip(rows, rows0)]

    # properties kriged from the well logs (src/property_model.py)
    kr = np.load(D / "properties.npz")
    lookup = np.full(m.size, -1, np.int64)
    lookup[np.flatnonzero(m)] = np.arange(m.sum())       # flat (k, j, i) -> cell index
    wc = lookup[kr["well_cells"]]
    assert (wc >= 0).all()
    wnames = sorted(set(kr["well_names"].tolist()))
    u8 = lambda a, lo, hi: b64(np.round(np.clip((a[m] - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8))  # noqa: E731
    kriged = dict(
        poro=u8(kr["poro"], 0, 0.3), poroNet=u8(kr["poro_net"], 0, 0.3),
        logk=u8(kr["logk"], -2, 4.5), logkMed=u8(kr["logk_median"], -2, 4.5), logkz=u8(kr["logkz"], -2, 4.5),
        ntg=u8(kr["ntg"], 0, 1), vsh=u8(kr["vsh"], 0, 1), swl=u8(kr["swl"], 0, 1),
        sd=u8(kr["poro_sd"], 0, 0.08), fipnum=b64(kr["fipnum"][m].astype(np.uint8)),
        wellCells=b64(wc.astype(np.uint32)),
        wellOf=b64(np.array([wnames.index(w) for w in kr["well_names"]], np.uint8)),
        wellNames=wnames,
        summary=json.loads((D / "property_summary.json").read_text()),
        grid={k: v for k, v in json.loads((D / "grid_summary.json").read_text()).items() if k != "picks"})

    # FAULTS keyword faces on model columns: col*4 + side (0: I+, 1: J+, 2: I-, 3: J-)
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
                  ncell=int(m.sum()), row=int(np.median(np.nonzero(has)[0])), col=int(np.median(np.nonzero(has)[1])),
                  zmin=float(top.min()), zmax=float(bot.max())),
        faults=b64(faults), kriged=kriged,
        pillars=b64(p.astype(np.float32).ravel()),
        col=b64((jj * g.nx + ii).astype(np.uint16)),
        top=b64(zenc(top).ravel()), bot=b64(zenc(bot).ravel()),
        colTop=b64(zenc(col_top).ravel()), colBot=b64(zenc(col_bot).ravel()),
        layerStart=b64(layer_start),
        horizons=hout, wells=wells, picks=picks)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB), {m.sum():,} cells, "
          f"{len(wells)} wells, {len(picks)} picks, e0/n0 = {e0:.0f}/{n0:.0f}")


if __name__ == "__main__":
    main()
