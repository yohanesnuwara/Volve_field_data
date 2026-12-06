"""Fill the rebuilt Volve grid with reservoir properties from the well logs (kriging).

Everything here comes from the CPI logs and the rebuilt grid itself; no property of the 2013
Eclipse model is used.

Steps
  1. Logs: the petrophysical interpretation (CPI) of 12 wells, input_data/ppinterp: PHIF
     (effective porosity), KLOGH (horizontal permeability, mD), VSH (shale volume), and SWIRR in
     15/9-19 A. Net sand = PHIF >= 0.10 and VSH <= 0.5, the cutoff behind the CPI SAND_FLAG.
  2. Positions: log depth is MD. F-wells use the surveyed trajectories
     (Volve_All_Wells_Trajectory.csv, TVD from RKB, minus RKB_ELEVATION). The 15/9-19 exploration
     wells have no survey here, so MD -> (E, N, TVDSS) is interpolated between their well picks.
  3. Upscaling: each log sample goes to the rebuilt cell that contains it. Per cell: arithmetic
     means of PHIF, VSH, net flag (NTG) and KLOGH (flow along the layers); kv/kh = harmonic /
     arithmetic mean of KLOGH (flow across the beds); net porosity and net K over net samples.
  4. Kriging in stratigraphic space (x, y of the cell centre, layer index k, so layers correlate
     across faults): every property is a vertical trend (layer means from the wells, smoothed)
     plus a simple-kriged residual with its own nested variogram (nugget, short stratigraphic
     structure, well-to-well zonal structure) fitted to the upscaled cells. log10 K = poro-perm
     transform of the kriged porosity + kriged residual. Cells with log data keep their values.
  5. Derived: PERMZ = PERMX * kv/kh; SWL from a SWIRR-log10 K fit on 15/9-19 A's net samples;
     FIPNUM = fault blocks of the rebuilt grid; ACTNUM = cells with thickness.
  6. Check: leave-one-well-out cross-validation against the vertical trend alone.

Writes output_data/reservoir_model/ (for GRID_hugin2014_pillars.grdecl)
  PORO_, PERMX_, PERMY_, PERMZ_, SWL_KRIGED.grdecl     gross set, used without NTG
  NTG_, PORO_NET_, PERMX_NET_KRIGED.grdecl            net set, NTG with net porosity and K
  VSH_KRIGED.grdecl, FIPNUM_FAULTBLOCKS.grdecl, ACTNUM_REBUILT.grdecl
  kriged_properties.npz, property_model_summary.json  for the web export
  property_model_qc.png                               variograms, cross-validation, porosity
  property_maps.png                                   every property on one layer, and FIPNUM

Usage: uv run src/property_model.py   (about 10 minutes)
"""

from __future__ import annotations

import copy
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import overlay_horizons as oh  # noqa: E402
import pillar_grid as pg  # noqa: E402
import visualize_grdecl as vg  # noqa: E402
from horizons import read_well_picks  # noqa: E402

CPI_DIR = vg.ROOT / "input_data" / "ppinterp"
OUT = vg.OUT_DIR
PERM_FLOOR = 0.01          # mD, floor before log10
MAX_LATERAL = 40.0         # m, a sample farther than this from any cell centre in its layer is dropped
NET_PHI, NET_VSH = 0.10, 0.5  # net sand: PHIF >= 0.10 and VSH <= 0.5 (matches the CPI SAND_FLAG
                              # on 97-99.9% of samples in the F-wells; F-12 has no flag)
SWIRR_WELL = "15_9-19_A_CPI.las"   # the only CPI with an SWIRR curve
KVKH_MIN = 1e-3
TREND_SMOOTH = 2           # layers either side in the vertical-trend running mean
CHUNK = 4000               # target cells per kriging block (memory)


# ----------------------------------------------------------------------------- logs and paths

def read_las(path):
    """{mnemonic: array} from a LAS 2.0 file, NULL values as NaN."""
    names, rows, null, section = [], [], -999.25, ""
    with open(path, errors="replace") as fh:
        for ln in fh:
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("~"):
                section = s[1].upper()
                continue
            if section == "W" and s.upper().startswith("NULL"):
                null = float(re.split(r"\s+", s.split(":")[0].split(".", 1)[1].strip())[-1])
            elif section == "C":
                names.append(s.split(".")[0].strip().upper())
            elif section == "A":
                rows += s.split()               # wrapped files spread one depth over many lines
    a = np.array(rows, float).reshape(-1, len(names))
    a[np.isclose(a, null)] = np.nan
    return {n: a[:, i] for i, n in enumerate(names)}


def cpi_logs():
    """{well: (MD, PHIF, KLOGH, VSH)} for every CPI file, well names as in the picks file ('F-1 A')."""
    out = {}
    for f in sorted(CPI_DIR.glob("*")):
        m = re.search(r"OUTPUT_1 - well 15_9-(.+)\.LAS$", f.name) or re.search(r"^15_9-(.+)_CPI\.las$", f.name)
        if not m:
            continue                        # input-curve files have no PHIF
        name = m.group(1).replace("_", " ")
        d = read_las(f)
        if "PHIF" not in d or "KLOGH" not in d:
            continue
        out[name] = (d["DEPTH"], d["PHIF"], d["KLOGH"], d.get("VSH", np.full_like(d["PHIF"], np.nan)))
    return out


def trajectories():
    """{well: (MD, E, N, TVDSS)}: surveyed F-wells, plus 15/9-19 wells from their picks."""
    rows = defaultdict(list)
    with open(vg.WELLS_CSV) as fh:
        for r in csv.DictReader(fh):
            if "ACTUAL" in r["Wellname"]:
                rows[r["Wellname"]].append([float(r[c]) for c in ("MD", "TrueEw", "TrueNs", "TVD")])
    out = {}
    for name, a in rows.items():
        a = np.array(a)
        a = a[np.argsort(a[:, 0])]
        label = name.split("ACTUAL")[0].strip(" _")
        label = re.sub(r"^(F-\d+)([A-Z])$", r"\1 \2", label)       # F-15D -> F-15 D
        out[label] = (a[:, 0], a[:, 1], a[:, 2], a[:, 3] - vg.RKB_ELEVATION)
    picks = defaultdict(list)
    for p in read_well_picks(oh.PICKS_FILE):
        if p["well"].startswith("15/9-19") and np.isfinite(p["md"]) and p["md"] > 2000:
            picks[p["well"].replace("15/9-", "")].append((p["md"], p["easting"], p["northing"], p["tvdss"]))
    for name, a in picks.items():
        a = np.unique(np.array(a), axis=0)
        out[name] = tuple(a.T)
    return out


def well_samples():
    """Log samples with positions: dict of arrays well, e, n, z, phi, logk, vsh, net."""
    logs, paths = cpi_logs(), trajectories()
    cols = defaultdict(list)
    for w, (md, phi, k, vsh) in logs.items():
        if w not in paths:
            print(f"  {w}: no trajectory, skipped")
            continue
        tmd, te, tn, tz = paths[w]
        ok = np.isfinite(phi) & np.isfinite(k) & np.isfinite(vsh) & (md >= tmd[0]) & (md <= tmd[-1])
        md, phi, k, vsh = md[ok], phi[ok], k[ok], np.clip(vsh[ok], 0, 1)
        cols["well"] += [w] * len(md)
        cols["e"].append(np.interp(md, tmd, te))
        cols["n"].append(np.interp(md, tmd, tn))
        cols["z"].append(np.interp(md, tmd, tz))
        cols["phi"].append(np.clip(phi, 0, 0.4))
        cols["logk"].append(np.log10(np.clip(k, PERM_FLOOR, None)))
        cols["vsh"].append(vsh)
        cols["net"].append(((phi >= NET_PHI) & (vsh <= NET_VSH)).astype(float))
    out = {c: np.concatenate(v) for c, v in cols.items() if c != "well"}
    out["well"] = np.array(cols["well"])
    return out


# ----------------------------------------------------------------------------- upscaling

def cell_geometry(g):
    """Cell centre x, y and top / base depth (means of the 4 corners), each (nz, ny, nx)."""
    X, Y, Z = g.corners(world=True)
    return (X.mean(axis=(1, 3, 5)), Y.mean(axis=(1, 3, 5)),
            Z[:, 0].mean(axis=(2, 4)), Z[:, 1].mean(axis=(2, 4)))


def upscale(g, s):
    """Average log samples into the cells that contain them.

    Returns a dict of per-cell arrays (k, j, i, x, y, phi, logk, n, well) and the sample ->
    flat cell index (-1 where the sample is outside the drawn grid)."""
    cx, cy, ztop, zbot = cell_geometry(g)
    m = g.mask
    kk, jj, ii = np.nonzero(m)
    px, py, pt, pb = cx[m], cy[m], ztop[m], zbot[m]
    # bucket cells by 100 m map squares
    B = 100.0
    bx, by = np.floor(px / B).astype(int), np.floor(py / B).astype(int)
    buckets = defaultdict(list)
    for idx, key in enumerate(zip(bx, by)):
        buckets[key].append(idx)
    buckets = {k: np.array(v) for k, v in buckets.items()}
    cell = np.full(len(s["z"]), -1)
    for t, (e, n, z) in enumerate(zip(s["e"], s["n"], s["z"])):
        ex, ny_ = int(np.floor(e / B)), int(np.floor(n / B))
        cand = [buckets[(ex + a, ny_ + b)] for a in (-1, 0, 1) for b in (-1, 0, 1) if (ex + a, ny_ + b) in buckets]
        if not cand:
            continue
        c = np.concatenate(cand)
        c = c[(pt[c] <= z) & (z < pb[c])]
        if c.size == 0:
            continue
        d = np.hypot(px[c] - e, py[c] - n)
        if d.min() <= MAX_LATERAL:
            cell[t] = c[np.argmin(d)]
    ok = cell >= 0
    uc, inv = np.unique(cell[ok], return_inverse=True)
    cnt = np.bincount(inv)
    phi = np.bincount(inv, s["phi"][ok]) / cnt
    kk_ = 10 ** s["logk"][ok]
    karith = np.bincount(inv, kk_) / cnt                              # flow along the layers
    kharm = cnt / np.bincount(inv, 1 / kk_)                           # flow across them
    logk = np.log10(karith)
    net = s["net"][ok]
    nnet = np.bincount(inv, net, len(uc))
    with np.errstate(invalid="ignore", divide="ignore"):
        phi_net = np.bincount(inv, s["phi"][ok] * net, len(uc)) / nnet
        logk_net = np.log10(np.bincount(inv, kk_ * net, len(uc)) / nnet)
    extra = dict(ntg=nnet / cnt, vsh=np.bincount(inv, s["vsh"][ok]) / cnt, phi_net=phi_net,
                 logk_net=logk_net, lkvkh=np.log10(np.clip(kharm / karith, KVKH_MIN, 1)))
    wells = s["well"][ok]
    first = np.zeros(len(uc), int)
    first[inv[::-1]] = np.arange(ok.sum())[::-1]
    cells = dict(k=kk[uc], j=jj[uc], i=ii[uc], x=px[uc], y=py[uc], phi=phi, logk=logk, n=cnt,
                 well=wells[first], flat=uc, **extra)
    return cells, cell


# ----------------------------------------------------------------------------- variograms
#
# Model: nugget + a stratigraphic structure (short vertical range, lateral range rA) + a zonal
# structure that depends only on lateral distance (range rB). The zonal part is the variance
# between wells' average values: within one well the vertical variogram levels off well below
# the total variance, so part of the variance only shows up from well to well.

HBINS = np.array([0, 100, 200, 300, 450, 600, 800, 1000, 1300, 1700, 2200, 3000])
VBINS = np.arange(0.5, 25, 1.0)


def expo(h, rng):
    return 1 - np.exp(-3 * h / rng)


def experimental(cells, v):
    """Lateral (same layer, cell pairs at any wells) and vertical (same well, within 60 m in map
    view) semivariograms: (lag, gamma, pairs) each."""
    x, y, k, w = cells["x"], cells["y"], cells["k"], cells["well"]
    dx = np.hypot(x[:, None] - x[None], y[:, None] - y[None])
    dk = np.abs(k[:, None] - k[None])
    g2 = 0.5 * (v[:, None] - v[None]) ** 2
    up = np.triu(np.ones_like(dk, bool), 1)
    out = []
    for sel, d, bins in ((up & (dk == 0), dx, HBINS),
                         (up & (w[:, None] == w[None]) & (dx < 60), dk.astype(float), VBINS)):
        h, gam, npair = [], [], []
        for a, b in zip(bins[:-1], bins[1:]):
            s = sel & (d >= a) & (d < b)
            if s.sum() >= 10:
                h.append(d[s].mean()); gam.append(g2[s].mean()); npair.append(int(s.sum()))
        out.append((np.array(h), np.array(gam), np.array(npair)))
    return out


def model_gamma(m, h=0.0, k=0.0):
    """Semivariogram of model m at lateral lag h (m) and vertical lag k (layers)."""
    c = m["nugget"] * ((np.asarray(h) > 0) | (np.asarray(k) > 0))
    for s, hr, vr in m["structs"]:
        c = c + s * expo(np.sqrt((h / hr) ** 2 + (k / vr) ** 2), 1.0)
    return c


def fit_model(cells, v):
    """Fit the nested model to the experimental variograms of v (see above)."""
    (hh, gh, nh), (hv, gv, nv) = experimental(cells, v)
    var = float(v.var())
    nug = float(np.clip(2 * gv[0] - gv[1], 0, gv[0]))
    plateau = float(np.clip(np.mean(gv[(hv >= 6) & (hv <= 20)]), nug, var))
    a, b = plateau - nug, var - plateau            # both >= 0, so the covariance stays valid
    vgrid = np.arange(1, 31, 0.5)
    vr = float(vgrid[np.argmin([np.sum(nv * (gv - nug - a * expo(hv, r)) ** 2) for r in vgrid])])
    hgrid = np.arange(50, 3001, 25.0)
    best = (np.inf, 0, 0)
    for ra in hgrid:
        for rb in hgrid[hgrid >= ra]:
            e = np.sum(nh * (gh - nug - a * expo(hh, ra) - b * expo(hh, rb)) ** 2)
            if e < best[0]:
                best = (e, ra, rb)
    m = dict(nugget=nug, structs=[(a, float(best[1]), vr), (b, float(best[2]), np.inf)], var=var)
    return m, ((hh, gh, nh), (hv, gv, nv))


# ----------------------------------------------------------------------------- kriging

def cov(m, ax, ay, ak, bx, by, bk):
    """Covariance of model m between point sets a (t) and b (n): (t, n), nugget excluded."""
    dh = np.hypot(ax[:, None] - bx[None], ay[:, None] - by[None])
    dk = ak[:, None].astype(float) - bk[None]
    c = np.zeros_like(dh)
    for s, hr, vr in m["structs"]:
        c += s * np.exp(-3 * np.sqrt((dh / hr) ** 2 + (dk / vr) ** 2))
    return c


def simple_krige(m, data, resid, targ, want_sd=True):
    """Global simple kriging (zero mean) of resid from data (x, y, k) at targ (x, y, k).

    The nugget sits on the data diagonal only, so the estimate is smooth through the wells (the
    upscaled value is a noisy measure of the cell's value). Returns estimate and kriging SD."""
    C = cov(m, *data, *data) + np.eye(len(data[0])) * (m["nugget"] + 1e-6 * m["var"])
    L = np.linalg.cholesky(C)
    w_dual = np.linalg.solve(L.T, np.linalg.solve(L, resid))
    sill = sum(s for s, _, _ in m["structs"])
    est, sd = np.empty(len(targ[0])), np.empty(len(targ[0]))
    for a in range(0, len(targ[0]), CHUNK):
        sl = slice(a, a + CHUNK)
        c = cov(m, *(t[sl] for t in targ), *data)
        est[sl] = c @ w_dual
        if want_sd:
            v = np.linalg.solve(L, c.T)
            sd[sl] = np.sqrt(np.clip(sill - (v * v).sum(axis=0), 0, None))
    return est, sd


def vertical_trend(k, v, nz):
    """Layer means of v from the well cells, filled and smoothed with a running mean."""
    s, c = np.bincount(k, v, nz), np.bincount(k, minlength=nz)
    lay = np.arange(nz)
    have = c > 0
    mean = np.interp(lay, lay[have], s[have] / c[have])
    w = np.ones(2 * TREND_SMOOTH + 1)
    num = np.convolve(np.pad(mean * np.maximum(c, 1), TREND_SMOOTH, mode="edge"), w, "valid")
    den = np.convolve(np.pad(np.maximum(c, 1).astype(float), TREND_SMOOTH, mode="edge"), w, "valid")
    return num / den


# ----------------------------------------------------------------------------- property model

def swirr_fit():
    """SWIRR = a + b log10 K from the 15/9-19 A CPI, net-sand samples; also the p1-p99 range."""
    d = read_las(CPI_DIR / SWIRR_WELL)
    ok = (np.isfinite(d["SWIRR"]) & np.isfinite(d["KLOGH"]) & np.isfinite(d["PHIF"]) & np.isfinite(d["VSH"])
          & (d["PHIF"] >= NET_PHI) & (d["VSH"] <= NET_VSH) & (d["KLOGH"] > 0) & (d["SWIRR"] <= 1))
    lk = np.log10(np.clip(d["KLOGH"][ok], PERM_FLOOR, None))
    b, a = np.polyfit(lk, d["SWIRR"][ok], 1)
    lo, hi = np.percentile(d["SWIRR"][ok], [1, 99])
    return float(a), float(b), float(lo), min(float(hi), 1.0)


def fault_blocks(g):
    """FIPNUM: columns flood-filled without crossing a FAULTS face, numbered by size (1 = largest).

    The faults are the grid's own (the pillars the rebuilt grid keeps); on Volve they close into
    separate blocks, so no block is open to another except through a fault."""
    has = g.mask.any(axis=0)
    ny, nx = has.shape
    bx, by = np.zeros((ny, nx), bool), np.zeros((ny, nx), bool)   # faces to (j, i+1) and (j+1, i)
    for _, i1, i2, j1, j2, _, _, face in g.faults:
        for j in range(j1 - 1, j2):
            for i in range(i1 - 1, i2):
                if face == "X":
                    bx[j, i] = True
                elif face == "X-" and i > 0:
                    bx[j, i - 1] = True
                elif face == "Y":
                    by[j, i] = True
                elif face == "Y-" and j > 0:
                    by[j - 1, i] = True
    lab, sizes = np.full((ny, nx), -1), []
    for j0, i0 in zip(*np.nonzero(has)):
        if lab[j0, i0] >= 0:
            continue
        n, stack, size = len(sizes), [(j0, i0)], 0
        lab[j0, i0] = n
        while stack:
            j, i = stack.pop()
            size += 1
            for jj, ii, blocked in ((j, i + 1, i + 1 >= nx or bx[j, i]), (j, i - 1, i < 1 or bx[j, i - 1]),
                                    (j + 1, i, j + 1 >= ny or by[j, i]), (j - 1, i, j < 1 or by[j - 1, i])):
                if not blocked and has[jj, ii] and lab[jj, ii] < 0:
                    lab[jj, ii] = n
                    stack.append((jj, ii))
        sizes.append(size)
    rank = np.empty(len(sizes), int)
    rank[np.argsort(-np.array(sizes), kind="stable")] = np.arange(1, len(sizes) + 1)
    col = np.where(has, rank[np.maximum(lab, 0)], 0)
    return np.where(g.mask, col[None], 0).astype(int)


# What is kriged: name -> (cell field, clip range, cells used as data). Each is a vertical
# trend (layer means of the well cells) plus a simple-kriged residual with its own variogram.
VARS = {
    "poro":     ("phi",     (0.0, 0.35),  None),
    "ntg":      ("ntg",     (0.0, 1.0),   None),
    "vsh":      ("vsh",     (0.0, 1.0),   None),
    "poro_net": ("phi_net", (NET_PHI, 0.35), "net"),          # only cells with some net sand
    "lkvkh":    ("lkvkh",   (np.log10(KVKH_MIN), 0.0), None),
}
# log10 permeability: poro-perm transform of the kriged porosity + kriged residual
PERMS = {"logk": ("logk", "poro", "phi", None), "logk_net": ("logk_net", "poro_net", "phi_net", "net")}


def krige_properties(g, cells, hold_out=None):
    """All properties for every drawn cell of g, from the upscaled well cells.

    hold_out: a well name whose cells are left out (for cross-validation); only that well's cells
    are then estimated (no SD). Returns dict of (nz, ny, nx) arrays and the fitted models."""
    use = np.ones(len(cells["k"]), bool) if hold_out is None else cells["well"] != hold_out
    cx, cy, _, _ = cell_geometry(g)
    m = g.mask
    if hold_out is not None:
        m = np.zeros(g.shape, bool)
        m.flat[cells["flat_grid"][~use]] = True
    kk = np.nonzero(m)[0]
    targ = (cx[m], cy[m], kk)
    has_net = cells["ntg"] > 0
    out, fit = {}, {}

    def krige(name, v, sel, want_sd):
        c = {key: a[sel] for key, a in cells.items()}
        trend = vertical_trend(c["k"], v[sel], g.nz)
        r = v[sel] - trend[c["k"]]
        mod, ev = fit_model(c, r)
        est, sd = simple_krige(mod, (c["x"], c["y"], c["k"]), r, targ, want_sd=want_sd)
        fit[name] = dict(model=mod, ev=ev, trend=trend)
        return trend[kk] + est, sd, trend[kk]

    for name, (field, (lo, hi), data) in VARS.items():
        sel = use & (has_net if data == "net" else True)
        est, sd, tr = krige(name, cells[field], sel, want_sd=hold_out is None and name == "poro")
        out[name], out[name + "_trend"] = np.clip(est, lo, hi), tr
        if name == "poro":
            out["poro_sd"] = sd
    for name, (field, pname, pfield, data) in PERMS.items():
        sel = use & (has_net if data == "net" else True)
        b, a = np.polyfit(cells[pfield][sel], cells[field][sel], 1)
        resid = cells[field] - (a + b * np.nan_to_num(cells[pfield]))
        est, _, _ = krige(name, resid, sel, want_sd=False)
        out[name] = np.clip(a + b * out[pname] + est, np.log10(PERM_FLOOR), 4.0)
        out[name + "_trend"] = a + b * out[pname + "_trend"]          # transform of the porosity trend
        fit[name]["poroperm"] = (a, b)

    # hard data: cells with log data keep their own upscaled values
    flat = cells["flat_grid"][use]
    pos = np.full(np.prod(g.shape), -1)
    pos[np.flatnonzero(m)] = np.arange(m.sum())
    hit = pos[flat] >= 0
    for name, field in (("poro", "phi"), ("ntg", "ntg"), ("vsh", "vsh"), ("lkvkh", "lkvkh"), ("logk", "logk"),
                        ("poro_net", "phi_net"), ("logk_net", "logk_net")):
        v = cells[field][use][hit]
        ok = np.isfinite(v)
        out[name][pos[flat[hit]][ok]] = v[ok]
    if hold_out is None:
        out["poro_sd"][pos[flat[hit]]] = 0.0
    # derived: vertical permeability, and irreducible water saturation from the SWIRR-K fit
    out["logkz"] = out["logk"] + out["lkvkh"]
    a, b, lo, hi = swirr_fit()
    out["swl"] = np.clip(a + b * out["logk"], lo, hi)

    grid = {}
    for name, v in out.items():
        a = np.zeros(g.shape)
        a[m] = v
        grid[name] = a
    return grid, fit


def cross_validate(g, cells):
    """Leave one well out: estimate each well's cells from the other wells.

    Returns per-well porosity rows and, per property, the held-out RMSE of the kriged estimate
    and of the vertical trend alone."""
    rows, acc = [], defaultdict(lambda: defaultdict(list))
    rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))  # noqa: E731
    checks = {"poro": "phi", "ntg": "ntg", "vsh": "vsh", "logk": "logk", "lkvkh": "lkvkh", "poro_net": "phi_net",
              "logk_net": "logk_net"}
    for w in np.unique(cells["well"]):
        out, _ = krige_properties(g, cells, hold_out=w)
        s = cells["well"] == w
        f = cells["flat_grid"][s]
        for name, field in checks.items():
            obs = cells[field][s]
            ok = np.isfinite(obs)
            acc[name]["obs"].append(obs[ok])
            acc[name]["kriged"].append(out[name].flat[f][ok])
            if name + "_trend" in out:
                acc[name]["trend"].append(out[name + "_trend"].flat[f][ok])
        obs, est = cells["phi"][s], out["poro"].flat[f]
        rows.append(dict(well=w, n=int(s.sum()), obs=float(obs.mean()), kriged=float(est.mean()),
                         rmse_kriged=rmse(est, obs), rmse_trend=rmse(out["poro_trend"].flat[f], obs)))
    summary = {}
    for name, d in acc.items():
        obs = np.concatenate(d["obs"])
        summary[name] = {key: rmse(np.concatenate(d[key]), obs) for key in ("kriged", "trend") if d[key]}
        summary[name]["n"] = int(obs.size)
        summary[name]["spread"] = float(obs.std())       # error of guessing the mean everywhere
    return rows, summary


def write_prop(path, kw, values, note):
    with open(path, "w") as fh:
        fh.write(f"-- {note}\n-- for GRID_hugin2014_pillars.grdecl, written by src/property_model.py\n{kw}\n")
        np.savetxt(fh, values.reshape(-1, 10), fmt="%.5g")
        fh.write("/\n")


def fig_qc(g, cells, fit, out, rows, pairs, wells, path):
    """Variograms, poro-perm transform, cross-validation and maps of the result."""
    blue, orange, accent = "#338ced", "#f47230", vg.INK
    fig, axs = plt.subplots(2, 3, figsize=(15, 9.2))
    for ax, (name, ev, m, unit) in zip(axs[0, :2], (("Porosity residual", fit["poro"]["ev"], fit["poro"]["model"], "v/v"),
                                                     ("log10 K residual", fit["logk"]["ev"], fit["logk"]["model"], "log10 mD"))):
        (hh, gh, nh), (hv, gv, nv) = ev
        hx = np.linspace(0, 3000, 200)
        ax.plot(hh, gh / m["var"], "o", color=blue, ms=5, label="lateral, same layer (data)")
        ax.plot(hx, model_gamma(m, h=hx) / m["var"], color=blue, lw=2, label="lateral (model)")
        ax2 = ax.twiny()
        kx = np.linspace(0, 25, 200)
        ax2.plot(hv, gv / m["var"], "s", color=orange, ms=4, label="vertical, along a well (data)")
        ax2.plot(kx, model_gamma(m, k=kx) / m["var"], color=orange, lw=2, label="vertical (model)")
        ax.set_xlabel("Lateral lag (m)", color=blue)
        ax2.set_xlabel("Vertical lag (layers, ~1 m)", color=orange)
        ax.set_ylabel("Semivariance / variance")
        ax.set_ylim(0, 1.5)
        a, b = m["structs"]
        ax.set_title(f"Variogram: {name}", fontsize=10, loc="left", pad=30)
        ax.text(0.02, 0.97, f"nugget {m['nugget'] / m['var']:.2f}\n"
                f"stratigraphic {a[0] / m['var']:.2f}: {a[1]:.0f} m laterally, {a[2]:.1f} layers vertically\n"
                f"zonal (well to well) {b[0] / m['var']:.2f}: {b[1]:.0f} m",
                transform=ax.transAxes, va="top", fontsize=7.5, color=vg.INK2)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, frameon=False, loc="lower right")
        ax.grid(color=vg.GRIDLINE, lw=0.6)

    ax = axs[0, 2]
    a, b = fit["logk"]["poroperm"]
    ax.scatter(cells["phi"], cells["logk"], s=6, color=blue, alpha=0.5, lw=0, label="upscaled cells")
    xs = np.linspace(0, 0.32, 10)
    ax.plot(xs, a + b * xs, color=accent, lw=2, label=f"log10 K = {a:.2f} + {b:.1f} phi")
    ax.set_xlabel("Porosity PHIF (v/v)")
    ax.set_ylabel("log10 KLOGH (mD)")
    ax.set_title("Poro-perm transform (K = transform + kriged residual)", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(color=vg.GRIDLINE, lw=0.6)

    ax = axs[1, 0]
    names = [r["well"] for r in rows]
    y = np.arange(len(rows))
    for off, key, col, lab in ((-0.18, "rmse_kriged", blue, "kriged from the other wells"),
                               (0.18, "rmse_trend", "#9dc8f7", "vertical trend only")):
        ax.barh(y + off, [r[key] for r in rows], height=0.34, color=col, label=lab)
    ax.set_yticks(y, [f"{n} ({r['n']})" for n, r in zip(names, rows)], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Porosity RMSE at the held-out well's cells (v/v)")
    ax.legend(fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              handlelength=1.2, columnspacing=1.0)
    ax.set_title("Leave-one-well-out check (cells in brackets)", fontsize=10, loc="left", pad=22)
    ax.grid(axis="x", color=vg.GRIDLINE, lw=0.6)

    # one layer in map view: the layer with the most well cells
    kl = int(np.bincount(cells["k"], minlength=g.nz).argmax())
    ax = axs[1, 1]
    has = g.mask[kl]
    pc = vg.draw_cells(ax, g, out["poro"][kl], np.full(has.shape, kl), has, cmap=vg.CMAP_PORO, clim=vg.PORO_RANGE)
    vg.style_map(ax, g)
    vg.draw_wells(ax, wells, labels=False)
    s = cells["k"] == kl
    ax.scatter(cells["x"][s], cells["y"][s], c=cells["phi"][s], cmap=vg.CMAP_PORO, vmin=vg.PORO_RANGE[0],
               vmax=vg.PORO_RANGE[1], s=22, edgecolors="white", linewidths=1, zorder=8)
    ax.set_title(f"Kriged porosity, layer K {kl + 1}; dots: upscaled log cells", fontsize=10, loc="left")
    vg.add_colorbar(fig, pc, ax, "Porosity (v/v)")

    # porosity by layer: wells, trend, kriged field and the 2013 model
    ax = axs[1, 2]
    m = g.mask
    kk = np.nonzero(m)[0]
    lay = np.arange(g.nz)
    mean_of = lambda a: np.bincount(kk, a[m], g.nz) / np.maximum(np.bincount(kk, minlength=g.nz), 1)  # noqa: E731
    ax.scatter(cells["phi"], cells["k"] + 1, s=5, color="#9dc8f7", lw=0, label="upscaled log cells")
    ax.plot(fit["poro"]["trend"], lay + 1, color=blue, lw=2.2, label="vertical trend (wells)")
    ax.plot(mean_of(out["poro"]), lay + 1, color=accent, lw=1.4, ls="--", label="kriged grid, layer mean")
    ax.invert_yaxis()
    ax.set_xlim(0, 0.32)
    ax.set_xlabel("Porosity (v/v)")
    ax.set_ylabel("Layer K (1 = Hugin top)")
    ax.set_title("Porosity by layer", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    ax.grid(color=vg.GRIDLINE, lw=0.6)
    fig.suptitle("Volve Hugin Fm: porosity and permeability kriged from 11 wells' CPI logs "
                 "on the rebuilt grid", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path}")


CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#a39e96"]


def fig_maps(g, out, cells, wells, path):
    """Every property on one layer (the one with the most well cells), plus FIPNUM."""
    from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
    kl = int(np.bincount(cells["k"], minlength=g.nz).argmax())
    has = g.mask[kl]
    kmap = np.full(has.shape, kl)
    panels = [("PORO", out["poro"][kl], vg.CMAP_PORO, dict(clim=vg.PORO_RANGE)),
              ("PERMX = PERMY (mD)", 10 ** out["logk"][kl], vg.CMAP_PERM, dict(norm=LogNorm(0.01, 1e4))),
              ("PERMZ (mD)", 10 ** out["logkz"][kl], vg.CMAP_PERM, dict(norm=LogNorm(0.01, 1e4))),
              ("NTG", out["ntg"][kl], vg.CMAP_PORO, dict(clim=(0, 1))),
              ("VSH", out["vsh"][kl], vg.CMAP_PERM, dict(clim=(0, 0.5))),
              ("SWL", out["swl"][kl], vg.CMAP_PORO, dict(clim=(0.05, 0.5))),
              ("Porosity kriging SD", out["poro_sd"][kl], vg.CMAP_PERM, dict(clim=(0, 0.06))),
              ("FIPNUM (fault blocks)", out["fipnum"][kl], ListedColormap(CAT), dict(norm=BoundaryNorm(np.arange(0.5, 10), 9)))]
    fig, axs = plt.subplots(2, 4, figsize=(20, 9.6))
    for ax, (title, v, cmap, kw) in zip(axs.ravel(), panels):
        from matplotlib.collections import PolyCollection
        ok = has & np.isfinite(v)
        pc = PolyCollection(vg.face_xy(g, kmap)[ok], array=v[ok], cmap=cmap, edgecolors="face", linewidths=0.3,
                            rasterized=True, norm=kw.get("norm"))
        if "clim" in kw:
            pc.set_clim(*kw["clim"])
        ax.add_collection(pc)
        vg.style_map(ax, g)
        vg.draw_wells(ax, wells, labels=False)
        ax.set_title(title, fontsize=11, loc="left")
        cb = fig.colorbar(pc, ax=ax, shrink=0.75, pad=0.02)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7)
        if title.startswith("FIPNUM"):
            cb.set_ticks(range(1, 10))
            for n in range(1, 10):
                jj, ii = np.nonzero(has & (v == n))
                if jj.size:
                    c = vg.face_xy(g, kmap)[jj, ii].mean(axis=(0, 1))
                    ax.annotate(str(n), c, ha="center", va="center", fontsize=9, fontweight="bold",
                                color=vg.INK, path_effects=vg.HALO, zorder=9)
    fig.suptitle(f"Rebuilt Volve grid, layer K {kl + 1}: properties kriged from 11 wells' CPI logs", x=0.01,
                 ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  wrote {path}")


LABELS = {"poro": "porosity", "ntg": "NTG", "vsh": "VSH", "poro_net": "net porosity",
          "lkvkh": "log10 kv/kh", "logk": "log10 K", "logk_net": "log10 net K"}


def main():
    g = vg.load_model()
    g.mask = g.actnum & (g.props["PORO"] > 0)
    hors = oh.load_horizons()
    print("Rebuilding the grid on the 2014 horizons ...")
    znew = pg.rebuild(g, hors)[0]
    g2 = copy.copy(g)
    g2.zcorn, g2._xyz = znew, None

    print("Reading CPI logs and placing them in the grid ...")
    s = well_samples()
    cells, cell = upscale(g2, s)
    cells["flat_grid"] = np.ravel_multi_index((cells["k"], cells["j"], cells["i"]), g.shape)
    for w in sorted(set(s["well"]) - set(cells["well"])):
        print(f"  {w}: no samples inside the drawn grid")
    print(f"  {len(cells['k']):,} cells from {int((cell >= 0).sum()):,} of {len(cell):,} samples, "
          f"{len(set(cells['well']))} wells; {int((cells['ntg'] > 0).sum()):,} cells hold net sand")

    print("Kriging ...")
    out, fit = krige_properties(g2, cells)
    for name, f in fit.items():
        m = f["model"]
        (a, ra, va), (b, rb, _) = m["structs"]
        extra = f"; transform {f['poroperm'][0]:.2f} + {f['poroperm'][1]:.2f} phi" if "poroperm" in f else ""
        print(f"  {LABELS[name]:13s} var {m['var']:.4f}: nugget {m['nugget'] / m['var']:.2f}, "
              f"strat {a / m['var']:.2f} ({ra:.0f} m x {va:.1f} lay), zonal {b / m['var']:.2f} ({rb:.0f} m){extra}")
    m = g.mask
    means = {}
    print(f"  {'drawn cells':16s} {'mean':>8s}")
    for name, lab, f in (("poro", "porosity", float), ("ntg", "NTG", float), ("vsh", "VSH", float),
                         ("poro_net", "net porosity", float), ("logk", "K geo-mean mD", lambda v: 10 ** v),
                         ("logkz", "Kz geo-mean mD", lambda v: 10 ** v), ("lkvkh", "kv/kh geo-mean", lambda v: 10 ** v),
                         ("swl", "SWL", float)):
        means[name] = f(out[name][m].mean())
        print(f"  {lab:16s} {means[name]:8.3f}")
    a, b, lo, hi = swirr_fit()
    print(f"  SWL = {a:.3f} + {b:.3f} log10 K (15/9-19 A SWIRR, net samples), clipped {lo:.3f}-{hi:.3f}")
    fip = fault_blocks(g2)
    sizes = np.bincount(fip[m])[1:]
    print(f"  FIPNUM: {len(sizes)} fault blocks, cells per block {sizes.tolist()}")
    thick = g2.thickness()
    actnum = m & (thick > 0.01)
    print(f"  ACTNUM: {int(actnum.sum()):,} cells ({int((m & ~actnum).sum())} pinched to zero thickness)")

    print("Leave-one-well-out cross-validation ...")
    rows, cv = cross_validate(g2, cells)
    print(f"  {'held-out RMSE':13s} {'kriged':>7s} {'trend':>7s} cells")
    for name, d in cv.items():
        print(f"  {LABELS[name]:13s} {d['kriged']:7.3f} {d.get('trend', np.nan):7.3f} {d['n']}")
    print(f"  {'well':8s} {'cells':>5s} {'obs':>6s} {'kriged':>6s}  porosity RMSE: {'kriged':>6s} {'trend':>6s}")
    for r in rows:
        print(f"  {r['well']:8s} {r['n']:5d} {r['obs']:6.3f} {r['kriged']:6.3f}                 "
              f"{r['rmse_kriged']:6.3f} {r['rmse_trend']:6.3f}")

    z = lambda a: np.where(m, a, 0.0)  # noqa: E731
    files = [
        ("PORO_KRIGED.grdecl", "PORO", z(out["poro"]), "Effective porosity PHIF (gross), kriged; use without NTG"),
        ("PERMX_KRIGED.grdecl", "PERMX", z(10 ** out["logk"]), "Horizontal permeability (mD), cell arithmetic mean of KLOGH; also PERMY"),
        ("PERMZ_KRIGED.grdecl", "PERMZ", z(10 ** out["logkz"]), "Vertical permeability (mD) = PERMX x kv/kh, kv/kh = harmonic / arithmetic KLOGH per cell"),
        ("PERMY_KRIGED.grdecl", "PERMY", z(10 ** out["logk"]), "PERMY = PERMX"),
        ("SWL_KRIGED.grdecl", "SWL", z(out["swl"]), f"SWL = {a:.3f} + {b:.3f} log10 PERMX: SWIRR vs KLOGH in the 15/9-19 A CPI, net samples"),
        ("FIPNUM_FAULTBLOCKS.grdecl", "FIPNUM", fip, "Fault blocks of the rebuilt grid (closed by its FAULTS faces), 1 = largest"),
        ("ACTNUM_REBUILT.grdecl", "ACTNUM", actnum.astype(int), "Drawn cells of the rebuilt grid with thickness > 0.01 m"),
        ("NTG_KRIGED.grdecl", "NTG", z(out["ntg"]), f"Net-to-gross, net = PHIF >= {NET_PHI} and VSH <= {NET_VSH}; "
         "use with PORO_NET_KRIGED and PERMX_NET_KRIGED, not with PORO_KRIGED"),
        ("PORO_NET_KRIGED.grdecl", "PORO", z(out["poro_net"]), "Net porosity (PHIF over net samples), for use with NTG_KRIGED"),
        ("PERMX_NET_KRIGED.grdecl", "PERMX", z(10 ** out["logk_net"]), "Net horizontal permeability (mD), for use with NTG_KRIGED"),
        ("VSH_KRIGED.grdecl", "VSH", z(out["vsh"]), "Shale volume VSH, kriged (not an Eclipse keyword; for maps and QC)"),
    ]
    for fname, kw, v, note in files:
        write_prop(OUT / fname, kw, v, note)
    print(f"  wrote {', '.join(f for f, *_ in files)}")
    np.savez_compressed(OUT / "kriged_properties.npz", **out, fipnum=fip, actnum=actnum, well_cells=cells["flat_grid"],
                        well_names=cells["well"], cell_phi=cells["phi"], cell_logk=cells["logk"])
    summary = dict(
        ncells=int(len(cells["k"])), nwells=len(set(cells["well"])),
        skipped=sorted(set(s["well"]) - set(cells["well"])), net_cutoff=[NET_PHI, NET_VSH],
        variograms={n: dict(var=f["model"]["var"], nugget=f["model"]["nugget"],
                            structs=[[a, h, None if not np.isfinite(v) else v] for a, h, v in f["model"]["structs"]])
                    for n, f in fit.items()},
        poroperm=list(fit["logk"]["poroperm"]), swl=[a, b, lo, hi], means=means, cvsum=cv,
        fipnum=sizes.tolist(),
        cv=[{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    (OUT / "property_model_summary.json").write_text(json.dumps(summary, indent=1))
    fig_qc(g2, cells, fit, out, rows, None, vg.load_wells(), OUT / "property_model_qc.png")
    fig_maps(g2, dict(out, fipnum=fip), cells, vg.load_wells(), OUT / "property_maps.png")


if __name__ == "__main__":
    main()
