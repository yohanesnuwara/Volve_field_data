"""Build a resim case (../reservoir-simulator) for Volve: the rebuilt grid and its log-derived
properties, coarsened, plus wells, production history, PVT, SCAL and initial conditions from raw data.

Run with the simulator's environment (it needs pandas and scipy, which this repo does not have):

    uv run --project ../reservoir-simulator python src/build_resim_case.py
    uv run --project ../reservoir-simulator python ../reservoir-simulator/run.py simulate output_data/simulation/resim_volve/config.yaml

Inputs (nothing is taken from the 2013 Eclipse model's properties or tables)
    grid        output_data/benchmark/GRID_hugin2014_pillars.grdecl (pillar_grid.py) and its FAULTS
    properties  output_data/benchmark/kriged_properties.npz (property_model.py): PORO, PERMX, PERMZ,
                SWL, FIPNUM, ACTNUM, all from the CPI logs
    history     input_data/Volve production data.xlsx, sheet 'Daily Production Data'
    wells       input_data/Volve_All_Wells_Trajectory.csv, input_data/dynamic/Well_perforations_Volve.dat
    PVT         15/9-19 A DST 2A single-phase sample (Oilphase report STAT550B, 1998, scanned): Pb 235.5 bar at
                110 C, flash GOR 111.8 Sm3/Sm3, Bo(Pb) 1.388, stock-tank oil 900.5 kg/m3, gas gravity 0.856,
                co 1.5e-4 1/bar (CME, 235-452 bar); oil viscosity from 15/9-F-4 MDT sample (ResLab report
                70-00286, 2008): 0.606 cP at its Pb, viscosibility from its undersaturated points
    SCAL        input_data/dynamic/relperm_15_9-19S.csv (3 unsteady-state water-oil tests, 15/9-19 S core)
    pressure    initial: Volve PUD (2005) p21, 340 bar at 3060 m TVDSS (case_inputs.yaml initial_pressure); the
                15/9-F-4 MDT (input_data/dynamic/f4_mdt_2008.csv, 27 Feb 2008, ~13 bar depleted) is a QC only
    contact     15/9-19 A CPI water saturation (1997, before production): transition 3100-3125 m TVDSS

Coarsening: 2 x 2 columns, the 63 layers grouped into NGROUP zones by an optimal split of the layer
mean porosity and log permeability. Porosity bulk-volume weighted, PERMX arithmetic, PERMZ harmonic down
each column then arithmetic; NTG carries the share of the coarse cell that is in the model (edges, pinch-outs).

Writes output_data/simulation/resim_volve/: config.yaml, history.csv, grid files, faults.csv, regions.txt, pvt_oil.csv,
pvt_gas.csv, build_summary.json, build_qc.png.
"""
from __future__ import annotations

import calendar
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import property_model as pm  # noqa: E402
import common as vg  # noqa: E402  (paths and plot helpers; was visualize_grdecl)
from common import CornerPointGrid  # noqa: E402

RESIM = vg.ROOT.parent / "reservoir-simulator"
sys.path.insert(0, str(RESIM))
from resim import pvt as rp  # noqa: E402

CASE = vg.SIM_DIR / "resim_volve"
CAT = ["#257de0", "#f47230", "#008a17"]       # categorical colours for the SCAL cores (fixed order)
DYN = vg.ROOT / "input_data" / "dynamic"
PROD_XLSX = vg.ROOT / "input_data" / "Volve production data.xlsx"
NGROUP = 10
CX, CY = 3, 3

# production wellbore -> trajectory and perforation names
WELLS = {
    "F-1 C": dict(path="F-1 C", perf=None, type="producer"),
    "F-11": dict(path="F-11 B", perf="NO 15/9-F-11 B", type="producer"),
    "F-12": dict(path="F-12", perf="NO 15/9-F-12", type="producer"),
    "F-14": dict(path="F-14", perf="NO 15/9-F-14", type="producer"),
    "F-15 D": dict(path="F-15 D", perf=None, type="producer"),
    "F-4": dict(path="F-4", perf="NO 15/9-F-4", type="injector"),
    "F-5": dict(path="F-5", perf="NO 15/9-F-5", type="injector"),
    "F-5 P": dict(path="F-5", perf="NO 15/9-F-5", type="producer"),   # F-5 produced from April 2016
}
RW = 0.108          # m, 8.5" hole

# fluid data (see the module docstring for the reports)
PB, RSI, BOB, T_RES = 235.5, 111.8, 1.388, 110.0
RHO_O, GAS_GRAVITY, RHO_W = 900.5, 0.856, 1025.0
CO = 1.5e-4
F4_PB, F4_MU = 213.1, [(1.0, 1.987), (34.0, 1.033), (75.0, 0.869), (140.0, 0.711), (175.8, 0.652), (213.1, 0.606)]
CMU = np.log(0.709 / 0.606) / (332.8 - 213.1)
SALINITY = 3.5      # wt% NaCl, assumed (no water analysis read)
OWC = 3120.0        # m TVDSS, free water level from 15/9-19 A
ROCK_C = 5.0e-5     # 1/bar, assumed
GOR_FIELD = 0.028316846592 / 0.158987294928      # scf/STB -> Sm3/Sm3


# ----------------------------------------------------------------------------- grid

def split_layers(prof, w, n):
    """Optimal split of nz layers into n contiguous groups: least weighted within-group variance of prof."""
    nz = len(prof)
    cost = np.full((nz + 1, nz + 1), np.inf)
    for a in range(nz):
        for b in range(a + 1, nz + 1):
            ww = w[a:b, None]
            m = (ww * prof[a:b]).sum(0) / max(ww.sum(), 1e-12)
            cost[a, b] = float((ww * (prof[a:b] - m) ** 2).sum())
    best = np.full((n + 1, nz + 1), np.inf)
    arg = np.zeros((n + 1, nz + 1), int)
    best[0, 0] = 0.0
    for g in range(1, n + 1):
        for b in range(g, nz + 1):
            c = best[g - 1, g - 1:b] + cost[g - 1:b, b]
            arg[g, b] = g - 1 + int(np.argmin(c))
            best[g, b] = c.min()
    edges, b = [nz], nz
    for g in range(n, 0, -1):
        b = arg[g, b]
        edges.append(b)
    edges = edges[::-1]
    group = np.zeros(nz, int)
    for g in range(n):
        group[edges[g]:edges[g + 1]] = g
    return group, edges


def coarsen(g, d):
    nz, ny, nx = g.shape
    act = d["actnum"] > 0
    h = np.where(act, g.thickness(), 0.0)
    hgeo = np.clip(g.thickness(), 0, None)
    poro, kx, kz = d["poro"], 10 ** d["logk"], 10 ** d["logkz"]
    w = h                                                     # bulk volume weight (equal column areas)
    lay_w = (w * poro).sum(axis=(1, 2))
    with np.errstate(invalid="ignore"):
        prof = np.stack([(w * poro).sum((1, 2)) / w.sum((1, 2)), (w * d["logk"]).sum((1, 2)) / w.sum((1, 2))], 1)
    prof = np.nan_to_num((prof - np.nanmean(prof, 0)) / np.nanstd(prof, 0))
    group, edges = split_layers(prof, lay_w, NGROUP)

    # Back-transform bias: 10^(kriged log10 K) is a median, and between wells it misses the high-permeability
    # streaks the logs carry (their arithmetic mean is ~20x the kriged field's). In each layer group, scale the
    # cells without log data so the group's mean K equals the arithmetic mean of its log-data cells.
    well = np.zeros(act.shape, bool)
    kw = np.zeros(act.shape)
    kk, jj, ii = np.unravel_index(d["well_cells"], act.shape)
    well[kk, jj, ii] = True
    kw[kk, jj, ii] = 10 ** d["cell_logk"]
    kfac = np.ones(NGROUP)
    for G in range(NGROUP):
        inG = (group == G)[:, None, None] & act
        wd, nd = inG & well, inG & ~well
        if wd.sum() >= 10 and nd.any():
            target = kw[wd].mean()
            kfac[G] = max((target * inG.sum() - kx[wd].sum()) / kx[nd].sum(), 1.0)
    fac = np.where(well, 1.0, kfac[group][:, None, None])
    kx, kz = kx * fac, kz * fac

    NX, NY, NZ = nx // CX, ny // CY, NGROUP
    incol = act.any(axis=0)                                   # fine columns in the model
    top_f = g.top_depth()[0]

    def blocks(a):                                            # (ny, nx) -> (NY, NX, CY*CX)
        return a[:NY * CY, :NX * CX].reshape(NY, CY, NX, CX).transpose(0, 2, 1, 3).reshape(NY, NX, CY * CX)

    def blocks3(a):                                           # (nz, ny, nx) -> (NZ, NY, NX): sum over members
        out = []
        for G in range(NZ):
            sel = a[group == G]                               # (l, ny, nx)
            b = sel[:, :NY * CY, :NX * CX].reshape(len(sel), NY, CY, NX, CX)
            out.append(b.transpose(1, 3, 0, 2, 4).reshape(NY, NX, -1).sum(-1))
        return np.stack(out)

    inb = blocks(incol)                                       # (NY, NX, 4)
    ncol = inb.sum(-1)
    top = np.where(ncol > 0, (blocks(top_f) * inb).sum(-1) / np.maximum(ncol, 1), np.nan)
    # column-group thickness (geometry) per fine column, averaged over the coarse cell's model columns
    Hf = np.stack([np.where(incol, hgeo[group == G].sum(0), 0.0) for G in range(NZ)])   # (NZ, ny, nx)
    H = np.stack([(blocks(Hf[G]) * inb).sum(-1) / np.maximum(ncol, 1) for G in range(NZ)])  # (NZ, NY, NX)
    W = blocks3(w)
    WP = blocks3(w * poro)
    WK = blocks3(w * kx)
    with np.errstate(invalid="ignore", divide="ignore"):
        phi = WP / W
        kxc = WK / W
        # PERMZ: harmonic down each fine column within the group, then thickness-weighted over the columns
        hz = np.stack([np.where(act[group == G], h[group == G] / kz[group == G], 0).sum(0) for G in range(NZ)])
        hc = np.stack([h[group == G].sum(0) for G in range(NZ)])
        kzcol = np.where(hz > 0, hc / hz, 0.0)
        kzc = np.stack([(blocks(hc[G] * kzcol[G])).sum(-1) for G in range(NZ)]) / W
        ntg = np.clip(W / (CX * CY * H), 0, 1)
    swl = d["swl"]
    WS = blocks3(w * poro * swl)
    with np.errstate(invalid="ignore", divide="ignore"):
        swlc = WS / WP
    active = (W > 0) & (H > 0.2) & (ntg > 0.02) & (phi > 0.01)
    # FIPNUM per coarse column: the most common fault block of its model columns
    fipcol = np.zeros((ny, nx), int)
    f3 = d["fipnum"]
    for j, i in zip(*np.nonzero(incol)):
        v = f3[:, j, i][f3[:, j, i] > 0]
        fipcol[j, i] = np.bincount(v).argmax() if v.size else 0
    fb = blocks(fipcol)
    fipc = np.zeros((NY, NX), int)
    for J in range(NY):
        for I in range(NX):
            v = fb[J, I][fb[J, I] > 0]
            fipc[J, I] = np.bincount(v).argmax() if v.size else 0
    return dict(kfac=kfac, group=group, edges=edges, NX=NX, NY=NY, NZ=NZ, top=top, H=H, phi=phi, kx=kxc, kz=kzc,
                ntg=ntg, swl=swlc, active=active, fip=fipc, ncol=ncol)


def axis_spacing(g, act):
    """Mean pillar spacing along i and along j over the model columns, and the grid's i and j unit vectors."""
    X, Y, _ = g.corners(world=True)
    x = X[0, 0, :, 0, :, 0]
    y = Y[0, 0, :, 0, :, 0]                                    # (ny, nx): corner (j, i) of each cell
    xi = X[0, 0, :, 0, :, 1]
    yi = Y[0, 0, :, 0, :, 1]
    xj = X[0, 0, :, 1, :, 0]
    yj = Y[0, 0, :, 1, :, 0]
    incol = act.any(axis=0)
    di = np.where(incol, np.hypot(xi - x, yi - y), np.nan)
    dj = np.where(incol, np.hypot(xj - x, yj - y), np.nan)
    dx = np.nan_to_num(np.nanmean(di, axis=0), nan=np.nanmean(di))
    dy = np.nan_to_num(np.nanmean(dj, axis=1), nan=np.nanmean(dj))
    ui = np.array([np.nanmean(np.where(incol, xi - x, np.nan)), np.nanmean(np.where(incol, yi - y, np.nan))])
    uj = np.array([np.nanmean(np.where(incol, xj - x, np.nan)), np.nanmean(np.where(incol, yj - y, np.nan))])
    return dx, dy, ui / np.linalg.norm(ui), uj / np.linalg.norm(uj)


def fault_faces(g, c):
    """Coarse fault faces: the grid's FAULTS faces moved to the nearest coarse boundary, plus every face between
    two different fault blocks. Throw = top of the i+1 / j+1 column minus top of the other."""
    NX, NY, act2 = c["NX"], c["NY"], c["active"].any(axis=0)
    faces = {}
    for name, i1, i2, j1, j2, _, _, face in g.faults:
        for j in range(j1 - 1, j2):
            for i in range(i1 - 1, i2):
                if face in ("X", "X-"):
                    ib = i if face == "X" else i - 1               # fine face between ib and ib + 1
                    I, J = (ib + 1) // CX - 1, j // CY
                    if 0 <= I < NX - 1 and J < NY:
                        faces.setdefault((I, J, "x"), name)
                elif face in ("Y", "Y-"):
                    jb = j if face == "Y" else j - 1
                    I, J = i // CX, (jb + 1) // CY - 1
                    if 0 <= J < NY - 1 and I < NX:
                        faces.setdefault((I, J, "y"), name)
    fip = c["fip"]
    for J in range(NY):
        for I in range(NX):
            if I + 1 < NX and fip[J, I] and fip[J, I + 1] and fip[J, I] != fip[J, I + 1]:
                faces.setdefault((I, J, "x"), "B%d-%d" % tuple(sorted((fip[J, I], fip[J, I + 1]))))
            if J + 1 < NY and fip[J, I] and fip[J + 1, I] and fip[J, I] != fip[J + 1, I]:
                faces.setdefault((I, J, "y"), "B%d-%d" % tuple(sorted((fip[J, I], fip[J + 1, I]))))
    rows = []
    for (I, J, d), name in sorted(faces.items()):
        I2, J2 = (I + 1, J) if d == "x" else (I, J + 1)
        if not (act2[J, I] and act2[J2, I2]):
            continue
        t = float(c["top"][J2, I2] - c["top"][J, I])
        rows.append((re.sub(r"\W", "_", name), I + 1, J + 1, d, round(t, 2)))
    return rows


# ----------------------------------------------------------------------------- wells

def read_perforations():
    """{well: [(top MD, base MD, date)]} from Well_perforations_Volve.dat (fixed-width text)."""
    out = defaultdict(list)
    lines = (DYN / "Well_perforations_Volve.dat").read_text(errors="replace").splitlines()
    head = lines[0]
    cols = [m.start() for m in re.finditer(r"\S+(?: \S+)*", head)]
    names = [head[a:b].strip() for a, b in zip(cols, cols[1:] + [None])]
    for ln in lines[1:]:
        if not ln.strip():
            continue
        r = {n: ln[a:b].strip() if a < len(ln) else "" for n, a, b in zip(names, cols, cols[1:] + [None])}
        top = float(r["Top MD"])
        base = float(r["Base MD"]) if r["Base MD"] else top + 10.0
        out[r["Well name"]].append((top, base, r["Perf date"]))
    return out


def locator(g, act):
    """Function (e, n, z) -> fine (k, j, i) of the active cell holding the point, or None."""
    cx, cy, zt, zb = pm.cell_geometry(g)
    kk, jj, ii = np.nonzero(act)
    px, py, pt, pb = cx[act], cy[act], zt[act], zb[act]
    B = 100.0
    buckets = defaultdict(list)
    for idx, key in enumerate(zip(np.floor(px / B).astype(int), np.floor(py / B).astype(int))):
        buckets[key].append(idx)
    buckets = {k: np.array(v) for k, v in buckets.items()}

    def find(e, n, z):
        ex, ny_ = int(np.floor(e / B)), int(np.floor(n / B))
        cand = [buckets[(ex + a, ny_ + b)] for a in (-1, 0, 1) for b in (-1, 0, 1) if (ex + a, ny_ + b) in buckets]
        if not cand:
            return None
        cc = np.concatenate(cand)
        cc = cc[(pt[cc] <= z) & (z < pb[cc])]
        if cc.size == 0:
            return None
        dd = np.hypot(px[cc] - e, py[cc] - n)
        if dd.min() > 45.0:
            return None
        q = cc[np.argmin(dd)]
        return kk[q], jj[q], ii[q]
    return find


def completions(g, c, act, ui, uj):
    paths, perfs = vg.trajectories(), read_perforations()
    find = locator(g, act)
    out, notes = {}, {}
    for w, spec in WELLS.items():
        tmd, te, tn, tz = paths[spec["path"]]
        if spec["perf"]:
            iv = [(a, b) for a, b, _ in perfs[spec["perf"]]]
            notes[w] = "perforations %s" % ", ".join("%.0f-%.0f" % ab for ab in sorted(iv))
        else:
            iv = [(tmd[0], tmd[-1])]
            notes[w] = "no perforation record: open over its whole reservoir section"
        cells = defaultdict(lambda: np.zeros(4))                # length, |di|, |dj|, |dz|
        step = 0.5
        for a, b in iv:
            md = np.arange(a, min(b, tmd[-1]), step)
            if md.size < 2:
                continue
            e, n, z = (np.interp(md, tmd, v) for v in (te, tn, tz))
            de, dn, dz = np.gradient(e), np.gradient(n), np.gradient(z)
            for t in range(md.size):
                f = find(e[t], n[t], z[t])
                if f is None:
                    continue
                k, j, i = f
                K, J, I = c["group"][k], j // CY, i // CX
                if J >= c["NY"] or I >= c["NX"] or not c["active"][K, J, I]:
                    continue
                v = np.array([de[t], dn[t]])
                cells[(I, J, K)] += [step, abs(v @ ui), abs(v @ uj), abs(dz[t])]
        comp = []
        for (I, J, K), (ln, a, b, zz) in sorted(cells.items(), key=lambda kv: (kv[0][2], kv[0][1], kv[0][0])):
            if ln < 1.0:
                continue
            comp.append({"i": I + 1, "j": J + 1, "k": K + 1, "dir": "xyz"[int(np.argmax([a, b, zz]))],
                         "length": round(float(ln), 1)})
        out[w] = comp
    return out, notes


# ----------------------------------------------------------------------------- history

def read_daily():
    """Daily sheet of the production workbook as {column: list} (no openpyxl needed)."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    z = zipfile.ZipFile(PROD_XLSX)
    ss = ["".join(t.text or "" for t in si.iter("{%s}t" % ns["m"]))
          for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)]
    wb = z.read("xl/workbook.xml").decode()
    sheets = re.findall(r'<sheet [^>]*name="([^"]+)"', wb)
    root = ET.fromstring(z.read("xl/worksheets/sheet%d.xml" % (sheets.index("Daily Production Data") + 1)))

    def col(r):
        n = 0
        for ch in re.match(r"[A-Z]+", r).group():
            n = n * 26 + ord(ch) - 64
        return n - 1
    rows = []
    for row in root.find("m:sheetData", ns):
        vals = {}
        for cc in row:
            v = cc.find("m:v", ns)
            if v is not None:
                vals[col(cc.get("r"))] = ss[int(v.text)] if cc.get("t") == "s" else v.text
        rows.append(vals)
    hdr = {i: rows[0][i] for i in rows[0]}
    return [{hdr[i]: r.get(i) for i in hdr} for r in rows[1:]]


def monthly_history():
    num = lambda v: 0.0 if v in (None, "NULL", "") else float(v)  # noqa: E731
    vol = defaultdict(lambda: np.zeros(4))                         # (well, year, month) -> oil, gas, water, wi
    for r in read_daily():
        w = r["NPD_WELL_BORE_NAME"].replace("15/9-", "")
        day = np.datetime64("1899-12-30") + np.timedelta64(int(float(r["DATEPRD"])), "D")
        y, m = int(str(day)[:4]), int(str(day)[5:7])
        vol[(w, y, m)] += [num(r["BORE_OIL_VOL"]), num(r["BORE_GAS_VOL"]), max(num(r["BORE_WAT_VOL"]), 0.0),
                           num(r["BORE_WI_VOL"])]
    rows = []
    for (w, y, m), (o, gg, wat, wi) in sorted(vol.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
        days = calendar.monthrange(y, m)[1]
        date = "%04d-%02d-%02d" % (y, m, days)
        if o + wat > 0:
            name = "F-5 P" if w == "F-5" else w
            rows.append((date, name, o / days, wat / days, gg / days, None))
        if wi > 0:
            rows.append((date, w, None, None, None, wi / days))
    return rows


# ----------------------------------------------------------------------------- fluids and SCAL

def pvt_tables():
    """Saturated oil (p, Rs, Bo, mu_o) to Pb and a dry-gas table, metric."""
    t_f = T_RES * 1.8 + 32
    api = 141.5 / (RHO_O / 999.0) - 131.5
    p = np.unique(np.concatenate([np.geomspace(1.01325, PB, 30), [PB]]))
    pp = p / rp.PSI_TO_BAR
    rs = rp.standing_rs(pp, api, GAS_GRAVITY, t_f)
    rs = RSI * rs / rp.standing_rs(PB / rp.PSI_TO_BAR, api, GAS_GRAVITY, t_f)
    rs[0] = 0.0
    rs = np.maximum.accumulate(rs + np.arange(rs.size) * 1e-6)
    bo_std = rp.standing_bo(rs / GOR_FIELD, api, GAS_GRAVITY, t_f)
    bo = 1.0 + (bo_std - 1.0) * (BOB - 1.0) / (bo_std[-1] - 1.0)
    mp, mv = np.array(F4_MU).T
    mu = np.interp(p * F4_PB / PB, mp, mv)                       # F-4 viscosity at the same p / Pb
    oil = np.column_stack([p, rs, bo, mu])
    pg = np.geomspace(1.01325, 500.0, 40)
    z = rp.gas_z(pg / rp.PSI_TO_BAR, GAS_GRAVITY, t_f)
    bg = 1.01325 / pg * (T_RES + 273.15) / 288.15 * z
    mug = rp.lee_gonzalez_eakin_mu(pg / rp.PSI_TO_BAR, z, GAS_GRAVITY, t_f)
    gas = np.column_stack([pg, bg, mug])
    pref = 300.0
    water = dict(bw=float(rp.mccain_bw(pref / rp.PSI_TO_BAR, t_f)),
                 muw=float(rp.mccain_muw(pref / rp.PSI_TO_BAR, t_f, SALINITY)), cw=4.35e-5, ref_pressure=pref)
    return oil, gas, water, api


def corey_fit():
    """Corey exponents and end points from the three 15/9-19 S tests (kro normalised to ko(Swi))."""
    lines = [ln for ln in (DYN / "relperm_15_9-19S.csv").read_text().splitlines() if not ln.startswith("#")]
    hdr = lines[0].split(",")
    rows = [dict(zip(hdr, ln.split(","))) for ln in lines[1:]]
    out = {}
    for s in sorted({r["sample"] for r in rows}):
        rr = [r for r in rows if r["sample"] == s]
        sw = np.array([float(r["sw"]) for r in rr])
        krw = np.array([float(r["krw"]) for r in rr])
        kro = np.array([float(r["kro"]) for r in rr])
        swi = float(rr[0]["swi"]) if rr[0].get("swi") else float(sw.min())
        sor = 1.0 - sw.max()
        swn = (sw - swi) / (1 - swi - sor)
        son = (1 - sw - sor) / (1 - swi - sor)
        a = (krw > 0) & (swn > 0) & (swn < 1)
        nw, lkw = np.polyfit(np.log(swn[a]), np.log(krw[a]), 1)
        b = (kro > 2e-4) & (son > 0) & (son < 1)
        no = np.polyfit(np.log(son[b]), np.log(kro[b]), 1)[0]
        out[s] = dict(swi=swi, sorw=sor, krw_max=float(np.exp(lkw)), nw=float(nw), now=float(no),
                      k=float(rr[0]["k_air_md"]))
    return out


# ----------------------------------------------------------------------------- write

def write_cells(path, a, note, fmt="%.5g"):
    """(NZ, NY, NX) array -> text, i fastest (resim's cell order)."""
    np.savetxt(path, np.asarray(a).ravel()[:, None], fmt=fmt, header=note, comments="# ")


def main():
    CASE.mkdir(parents=True, exist_ok=True)
    print("Reading the rebuilt grid and the log-derived properties ...")
    g = CornerPointGrid.from_files(vg.OUT_DIR / "GRID_hugin2014_pillars.grdecl")
    d = dict(np.load(vg.OUT_DIR / "kriged_properties.npz"))
    act = d["actnum"] > 0
    c = coarsen(g, d)
    NX, NY, NZ = c["NX"], c["NY"], c["NZ"]
    A = c["active"]
    print(f"  fine {g.nx} x {g.ny} x {g.nz}, {int(act.sum()):,} active -> coarse {NX} x {NY} x {NZ}, "
          f"{int(A.sum()):,} active; layer groups {np.diff(c['edges']).tolist()}")
    print(f"  K back-transform factor per layer group: {np.round(c['kfac'], 1).tolist()}")
    dx, dy, ui, uj = axis_spacing(g, act)
    DX = dx[:NX * CX].reshape(NX, CX).sum(1)
    DY = dy[:NY * CY].reshape(NY, CY).sum(1)

    # model files: columns outside the model get a dummy 1 m thickness and are inactive
    incol = c["ncol"] > 0
    top = np.where(incol, c["top"], np.nanmean(c["top"]))
    H = np.where(A, c["H"], 0.0)
    thick = H.sum(0)
    thick_f = np.where(thick > 0.1, thick, 1.0)
    frac = np.where(thick[None] > 0.1, np.maximum(H, 1e-4 * thick_f) / thick_f, 1.0 / NZ)
    f = lambda a, fill: np.where(A, np.nan_to_num(a, nan=fill), fill)  # noqa: E731
    np.savetxt(CASE / "top.txt", top, fmt="%.2f", header="Top of the model (m TVDSS) per column, ny x nx")
    np.savetxt(CASE / "thickness.txt", thick_f, fmt="%.3f", header="Gross thickness (m) per column, ny x nx")
    write_cells(CASE / "layer_fractions.txt", frac, "Share of each column's thickness per layer group")
    write_cells(CASE / "poro.txt", f(c["phi"], 0.1), "Porosity, bulk-volume weighted PHIF (kriged from the CPI logs)")
    write_cells(CASE / "ntg.txt", f(c["ntg"], 0.0), "Share of the coarse cell inside the fine model (edges, pinch-outs)")
    write_cells(CASE / "permx.txt", f(c["kx"], 1.0), "PERMX = PERMY (mD), arithmetic mean of the kriged PERMX")
    write_cells(CASE / "permz.txt", f(c["kz"], 0.1), "PERMZ (mD), harmonic down each column, arithmetic across")
    write_cells(CASE / "active.txt", A.astype(int), "1 = active", fmt="%d")
    fipc = c["fip"].copy()
    if (fipc == 0).any():                                     # outside columns: nearest block, for the file only
        jj, ii = np.nonzero(fipc > 0)
        for J, I in zip(*np.nonzero(fipc == 0)):
            q = np.argmin((jj - J) ** 2 + (ii - I) ** 2)
            fipc[J, I] = c["fip"][jj[q], ii[q]]
    np.savetxt(CASE / "regions.txt", fipc, fmt="%d", header="Fault block (FIPNUM) per column, ny x nx")
    faults = fault_faces(g, c)
    with open(CASE / "faults.csv", "w") as fh:
        fh.write("name,i,j,face,throw\n")
        for r in faults:
            fh.write("%s,%d,%d,%s,%.2f\n" % r)
    print(f"  {len(faults)} fault faces, {len({r[0] for r in faults})} faults; "
          f"throw |t| median {np.median([abs(r[4]) for r in faults]):.1f} m")

    # pore volume and SWL in the oil zone
    dep = top[None] + np.cumsum(H, 0) - H / 2
    pv = DX[None, None, :] * DY[None, :, None] * H * np.nan_to_num(c["ntg"]) * np.nan_to_num(c["phi"])
    oilz = A & (dep < OWC)
    swc = float((pv * np.nan_to_num(c["swl"]))[oilz].sum() / pv[oilz].sum())
    scal = corey_fit()
    S = {k: float(np.mean([v[k] for v in scal.values()])) for k in ("sorw", "krw_max", "nw", "now")}
    print(f"  pore volume {pv[A].sum() / 1e6:.1f} million rm3, above the contact {pv[oilz].sum() / 1e6:.1f}; "
          f"SWL (log model, oil zone) {swc:.3f}")
    for s, v in scal.items():
        print(f"  SCAL {s}: k {v['k']:.0f} mD swi {v['swi']:.3f} sorw {v['sorw']:.3f} krw_max {v['krw_max']:.2f} "
              f"nw {v['nw']:.2f} now {v['now']:.2f}")

    print("Wells ...")
    comp, notes = completions(g, c, act, ui, uj)
    for w, cc in comp.items():
        print(f"  {w:7s} {len(cc):3d} completed cells, {sum(e['length'] for e in cc):6.0f} m  ({notes[w]})")

    print("History ...")
    hist = monthly_history()
    with open(CASE / "history.csv", "w") as fh:
        fh.write("# Monthly calendar-day average rates (Sm3/d) from the daily production sheet\n")
        fh.write("date,well,oil_rate,water_rate,gas_rate,water_inj_rate\n")
        for r in hist:
            fh.write(",".join([r[0], r[1]] + ["" if v is None else "%.3f" % v for v in r[2:]]) + "\n")
    print(f"  {len(hist)} well-months, {hist[0][0]} to {hist[-1][0]}")

    oil, gas, water, api = pvt_tables()
    np.savetxt(CASE / "pvt_oil.csv", oil, fmt="%.5f", delimiter=",", header="p,rs,bo,muo", comments="")
    np.savetxt(CASE / "pvt_gas.csv", gas, fmt="%.6g", delimiter=",", header="p,bg,mug", comments="")

    mdt = [ln.split(",") for ln in (DYN / "f4_mdt_2008.csv").read_text().splitlines()[2:]]
    mdt = [(float(r[3]), float(r[4])) for r in mdt if r[1] == "Hugin"]
    ip = vg.case_inputs()["initial_pressure"]
    zd, pd_ = ip["datum_tvdss"], ip["pressure"]

    cfg = build_config(NX, NY, NZ, DX, DY, swc, S, water, api, comp, zd, pd_)
    (CASE / "config.yaml").write_text(cfg)
    summary = dict(
        coarse=[NX, NY, NZ], active=int(A.sum()), layer_groups=np.diff(c["edges"]).tolist(),
        pore_volume_mrm3=float(pv[A].sum() / 1e6), pv_above_owc_mrm3=float(pv[oilz].sum() / 1e6),
        swl_oil_zone=swc, scal=scal, scal_mean=S, owc=OWC, datum=[zd, pd_],
        pvt=dict(pb=PB, rsi=RSI, bob=BOB, api=api, gas_gravity=GAS_GRAVITY, co=CO, cmu=CMU, water=water),
        wells={w: dict(cells=len(cc), length=sum(e["length"] for e in cc), note=notes[w]) for w, cc in comp.items()},
        faults=len(faults), k_backtransform=c["kfac"].tolist())
    (CASE / "build_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    fig_qc(c, d, g, act, top, comp, mdt, oil, scal, S, swc, CASE / "build_qc.png")
    print(f"  wrote {CASE}")


def build_config(NX, NY, NZ, DX, DY, swc, S, water, api, comp, zd, pd_):
    L = []
    w = L.append
    w("# Volve, Hugin Fm: resim case written by src/build_resim_case.py (do not edit; rerun the builder)")
    w("name: Volve (rebuilt 2014-horizon grid, log-derived properties)")
    w("units: metric\nreservoir_fluid: oil\nstart_date: 2008-01-31\n")
    w("rock:\n  compressibility: %.2e        # 1/bar, assumed\n  ref_pressure: %.1f\n" % (ROCK_C, pd_))
    w("pvt:\n  source: tables               # 15/9-19 A DST 2A sample; viscosity from the 15/9-F-4 MDT sample")
    w("  oil_table: pvt_oil.csv\n  gas_table: pvt_gas.csv\n  pb: %.1f\n  co: %.2e\n  cmu: %.3e" % (PB, CO, CMU))
    w("  surface_density: {oil: %.1f, gas: %.3f, water: %.1f}" % (RHO_O, GAS_GRAVITY * 1.2232, RHO_W))
    w("  water: {bw: %.4f, cw: %.2e, muw: %.3f, ref_pressure: %.0f}   # McCain, %.1f wt%% NaCl assumed\n" % (
        water["bw"], water["cw"], water["muw"], water["ref_pressure"], SALINITY))
    w("relperm:                     # Corey fitted to the 15/9-19 S core tests; swc = SWL of the log model")
    w("  swc: %.3f\n  sorw: %.3f\n  krw_max: %.3f\n  kro_max: 1.0\n  nw: %.2f\n  now: %.2f" % (
        swc, S["sorw"], S["krw_max"], S["nw"], S["now"]))
    w("  sorg: 0.10\n  sgc: 0.05\n  krg_max: 0.8\n  ng: 2.0\n  nog: 2.0       # gas curves assumed (no gas SCAL)")
    w("  pcow_max: 0.0\n  pcog_max: 0.0\n")
    w("grid:\n  nx: %d\n  ny: %d\n  nz: %d" % (NX, NY, NZ))
    w("  dx: [%s]" % ", ".join("%.1f" % v for v in DX))
    w("  dy: [%s]" % ", ".join("%.1f" % v for v in DY))
    w("  dz: %s\n  thickness: {file: thickness.txt}\n  layer_fractions: {file: layer_fractions.txt}" % ([1] * NZ))
    w("  top: 2800\n  structure: {type: file, file: top.txt}")
    w("  porosity: {file: poro.txt}\n  ntg: {file: ntg.txt}\n  permx: {file: permx.txt}\n  permz: {file: permz.txt}")
    w("  perm_multiplier: 1.0\n  poro_multiplier: 1.0\n  trans_multipliers: {x: 1.0, y: 1.0, z: 1.0}")
    w("  active: {file: active.txt}")
    w("  regions: {file: regions.txt}")
    w("  faults: {file: faults.csv, multiplier: 1.0}\n")
    w("initial:                     # Volve PUD (2005) p21 initial pressure; free water level from the 15/9-19 A logs")
    w("  datum_depth: %.1f\n  datum_pressure: %.2f\n  owc: %.1f\n" % (zd, pd_, OWC))
    w("aquifer:\n  type: fetkovich\n  location: bottom\n  min_depth: %.0f\n  pv_ratio: 5\n"
      "  compressibility: 1.0e-4\n  productivity_index: 50\n" % (OWC - 20))
    w("wells:")
    for name, cc in comp.items():
        spec = WELLS[name]
        w("  - name: %s\n    type: %s" % (name, spec["type"]))
        if spec["type"] == "injector":
            w("    fluid: water")
        w("    rw: %.3f\n    skin: 0\n    completions:" % RW)
        for e in cc:
            w("      - {i: %d, j: %d, k: %d, dir: %s, length: %.1f}" % (e["i"], e["j"], e["k"], e["dir"], e["length"]))
    w("\nhistory:\n  file: history.csv\n  control: lrat\n  bhp_min: 100\n  injector_bhp_max: 450")
    w("  match: [oil_rate, water_rate]   # gas not matched: produced GOR ~150 is above every lab Rs (105-127)")
    w("  errors:\n    oil_rate: {rel: 0.10, abs: 10}\n    water_rate: {rel: 0.10, abs: 20}\n    inflation: 2.5\n")
    w("history_match:\n  method: esmda\n  ensemble_size: 40\n  iterations: 4\n  seed: 7\n  parameters:")
    for p in ("{name: Perm multiplier, path: grid.perm_multiplier, prior: loguniform, min: 0.2, max: 5.0}",
              "{name: Poro multiplier, path: grid.poro_multiplier, prior: uniform, min: 0.85, max: 1.15}",
              "{name: Vertical trans mult, path: grid.trans_multipliers.z, prior: loguniform, min: 0.05, max: 5}",
              "{name: Fault trans mult, path: grid.faults.multiplier, prior: loguniform, min: 0.01, max: 1.0}",
              "{name: OWC, path: initial.owc, prior: uniform, min: 3100, max: 3140}",
              "{name: Aquifer PI, path: aquifer.productivity_index, prior: loguniform, min: 1, max: 500}",
              "{name: Aquifer size, path: aquifer.pv_ratio, prior: loguniform, min: 0.5, max: 50}",
              "{name: Corey nw, path: relperm.nw, prior: uniform, min: 1.5, max: 4.0}",
              "{name: Corey now, path: relperm.now, prior: uniform, min: 1.5, max: 5.0}",
              "{name: Sorw, path: relperm.sorw, prior: uniform, min: 0.10, max: 0.30}",
              "{name: krw max, path: relperm.krw_max, prior: uniform, min: 0.3, max: 0.8}"):
        w("    - " + p)
    w("\nforecast:\n  years: 5\n  step_days: 91.3125\n  producer_control: {mode: lrat, target: last, bhp_min: 100}")
    w("  injector_control: {mode: rate, target: last, bhp_max: 450}")
    w("  economic_limits: {min_oil_rate: 20, max_water_cut: 0.98}\n")
    w("simulation:\n  dt_max: 31\n")
    return "\n".join(L)


def fig_qc(c, d, g, act, top, comp, mdt, oil, scal, S, swc, path):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    A = c["active"]
    a = ax[0, 0]
    phi = np.where(A, c["phi"], np.nan)
    im = a.imshow(np.nanmean(phi, 0), origin="lower", cmap="viridis")
    fig.colorbar(im, ax=a, shrink=0.8, label="porosity, column mean")
    for name, cc in comp.items():
        if cc:
            a.plot([e["i"] - 1 for e in cc], [e["j"] - 1 for e in cc], ".", ms=3, color="#ec4647")
            a.annotate(name, (cc[0]["i"] - 1, cc[0]["j"] - 1), fontsize=7)
    a.set_title(f"Coarse grid {c['NX']} x {c['NY']} x {c['NZ']}: porosity and completed cells")
    a = ax[0, 1]
    im = a.imshow(np.where(c["ncol"] > 0, top, np.nan), origin="lower", cmap="viridis_r")
    fig.colorbar(im, ax=a, shrink=0.8, label="m TVDSS")
    a.set_title("Top of the model (coarse)")
    a = ax[0, 2]
    nz = len(c["group"])
    w = np.where(act, g.thickness(), 0)
    with np.errstate(invalid="ignore"):
        lp = (w * d["poro"]).sum((1, 2)) / w.sum((1, 2))
        lk = (w * d["logk"]).sum((1, 2)) / w.sum((1, 2))
    a.plot(lp, np.arange(nz), color="#257de0", label="porosity (fine layers)")
    a2 = a.twiny()
    a2.plot(lk, np.arange(nz), color="#f47230", label="log10 PERMX")
    for e in c["edges"]:
        a.axhline(e - 0.5, color="#a39e96", lw=0.6)
    a.invert_yaxis()
    a.set_ylabel("fine layer")
    a.set_xlabel("porosity")
    a2.set_xlabel("log10 PERMX")
    a.set_title(f"{NGROUP} layer groups (grey lines)", pad=28)
    a = ax[1, 0]
    z, p = np.array(mdt).T
    a.plot(p, z, "o", color="#257de0", label="F-4 MDT, 27 Feb 2008 (depleted)")
    ip = vg.case_inputs()["initial_pressure"]
    a.plot([ip["pressure"]], [ip["datum_tvdss"]], "s", color="#f47230", ms=8, label="initial datum (PUD 2005 p21)")
    a.invert_yaxis()
    a.axhline(OWC, color="#008a17", ls="--", label=f"FWL {OWC:.0f} m (15/9-19 A logs)")
    a.set_xlabel("pressure (bar)")
    a.set_ylabel("m TVDSS")
    a.legend(fontsize=8)
    a.set_title("Hugin pressure: initial datum and F-4 MDT")
    a = ax[1, 1]
    a.plot(oil[:, 0], oil[:, 1], color="#257de0", label="Rs (Sm3/Sm3)")
    a.set_xlabel("pressure (bar)")
    a.set_ylabel("Rs")
    a3 = a.twinx()
    a3.plot(oil[:, 0], oil[:, 2], color="#f47230", label="Bo")
    a3.plot(oil[:, 0], oil[:, 3], color="#00b894", label="mu_o (cP)")
    a3.legend(fontsize=8, loc="center right")
    a.set_title(f"Saturated oil to Pb {PB} bar")
    a = ax[1, 2]
    rows = [ln.split(",") for ln in (DYN / "relperm_15_9-19S.csv").read_text().splitlines() if not ln.startswith("#")]
    hdr = rows[0]
    for n, s in enumerate(sorted(scal)):
        rr = [dict(zip(hdr, r)) for r in rows[1:] if r[0] == s]
        sw = np.array([float(r["sw"]) for r in rr])
        a.plot(sw, [float(r["krw"]) for r in rr], "o", ms=3, color=CAT[n], label=f"core {s} krw / kro")
        a.plot(sw, [float(r["kro"]) for r in rr], "^", ms=3, color=CAT[n])
    sw = np.linspace(swc, 1 - S["sorw"], 50)
    sn = (sw - swc) / (1 - swc - S["sorw"])
    a.plot(sw, S["krw_max"] * sn ** S["nw"], color="#2b2b2b", label="model krw")
    a.plot(sw, (1 - sn) ** S["now"], color="#2b2b2b", ls="--", label="model kro")
    a.set_xlabel("Sw")
    a.legend(fontsize=7)
    a.set_title(f"Water-oil relative permeability (swc = log SWL {swc:.2f})")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--columns", type=int, default=CX, help="fine columns merged along i and along j (default %(default)s)")
    ap.add_argument("--layers", type=int, default=NGROUP, help="layer groups (default %(default)s)")
    ap.add_argument("--out", default=str(CASE), help="case folder (default %(default)s)")
    a = ap.parse_args()
    CX = CY = a.columns
    NGROUP = a.layers
    CASE = Path(a.out)
    main()
