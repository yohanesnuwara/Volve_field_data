"""Shared paths, styling and helpers for the Volve scripts (no data from any reservoir model).

Every Volve script imports this first: it puts the simulator repo (../reservoir-simulator) on the path,
so `resim` and its static-model tools (`resim.static`) can be imported.

    import common as C
    C.ROOT, C.HOR_DIR, C.CPI_DIR ...       input and output folders
    C.load_horizon("Hugin_Fm_Top")         a 2014 depth horizon as a resim LatticeSurface
    C.case_inputs()                        input_data/case_inputs.yaml: every case value with its source
    C.load_wells(), C.read_well_picks()    trajectories and formation tops
    C.draw_cells(...), C.style_map(...)    map plotting of any corner-point grid
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESIM = ROOT.parent / "reservoir-simulator"
if str(RESIM) not in sys.path:
    sys.path.insert(0, str(RESIM))
from resim.static.grdecl import CornerPointGrid  # noqa: E402
from resim.static.surfaces import LatticeSurface, read_ilxl_xyz  # noqa: E402

IN = ROOT / "input_data"
HOR_DIR = IN / "horizons"
CPI_DIR = IN / "ppinterp"
WELLS_CSV = IN / "Volve_All_Wells_Trajectory.csv"
PICKS_FILE = HOR_DIR / "Well_picks_Volve_v1.dat"
FAULT_POLYGON_FILES = {"Hugin Fm Top": HOR_DIR / "2014_Volve_Hugin_Top.dat",
                       "Hugin Fm Base": HOR_DIR / "2014_Volve_Hugin_Base.dat"}
CASE_INPUTS = IN / "case_inputs.yaml"
OUTPUT = ROOT / "output_data"                         # one subfolder per step (output_data/README.md)
MODEL_DIR = OUTPUT / "static_model"                    # step 1: grid and properties from raw data
PVT_DIR = OUTPUT / "pvt"                               # step 2: fluid model from the PVT reports
SCAL_DIR = OUTPUT / "scal"                             # step 3: relative permeability, SWL, Pc
SIM_DIR = OUTPUT / "simulation"                        # resim cases and their runs
WEB_DIR = OUTPUT / "web"                               # files of the results artifact
OUT_DIR = BENCH_DIR = OUTPUT / "benchmark"             # Volve's own 2013 model: figures and comparisons only


def case_inputs() -> dict:
    """input_data/case_inputs.yaml as a dict of {name: value} (each entry's value; sources stay in the file)."""
    import yaml
    d = yaml.safe_load(CASE_INPUTS.read_text())
    return {k: (v["value"] if isinstance(v, dict) and "value" in v else v) for k, v in d.items()}


def load_horizon(pattern: str) -> LatticeSurface:
    """The 2014 depth horizon whose file name starts with pattern (e.g. "Hugin_Fm_Top")."""
    files = sorted(HOR_DIR.glob(pattern + "+*DEPTH.dat")) or sorted(HOR_DIR.glob(pattern + "*.dat"))
    if not files:
        sys.exit(f"Missing horizon {pattern}*.dat in {HOR_DIR}")
    return read_ilxl_xyz(files[0], name=files[0].name.split("+")[0].replace("_", " "))


# ---------------------------------------------------------------- styling
INK, INK2, GRIDLINE, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
             "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
ORANGE_RAMP = ["#fde6d8", "#fbcdb2", "#f8ab84", "#f68b57", "#f47230", "#d95b1c",
               "#b44812", "#8c370c", "#672807"]
CMAP_PORO = LinearSegmentedColormap.from_list("poro_blue", BLUE_RAMP)
CMAP_PERM = LinearSegmentedColormap.from_list("perm_orange", ORANGE_RAMP)
CMAP_DEPTH = LinearSegmentedColormap.from_list("depth_blue", BLUE_RAMP)  # light = shallow

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})
HALO = [pe.withStroke(linewidth=2.5, foreground="white")]
PERM_FLOOR = 0.01  # mD, floor for log scale
PORO_RANGE = (0.10, 0.30)  # colour range; most reservoir cells sit at 0.18-0.28




def pillar_xy(g: CornerPointGrid):
    """Map xy of pillar tops, (ny+1, nx+1). Only for map extents: 75% of the Volve pillars are
    inclined (they follow fault dip), so cells at reservoir depth sit up to ~300 m from here.
    Use face_xy() for positions."""
    return g.to_world(g.coord[..., 0], g.coord[..., 1])


def corners_cached(g: CornerPointGrid):
    if getattr(g, "_xyz", None) is None:
        g._xyz = g.corners(world=True)
    return g._xyz


def top_k(g: CornerPointGrid):
    """Index of the first / last drawn layer in each column, and which columns have any."""
    m = g.mask
    return np.argmax(m, axis=0), g.nz - 1 - np.argmax(m[::-1], axis=0), m.any(axis=0)


def face_xy(g: CornerPointGrid, kmap, kz=0):
    """True map xy of the 4 corners of the top (kz=0) or bottom (kz=1) face of cell
    (kmap[j, i], j, i), as (ny, nx, 4, 2) rings ordered (jy, ix) = 00, 01, 11, 10."""
    X, Y, _ = corners_cached(g)
    jj, ii = np.indices(kmap.shape)
    fx, fy = X[kmap, kz, jj, :, ii, :], Y[kmap, kz, jj, :, ii, :]      # (ny, nx, jy, ix)
    ring = [(0, 0), (0, 1), (1, 1), (1, 0)]
    return np.stack([np.stack([fx[..., a, b], fy[..., a, b]], axis=-1) for a, b in ring], axis=2)


def draw_cells(ax, g, values, kmap, valid, kz=0, cmap=None, clim=None):
    """Map of one value per column, each cell drawn at its true face corners."""
    v = np.ma.filled(np.ma.asarray(values, dtype=float), np.nan)
    ok = valid & np.isfinite(v)
    pc = PolyCollection(face_xy(g, kmap, kz)[ok], array=v[ok], cmap=cmap, edgecolors="face",
                        linewidths=0.3, rasterized=True)
    if clim:
        pc.set_clim(*clim)
    ax.add_collection(pc)
    return pc


def fault_segments(g: CornerPointGrid):
    """Map-view line segments for every FAULTS record (X/Y faces; Z faces are skipped),
    at the cell corners of the top of the drawn model."""
    k0, _, _ = top_k(g)
    F = face_xy(g, k0)
    edge = {"X": (1, 2), "X-": (0, 3), "Y": (3, 2), "Y-": (0, 1)}
    segs = defaultdict(list)
    for name, i1, i2, j1, j2, _k1, _k2, face in g.faults:
        if face not in edge:
            continue
        a, b = edge[face]
        for j in range(j1 - 1, j2):
            for i in range(i1 - 1, i2):
                segs[name].append([tuple(F[j, i, a]), tuple(F[j, i, b])])
    return segs


RKB_ELEVATION = 54.9  # m above MSL for the Volve F-wells (Well_picks_Volve_v1.dat: TVD - TVDSS)


def load_wells():
    """{well: (E, N, TVDSS arrays)} for ACTUAL wells in the trajectory CSV (plans skipped).

    The CSV's TVD is measured from the rig floor (RKB); the grid and horizons are in m below
    MSL, so RKB_ELEVATION is subtracted.
    """
    if not WELLS_CSV.exists():
        return {}
    wells = defaultdict(list)
    with open(WELLS_CSV) as fh:
        for r in csv.DictReader(fh):
            if "ACTUAL" in r["Wellname"]:
                wells[r["Wellname"]].append((float(r["TrueEw"]), float(r["TrueNs"]), float(r["TVD"])))
    out = {}
    for name, rows in wells.items():
        a = np.array(rows)
        label = name.split("ACTUAL")[0].strip(" _").replace(" ", "")
        out[label] = (a[:, 0], a[:, 1], a[:, 2] - RKB_ELEVATION)
    return out


def column_average(values, weights, mask):
    w = np.where(mask, weights, 0.0)
    tot = w.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = (values * w).sum(axis=0) / tot
    return np.ma.masked_where(tot <= 0, avg)


def style_map(ax, g):
    px, py = pillar_xy(g)
    ax.set_aspect("equal")
    ax.set_xlim(px.min(), px.max())
    ax.set_ylim(py.min(), py.max())
    ax.set_xlabel("Easting (m, UTM 31N)")
    ax.set_ylabel("Northing (m)")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize=7)


def draw_faults(ax, segs, lw=1.1):
    for lines in segs.values():
        ax.add_collection(LineCollection(lines, colors=INK, linewidths=lw, zorder=4))


def draw_wells(ax, wells, labels=True):
    for name, (e, n, _tvdss) in wells.items():
        ax.plot(e, n, color=INK, lw=0.9, zorder=5, path_effects=HALO)
        ax.plot(e[-1], n[-1], "o", ms=4, mfc="white", mec=INK, mew=1, zorder=6)
        if labels:
            ax.annotate(name, (e[-1], n[-1]), xytext=(4, 3), textcoords="offset points",
                        fontsize=6.5, color=INK, zorder=7, path_effects=HALO)


def add_colorbar(fig, mappable, ax, label, **kw):
    kw.setdefault("extend", "min" if label.startswith("Porosity") else "neither")
    cb = fig.colorbar(mappable, ax=ax, shrink=0.8, pad=0.02, **kw)
    cb.set_label(label, color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, color=INK2)
    return cb



def read_well_picks(path):
    """Parse Well_picks_Volve_v1.dat (fixed-width blocks per well) into a list of dicts.

    Keys: well, surface, obs, qlf, md, tvd, tvdss, twt, easting, northing (floats NaN if blank).
    TVDSS is negative-up in the file; it is returned as positive depth below MSL.
    """
    picks, spans = [], None
    with open(path, errors="replace") as fh:
        for ln in fh:
            if ln.strip().startswith("---"):
                spans, pos = [], 0
                for tok in ln.rstrip("\n").split(" "):
                    if tok:
                        spans.append((pos, pos + len(tok)))
                    pos += len(tok) + 1
                continue
            if spans is None or not ln.startswith("  NO "):
                continue
            f = [ln[a:b + 1].strip() for a, b in spans]
            num = lambda s: float(s) if s else np.nan  # noqa: E731
            picks.append(dict(well=f[0].replace("NO ", ""), surface=f[1], obs=int(f[2] or 1),
                              qlf=f[3], md=num(f[4]), tvd=num(f[5]), tvdss=-num(f[6]),
                              twt=num(f[7]), easting=num(f[10]), northing=num(f[11])))
    return picks


def trajectories():
    """{well: (MD, E, N, TVDSS)}: the surveyed F-wells (TVD from RKB minus RKB_ELEVATION), plus the
    15/9-19 exploration wells, which have no survey here, from their formation picks (MD -> E, N, TVDSS
    interpolated between picks). Names as in the picks file without '15/9-' ('F-1 A', '19 A')."""
    import re
    rows = defaultdict(list)
    with open(WELLS_CSV) as fh:
        for r in csv.DictReader(fh):
            if "ACTUAL" in r["Wellname"]:
                rows[r["Wellname"]].append([float(r[c]) for c in ("MD", "TrueEw", "TrueNs", "TVD")])
    out = {}
    for name, a in rows.items():
        a = np.array(a)
        a = a[np.argsort(a[:, 0])]
        label = name.split("ACTUAL")[0].strip(" _")
        label = re.sub(r"^(F-\d+)([A-Z])$", r"\1 \2", label)       # F-15D -> F-15 D
        out[label] = (a[:, 0], a[:, 1], a[:, 2], a[:, 3] - RKB_ELEVATION)
    picks = defaultdict(list)
    for p in read_well_picks(PICKS_FILE):
        if p["well"].startswith("15/9-19") and np.isfinite(p["md"]) and p["md"] > 2000:
            picks[p["well"].replace("15/9-", "")].append((p["md"], p["easting"], p["northing"], p["tvdss"]))
    for name, a in picks.items():
        a = np.unique(np.array(a), axis=0)
        out[name] = tuple(a.T)
    return out


def cpi_logs():
    """{well: (MD, PHIF, KLOGH, VSH)} for every CPI file in input_data/ppinterp, names as in trajectories()."""
    import re
    from resim.static.las import read_las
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


DYN = IN / "dynamic"

# Production wellbores in "Volve production data.xlsx" -> (trajectory name, name in Well_perforations_Volve.dat
# or None where the file has no record: those wells are taken as open over their whole Hugin section).
PRODUCERS = {
    "F-1 C": ("F-1 C", None),
    "F-11": ("F-11 B", "NO 15/9-F-11 B"),
    "F-12": ("F-12", "NO 15/9-F-12"),
    "F-14": ("F-14", "NO 15/9-F-14"),
    "F-15 D": ("F-15 D", None),
    "F-5 P": ("F-5", "NO 15/9-F-5"),          # F-5 injected, then produced oil from April 2016
}
INJECTORS = {"F-4": ("F-4", "NO 15/9-F-4"), "F-5": ("F-5", "NO 15/9-F-5")}


def read_perforations():
    """{well: [(top MD, base MD, date)]} from input_data/dynamic/Well_perforations_Volve.dat (fixed-width)."""
    import re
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


def cpi_sw():
    """{well: (MD, PHIF, VSH, SW)} for the CPI files that carry a water saturation curve."""
    import re
    from resim.static.las import read_las
    out = {}
    for f in sorted(CPI_DIR.glob("*")):
        m = re.search(r"OUTPUT_1 - well 15_9-(.+)\.LAS$", f.name) or re.search(r"^15_9-(.+)_CPI\.las$", f.name)
        if not m:
            continue
        d = read_las(f)
        if "SW" in d and "PHIF" in d:
            out[m.group(1).replace("_", " ")] = (d["DEPTH"], d["PHIF"], d.get("VSH", np.zeros_like(d["PHIF"])), d["SW"])
    return out
