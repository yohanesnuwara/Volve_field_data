"""Step 1 (second half): fill the Volve grid built by src/build_grid.py with properties from the well logs.

Everything comes from the CPI logs and the grid itself; nothing from Volve's own reservoir models.
Tools: resim.static.kriging (upscaling, variograms, simple kriging); values in input_data/case_inputs.yaml.

Steps
  1. Logs: the petrophysical interpretation (CPI) of the wells in input_data/ppinterp: PHIF (effective
     porosity), KLOGH (horizontal permeability, mD), VSH (shale volume), and SWIRR in 15/9-19 A.
     Net sand = PHIF >= net_phif_min and VSH <= net_vsh_max.
  2. Positions: log depth is MD. F-wells use the surveyed trajectories; the 15/9-19 wells, which have no
     survey here, are placed between their formation picks (common.trajectories).
  3. Upscaling: each log sample goes to the cell that contains it. Per cell: arithmetic means of PHIF,
     VSH, net flag (NTG) and KLOGH (flow along the layers); kv/kh = harmonic / arithmetic KLOGH (flow
     across the beds); net porosity and net K over the net samples.
  4. Kriging in stratigraphic space (x, y, layer): every property is a vertical trend (layer means of
     the well cells, smoothed) plus a simple-kriged residual with its own variogram. log10 K = poro-perm
     transform of the kriged porosity + kriged residual, back-transformed to each cell's expected K
     (perm_backtransform). Cells with log data keep their own values.
  5. Derived: PERMZ = PERMX * kv/kh; SWL from a SWIRR-log10 K fit on 15/9-19 A's net samples.
  6. Check: leave-one-well-out cross-validation against the vertical trend alone.

Writes output_data/static_model/ (for GRID.grdecl):
  PORO, PERMX, PERMY, PERMZ, NTG, PORO_NET, PERMX_NET, SWL, VSH .grdecl
  properties.npz, property_summary.json, property_qc.png, property_maps.png

Usage: uv run src/property_model.py   (after src/build_grid.py)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import plt  # noqa: E402
from resim.static.grdecl import CornerPointGrid, read_grdecl, write_property  # noqa: E402
from resim.static.kriging import (KrigingOptions, cell_geometry, fit_variogram, model_gamma,  # noqa: E402
                                  simple_krige, upscale, vertical_trend)
from resim.static.las import read_las  # noqa: E402

P = C.case_inputs()
KOPT = KrigingOptions()
LN10 = np.log(10.0)


# ----------------------------------------------------------------------------- logs
def well_samples():
    """Log samples with positions: dict of arrays well, e, n, z, phi, k (mD), vsh, net."""
    logs, paths = C.cpi_logs(), C.trajectories()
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
        cols["k"].append(np.clip(k, P["perm_floor"], None))
        cols["vsh"].append(vsh)
        cols["net"].append(((phi >= P["net_phif_min"]) & (vsh <= P["net_vsh_max"])).astype(float))
    out = {c: np.concatenate(v) for c, v in cols.items() if c != "well"}
    out["well"] = np.array(cols["well"])
    return out


def swirr_fit():
    """SWIRR = a + b log10 K from the SWIRR CPI's net-sand samples; also its p1-p99 range."""
    d = read_las(C.CPI_DIR / P["swirr_well"])
    ok = (np.isfinite(d["SWIRR"]) & np.isfinite(d["KLOGH"]) & np.isfinite(d["PHIF"]) & np.isfinite(d["VSH"])
          & (d["PHIF"] >= P["net_phif_min"]) & (d["VSH"] <= P["net_vsh_max"]) & (d["KLOGH"] > 0)
          & (d["SWIRR"] <= 1))
    lk = np.log10(np.clip(d["KLOGH"][ok], P["perm_floor"], None))
    b, a = np.polyfit(lk, d["SWIRR"][ok], 1)
    lo, hi = np.percentile(d["SWIRR"][ok], [1, 99])
    return float(a), float(b), float(lo), min(float(hi), 1.0)


# ----------------------------------------------------------------------------- kriging
# What is kriged: name -> (cell field, clip range, cells used as data). Each is a vertical trend (layer
# means of the well cells) plus a simple-kriged residual with its own variogram.
VARS = {
    "poro":     ("phi",     (0.0, 0.35),  None),
    "ntg":      ("ntg",     (0.0, 1.0),   None),
    "vsh":      ("vsh",     (0.0, 1.0),   None),
    "poro_net": ("phi_net", (P["net_phif_min"], 0.35), "net"),      # only cells with some net sand
    "lkvkh":    ("lkvkh",   (-3.0, 0.0), None),
}
# log10 permeability: poro-perm transform of the kriged porosity + kriged residual
PERMS = {"logk": ("logk", "poro", "phi", None), "logk_net": ("logk_net", "poro_net", "phi_net", "net")}


def krige_properties(g, cells, hold_out=None):
    """All properties for every active cell of g, from the upscaled well cells.

    hold_out: a well whose cells are left out (cross-validation); only that well's cells are then
    estimated. Returns dict of (nz, ny, nx) arrays and the fitted models."""
    use = np.ones(len(cells["k"]), bool) if hold_out is None else cells["well"] != hold_out
    cx, cy, _, _ = cell_geometry(g)
    m = g.actnum.copy()
    if hold_out is not None:
        m = np.zeros(g.shape, bool)
        m.flat[cells["flat"][~use]] = True
    kk = np.nonzero(m)[0]
    targ = (cx[m], cy[m], kk)
    has_net = cells["ntg"] > 0
    out, fit = {}, {}

    def krige(name, v, sel, want_sd):
        c = {key: a[sel] for key, a in cells.items()}
        trend = vertical_trend(c["k"], v[sel], g.nz, KOPT)
        r = v[sel] - trend[c["k"]]
        mod, ev = fit_variogram(c, r, KOPT)
        est, sd = simple_krige(mod, (c["x"], c["y"], c["k"]), r, targ, want_sd=want_sd, opts=KOPT)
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
        est, sd, _ = krige(name, resid, sel, want_sd=True)
        med = a + b * out[pname] + est                                       # median of log10 K
        out[name + "_median"] = np.clip(med, np.log10(P["perm_floor"]), 4.0)
        if P["perm_backtransform"] == "lognormal_mean":
            med = med + 0.5 * LN10 * sd ** 2                                  # log10 of the expected K
        out[name] = np.clip(med, np.log10(P["perm_floor"]), 4.5)
        out[name + "_sd"] = sd
        out[name + "_trend"] = a + b * out[pname + "_trend"]
        fit[name]["poroperm"] = (a, b)

    # hard data: cells with log data keep their own upscaled values
    flat = cells["flat"][use]
    pos = np.full(np.prod(g.shape), -1)
    pos[np.flatnonzero(m)] = np.arange(m.sum())
    hit = pos[flat] >= 0
    for name, field in (("poro", "phi"), ("ntg", "ntg"), ("vsh", "vsh"), ("lkvkh", "lkvkh"), ("logk", "logk"),
                        ("logk_median", "logk"), ("poro_net", "phi_net"), ("logk_net", "logk_net")):
        v = cells[field][use][hit]
        ok = np.isfinite(v)
        out[name][pos[flat[hit]][ok]] = v[ok]
    if hold_out is None:
        out["poro_sd"][pos[flat[hit]]] = 0.0
    out["logkz"] = out["logk"] + out["lkvkh"]
    a, b, lo, hi = swirr_fit()
    out["swl"] = np.clip(a + b * out["logk_median"], lo, hi)       # SWL follows the typical (median) K

    grid = {}
    for name, v in out.items():
        arr = np.zeros(g.shape)
        arr[m] = v
        grid[name] = arr
    return grid, fit


def cross_validate(g, cells):
    """Leave one well out: estimate each well's cells from the other wells. Returns per-well porosity
    rows and, per property, the held-out RMSE of the kriged estimate and of the vertical trend alone."""
    rows, acc = [], defaultdict(lambda: defaultdict(list))
    rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))  # noqa: E731
    checks = {"poro": "phi", "ntg": "ntg", "vsh": "vsh", "logk_median": "logk", "lkvkh": "lkvkh",
              "poro_net": "phi_net", "logk_net": "logk_net"}
    for w in np.unique(cells["well"]):
        if (cells["well"] != w).sum() < 50:
            continue
        out, _ = krige_properties(g, cells, hold_out=w)
        s = cells["well"] == w
        f = cells["flat"][s]
        for name, field in checks.items():
            obs = cells[field][s]
            ok = np.isfinite(obs)
            acc[name]["obs"].append(obs[ok])
            acc[name]["kriged"].append(out[name].flat[f][ok])
            tname = (name.replace("_median", "")) + "_trend"
            if tname in out:
                acc[name]["trend"].append(out[tname].flat[f][ok])
        obs, est = cells["phi"][s], out["poro"].flat[f]
        rows.append(dict(well=w, n=int(s.sum()), obs=float(obs.mean()), kriged=float(est.mean()),
                         rmse_kriged=rmse(est, obs), rmse_trend=rmse(out["poro_trend"].flat[f], obs)))
    summary = {}
    for name, d in acc.items():
        obs = np.concatenate(d["obs"])
        summary[name] = {key: rmse(np.concatenate(d[key]), obs) for key in ("kriged", "trend") if d[key]}
        summary[name]["n"] = int(obs.size)
        summary[name]["spread"] = float(obs.std())
    return rows, summary


# ----------------------------------------------------------------------------- figures
def fig_qc(g, cells, fit, out, rows, wells, path):
    blue, orange, accent = "#338ced", "#f47230", C.INK
    fig, axs = plt.subplots(2, 3, figsize=(15, 9.2))
    for ax, (name, key, unit) in zip(axs[0, :2], (("Porosity residual", "poro", "v/v"),
                                                  ("log10 K residual", "logk", "log10 mD"))):
        (hh, gh, nh), (hv, gv, nv) = fit[key]["ev"]
        m = fit[key]["model"]
        hx = np.linspace(0, 3000, 200)
        ax.plot(hh, gh / m["var"], "o", color=blue, ms=5, label="lateral, same layer (data)")
        ax.plot(hx, model_gamma(m, h=hx) / m["var"], color=blue, lw=2, label="lateral (model)")
        ax2 = ax.twiny()
        kx = np.linspace(0, 25, 200)
        ax2.plot(hv, gv / m["var"], "s", color=orange, ms=4, label="vertical, along a well (data)")
        ax2.plot(kx, model_gamma(m, k=kx) / m["var"], color=orange, lw=2, label="vertical (model)")
        ax.set_xlabel("Lateral lag (m)", color=blue)
        ax2.set_xlabel(f"Vertical lag (layers, ~{P['target_layer_thickness']:.0f} m)", color=orange)
        ax.set_ylabel("Semivariance / variance")
        ax.set_ylim(0, 1.5)
        a, b = m["structs"]
        ax.set_title(f"Variogram: {name}", fontsize=10, loc="left", pad=30)
        ax.text(0.02, 0.97, f"nugget {m['nugget'] / m['var']:.2f}\n"
                f"stratigraphic {a[0] / m['var']:.2f}: {a[1]:.0f} m laterally, {a[2]:.1f} layers vertically\n"
                f"zonal (well to well) {b[0] / m['var']:.2f}: {b[1]:.0f} m",
                transform=ax.transAxes, va="top", fontsize=7.5, color=C.INK2)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, frameon=False, loc="lower right")
        ax.grid(color=C.GRIDLINE, lw=0.6)

    ax = axs[0, 2]
    a, b = fit["logk"]["poroperm"]
    ax.scatter(cells["phi"], cells["logk"], s=6, color=blue, alpha=0.5, lw=0, label="upscaled cells")
    xs = np.linspace(0, 0.32, 10)
    ax.plot(xs, a + b * xs, color=accent, lw=2, label=f"log10 K = {a:.2f} + {b:.1f} phi")
    ax.set_xlabel("Porosity PHIF (v/v)")
    ax.set_ylabel("log10 KLOGH (mD)")
    ax.set_title("Poro-perm transform (K = transform + kriged residual)", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(color=C.GRIDLINE, lw=0.6)

    ax = axs[1, 0]
    y = np.arange(len(rows))
    for off, key, col, lab in ((-0.18, "rmse_kriged", blue, "kriged from the other wells"),
                               (0.18, "rmse_trend", "#9dc8f7", "vertical trend only")):
        ax.barh(y + off, [r[key] for r in rows], height=0.34, color=col, label=lab)
    ax.set_yticks(y, [f"{r['well']} ({r['n']})" for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Porosity RMSE at the held-out well's cells (v/v)")
    ax.legend(fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title("Leave-one-well-out check (cells in brackets)", fontsize=10, loc="left", pad=22)
    ax.grid(axis="x", color=C.GRIDLINE, lw=0.6)

    kl = int(np.bincount(cells["k"], minlength=g.nz).argmax())
    ax = axs[1, 1]
    has = g.actnum[kl]
    pc = C.draw_cells(ax, g, out["poro"][kl], np.full(has.shape, kl), has, cmap=C.CMAP_PORO, clim=C.PORO_RANGE)
    C.style_map(ax, g)
    C.draw_wells(ax, wells, labels=False)
    s = cells["k"] == kl
    ax.scatter(cells["x"][s], cells["y"][s], c=cells["phi"][s], cmap=C.CMAP_PORO, vmin=C.PORO_RANGE[0],
               vmax=C.PORO_RANGE[1], s=22, edgecolors="white", linewidths=1, zorder=8)
    ax.set_title(f"Kriged porosity, layer K {kl + 1}; dots: upscaled log cells", fontsize=10, loc="left")
    C.add_colorbar(fig, pc, ax, "Porosity (v/v)")

    ax = axs[1, 2]
    m = g.actnum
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
    ax.grid(color=C.GRIDLINE, lw=0.6)
    fig.suptitle(f"Volve Hugin Fm: properties kriged from {len(set(cells['well']))} wells' CPI logs on the grid "
                 "built from the 2014 horizons", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  wrote {path}")


def fig_maps(g, out, cells, wells, path):
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
    kl = int(np.bincount(cells["k"], minlength=g.nz).argmax())
    has = g.actnum[kl]
    kmap = np.full(has.shape, kl)
    cat = ListedColormap(["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
                          "#a39e96"])
    panels = [("PORO", out["poro"][kl], C.CMAP_PORO, dict(clim=C.PORO_RANGE)),
              ("PERMX = PERMY (mD), expected K", 10 ** out["logk"][kl], C.CMAP_PERM, dict(norm=LogNorm(0.1, 1e4))),
              ("PERMX median (mD)", 10 ** out["logk_median"][kl], C.CMAP_PERM, dict(norm=LogNorm(0.1, 1e4))),
              ("PERMZ (mD)", 10 ** out["logkz"][kl], C.CMAP_PERM, dict(norm=LogNorm(0.01, 1e4))),
              ("NTG", out["ntg"][kl], C.CMAP_PORO, dict(clim=(0, 1))),
              ("SWL", out["swl"][kl], C.CMAP_PORO, dict(clim=(0.05, 0.5))),
              ("Porosity kriging SD", out["poro_sd"][kl], C.CMAP_PERM, dict(clim=(0, 0.06))),
              ("FIPNUM (fault blocks)", out["fipnum"][kl], cat, dict(norm=BoundaryNorm(np.arange(0.5, 10), 9)))]
    fig, axs = plt.subplots(2, 4, figsize=(20, 9.6))
    for ax, (title, v, cmap, kw) in zip(axs.ravel(), panels):
        ok = has & np.isfinite(v)
        pc = PolyCollection(C.face_xy(g, kmap)[ok], array=v[ok], cmap=cmap, edgecolors="face", linewidths=0.3,
                            rasterized=True, norm=kw.get("norm"))
        if "clim" in kw:
            pc.set_clim(*kw["clim"])
        ax.add_collection(pc)
        C.style_map(ax, g)
        C.draw_wells(ax, wells, labels=False)
        ax.set_title(title, fontsize=11, loc="left")
        cb = fig.colorbar(pc, ax=ax, shrink=0.75, pad=0.02)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7)
    fig.suptitle(f"Volve grid from the 2014 horizons, layer K {kl + 1}: properties kriged from the CPI logs",
                 x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  wrote {path}")


LABELS = {"poro": "porosity", "ntg": "NTG", "vsh": "VSH", "poro_net": "net porosity", "lkvkh": "log10 kv/kh",
          "logk": "log10 K", "logk_net": "log10 net K", "logk_median": "log10 K"}


def main():
    D = C.MODEL_DIR
    g = CornerPointGrid.from_files(D / "GRID.grdecl")
    g.mask = g.actnum
    fip = read_grdecl(D / "FIPNUM.grdecl")["FIPNUM"].reshape(g.shape)
    print(f"Grid {g.nx} x {g.ny} x {g.nz}, {int(g.actnum.sum()):,} active cells")

    print("Reading CPI logs and placing them in the grid ...")
    s = well_samples()
    cells, sample_cell = upscale(g, g.actnum, s, KOPT)
    for w in sorted(set(s["well"]) - set(cells["well"])):
        print(f"  {w}: no samples inside the model")
    print(f"  {len(cells['k']):,} cells from {int((sample_cell >= 0).sum()):,} of {len(sample_cell):,} samples, "
          f"{len(set(cells['well']))} wells; {int((cells['ntg'] > 0).sum()):,} cells hold net sand")

    print("Kriging ...")
    out, fit = krige_properties(g, cells)
    for name, f in fit.items():
        m = f["model"]
        (a, ra, va), (b, rb, _) = m["structs"]
        extra = f"; transform {f['poroperm'][0]:.2f} + {f['poroperm'][1]:.2f} phi" if "poroperm" in f else ""
        print(f"  {LABELS[name]:13s} var {m['var']:.4f}: nugget {m['nugget'] / m['var']:.2f}, "
              f"strat {a / m['var']:.2f} ({ra:.0f} m x {va:.1f} lay), zonal {b / m['var']:.2f} ({rb:.0f} m){extra}")
    m = g.actnum
    pv = cell_volume(g) * out["poro"]
    means = dict(
        poro_bulk_weighted=float((cell_volume(g) * out["poro"])[m].sum() / cell_volume(g)[m].sum()),
        ntg=float(out["ntg"][m].mean()), vsh=float(out["vsh"][m].mean()),
        k_arith_cells=float((10 ** out["logk"][m]).mean()), k_median_geo=float(10 ** out["logk_median"][m].mean()),
        k_arith_log_cells=float((10 ** cells["logk"]).mean()), k_geo_log_cells=float(10 ** cells["logk"].mean()),
        kvkh_geo=float(10 ** out["lkvkh"][m].mean()), swl=float(out["swl"][m].mean()))
    for k_, v in means.items():
        print(f"  {k_:20s} {v:10.3f}")
    a, b, lo, hi = swirr_fit()
    print(f"  SWL = {a:.3f} + {b:.3f} log10 K (15/9-19 A SWIRR, net samples), clipped {lo:.3f}-{hi:.3f}")

    print("Leave-one-well-out cross-validation ...")
    rows, cv = cross_validate(g, cells)
    print(f"  {'held-out RMSE':13s} {'kriged':>7s} {'trend':>7s} {'spread':>7s} cells")
    for name, d in cv.items():
        print(f"  {LABELS[name]:13s} {d['kriged']:7.3f} {d.get('trend', np.nan):7.3f} {d['spread']:7.3f} {d['n']}")

    z = lambda a: np.where(m, a, 0.0)  # noqa: E731
    files = [
        ("PORO.grdecl", "PORO", z(out["poro"]), "Effective porosity PHIF (gross), kriged; use without NTG"),
        ("PERMX.grdecl", "PERMX", z(10 ** out["logk"]), "Horizontal permeability (mD): expected K of each cell "
         "(lognormal back-transform of kriged log10 K); cells with logs: arithmetic mean of KLOGH"),
        ("PERMY.grdecl", "PERMY", z(10 ** out["logk"]), "PERMY = PERMX"),
        ("PERMZ.grdecl", "PERMZ", z(10 ** out["logkz"]), "Vertical permeability (mD) = PERMX x kv/kh, kv/kh = "
         "harmonic / arithmetic KLOGH per cell, kriged"),
        ("SWL.grdecl", "SWL", z(out["swl"]), f"SWL = {a:.3f} + {b:.3f} log10 K (median K): SWIRR vs KLOGH in the "
         "15/9-19 A CPI, net samples"),
        ("NTG.grdecl", "NTG", z(out["ntg"]), f"Net-to-gross, net = PHIF >= {P['net_phif_min']} and VSH <= "
         f"{P['net_vsh_max']}; use with PORO_NET and PERMX_NET, not with PORO"),
        ("PORO_NET.grdecl", "PORO", z(out["poro_net"]), "Net porosity (PHIF over net samples), for use with NTG"),
        ("PERMX_NET.grdecl", "PERMX", z(10 ** out["logk_net"]), "Net horizontal permeability (mD), for use with NTG"),
        ("VSH.grdecl", "VSH", z(out["vsh"]), "Shale volume VSH, kriged (for maps and QC)"),
    ]
    for fname, kw, v, note in files:
        write_property(D / fname, kw, v, note="for GRID.grdecl, written by Volve_field_data/src/property_model.py\n"
                       + note)
    print(f"  wrote {', '.join(f for f, *_ in files)}")
    np.savez_compressed(D / "properties.npz", **out, fipnum=fip, actnum=m, well_cells=cells["flat"],
                        well_names=cells["well"], cell_phi=cells["phi"], cell_logk=cells["logk"])
    summary = dict(
        ncells=int(len(cells["k"])), nwells=len(set(cells["well"])),
        wells=sorted(set(cells["well"])), skipped=sorted(set(s["well"]) - set(cells["well"])),
        variograms={n: dict(var=f["model"]["var"], nugget=f["model"]["nugget"],
                            structs=[[a_, h, None if not np.isfinite(v) else v] for a_, h, v in f["model"]["structs"]])
                    for n, f in fit.items()},
        poroperm=list(fit["logk"]["poroperm"]), swl=[a, b, lo, hi], means=means, cvsum=cv,
        pore_volume_rm3=float(pv[m].sum()), bulk_volume_rm3=float(cell_volume(g)[m].sum()),
        cv=[{k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in r.items()} for r in rows])
    (D / "property_summary.json").write_text(json.dumps(summary, indent=1))
    wells = C.load_wells()
    fig_qc(g, cells, fit, out, rows, wells, D / "property_qc.png")
    fig_maps(g, dict(out, fipnum=fip), cells, wells, D / "property_maps.png")


def cell_volume(g):
    """Cell bulk volume (m3): column area (from the pillar spacing) x thickness. The pillars are vertical,
    so every column of the grid has the same area."""
    X, Y, _ = g.corners()
    ax_ = np.hypot(X[0, 0, 0, 0, 1, 1] - X[0, 0, 0, 0, 0, 0], Y[0, 0, 0, 0, 1, 1] - Y[0, 0, 0, 0, 0, 0])
    ay_ = np.hypot(X[0, 0, 0, 1, 0, 0] - X[0, 0, 0, 0, 0, 0], Y[0, 0, 0, 1, 0, 0] - Y[0, 0, 0, 0, 0, 0])
    return ax_ * ay_ * np.clip(g.thickness(), 0, None)


if __name__ == "__main__":
    main()
