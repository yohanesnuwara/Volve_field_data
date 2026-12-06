"""Step 2: the Volve oil's PVT, from the laboratory reports only (input_data/pvt_lab/volve_pvt_lab.yaml).

  1. Characterise the 15/9-19 SR DST 1 reservoir fluid (Hugin, crest, composition to C20+) for the Peng-Robinson
     EOS (resim.fluids): defined components to C5, C6..C19 from their lab M and SG, C20+ split by a gamma
     distribution, lumped to 15 components.
  2. Tune the EOS to that sample's bubble point, CME, differential liberation and single flash (one multiplier each
     on Tc, Pc, omega of the C7+ pseudo-components, the C1-heavy interaction, a temperature-dependent volume
     shift), then the LBC viscosity to its viscosity data (critical-volume multiplier). The same is done with SRK
     as a check on the choice of Peng-Robinson.
  3. Blind test: the same characterisation and multipliers on 15/9-19 A DST 2A (Hugin, 200 m deeper,
     composition to C10+) against its own bubble point, CME and flash.
  4. Grading: isothermal gravity-chemical equilibrium from 19 SR's depth down to 19 A's: does gravity explain
     the drop in bubble point with depth?
  5. Black-oil tables for resim at the model's reservoir temperature, through the two-stage separator of the
     F-4 report (35 bar / 35 C, then 1 atm / 15 C): saturated (p, Rs, Bo, mu_o), gas (p, Bg, mu_g), co, c_mu.
     Oil viscosity, co and c_mu come from 19 SR's own measurements where they exist (LBC cannot follow its
     viscosity curve). A 19 A table is written as an option for a second PVT region (east block, deep): the same
     EOS with only the C1-heavy interaction refitted so it honours 19 A's lab bubble point.

The F-4 MDT oil is from the Heather sand (a separate, overpressured compartment) and mud-contaminated, so it is not
used for the fluid; only its separator conditions are. Nothing is taken from Volve's own simulation model.

Writes output_data/pvt/: pvt_oil.csv, pvt_gas.csv (base), pvt_oil_19a.csv, pvt_gas_19a.csv (region option),
eos_components.csv, pvt_summary.json, pvt_qc.png

Usage: uv run src/pvt_model.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import brentq, least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import plt  # noqa: E402
from resim.fluids import characterize as ch  # noqa: E402
from resim.fluids import experiments as ex  # noqa: E402
from resim.fluids.eos import P_STD, T_STD  # noqa: E402

LAB = yaml.safe_load((C.IN / "pvt_lab" / "volve_pvt_lab.yaml").read_text())["samples"]
SR, A = LAB["19SR_DST1"], LAB["19A_DST2A"]
STAGES = [tuple(s) for s in LAB["F4_MDT"]["separator_test"]["stages"]]
GROUPS = [("C6", 6, 6), ("C7-C9", 7, 9), ("C10-C13", 10, 13), ("C14-C19", 14, 19), ("C20-C29", 20, 29),
          ("C30+", 30, None)]
FORM = "pr78"                       # base EOS (case_inputs.yaml pvt_eos); "srk" is run as a check
TUNED = ("C7-C9", "C10-C13", "C14-C19", "C20-C29", "C30+")     # pseudo-components whose Tc, Pc, omega are tuned
# Tuning (a choice, see case_inputs.yaml pvt_eos): ONE multiplier each on Tc, Pc, omega of all C7+ pseudo-components
# (so their order with molar mass is kept), the Chueh-Prausnitz A of the C1-heavy BIPs, and dshift, the temperature
# dependence of the characterised fractions' volume shifts (dc_i/dT = dshift * 1e-3 * b_i per K; a constant
# Peneloux shift gives the residual oil half the thermal expansion the lab measured from 15 to 106 C).
# The multipliers carry a soft penalty toward 1 (PRIOR_SD), so they move only as far as the data need.
PARAMS = ["tc_mult", "pc_mult", "w_mult", "kij_c1_A", "dshift"]
BOUNDS = ([0.90, 0.90, 0.80, 0.0, -1.0], [1.10, 1.10, 1.20, 0.25, 1.0])
X0 = [1.0, 1.0, 1.0, 0.18, 0.0]
PRIOR_SD = [0.03, 0.03, 0.06, None, None]
VISC_GROUPS = {"C7+": ("C7-C9", "C10-C13", "C14-C19", "C20-C29", "C30+")}   # LBC Vc multiplier (gas viscosity,
# temperature correction and the 19 A option; the base oil viscosity comes from the lab curve, see lab_viscosity)


def build(sample, form=FORM, n_split_alpha=1.0):
    rows = ch.expand([tuple(r) for r in sample["composition"]], plus_split=dict(alpha=n_split_alpha))
    return ch.fluid(ch.lump(rows, GROUPS), form=form)


def mid(a):
    return 0.5 * (a[0] + a[1])


def tuned(base, x):
    """Apply the multipliers (PARAMS order) to the untouched characterisation base = (fluid, z)."""
    fl0, z = base
    tc, pc, w = fl0.tc.copy(), fl0.pc.copy(), fl0.omega.copy()
    i = [fl0.names.index(n) for n in TUNED if n in fl0.names]
    tc[i] *= x[0]
    pc[i] *= x[1]
    w[i] *= x[2]
    fl = fl0.copy(tc=tc, pc=pc, omega=w, kij=ch.default_kij(fl0.names, fl0.vc, cp_a=x[3]))
    ch.fit_shifts(fl)
    fl.shift_dt = np.where(np.isfinite(fl.sg), x[4] * 1e-3 * fl.b(), 0.0)
    fl._cache_t = None
    return fl, z


def order_check(fl):
    """Tc and omega must rise with molar mass over all characterised fractions, and Pc fall over the tuned C7+
    ones (between C6 and C7 Pc can rise: the C7 cut's aromatics, SG 0.742 against 0.669)."""
    i = np.flatnonzero(np.isfinite(fl.sg))
    i = i[np.argsort(fl.mw[i])]
    j = [fl.names.index(n) for n in TUNED if n in fl.names]
    return bool(np.all(np.diff(fl.tc[i]) > 0) and np.all(np.diff(fl.omega[i]) > 0) and np.all(np.diff(fl.pc[j]) < 0))


def predict(fl, z, s, flash_t=15.0):
    t = s["temperature"]
    pb, v = ex.cme(fl, z, t, s["cme"]["p"])
    out = dict(pb=pb, cme=v)
    if "dl" in s:
        d = ex.differential_liberation(fl, z, t, s["dl"]["p"][1:])
        out["dl"] = d
    out["flash"] = ex.single_flash(fl, z, s["single_flash"].get("flash_temperature", flash_t))
    out["rho_pb"] = fl.density(z, pb, t + 273.15, "liq")
    out["bo_pb"] = fl.molar_volume(z, pb, t + 273.15, "liq")[0] / out["flash"]["sto_m3"]
    return out


def residuals(x, base, s):
    fl, z = tuned(base, x)
    try:
        r = predict(fl, z, s)
    except Exception:  # noqa: BLE001
        return np.full(64, 10.0)
    lab = s["cme"]
    res = [(r["pb"] - lab["pb"]) / 0.3]
    p, v = np.array(lab["p"]), np.array(lab["vrel"])
    res += list(np.where(p > lab["pb"], (r["cme"] - v) / 0.001, (r["cme"] - v) / 0.005))
    d, dl = r["dl"], s["dl"]
    n = min(len(d["p"]), len(dl["p"]))
    res += list((d["bod"][:n] - np.array(dl["bod"][:n])) / 0.005)
    res += list((d["rsd"][:n] - np.array(dl["rsd"][:n])) / 2.0)
    res += list((d["rho"][:n] / 1000 - np.array(dl["oil_density"][:n])) / 0.005)
    sf = s["single_flash"]
    res += [(r["flash"]["gor"] - sf["gor"]) / 0.5, (r["bo_pb"] - sf["bo_pb"]) / 0.002,
            (r["flash"]["sto_density"] / 1000 - sf["sto_density"]) / 0.001,
            (r["rho_pb"] / 1000 - sf["density_pb"]) / 0.002,
            (d["rho"][-1] / 1000 - dl["oil_density"][-1]) / 0.002]
    res += [(v - 1.0) / sd for v, sd in zip(x, PRIOR_SD) if sd is not None]
    return np.array(res)


def tune_viscosity(fl, z, s):
    """LBC critical-volume multipliers on C7-C19 and on C20+ (VISC_GROUPS), least squares in log viscosity against
    the sample's viscosity data (one phase above Pb; the differential-liberation oil below, as the lab measured)."""
    t = s["temperature"] + 273.15
    groups = [np.array([n in names for n in fl.names]) for names in VISC_GROUPS.values()]
    pb = ex.cme(fl, z, s["temperature"], [])[0]
    d = ex.differential_liberation(fl, z, s["temperature"], [p for p in s["viscosity"]["p"] if p < pb])
    comps = {round(p, 3): x for p, x in zip(d["p"], d["x"])}

    def mult(m):
        out = np.ones(fl.n)
        for g, v in zip(groups, m):
            out[g] = v
        return out

    def mu_at(m, p):
        x = z if p >= pb else comps[min(comps, key=lambda q: abs(q - p))]
        return fl.viscosity(x, p, t, "liq", mult(m))

    def res(m):
        return [np.log(mu_at(m, p) / mu) for p, mu in zip(s["viscosity"]["p"], s["viscosity"]["mu"])]
    f = least_squares(res, [1.0] * len(groups), bounds=([0.6] * len(groups), [1.6] * len(groups)))
    return f.x, mult(f.x), [mu_at(f.x, p) for p in s["viscosity"]["p"]]


def lab_undersaturated(s, p_hi):
    """co and c_mu of the sample from its own lab data between Pb and p_hi (log-linear least squares)."""
    pb = s["cme"]["pb"]
    p, v = np.array(s["cme"]["p"]), np.array(s["cme"]["vrel"])
    k = (p >= pb) & (p <= p_hi + 25)
    co = -np.polyfit(p[k] - pb, np.log(v[k]), 1)[0]
    pm, mu = np.array(s["viscosity"]["p"]), np.array(s["viscosity"]["mu"])
    k = (pm >= pb) & (pm <= p_hi + 25)
    cmu = np.polyfit(pm[k] - pb, np.log(mu[k]), 1)[0]
    return float(co), float(cmu)


def lab_viscosity(bo, fl, z, vc_mult, t_c):
    """Oil viscosity for the base table from 19 SR's measured curve (rolling ball, 106 C; below Pb the lab measured
    the differential-liberation oil, the same oil the table follows), read at the same p / Pb, times the LBC ratio
    mu(t_c) / mu(106 C) of the reservoir oil at Pb for the small temperature difference. LBC alone cannot follow
    this curve (it is 7 % low at Pb and twice as steep above it even with its Vc multipliers at their bounds)."""
    v = SR["viscosity"]
    p_lab, mu_lab = np.array(v["p"])[::-1], np.array(v["mu"])[::-1]
    pb_lab = SR["cme"]["pb"]
    t_lab = SR["temperature"]
    ratio = (fl.viscosity(z, bo["pb"], t_c + 273.15, "liq", vc_mult)
             / fl.viscosity(z, bo["pb"], t_lab + 273.15, "liq", vc_mult))
    below = p_lab <= pb_lab
    mu = np.exp(np.interp(bo["p"] * pb_lab / bo["pb"], p_lab[below], np.log(mu_lab[below]))) * ratio
    return mu, float(ratio)


def scaled_to_030(bo_a, fa, za, vc_mult):
    """19 A region option: the LBC oil viscosity scaled to the 19 A recombined sample's measurements (report 030,
    110 C, all above both saturation pressures): one factor, the mean ratio lab / LBC."""
    rc = A["recombined_030"]["viscosity"]
    t = A["temperature"] + 273.15
    k = [i for i, p in enumerate(rc["p"]) if p > bo_a["pb"]]
    f = float(np.exp(np.mean([np.log(rc["mu"][i] / fa.viscosity(za, rc["p"][i], t, "liq", vc_mult)) for i in k])))
    return bo_a["mu_o"] * f, f


def table_checks(bo):
    """Black-oil table sanity: Rs and Bo rise with pressure, and the total compressibility below Pb is positive
    (dBo/dp > Bg dRs/dp), otherwise a simulator can see negative compressibility on gas release."""
    p, rs, b = bo["p"][::-1], bo["rs"][::-1], bo["bo"][::-1]
    bg = np.interp(p, bo["p"][1:][::-1], bo["bg"][1:][::-1])
    dbo, drs = np.diff(b) / np.diff(p), np.diff(rs) / np.diff(p)
    return dict(rs_monotone=bool(np.all(np.diff(rs) > 0)), bo_monotone=bool(np.all(np.diff(b) > 0)),
                total_compressibility_positive=bool(np.all(bg[1:] * drs - dbo > 0)))


def model_temperature_and_depth():
    """Reservoir temperature at the HCPV-weighted mean depth of the static model's oil column, linear between the
    two Hugin DSTs (19 SR 106 C, 19 A 110 C)."""
    from resim.static.grdecl import CornerPointGrid
    import property_model as pm
    g = CornerPointGrid.from_files(C.MODEL_DIR / "GRID.grdecl")
    d = np.load(C.MODEL_DIR / "properties.npz")
    _, _, zc = g.cell_centers()
    fwl = C.case_inputs()["fwl_tvdss"]
    oil = g.actnum.astype(bool) & (zc < fwl)
    w = (pm.cell_volume(g) * d["poro"] * (1 - d["swl"]))[oil]
    h = float(np.sum(w * zc[oil]) / w.sum())
    h_sr, h_a = mid(SR["interval_tvdss"]), mid(A["interval_tvdss"])
    t = SR["temperature"] + (A["temperature"] - SR["temperature"]) * (h - h_sr) / (h_a - h_sr)
    return h, float(t)


# ----------------------------------------------------------------------------- figure
def fig_qc(fits, grad, bo, mu_fit, path):
    blue, orange, ink, green = "#257de0", "#f47230", C.INK, "#008a17"
    f = fits[FORM]
    sr, a = f["sr"], f["a"]
    fig = plt.figure(figsize=(16, 13))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.62])
    axs = [[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)]
    tag = FORM.upper()

    ax = axs[0][0]
    for s, r, col, lab in ((SR, sr, blue, "19 SR (tuned)"), (A, a, orange, "19 A (blind)")):
        ax.plot(s["cme"]["p"], s["cme"]["vrel"], "o", color=col, ms=5, label=f"{lab}: lab")
        ax.plot(s["cme"]["p"], r["cme"], "-", color=col, lw=1.6, label=f"{lab}: {tag}")
    ax.set_xlabel("Pressure (bar)")
    ax.set_ylabel("Relative volume V / Vsat")
    ax.set_title("Constant mass expansion", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False)

    dl, d = SR["dl"], sr["dl"]
    for ax, key, lab_key, tab_key, ylab in ((axs[0][1], "rsd", "rsd", "rs", "Gas in solution (Sm3 per m3 or Sm3 oil)"),
                                           (axs[0][2], "bod", "bod", "bo", "Oil volume factor (m3 per m3 or Sm3 oil)")):
        ax.plot(dl["p"], dl[lab_key], "o", color=blue, ms=5, label=f"19 SR differential liberation, 106 C: lab")
        ax.plot(d["p"], d[key], "-", color=blue, lw=1.6, label=f"19 SR differential liberation: {tag}")
        ax.plot(bo["p"], bo[tab_key], "--", color=ink, lw=1.4,
                label=f"black-oil table, {bo['t']:.1f} C, two-stage separator (per Sm3 stock-tank oil)")
        ax.set_xlabel("Pressure (bar)")
        ax.set_ylabel(ylab)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    axs[0][1].set_title("Solution gas: Rsd (lab basis) and Rs (simulator table)", loc="left", fontsize=10)
    axs[0][2].set_title("Oil formation volume factor: Bod and Bo", loc="left", fontsize=10)

    ax = axs[1][0]
    k = [i for i, v in enumerate(dl["bg"]) if v is not None]
    ax.plot(np.array(dl["p"])[k], np.array(dl["bg"], float)[k], "o", color=blue, ms=5, label="19 SR DL gas: lab")
    ax.plot(d["p"][1:], d["bg"][1:], "-", color=blue, lw=1.6, label=f"19 SR DL gas: {tag}")
    ax.set_yscale("log")
    ax.set_xlabel("Pressure (bar)")
    ax.set_ylabel("Gas formation volume factor Bg (m3/Sm3)")
    ax.set_title("Liberated gas volume factor", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False)

    ax = axs[1][1]
    ax.plot(SR["viscosity"]["p"], SR["viscosity"]["mu"], "o", color=blue, ms=5, label="19 SR: lab (106 C)")
    rc = A["recombined_030"]["viscosity"]
    ax.plot(rc["p"], rc["mu"], "o", color=orange, ms=5, label="19 A recombined (Psat 226.5, 110 C): lab")
    ax.plot(bo["p"], bo["mu_o_lbc"], ":", color=C.INK2, lw=1.4, label=f"LBC at {bo['t']:.1f} C (not used)")
    ax.plot(bo["p"], bo["mu_o"], "--", color=ink, lw=1.4, label=f"black-oil table: lab curve at {bo['t']:.1f} C")
    pu = np.array([bo["pb"], SR["reservoir_pressure"]])
    ax.plot(pu, bo["mu_o"][0] * np.exp(bo["cmu"] * (pu - bo["pb"])), "--", color=ink, lw=1.4)
    ax.set_xlabel("Pressure (bar)")
    ax.set_ylabel("Oil viscosity (cP)")
    ax.set_title("Oil viscosity", loc="left", fontsize=10)
    ax.set_ylim(0.3, None)
    ax.legend(fontsize=7.5, frameon=False)

    ax = axs[1][2]
    ax.plot(grad["pb"], grad["depth"], "-", color=blue, lw=2, label="gravity grading from 19 SR (EOS)")
    ax.plot([SR["cme"]["pb"]], [mid(SR["interval_tvdss"])], "o", color=blue, ms=8, label="19 SR DST 1: lab")
    ax.plot([A["cme"]["pb"]], [mid(A["interval_tvdss"])], "o", color=orange, ms=8, label="19 A DST 2A: lab")
    fwl = C.case_inputs()["fwl_tvdss"]
    ax.axhline(fwl, color=green, ls="--", lw=1, label=f"free-water level {fwl:,.0f} m")
    ax.invert_yaxis()
    ax.set_xlabel("Bubble point (bar)")
    ax.set_ylabel("Depth (m TVDSS)")
    ax.set_title("Bubble point with depth", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    ax = fig.add_subplot(gs[2, :])
    ax.axis("off")
    q = [("Bubble point (bar)", "pb", lambda s: s["cme"]["pb"], 1),
         ("Single-flash GOR (Sm3/Sm3)", "gor", lambda s: s["single_flash"]["gor"], 1),
         ("Bo at Pb, single flash (m3/Sm3)", "bo_pb", lambda s: s["single_flash"]["bo_pb"], 1),
         ("Stock-tank oil density (kg/m3)", "sto", lambda s: s["single_flash"]["sto_density"], 1000),
         ("Oil density at Pb (kg/m3)", "rho", lambda s: s["single_flash"]["density_pb"], 1000)]

    def val(r, key):
        return {"pb": r["pb"], "gor": r["flash"]["gor"], "bo_pb": r["bo_pb"], "sto": r["flash"]["sto_density"],
                "rho": r["rho_pb"]}[key]

    def fmt(v):
        return f"{v:.3f}" if v < 10 else f"{v:.1f}"
    cell = [[name, fmt(lab(SR) * m), fmt(val(sr, key)), fmt(val(fits["srk"]["sr"], key)), fmt(lab(A) * m),
             fmt(val(a, key)), fmt(val(fits["srk"]["a"], key))] for name, key, lab, m in q]
    tb = ax.table(cellText=cell, colLabels=["", "19 SR lab", f"19 SR {tag} (tuned)", "19 SR SRK (tuned)", "19 A lab",
                                            f"19 A {tag} (blind)", "19 A SRK (blind)"],
                  cellLoc="right", colLoc="right", colWidths=[0.22] + [0.13] * 6, bbox=[0, 0, 1, 0.86])
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    for (row, col), c in tb.get_celld().items():
        c.set_edgecolor(C.GRIDLINE)
        if col == 0:
            c.set_text_props(ha="left")
    ax.set_title(f"Tuned on 19 SR, tested blind on 19 A: {tag} (base) and SRK (check)", loc="left", fontsize=10)
    fig.suptitle(f"Volve Hugin oil: {tag} equation of state from the 19 SR and 19 A DST reports", x=0.01, ha="left",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  wrote {path}")


def fit(form):
    """Characterise and tune on 19 SR with one EOS form, then the blind test on 19 A."""
    base_sr = build(SR, form)
    fl, z = base_sr
    r0 = predict(fl, z, SR)
    fit_ = least_squares(residuals, X0, args=(base_sr, SR), bounds=BOUNDS, diff_step=1e-3, x_scale=0.05,
                         max_nfev=200)
    x = fit_.x
    fl, z = tuned(base_sr, x)
    sr = predict(fl, z, SR)
    vcm, vc_mult, mu_fit = tune_viscosity(fl, z, SR)
    base_a = build(A, form)
    fa, za = tuned(base_a, x)
    a = predict(fa, za, A)
    # 19 A region option: honour its own lab bubble point by refitting only the C1-heavy interaction (case_inputs.yaml
    # pvt_region_option); every other parameter stays as tuned on 19 SR
    t_a = A["temperature"] + 273.15

    def pb_miss(cp_a):
        xx = x.copy()
        xx[PARAMS.index("kij_c1_A")] = cp_a
        fr, zr = tuned(base_a, xx)
        return fr.bubble_point(zr, t_a) - A["cme"]["pb"]
    xr, ar, far, zar = None, None, None, None
    if form == FORM:                                    # the region option is built with the base EOS only
        i = PARAMS.index("kij_c1_A")
        lo, hi = (BOUNDS[0][i], x[i]) if a["pb"] > A["cme"]["pb"] else (x[i], BOUNDS[1][i])
        xr = x.copy()
        xr[i] = brentq(pb_miss, lo, hi)
        far, zar = tuned(base_a, xr)
        ar = predict(far, zar, A)
    k = len(PRIOR_SD) - PRIOR_SD.count(None)
    return dict(form=form, fl=fl, z=z, x=x, rms=float(np.sqrt(np.mean(fit_.fun[:-k] ** 2))), r0=r0, sr=sr, a=a,
                vcm=vcm, vc_mult=vc_mult, mu_fit=mu_fit, fa=fa, za=za, ordered=order_check(fl),
                x_19a=xr, a_region=ar, fa_region=far, za_region=zar)


def report(f):
    sr, a = f["sr"], f["a"]
    print(f"  {f['form']}: untuned Pb {f['r0']['pb']:.1f}; tuned " + ", ".join(f"{n} {v:.3f}" for n, v in
                                                                             zip(PARAMS, f["x"]))
          + f"; data rms {f['rms']:.2f}; Tc/Pc/omega in order with M: {f['ordered']}")
    print(f"    19 SR: Pb {sr['pb']:.1f} (lab {SR['cme']['pb']}), GOR {sr['flash']['gor']:.1f} "
          f"(lab {SR['single_flash']['gor']}), Bo {sr['bo_pb']:.3f} (lab {SR['single_flash']['bo_pb']}), STO "
          f"{sr['flash']['sto_density']:.1f}; LBC Vc multipliers {np.round(f['vcm'], 3).tolist()}")
    print(f"    19 A blind: Pb {a['pb']:.1f} (lab {A['cme']['pb']}), GOR {a['flash']['gor']:.1f} "
          f"(lab {A['single_flash']['gor']}), Bo {a['bo_pb']:.3f} (lab {A['single_flash']['bo_pb']}), STO "
          f"{a['flash']['sto_density']:.1f} (lab {A['single_flash']['sto_density'] * 1000:.1f})")


def gas_table(fl, z, pb, t_c, vc_mult):
    """Gas table to 500 bar: the first liberated gas below Pb, as one phase above."""
    t_k = t_c + 273.15
    gas = fl.flash(z, pb - 1.0, t_k).y
    sep_g = ex.separator(fl, gas, STAGES)
    pg = np.r_[np.geomspace(1.01325, 20, 6)[:-1], np.arange(20, 501, 10.0)]
    bg = np.array([fl.molar_volume(gas, p, t_k, "vap")[0] / sep_g["gas_sm3"] for p in pg])
    mug = np.array([fl.viscosity(gas, p, t_k, "vap", vc_mult) for p in pg])
    return np.column_stack([pg, bg, mug])


def write_oil(path, bo, header):
    tab = np.column_stack([bo["p"][::-1], bo["rs"][::-1], bo["bo"][::-1], bo["mu_o"][::-1]])
    tab[0, 1] = 0.0
    np.savetxt(path, tab, fmt="%.5f", delimiter=",", header=header + "\np,rs,bo,muo", comments="")


def main():
    out = C.PVT_DIR
    out.mkdir(parents=True, exist_ok=True)
    fl0, _ = build(SR)
    print(f"19 SR characterised: {fl0.n} components: {', '.join(fl0.names)}")
    print("Tuning to 19 SR (Pb, CME, DL, single flash), blind test on 19 A ...")
    fits = {}
    for form in (FORM, "srk"):
        fits[form] = fit(form)
        report(fits[form])
    f = fits[FORM]
    fl, z, x, sr, a, vc_mult = f["fl"], f["z"], f["x"], f["sr"], f["a"], f["vc_mult"]

    print("Gravity grading from 19 SR ...")
    h0, h1 = mid(SR["interval_tvdss"]), mid(A["interval_tvdss"])
    depths = np.linspace(2750, 3150, 17)
    gr = ex.grading(fl, z, SR["reservoir_pressure"], h0, SR["temperature"], depths)
    grad = dict(depth=depths.tolist(), p=[p for p, _ in gr],
                pb=[fl.bubble_point(zz, SR["temperature"] + 273.15) for _, zz in gr])
    pb_at_a = float(np.interp(h1, depths, grad["pb"]))
    print(f"  Pb at 19 A's depth {h1:.0f} m: {pb_at_a:.1f} bar by gravity alone (lab {A['cme']['pb']}); "
          f"at the crest 2,750 m {grad['pb'][0]:.1f}, at the FWL {np.interp(3120, depths, grad['pb']):.1f}")

    print("Black-oil tables ...")
    h_res, t_res = model_temperature_and_depth()
    p_init = SR["reservoir_pressure"]                   # 328 bar at 19 SR, initial (DST 1, 1993)
    print(f"  oil column HCPV-weighted depth {h_res:.0f} m TVDSS -> {t_res:.1f} C; undersaturated range Pb to "
          f"{p_init:.0f} bar")
    pres = np.r_[1.01325, 5.0, 10.0, 15.0, np.arange(20, 300, 10.0)]
    bo = ex.black_oil(fl, z, t_res, pres, STAGES, mu_vc_mult=vc_mult, p_under=p_init)
    bo["t"] = t_res
    co_lab, cmu_lab = lab_undersaturated(SR, p_init)
    bo["mu_o_lbc"] = bo["mu_o"].copy()
    bo["mu_o"], t_ratio = lab_viscosity(bo, fl, z, vc_mult, t_res)
    bo["co_eos"], bo["cmu_lbc"] = bo["co"], bo["cmu"]
    bo["co"], bo["cmu"] = co_lab, cmu_lab               # measured on this fluid (CME and viscosity, Pb to p_init)
    print(f"  oil viscosity from the 19 SR lab curve, x {t_ratio:.3f} for {SR['temperature']:.0f} -> {t_res:.1f} C")
    print(f"  19 SR fluid at {t_res:.1f} C: Pb {bo['pb']:.1f}, Rsi {bo['rsi']:.1f}, Bob {bo['bob']:.3f}, "
          f"mu_ob {bo['mu_o'][0]:.3f}, STO {bo['sto_density']:.1f}, gas gravity {bo['gas_gravity']:.3f}")
    print(f"  above Pb (used: lab): co EOS {bo['co_eos']:.2e} / lab {co_lab:.2e} per bar; c_mu LBC "
          f"{bo['cmu_lbc']:.2e} / lab {cmu_lab:.2e} per bar")
    checks = table_checks(bo)
    print(f"  table checks: {checks}")
    zres = gr[int(np.argmin(np.abs(depths - h_res)))][1]
    bo_g = ex.black_oil(fl, zres, t_res, pres, STAGES, mu_vc_mult=vc_mult, p_under=p_init)
    print(f"  graded fluid at {h_res:.0f} m: Pb {bo_g['pb']:.1f}, Rsi {bo_g['rsi']:.1f}, Bob {bo_g['bob']:.3f}")
    # option for a second PVT region (east block, deep): the 19 A fluid through the same tuned EOS, at its own T
    t_a = A["temperature"]
    ar = f["a_region"]
    print(f"  19 A region: C1-heavy CP A {x[PARAMS.index('kij_c1_A')]:.4f} -> {f['x_19a'][PARAMS.index('kij_c1_A')]:.4f} "
          f"for its lab Pb: Pb {ar['pb']:.1f} (lab {A['cme']['pb']}), GOR {ar['flash']['gor']:.1f} "
          f"(lab {A['single_flash']['gor']}), Bo {ar['bo_pb']:.4f} (lab {A['single_flash']['bo_pb']})")
    fa, za = f["fa_region"], f["za_region"]
    bo_a = ex.black_oil(fa, za, t_a, pres, STAGES, mu_vc_mult=vc_mult, p_under=A["reservoir_pressure_initial"])
    bo_a["mu_o"], f030 = scaled_to_030(bo_a, fa, za, vc_mult)
    print(f"  19 A viscosity: LBC x {f030:.3f} to match the report 030 recombined-sample data")
    print(f"  19 A fluid (region option) at {t_a:.0f} C: Pb {bo_a['pb']:.1f}, Rsi {bo_a['rsi']:.1f}, "
          f"Bob {bo_a['bob']:.3f}, mu_ob {bo_a['mu_o'][0]:.3f}; checks {table_checks(bo_a)}")
    bs = ex.black_oil(fits["srk"]["fl"], fits["srk"]["z"], t_res, pres, STAGES, mu_vc_mult=fits["srk"]["vc_mult"],
                      p_under=p_init)
    print(f"  SRK check at {t_res:.1f} C: Pb {bs['pb']:.1f}, Rsi {bs['rsi']:.1f}, Bob {bs['bob']:.3f}, "
          f"mu_ob {bs['mu_o'][0]:.3f}")

    hdr = "# {} black-oil table, {} EOS tuned to 15/9-19 SR DST 1, {:.1f} C, separator {} (src/pvt_model.py)"
    write_oil(out / "pvt_oil.csv", bo, hdr.format("19 SR (base)", FORM.upper(), t_res, STAGES))
    write_oil(out / "pvt_oil_19a.csv", bo_a, hdr.format("19 A (region option)", FORM.upper(), t_a, STAGES)
              .replace("tuned to 15/9-19 SR DST 1", "tuned to 15/9-19 SR DST 1, C1-heavy BIP refitted to 19 A's lab Pb"))
    np.savetxt(out / "pvt_gas.csv", gas_table(fl, z, bo["pb"], t_res, vc_mult), fmt="%.6g", delimiter=",",
               header="p,bg,mug", comments="")
    np.savetxt(out / "pvt_gas_19a.csv", gas_table(fa, za, bo_a["pb"], t_a, vc_mult), fmt="%.6g",
               delimiter=",", header="p,bg,mug", comments="")
    with open(out / "eos_components.csv", "w") as fh:
        fh.write(f"# {FORM.upper()} EOS, tuned to 15/9-19 SR DST 1 (src/pvt_model.py); shift c at 15 C in m3/kmol, "
                 "shift_dt in m3/(kmol K)\n")
        fh.write("name,z,mw,tc_K,pc_bar,omega,vc_m3_kmol,shift,shift_dt,lbc_vc_mult,kij_C1\n")
        c1 = fl.names.index("C1")
        for i, n in enumerate(fl.names):
            fh.write(f"{n},{z[i]:.6f},{fl.mw[i]:.3f},{fl.tc[i]:.3f},{fl.pc[i]:.4f},{fl.omega[i]:.5f},{fl.vc[i]:.5f},"
                     f"{fl.shift[i]:.6f},{fl.shift_dt[i]:.3e},{vc_mult[i]:.4f},{fl.kij[c1, i]:.5f}\n")

    def res_row(r):
        return dict(pb=r["pb"], gor=r["flash"]["gor"], bo_pb=r["bo_pb"], sto=r["flash"]["sto_density"],
                    rho_pb=r["rho_pb"])
    summary = dict(
        fluid=f"15/9-19 SR DST 1 (Hugin), {FORM.upper()} EOS tuned; black-oil through the F-4 report's two-stage "
              "separator",
        separator_stages=STAGES, temperature_c=t_res, hcpv_depth_tvdss=h_res, p_under_max=p_init,
        pb=bo["pb"], rsi=bo["rsi"], bob=bo["bob"], mu_ob=float(bo["mu_o"][0]), co=bo["co"], cmu=bo["cmu"],
        co_source="19 SR CME, Pb to p_under_max (EOS: %.2e)" % bo["co_eos"],
        cmu_source="19 SR viscosity data, Pb to p_under_max (LBC: %.2e)" % bo["cmu_lbc"],
        mu_o_source="19 SR measured viscosity at the same p / Pb, x %.3f (LBC temperature ratio)" % t_ratio,
        sto_density=bo["sto_density"], gas_gravity=bo["gas_gravity"],
        gas_density_std=bo["gas_density_std"], table_checks=checks,
        tuning=dict(zip(PARAMS, map(float, x))), lbc_vc_mult=dict(zip(VISC_GROUPS, map(float, f["vcm"]))),
        data_rms=f["rms"], properties_ordered=f["ordered"],
        fit_19sr=res_row(sr), blind_19a=res_row(a),
        srk_check=dict(tuning=dict(zip(PARAMS, map(float, fits["srk"]["x"]))), data_rms=fits["srk"]["rms"],
                       fit_19sr=res_row(fits["srk"]["sr"]), blind_19a=res_row(fits["srk"]["a"]),
                       table=dict(pb=bs["pb"], rsi=bs["rsi"], bob=bs["bob"], mu_ob=float(bs["mu_o"][0]))),
        region_19a=dict(kij_c1_A=float(f["x_19a"][PARAMS.index("kij_c1_A")]), fit_19a=res_row(ar),
                        temperature_c=t_a, pb=bo_a["pb"], rsi=bo_a["rsi"], bob=bo_a["bob"], mu_scale_to_030=f030,
                        mu_ob=float(bo_a["mu_o"][0]), co=bo_a["co"], cmu=bo_a["cmu"],
                        sto_density=bo_a["sto_density"], gas_density_std=bo_a["gas_density_std"]),
        grading=dict(grad, pb_at_19a_depth=pb_at_a),
        graded_at_hcpv_depth=dict(pb=bo_g["pb"], rsi=bo_g["rsi"], bob=bo_g["bob"]),
        produced_gor_note="Volve produced GOR 140-160 Sm3/Sm3 from first oil (Volve_production_data.csv)")
    (out / "pvt_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    fig_qc(fits, grad, bo, f["mu_fit"], out / "pvt_qc.png")


if __name__ == "__main__":
    main()
