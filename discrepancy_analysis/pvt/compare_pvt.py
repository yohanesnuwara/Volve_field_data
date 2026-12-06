"""PVT discrepancy analysis: our agent-built Volve PVT (src/pvt_model.py -> output_data/pvt) against the Whitson AS
whitsonPVT model in Volve-Fluid-Model-Development/ (github.com/WhitsonAS/Volve-Fluid-Model-Development).

  1. Read their exports: Eclipse 300 EOS (Reservoir Model.ecl), Eclipse 100 black-oil table (Extrapolated-BOT.ecl),
     RSVD table (ECL-RSVD-Data.inc).
  2. Engine check: run THEIR 8-component EOS in OUR engine (resim.fluids) and compare with the numbers their
     software exported (Pb, Rsi, Bo, densities, viscosity). Agreement means differences below are inputs, not code.
  3. Decompose the Rsi difference: fluid sample (F-4 MDT, Heather, decontaminated vs 15/9-19 SR DST, Hugin) and
     separator (their single stage vs our two-stage), each EOS through both separators.
  4. Compare against data neither model was given here: the other wells' lab samples (Rs and Pb with depth) and
     the field's produced GOR from first oil.

One-way: nothing here feeds back into src/ or resim. Lab and field data come only from the Volve data village
(input_data/); the repo is read only for Whitson's own model outputs.

Writes discrepancy_analysis/pvt/results/: pvt_comparison.png, comparison.json.
Usage: uv run discrepancy_analysis/pvt/compare_pvt.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common as C  # noqa: E402
from common import plt  # noqa: E402
import pvt_model as pm  # noqa: E402
from resim.fluids import eos as eosmod  # noqa: E402
from resim.fluids import experiments as ex  # noqa: E402
from resim.fluids.eos import Fluid  # noqa: E402

REPO = HERE / "Volve-Fluid-Model-Development" / "Fluid-Models"
OUT = HERE / "results"
OURS = C.PVT_DIR
THEIR_SEP = [(1.01325, 15.56)]            # their surface process (Extrapolated-BOT.ecl header): one stage
OUR_SEP = pm.STAGES                       # F-4 report's two-stage test: 35 bar / 35 C, then 1 atm / 15 C
T_THEIRS, T_OURS = 107.0, None            # their RTEMP; ours from pvt_summary.json


# ----------------------------------------------------------------------------- their files
def _numbers(text):
    return [float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)]


def ecl_keywords(path):
    """Keyword -> text up to its terminating '/', comments removed."""
    lines = [ln.split("--")[0] for ln in Path(path).read_text(errors="replace").splitlines()]
    out, key, buf = {}, None, []
    for ln in lines:
        s = ln.strip()
        if re.fullmatch(r"[A-Z][A-Z0-9]*", s):
            if key:
                out[key] = "\n".join(buf)
            key, buf = s, []
        elif key:
            buf.append(ln)
    if key:
        out[key] = "\n".join(buf)
    return out


def their_eos():
    k = ecl_keywords(REPO / "Reservoir Model.ecl")
    names = re.findall(r"'([^']+)'", k["CNAMES"])
    num = {key: np.array(_numbers(k[key].split("/")[0])) for key in
           ("ZI", "MW", "PCRIT", "TCRIT", "ACF", "SSHIFT", "VCRIT", "VCRITVIS", "LBCCOEF", "RTEMP", "STCOND")}
    n = len(names)
    tri = _numbers(k["BIC"].split("/")[0])
    kij = np.zeros((n, n))
    it = iter(tri)
    for i in range(1, n):
        for j in range(i):
            kij[i, j] = kij[j, i] = next(it)
    b = 0.0777961 * eosmod.R * num["TCRIT"] / num["PCRIT"]
    fl = Fluid(names, num["MW"], num["TCRIT"], num["PCRIT"], num["ACF"], num["VCRIT"], num["SSHIFT"] * b, kij,
               form="pr78")
    return dict(fl=fl, z=num["ZI"] / num["ZI"].sum(), vc_mult=num["VCRITVIS"] / num["VCRIT"],
                lbc=tuple(num["LBCCOEF"]), t=float(num["RTEMP"][0]), stcond=num["STCOND"].tolist())


def their_bot():
    """Saturated oil (Pb, Rs, Bo, mu) from PVTO, the undersaturated branch at the initial Rs, saturated gas from
    PVTG, surface densities, and the header's initial conditions."""
    text = (REPO / "Extrapolated-BOT.ecl").read_text(errors="replace")
    head = dict(p_init=float(re.search(r"Initial Reservoir Pressure\.*:\s*([\d.]+)", text).group(1)),
                pb_init=float(re.search(r"Initial Saturation Pressure\.*:\s*([\d.]+)", text).group(1)),
                rs_init=float(re.search(r"Initial Tot\. Gas-Oil Ratio\.*:\s*([\d.]+)", text).group(1)))
    k = ecl_keywords(REPO / "Extrapolated-BOT.ecl")
    den = _numbers(k["DENSITY"].split("/")[0])
    sat, under = [], {}
    for blk in k["PVTO"].split("/"):
        v = _numbers(blk)
        if len(v) < 4:
            continue
        rs, rows = v[0], np.array(v[1:]).reshape(-1, 3)
        sat.append((rows[0, 0], rs, rows[0, 1], rows[0, 2]))
        under[rs] = rows
    sat = np.array(sat)
    rs_i = min(under, key=lambda r: abs(r - head["rs_init"]))
    gas = []
    for blk in k["PVTG"].split("/"):
        v = _numbers(blk)
        if len(v) >= 4:
            gas.append(v[:4])                              # p, Rv (saturated), Bg, mu_g
    return dict(sat=sat, under=under[rs_i], gas=np.array(gas), sto_density=den[0], gas_density=den[2], **head)


def their_rsvd():
    k = ecl_keywords(REPO / "ECL-RSVD-Data.inc")
    return np.array(_numbers(k["RSVD"].split("/")[0])).reshape(-1, 2)


def log_slope(p, y, p0, p1):
    k = (p >= p0 - 1e-6) & (p <= p1 + 1e-6)
    return float(np.polyfit(p[k] - p0, np.log(y[k]), 1)[0])


# ----------------------------------------------------------------------------- engines
def with_lbc(coef, fn, *a, **kw):
    old = eosmod.LBC_A
    eosmod.LBC_A = coef
    try:
        return fn(*a, **kw)
    finally:
        eosmod.LBC_A = old


def our_fluid(summary):
    x = list(summary["tuning"].values())
    fl, z = pm.tuned(pm.build(pm.SR), x)
    return fl, z


def surface(fl, z, stages):
    s = ex.separator(fl, z, stages)
    return dict(gor=s["gor"], sto_density=s["sto_density"], gas_density=s["gas_gravity"] * ex.AIR_MW / ex.V_STD,
                sto_m3=s["sto_m3"])


def bo_at_pb(fl, z, t_c, stages):
    pb = fl.bubble_point(z, t_c + 273.15)
    s = surface(fl, z, stages)
    return pb, fl.molar_volume(z, pb, t_c + 273.15, "liq")[0] / s["sto_m3"], s


def field_gor():
    d = pd.read_csv(C.IN / "Volve_production_data.csv", sep="\t", skiprows=[1], thousands=",")
    d["date"] = pd.to_datetime(dict(year=d["Year"], month=d["Month"], day=15))
    m = d.groupby("date")[["Oil", "Gas", "GI"]].sum()
    m = m[m["Oil"] > 0]
    m["gor"] = m["Gas"] / m["Oil"]
    return m


# ----------------------------------------------------------------------------- figure
def figure(res, path):
    blue, orange, ink, green, grey = "#257de0", "#f47230", C.INK, "#008a17", C.INK2
    fig, axs = plt.subplots(2, 3, figsize=(16, 9.6))
    th, ou = res["their_bot"], res["our_tables"]
    pb_t = th["pb_init"]
    k = th["sat"][:, 0] <= pb_t + 1e-6
    st = th["sat"][k]

    def lines(ax, col_t, col_o, col_os, col_ts, ylabel, title):
        ax.plot(st[:, 0], st[:, col_t], "-", color=orange, lw=2, label="Whitson (F-4 MDT, 1-stage), their table")
        ax.plot(res["their_two_stage"]["p"], res["their_two_stage"][col_ts], ":", color=orange, lw=1.6,
                label="Whitson EOS through our 2-stage separator (our engine)")
        ax.plot(ou["p"], ou[col_o], "-", color=blue, lw=2, label="ours (19 SR DST, 2-stage), our table")
        ax.plot(res["our_one_stage"]["p"], res["our_one_stage"][col_os], ":", color=blue, lw=1.6,
                label="our EOS through their 1-stage separator")
        ax.set_xlabel("Pressure (bar)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=10)

    ax = axs[0, 0]
    lines(ax, 1, "rs", "rs", "rs", "Solution GOR Rs (Sm3/Sm3)", "Solution gas-oil ratio, saturated")
    lab = res["lab"]
    for nm, (p, g, col) in {"19 SR lab, 1-stage flash (Hugin)": (lab["sr_pb"], lab["sr_gor"], blue),
                            "19 A lab, 1-stage flash (Hugin)": (lab["a_pb"], lab["a_gor"], green),
                            "F-4 lab, decontaminated flash (Heather)": (pb_t, lab["f4_gor_corr"], orange)}.items():
        ax.plot([p], [g], "D", color=col, ms=7, mec="white", label=nm)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax = axs[0, 1]
    lines(ax, 2, "bo", "bo", "bo", "Oil FVF Bo (m3/Sm3)", "Oil formation volume factor, saturated")
    ax.plot([lab["sr_pb"]], [lab["sr_bo"]], "D", color=blue, ms=7, mec="white")
    ax.plot([lab["a_pb"]], [lab["a_bo"]], "D", color=green, ms=7, mec="white")
    ax = axs[0, 2]
    ax.plot(st[:, 0], st[:, 3], "-", color=orange, lw=2, label="Whitson table (LBC, tuned)")
    pu = th["under"]
    ax.plot(pu[:, 0], pu[:, 2], "-", color=orange, lw=1.2)
    ax.plot(ou["p"], ou["muo"], "-", color=blue, lw=2, label="ours (19 SR lab curve)")
    p_u = np.array([ou["p"][-1], 340.0])
    ax.plot(p_u, ou["muo"][-1] * np.exp(res["ours"]["cmu"] * (p_u - p_u[0])), "-", color=blue, lw=1.2)
    v = pm.SR["viscosity"]
    ax.plot(v["p"], v["mu"], "o", color=blue, ms=4, mfc="white", label="19 SR lab, 106 C (Hugin)")
    f4 = res["lab"]["f4_visc"]
    ax.plot(f4["p"], f4["mu"], "o", color=orange, ms=4, mfc="white", label="F-4 lab, 107 C (Heather, 12.5 % mud)")
    ax.set_ylim(0.3, 2.6)
    ax.set_xlabel("Pressure (bar)")
    ax.set_ylabel("Oil viscosity (cP)")
    ax.set_title("Oil viscosity", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False)

    ax = axs[1, 0]
    g = th["gas"]
    ax.plot(g[:, 0], g[:, 2], "-", color=orange, lw=2, label="Whitson table")
    og = res["our_gas"]
    ax.plot(og[:, 0], og[:, 1], "-", color=blue, lw=2, label="ours")
    ax.set_yscale("log")
    ax.set_xlim(0, 400)
    ax.set_xlabel("Pressure (bar)")
    ax.set_ylabel("Gas FVF Bg (m3/Sm3)")
    ax.set_title("Gas formation volume factor", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False)

    ax = axs[1, 1]
    rv = res["their_rsvd"]
    ax.plot(rv[:, 1], rv[:, 0], "-", color=orange, lw=2, label="Whitson RSVD (grading from F-4, 1-stage)")
    gd = res["our_grading"]
    ax.plot(gd["rs_1stage"], gd["depth"], "-", color=blue, lw=2, label="ours: grading from 19 SR, 1-stage")
    ax.plot([lab["sr_gor"]], [lab["sr_depth"]], "D", color=blue, ms=8, mec="white", label="19 SR lab (Hugin)")
    ax.plot([lab["a_gor"]], [lab["a_depth"]], "D", color=green, ms=8, mec="white", label="19 A lab (Hugin)")
    ax.plot([lab["f4_gor_corr"]], [lab["f4_depth"]], "D", color=orange, ms=8, mec="white",
            label="F-4 lab, decontaminated (Heather)")
    fwl = C.case_inputs()["fwl_tvdss"]
    ax.axhline(fwl, color=grey, ls="--", lw=1, label=f"free-water level {fwl:,.0f} m")
    ax.invert_yaxis()
    ax.set_xlabel("Rs, single-stage flash (Sm3/Sm3)")
    ax.set_ylabel("Depth (m TVDSS)")
    ax.set_title("Solution GOR with depth", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_xlim(105, None)

    ax = axs[1, 2]
    fg = res["field"]
    ax.plot(fg.index, fg["gor"], "-", color=ink, lw=1.4, label="Volve field produced GOR (monthly)")
    ax.axhline(th["rs_init"], color=orange, lw=1.6, ls="--", label=f"Whitson Rsi {th['rs_init']:.0f} (1-stage)")
    ax.axhline(res["ours"]["rsi"], color=blue, lw=1.6, ls="--", label=f"our Rsi {res['ours']['rsi']:.0f} (2-stage)")
    ax.set_xlim(pd.Timestamp("2008-01-01"), pd.Timestamp("2011-01-01"))
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(80, 240)
    ax.set_ylabel("GOR (Sm3/Sm3)")
    ax.set_title("Field produced GOR, first three years", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.suptitle("Volve PVT: our model (15/9-19 SR DST, Hugin) against Whitson AS (15/9-F-4 MDT 6103-MA)",
                 x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    OUT.mkdir(exist_ok=True)
    summary = json.loads((OURS / "pvt_summary.json").read_text())
    t_ours = summary["temperature_c"]
    th_eos, th_bot, th_rsvd = their_eos(), their_bot(), their_rsvd()
    fl_t, z_t, lbc_t, vm_t = th_eos["fl"], th_eos["z"], th_eos["lbc"], th_eos["vc_mult"]

    # 2. engine check: their EOS in our engine, their conditions
    pb, bo, s1 = bo_at_pb(fl_t, z_t, T_THEIRS, THEIR_SEP)
    mu = with_lbc(lbc_t, fl_t.viscosity, z_t, pb, T_THEIRS + 273.15, "liq", vm_t)
    k = np.argmin(np.abs(th_bot["sat"][:, 0] - th_bot["pb_init"]))
    engine = dict(pb=(th_bot["pb_init"], pb), rsi=(th_bot["rs_init"], s1["gor"]), bo_pb=(th_bot["sat"][k, 2], bo),
                  mu_pb=(th_bot["sat"][k, 3], mu), sto_density=(th_bot["sto_density"], s1["sto_density"]),
                  gas_density=(th_bot["gas_density"], s1["gas_density"]))
    print("Engine check, Whitson EOS in resim.fluids (theirs / ours):")
    for kk, (a, b) in engine.items():
        print(f"  {kk:12s} {a:9.4f} {b:9.4f}  {100 * (b / a - 1):+.2f} %")

    # 3. both fluids through both separators
    fl_o, z_o = our_fluid(summary)
    pres = np.r_[1.01325, 5.0, 10.0, 15.0, np.arange(20, 300, 10.0)]
    bo_t2 = with_lbc(lbc_t, ex.black_oil, fl_t, z_t, T_THEIRS, pres, OUR_SEP, mu_vc_mult=vm_t)
    bo_o1 = ex.black_oil(fl_o, z_o, t_ours, pres, THEIR_SEP)
    _, _, s_t2 = bo_at_pb(fl_t, z_t, T_THEIRS, OUR_SEP)
    pb_o, bo_o, s_o1 = bo_at_pb(fl_o, z_o, t_ours, THEIR_SEP)
    _, _, s_o2 = bo_at_pb(fl_o, z_o, t_ours, OUR_SEP)
    matrix = {"Whitson fluid (F-4)": dict(one_stage=s1["gor"], two_stage=s_t2["gor"]),
              "our fluid (19 SR)": dict(one_stage=s_o1["gor"], two_stage=s_o2["gor"])}
    print("Rsi by fluid and separator (Sm3/Sm3):", json.dumps(matrix, default=lambda v: round(v, 1)))

    # 4. data checks: lab samples with depth, field GOR
    sr, a, f4 = pm.SR, pm.A, pm.LAB["F4_MDT"]
    lab = dict(sr_pb=sr["cme"]["pb"], sr_gor=sr["single_flash"]["gor"], sr_bo=sr["single_flash"]["bo_pb"],
               sr_depth=pm.mid(sr["interval_tvdss"]), a_pb=a["cme"]["pb"], a_gor=a["single_flash"]["gor"],
               a_bo=a["single_flash"]["bo_pb"], a_depth=pm.mid(a["interval_tvdss"]),
               f4_gor_corr=f4["single_flash_corrected"]["gor"], f4_depth=f4["sample_tvdss"],
               f4_visc=f4["viscosity"])        # all from input_data/pvt_lab (Volve reports), none from the repo
    rsvd_at = {nm: float(np.interp(lab[f"{nm}_depth"], th_rsvd[:, 0], th_rsvd[:, 1])) for nm in ("sr", "a")}
    rsvd_at["a_note"] = f"their RSVD ends at {th_rsvd[-1, 0]:.0f} m; value at that depth (19 A is at " \
                        f"{lab['a_depth']:.0f} m)"
    fv = f4["viscosity"]
    f4_cmu = log_slope(np.array(fv["p"]), np.array(fv["mu"]), f4["cme_pb"], f4["reservoir_pressure"])
    slope_t = float(np.polyfit(th_rsvd[:, 0], th_rsvd[:, 1], 1)[0])
    depths = np.linspace(2750, 3150, 17)
    gr = ex.grading(fl_o, z_o, sr["reservoir_pressure"], lab["sr_depth"], sr["temperature"], depths)
    rs1 = np.array([ex.separator(fl_o, zz, THEIR_SEP)["gor"] for _, zz in gr])
    our_at = {nm: float(np.interp(lab[f"{nm}_depth"], depths, rs1)) for nm in ("sr", "a")}
    our_at["f4"] = float(np.interp(lab["f4_depth"], depths, rs1))
    k = (depths >= 2850) & (depths <= 3000)
    slope_o = float(np.polyfit(depths[k], rs1[k], 1)[0])
    fg = field_gor()
    early = fg.loc["2008-02-01":"2009-12-31"]
    field = dict(first_month=str(fg.index[0].date()), gor_2008_2009_median=float(early["gor"].median()),
                 gor_2008_2009_p10_p90=[float(early["gor"].quantile(0.1)), float(early["gor"].quantile(0.9))],
                 gas_injected_2008_2009=float(early["GI"].sum()))
    print(f"Field GOR {field}")

    our_tab = {c: v.to_numpy() for c, v in pd.read_csv(OURS / "pvt_oil.csv", comment="#").items()}
    th_under = th_bot["under"]
    res = dict(
        sources=dict(theirs="WhitsonAS/Volve-Fluid-Model-Development @ "
                            + (HERE / "Volve-Fluid-Model-Development" / ".git" / "HEAD").read_text().strip(),
                     ours="output_data/pvt (src/pvt_model.py)"),
        engine_check={kk: dict(theirs=a_, our_engine=b_, diff_pct=100 * (b_ / a_ - 1)) for kk, (a_, b_) in
                      engine.items()},
        rsi_matrix=matrix,
        headline=dict(
            theirs=dict(sample="15/9-F-4 MDT 6103-MA, 2928.7 m TVD, Heather Fm (report Table 2.1.1), 12.5 % OBM",
                        temperature_c=T_THEIRS, separator=THEIR_SEP, p_init=th_bot["p_init"], pb=th_bot["pb_init"],
                        rsi=th_bot["rs_init"], bob=engine["bo_pb"][0], mu_ob=engine["mu_pb"][0],
                        co=-log_slope(th_under[:, 0], th_under[:, 1], th_bot["pb_init"], th_bot["p_init"]),
                        cmu=log_slope(th_under[:, 0], th_under[:, 2], th_bot["pb_init"], th_bot["p_init"]),
                        sto_density=th_bot["sto_density"], gas_density=th_bot["gas_density"],
                        eos="PR79, 8 components, LBC P4 tuned"),
            ours=dict(sample="15/9-19 SR DST 1, 2861-2878 m TVDSS, Hugin Fm", temperature_c=t_ours,
                      separator=OUR_SEP, p_init=sr["reservoir_pressure"], pb=summary["pb"], rsi=summary["rsi"],
                      bob=summary["bob"], mu_ob=summary["mu_ob"], co=summary["co"], cmu=summary["cmu"],
                      sto_density=summary["sto_density"], gas_density=summary["gas_density_std"],
                      eos="PR78, 15 components; oil viscosity from the lab curve")),
        depth_check=dict(theirs_rsvd_at=rsvd_at, ours_1stage_at=our_at, lab_1stage=dict(
            sr=lab["sr_gor"], a=lab["a_gor"], f4_corrected=lab["f4_gor_corr"]),
            slope_per_m=dict(theirs=slope_t, ours=slope_o)),
        field=field,
        viscosibility_lab=dict(f4_lab=f4_cmu, sr_lab=summary["cmu"],
                               note="F-4: its own lab curve, Pb 213.1 to 332.8 bar (contaminated fluid)"))
    (OUT / "comparison.json").write_text(json.dumps(res, indent=1, default=float))
    res.update(their_bot=th_bot, their_rsvd=th_rsvd, our_tables=our_tab, our_gas=np.loadtxt(OURS / "pvt_gas.csv",
               delimiter=",", skiprows=1), their_two_stage=bo_t2, our_one_stage=bo_o1, lab=lab,
               our_grading=dict(depth=depths, rs_1stage=rs1), field=fg, ours=res["headline"]["ours"])
    figure(res, OUT / "pvt_comparison.png")
    print(f"wrote {OUT / 'comparison.json'} and {OUT / 'pvt_comparison.png'}")


if __name__ == "__main__":
    main()
