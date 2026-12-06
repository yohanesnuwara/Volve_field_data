"""Follow-up to compare_pvt.py: the user's five questions on the PVT discrepancy with Whitson AS.

  Q1  Why the Whitson model is built on a Heather-sand sample, and whether the Volve data support it as the
      reservoir fluid: sample location, F-4 MDT pressures against the virgin Hugin pressure, F-12's production
      before the survey, what the Volve PUD (2005) says about the fluids.
  Q2  The 2.8-bar bubble-point gap in the engine check: their 8-component lumped EOS against their detailed
      (72-component) model, both run in our engine; a direct saturation-pressure solve as an independent check of
      our bisection.
  Q3  How the F-4 oil differs from the 19 SR and 19 A oils: lab compositions (Volve reports), lab GOR with depth,
      decontamination spread between the two F-4 bottles; our tuned EOS predicting the F-4 oil blind.
  Q4  The field-GOR argument: daily GOR and downhole gauge pressure of the first producers against each model's
      Rsi and bubble point.
  Q5  Viscosity above the bubble point (viscosibility): lab curves against both tables.

One-way, as compare_pvt.py: nothing here feeds src/ or resim. Lab and field data come from the Volve data village
(input_data/); from the Whitson repo only their model files are read (Reservoir Model.ecl, Extrapolated-BOT.ecl,
Detailed-Model.xlsx, Detailed-Slate-Sample-Compositions.xlsx), for the engine check only.

Writes discrepancy_analysis/pvt/results/: q1_sample.png, q3_oil.png, q4_field_gor.png, q5_viscosity.png,
followup.json.
Usage: uv run --with openpyxl discrepancy_analysis/pvt/followup_pvt.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_pvt as cp  # noqa: E402
from compare_pvt import C, ex, pm, plt  # noqa: E402
from resim.fluids.eos import Fluid  # noqa: E402

OUT = cp.OUT
BLUE, ORANGE, GREEN, INK, GREY, PURPLE = "#257de0", "#f47230", "#008a17", C.INK, C.INK2, "#7b4fd6"
T_F4 = 107.0
VIRGIN_REF = (340.0, 3060.0)      # Volve PUD (Feb 2005) p21: "reservoartrykket er 340 bar ved 3060 m MHN"
OIL_POINTS_MAX = 3001.0           # F-4 MDT points on the oil gradient (2,933-3,000 m); deeper ones follow water
                                  # (water sampled at 3,028-3,030 m, f4_mdt_2008.csv)


# ----------------------------------------------------------------------------- data
def daily_production():
    d = pd.read_excel(C.IN / "Volve production data.xlsx", "Daily Production Data")
    d["DATEPRD"] = pd.to_datetime(d["DATEPRD"])
    return d


def f4_mdt():
    return pd.read_csv(C.IN / "dynamic" / "f4_mdt_2008.csv", comment="#")


def picks(wells, surfaces):
    out = {}
    for p in C.read_well_picks(C.PICKS_FILE):
        if p["well"] in wells and p["surface"] in surfaces:
            out.setdefault((p["well"], p["surface"]), p)
    return out


def their_detailed():
    """Whitson's detailed whitsonPVT model (Detailed-Model.xlsx) and its adjusted compositions of the two F-4
    bottles (with mud components C7M..C36M)."""
    def sheet(name, tab):
        x = pd.read_excel(cp.REPO / name, tab, header=None)
        i = x.index[x.iloc[:, 0].astype(str).isin(["Component", "BIPS"])][0]
        x.columns = x.iloc[i]
        x = x.iloc[i + 1:]
        return x[x.iloc[:, 0] != "-"].dropna(subset=[x.columns[0]])
    props = sheet("Detailed-Model.xlsx", "Component Properties").set_index("Component")
    bips = sheet("Detailed-Model.xlsx", "Binary Interaction - BIPs").set_index("BIPS")
    comp = sheet("Detailed-Slate-Sample-Compositions.xlsx", "adjusted-mole-compositions")
    names = comp["Component"].tolist()
    p = props.loc[names].astype(float)
    tc = p["Tc"].to_numpy() + 273.15
    pc = p["Pc"].to_numpy()
    b = 0.0777961 * cp.eosmod.R * tc / pc
    fl = Fluid(names, p["MW"].to_numpy(), tc, pc, p["AF, ω"].to_numpy(), p["Vc"].to_numpy(),
               p["Volume Shift, s"].to_numpy() * b, bips.loc[names, names].astype(float).to_numpy(), form="pr78")
    mud = np.array([n.endswith("M") for n in names])
    samples = {}
    for col in comp.columns[1:]:
        z = comp[col].astype(float).to_numpy()
        zc = np.where(mud, 0.0, z)
        samples[col.strip().split(" ")[0]] = dict(contaminated=z / z.sum(), decontaminated=zc / zc.sum())
    return fl, samples


def direct_bubble_point(fl, z, t, p0, p1):
    """Saturation pressure from sum(z K) = 1 with K by successive substitution on an incipient vapour, bracketed
    in [p0, p1]: independent of the stability-test bisection in Fluid.bubble_point."""
    from scipy.optimize import brentq
    y0 = fl.flash(z, p0 - 10.0, t).y

    def g(p):
        lpl, _ = fl.ln_phi(z, p, t, "liq")
        y = y0.copy()
        for _ in range(2000):
            lpv, _ = fl.ln_phi(y, p, t, "vap")
            k = np.exp(lpl - lpv)
            yn = z * k / np.sum(z * k)
            if np.max(np.abs(yn - y)) < 1e-13:
                break
            y = yn
        if np.max(np.abs(y - z)) < 1e-4:
            raise ValueError("trivial solution")
        return float(np.sum(z * k) - 1.0)
    return brentq(g, p0, p1, xtol=1e-4)


# ----------------------------------------------------------------------------- Q2
def q2_engine():
    th = cp.their_eos()
    bot = cp.their_bot()
    t = T_F4 + 273.15
    lumped_bisect = th["fl"].bubble_point(th["z"], t)
    lumped_direct = direct_bubble_point(th["fl"], th["z"], t, 236.0, 250.0)
    fl, samples = their_detailed()
    rows = {}
    lab_pb = {"6103-MA": pm.LAB["F4_MDT"]["cme_pb"], "4720-EA": pm.LAB["F4_MDT"]["sample_4720EA"]["cme_pb"]}
    lab_gor = {"6103-MA": pm.LAB["F4_MDT"]["single_flash_measured"]["gor"],
               "4720-EA": pm.LAB["F4_MDT"]["sample_4720EA"]["single_flash_measured"]["gor"]}
    lab_gor_c = {"6103-MA": pm.LAB["F4_MDT"]["single_flash_corrected"]["gor"],
                 "4720-EA": pm.LAB["F4_MDT"]["sample_4720EA"]["single_flash_corrected"]["gor"]}
    for nm, zz in samples.items():
        r = {}
        for state, z in zz.items():
            pb = fl.bubble_point(z, t)
            s = ex.separator(fl, z, cp.THEIR_SEP)
            r[state] = dict(pb=pb, gor=s["gor"], bo=fl.molar_volume(z, pb, t, "liq")[0] / s["sto_m3"],
                            sto_density=s["sto_density"])
        r["lab_contaminated"] = dict(pb=lab_pb[nm], gor=lab_gor[nm])
        r["lab_decontaminated_gor"] = lab_gor_c[nm]
        rows[nm] = r
    k = np.argmin(np.abs(bot["sat"][:, 0] - bot["pb_init"]))
    return dict(their_table=dict(pb=bot["pb_init"], rsi=bot["rs_init"], bo=float(bot["sat"][k, 2])),
                lumped_8=dict(pb_bisection=lumped_bisect, pb_direct=lumped_direct),
                detailed_72=rows)


# ----------------------------------------------------------------------------- Q1
def q1_sample(d):
    mdt = f4_mdt()
    hug = mdt[mdt.formation == "Hugin"]
    oil = hug[hug.tvdss <= OIL_POINTS_MAX]
    grad = float(np.polyfit(oil.tvdss, oil.pressure_bar, 1)[0])          # oil gradient in the Hugin at F-4
    p_ref, h_ref = VIRGIN_REF

    def virgin(h):
        return p_ref + grad * (h - h_ref)
    sr, a = pm.SR, pm.A
    checks = {"19 SR DST 1 (1993), PVT report": (pm.mid(sr["interval_tvdss"]), sr["reservoir_pressure"]),
              "19 A DST 2A (1997), initial (reports 027 and 030)": (pm.mid(a["interval_tvdss"]), a["reservoir_pressure_initial"])}
    heather = mdt[mdt.formation == "Heather"].iloc[0]
    hug_top = hug.iloc[0]
    f12 = d[(d.NPD_WELL_BORE_NAME == "15/9-F-12") & (d.DATEPRD <= "2008-03-31")].set_index("DATEPRD")
    before = f12.loc[:"2008-02-26"]
    q = dict(gradient_bar_per_m=grad, gradient_points=f"F-4 Hugin MDT, {oil.tvdss.min():.0f}-{oil.tvdss.max():.0f} m", virgin_ref=dict(p=p_ref, tvdss=h_ref, source="Volve PUD 2005, p21"),
             virgin_at_heather_sample=virgin(heather.tvdss), heather_measured=heather.pressure_bar,
             virgin_at_hugin_top=virgin(hug_top.tvdss), hugin_measured=hug_top.pressure_bar,
             hugin_depletion=virgin(hug_top.tvdss) - hug_top.pressure_bar,
             checks={k: dict(tvdss=h, p=p, virgin_line=virgin(h)) for k, (h, p) in checks.items()},
             f12_oil_before_survey_sm3=float(before.BORE_OIL_VOL.sum()),
             f12_first_day=str(f12.index[0].date()), mdt_date="2008-02-27",
             heather_mobility=float(heather.mobility_md_cp),
             hugin_mobility_median=float(hug.mobility_md_cp.median()))

    fig, axs = plt.subplots(1, 3, figsize=(17, 6.2), gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
    # (a) plan view
    ax = axs[0]
    tr = C.trajectories()
    shown = {"19 SR": BLUE, "19 A": GREEN, "F-4": ORANGE, "F-12": INK, "F-14": INK, "F-5": GREY, "F-1 C": GREY,
             "F-11": GREY, "F-15 D": GREY}
    for w, col in shown.items():
        md, e, n, z = tr[w]
        k = (z > 2700) & (z < 3200)
        if k.sum() < 2:
            continue
        ax.plot(e[k], n[k], "-", color=col, lw=2 if col != GREY else 1.2)
        ax.annotate(w, (e[k][-1], n[k][-1]), xytext=(4, 2), textcoords="offset points", fontsize=8, color=INK)
    pts = {"19 SR DST 1 (Hugin)": ("19 SR", pm.mid(sr["interval_tvdss"]), BLUE),
           "19 A DST 2A (Hugin)": ("19 A", pm.mid(a["interval_tvdss"]), GREEN),
           "F-4 MDT 6103-MA (Heather sand)": ("F-4", pm.LAB["F4_MDT"]["sample_tvdss"], ORANGE)}
    for lab_, (w, h, col) in pts.items():
        md, e, n, z = tr[w]
        o = np.argsort(z)
        ax.plot(np.interp(h, z[o], e[o]), np.interp(h, z[o], n[o]), "D", color=col, ms=9, mec="white", label=lab_)
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.tick_params(labelsize=7)
    ax.set_title("a) PVT samples: well paths between 2,700 and 3,200 m TVDSS", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    # (b) F-4 pressures
    ax = axs[1]
    hh = np.linspace(2850, 3090, 50)
    ax.plot(virgin(hh), hh, "--", color=GREY, lw=1.2,
            label=f"virgin pressure: PUD 340 bar at 3,060 m,\nF-4 Hugin oil gradient {grad:.3f} bar/m")
    for (k, (h, p)), col in zip(checks.items(), (BLUE, GREEN)):
        ax.plot(p, h, "s", color=col, ms=7, mec="white", label=k)
    ax.plot(oil.pressure_bar, oil.tvdss, "o", color=INK, ms=5, label="F-4 MDT, Hugin oil, 27 Feb 2008")
    wat = hug[hug.tvdss > OIL_POINTS_MAX]
    ax.plot(wat.pressure_bar, wat.tvdss, "o", color=GREY, mfc="white", ms=5, label="F-4 MDT, Hugin, water gradient")
    a030 = pm.A["recombined_030"]["reservoir_pressure"]
    ax.plot([a["reservoir_pressure_initial"], a030], [pm.mid(a["interval_tvdss"])] * 2, "-", color=GREEN, lw=1.5)
    ax.text(a030, pm.mid(a["interval_tvdss"]) - 6, f"{a['reservoir_pressure_initial']:.1f}-{a030:.0f}",
            fontsize=7.5, color=INK, ha="center")
    ax.plot(heather.pressure_bar, heather.tvdss, "D", color=ORANGE, ms=9, mec="white",
            label=f"F-4 MDT, Heather sand (sample point), {heather.pressure_bar:.1f} bar")
    ax.annotate(f"Hugin {q['hugin_depletion']:.0f} bar below virgin", (hug_top.pressure_bar, hug_top.tvdss),
                xytext=(28, -38), textcoords="offset points", fontsize=8, ha="left", color=INK,
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    pk = picks({"15/9-F-4"}, {"Heather Fm. Sand VOLVE Top", "Hugin Fm. VOLVE Top", "Hugin Fm. VOLVE Base"})
    hs, ht, hb = (pk[("15/9-F-4", s)]["tvdss"] for s in
                  ("Heather Fm. Sand VOLVE Top", "Hugin Fm. VOLVE Top", "Hugin Fm. VOLVE Base"))
    ax.axhspan(hs, ht, color=ORANGE, alpha=0.12, lw=0)
    ax.axhspan(ht, hb, color=GREY, alpha=0.07, lw=0)
    ax.text(310.5, (hs + ht) / 2, "Heather sand at F-4", fontsize=7.5, va="center", color=INK)
    ax.text(310.5, (ht + hb) / 2, "Hugin at F-4", fontsize=7.5, va="center", color=INK)
    ax.invert_yaxis()
    ax.set_xlim(310, 345)
    ax.set_xlabel("Pressure (bar)")
    ax.set_ylabel("Depth (m TVDSS)")
    ax.set_title("b) F-4 pressures against the virgin pressure", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    # (c) F-12 before the survey
    ax = axs[2]
    cum = f12.BORE_OIL_VOL.cumsum() / 1e3
    ax.plot(cum.index, cum, "-", color=INK, lw=2, label="F-12 cumulative oil (thousand Sm3)")
    ax.axvline(pd.Timestamp("2008-02-27"), color=ORANGE, lw=1.4, ls="--")
    ax.text(pd.Timestamp("2008-02-27"), cum.max() * 0.95, " F-4 MDT\n 27 Feb 2008", fontsize=8, color=INK, va="top")
    ax.set_ylabel("Cumulative oil, F-12 (thousand Sm3)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_title(f"c) F-12 produced {q['f12_oil_before_survey_sm3'] / 1e3:.0f} thousand Sm3 by 26 Feb, the day "
                 "before the F-4 survey;\n    no water injection until 23 Apr 2008", loc="left", fontsize=10)
    fig.suptitle("Q1  The Whitson sample: Heather sand at F-4, a pressure compartment apart from the producing Hugin",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "q1_sample.png", dpi=130)
    plt.close(fig)
    return q


# ----------------------------------------------------------------------------- Q3
GROUPS3 = [("N2+CO2", ("N2", "CO2")), ("C1", ("C1",)), ("C2-C3", ("C2", "C3")),
           ("C4-C6", ("iC4", "nC4", "iC5", "nC5", "C6")), ("C7-C9", ("C7", "C8", "C9"))]


def grouped(rows):
    m = {r[0]: r[1] for r in rows}
    out = {g: sum(m.get(c, 0.0) for c in cs) for g, cs in GROUPS3}
    out["C10+"] = sum(v for k, v in m.items() if k not in sum((list(cs) for _, cs in GROUPS3), []))
    return out


def q3_oil(summary):
    f4 = pm.LAB["F4_MDT"]
    x = list(summary["tuning"].values())
    samples = {"19 SR DST 1, Hugin": (pm.SR["composition"], BLUE),
               "F-4 MDT 6103-MA, Heather sand,\ncorrected for mud": (f4["composition_corrected"], ORANGE),
               "19 A DST 2A, Hugin": (pm.A["composition"], GREEN)}
    comp = {k: grouped(v) for k, (v, _) in samples.items()}
    # our tuned EOS (fitted to 19 SR only) predicting each oil blind
    blind = {}
    for key, s, t, ft in (("19 SR", pm.SR, pm.SR["temperature"], 15.0),
                          ("F-4", dict(composition=f4["composition_corrected"]), T_F4,
                           f4["flash_temperature_corrected"]),
                          ("19 A", pm.A, pm.A["temperature"], pm.A["single_flash"]["flash_temperature"])):
        fl, z = pm.tuned(pm.build(s), x)
        tk = t + 273.15
        pb = fl.bubble_point(z, tk)
        f1 = ex.single_flash(fl, z, ft)
        blind[key] = dict(pb=pb, gor_1stage=f1["gor"], sto_density=f1["sto_density"],
                          gor_2stage=ex.separator(fl, z, pm.STAGES)["gor"])
    lab = {"19 SR": dict(depth=pm.mid(pm.SR["interval_tvdss"]), gor=pm.SR["single_flash"]["gor"],
                         pb=pm.SR["cme"]["pb"], sto=pm.SR["single_flash"]["sto_density"] * 1000,
                         gas_gravity=pm.SR["single_flash"]["gas_gravity"]),
           "F-4": dict(depth=f4["sample_tvdss"], gor=f4["single_flash_corrected"]["gor"], pb=None,
                       sto=f4["single_flash_corrected"]["sto_density"] * 1000,
                       gas_gravity=f4["single_flash_corrected"]["gas_gravity"],
                       gor_4720=f4["sample_4720EA"]["single_flash_corrected"]["gor"],
                       gor_measured=f4["single_flash_measured"]["gor"],
                       gor_measured_4720=f4["sample_4720EA"]["single_flash_measured"]["gor"]),
           "19 A": dict(depth=pm.mid(pm.A["interval_tvdss"]), gor=pm.A["single_flash"]["gor"],
                        pb=pm.A["cme"]["pb"], sto=pm.A["single_flash"]["sto_density"] * 1000,
                        gas_gravity=pm.A["single_flash"]["gas_gravity"])}

    fig, axs = plt.subplots(1, 3, figsize=(17, 5.8), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
    ax = axs[0]
    groups = list(next(iter(comp.values())).keys())
    w = 0.26
    for i, (k, (_, col)) in enumerate(samples.items()):
        vals = [comp[k][g] for g in groups]
        xs = np.arange(len(groups)) + (i - 1) * (w + 0.02)
        ax.bar(xs, vals, w, color=col, label=k.replace("\n", " "))
        for xx, v, g in zip(xs, vals, groups):
            if g in ("N2+CO2", "C1", "C10+"):
                ax.text(xx, v + 0.5, f"{v:.1f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(np.arange(len(groups)), groups)
    ax.set_ylabel("Reservoir fluid (mol %)")
    ax.set_title("a) Lab compositions (Volve reports)", loc="left", fontsize=10)
    ax.set_ylim(0, 52)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax = axs[1]
    for key, col in (("19 SR", BLUE), ("F-4", ORANGE), ("19 A", GREEN)):
        L = lab[key]
        ax.plot(L["gor"], L["depth"], "D", color=col, ms=9, mec="white", label=f"{key} lab, corrected" if key ==
                "F-4" else f"{key} lab")
    L = lab["F-4"]
    ax.plot(L["gor_4720"], L["depth"], "D", color=ORANGE, ms=8, mfc="white", label="F-4 bottle 4720-EA, corrected")
    ax.plot([L["gor_measured"], L["gor_measured_4720"]], [L["depth"]] * 2, "x", color=ORANGE, ms=7,
            label="F-4 both bottles as measured (12.5-13.5 % mud)")
    ax.plot([blind[k]["gor_1stage"] for k in ("19 SR", "F-4", "19 A")],
            [lab[k]["depth"] for k in ("19 SR", "F-4", "19 A")], "o", color=INK, ms=4,
            label="our EOS (tuned on 19 SR only)")
    ax.set_ylim(3095, 2850)
    ax.set_xlabel("Single-stage flash GOR (Sm3/Sm3)")
    ax.set_ylabel("Depth (m TVDSS)")
    ax.set_title("b) Gas in solution against depth", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax = axs[2]
    ax.axis("off")
    cells = [["", "19 SR", "F-4 (corr.)", "19 A"],
             ["Depth, m TVDSS", *(f"{lab[k]['depth']:,.0f}" for k in ("19 SR", "F-4", "19 A"))],
             ["Formation", "Hugin", "Heather sand", "Hugin"],
             ["N2+CO2+C1, mol %", *(f"{comp[k]['N2+CO2'] + comp[k]['C1']:.1f}" for k in comp)],
             ["CO2, mol %", *(f"{dict((r[0], r[1]) for r in v)['CO2']:.2f}" for v, _ in samples.values())],
             ["GOR 1-stage, lab", *(f"{lab[k]['gor']:.1f}" for k in ("19 SR", "F-4", "19 A"))],
             ["Pb, lab (bar)", f"{lab['19 SR']['pb']:.1f}", "none*", f"{lab['19 A']['pb']:.1f}"],
             ["Pb, our EOS (bar)", *(f"{blind[k]['pb']:.1f}" for k in ("19 SR", "F-4", "19 A"))],
             ["STO density, kg/m3", *(f"{lab[k]['sto']:.1f}" for k in ("19 SR", "F-4", "19 A"))],
             ["Gas gravity", *(f"{lab[k]['gas_gravity']:.3f}" for k in ("19 SR", "F-4", "19 A"))],
             ["GOR 2-stage, our EOS", *(f"{blind[k]['gor_2stage']:.1f}" for k in ("19 SR", "F-4", "19 A"))]]
    tb = ax.table(cellText=cells, loc="upper center", cellLoc="center", colWidths=[0.42, 0.2, 0.22, 0.2])
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1, 1.45)
    for (r, c_), cell in tb.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if r == 0 or c_ == 0:
            cell.set_text_props(weight="bold")
    ax.text(0.0, 0.08, "* the lab measured Pb only on the contaminated oil (213.1 bar);\n"
            "   Whitson's decontaminated model gives 245.0 bar.\n"
            "STO = stock-tank oil. Our EOS was tuned on 19 SR; F-4 and 19 A are blind.",
            transform=ax.transAxes, fontsize=7.5, color=GREY)
    ax.set_title("c) The three oils side by side", loc="left", fontsize=10)
    fig.suptitle("Q3  The F-4 Heather oil has the same kind of stock-tank oil as 19 SR, with less gas dissolved in it",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "q3_oil.png", dpi=130)
    plt.close(fig)
    return dict(groups_mol_pct=comp, lab=lab, our_eos_blind=blind)


# ----------------------------------------------------------------------------- Q4
def q4_field(d, summary, th_bot, rsi_matrix):
    wells = {"15/9-F-12": INK, "15/9-F-14": PURPLE}
    k = d.NPD_WELL_BORE_NAME.isin(wells) & (d.BORE_OIL_VOL > 50) & (d.DATEPRD < "2010-01-01")
    e = d[k].copy()
    e["gor"] = e.BORE_GAS_VOL / e.BORE_OIL_VOL
    first = e[(e.NPD_WELL_BORE_NAME == "15/9-F-12") & (e.DATEPRD < "2008-03-10")]
    first = first[first.BORE_OIL_VOL > 1000]
    q = dict(f12_first_weeks=dict(period=f"{first.DATEPRD.min().date()} to {first.DATEPRD.max().date()}",
                                  gor_median=float(first.gor.median()),
                                  gor_p10_p90=[float(first.gor.quantile(0.1)), float(first.gor.quantile(0.9))],
                                  gauge_min=float(first.AVG_DOWNHOLE_PRESSURE.min()),
                                  gauge_max=float(first.AVG_DOWNHOLE_PRESSURE.max()),
                                  whp_median=float(first.AVG_WHP_P.median()),
                                  water_cut=float(first.BORE_WAT_VOL.sum() / (first.BORE_WAT_VOL.sum()
                                                                              + first.BORE_OIL_VOL.sum()))))
    for w in wells:
        g = e[e.NPD_WELL_BORE_NAME == w]
        q[w] = dict(gor_median_2008_2009=float(g.gor.median()),
                    share_days_gauge_below_245=float((g.AVG_DOWNHOLE_PRESSURE.between(1, 245)).mean()),
                    share_days_gauge_below_275=float((g.AVG_DOWNHOLE_PRESSURE.between(1, 275)).mean()))
    lines = [(rsi_matrix["our fluid (19 SR)"]["two_stage"], BLUE, "-", "ours, 19 SR oil, 2-stage (our table)"),
             (rsi_matrix["our fluid (19 SR)"]["one_stage"], BLUE, ":", "ours, 19 SR oil, 1-stage"),
             (th_bot["rs_init"], ORANGE, "-", "Whitson, F-4 oil, 1-stage (their table)"),
             (rsi_matrix["Whitson fluid (F-4)"]["two_stage"], ORANGE, ":", "Whitson, F-4 oil, 2-stage")]

    fig, axs = plt.subplots(2, 1, figsize=(13, 9), sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1]))
    ax = axs[0]
    for w, col in wells.items():
        g = e[e.NPD_WELL_BORE_NAME == w].set_index("DATEPRD").gor
        ax.plot(g.index, g, ".", color=col, ms=2, alpha=0.35)
        ax.plot(g.rolling("14D").median().index, g.rolling("14D").median(), "-", color=col, lw=1.6,
                label=f"{w[5:]} daily GOR (dots) and 14-day median")
    for v, col, ls, lab in lines:
        ax.axhline(v, color=col, ls=ls, lw=1.8, label=f"Rsi {v:.0f}: {lab}")
    ax.axvspan(first.DATEPRD.min(), first.DATEPRD.max(), color=GREY, alpha=0.12, lw=0)
    ax.text(first.DATEPRD.min(), 182, " first 4 weeks", fontsize=8, color=INK)
    ax.set_ylim(100, 185)
    ax.set_ylabel("GOR (Sm3/Sm3)")
    ax.set_title("a) Produced GOR of the first two producers against each model's initial solution GOR",
                 loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="lower left")
    ax = axs[1]
    for w, col in wells.items():
        g = e[(e.NPD_WELL_BORE_NAME == w) & (e.AVG_DOWNHOLE_PRESSURE > 1)].set_index("DATEPRD").AVG_DOWNHOLE_PRESSURE
        ax.plot(g.index, g, "-", color=col, lw=1.1, label=f"{w[5:]} downhole gauge (flowing)")
    ax.axhline(summary["pb"], color=BLUE, lw=1.8, label=f"bubble point, ours {summary['pb']:.0f} bar")
    ax.axhline(th_bot["pb_init"], color=ORANGE, lw=1.8, label=f"bubble point, Whitson {th_bot['pb_init']:.0f} bar")
    ax.axvspan(first.DATEPRD.min(), first.DATEPRD.max(), color=GREY, alpha=0.12, lw=0)
    ax.set_ylim(180, 320)
    ax.set_ylabel("Pressure (bar)")
    ax.set_title("b) Downhole gauge pressure (gauge above the perforations: the sandface pressure is higher)",
                 loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="lower left")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle("Q4  Field GOR from first oil (Volve production data, daily allocation)", x=0.01, ha="left",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "q4_field_gor.png", dpi=130)
    plt.close(fig)
    return q


# ----------------------------------------------------------------------------- Q5
def q5_viscosity(summary, th_bot):
    f4, sr = pm.LAB["F4_MDT"], pm.SR
    th_u = th_bot["under"]                                   # p, Bo, mu at Rsi
    p_init = th_bot["p_init"]
    cmu_t = cp.log_slope(th_u[:, 0], th_u[:, 2], th_bot["pb_init"], p_init)
    curves = {}
    for nm, s, pb_ in (("F-4 lab (6103-MA)", f4, f4["cme_pb"]), ("19 SR lab", sr, sr["cme"]["pb"])):
        p, mu = np.array(s["viscosity"]["p"]), np.array(s["viscosity"]["mu"])
        k = p >= pb_ - 1e-6
        curves[nm] = (p[k] - pb_, mu[k] / mu[np.argmin(np.abs(p - pb_))])
    cmu_f4 = cp.log_slope(np.array(f4["viscosity"]["p"]), np.array(f4["viscosity"]["mu"]), f4["cme_pb"],
                          f4["reservoir_pressure"])
    cmu_sr = cp.log_slope(np.array(sr["viscosity"]["p"]), np.array(sr["viscosity"]["mu"]), sr["cme"]["pb"],
                          sr["viscosity"]["p"][0])
    dp = p_init - th_bot["pb_init"]
    q = dict(cmu=dict(whitson_lbc=cmu_t, f4_lab=cmu_f4, sr_lab_to_360=cmu_sr, ours=summary["cmu"]),
             increase_pct_over_whitson_span=dict(span_bar=dp, **{k: 100 * (np.exp(v * dp) - 1) for k, v in
                                                                 dict(whitson_lbc=cmu_t, f4_lab=cmu_f4,
                                                                      ours=summary["cmu"]).items()}))
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.8))
    ax = axs[0]
    st = th_bot["sat"]
    k = st[:, 0] <= th_bot["pb_init"] + 1e-6
    ax.plot(st[k, 0], st[k, 3], "-", color=ORANGE, lw=2, label="Whitson table, saturated (LBC)")
    ax.plot(th_u[:, 0], th_u[:, 2], "--", color=ORANGE, lw=2, label="Whitson table, above Pb (LBC)")
    ou = pd.read_csv(cp.OURS / "pvt_oil.csv", comment="#")
    ax.plot(ou.iloc[:, 0], ou["muo"], "-", color=BLUE, lw=2, label="ours, saturated (19 SR lab curve)")
    pu = np.linspace(summary["pb"], 400, 20)
    ax.plot(pu, summary["mu_ob"] * np.exp(summary["cmu"] * (pu - summary["pb"])), "--", color=BLUE, lw=2,
            label="ours, above Pb")
    ax.plot(f4["viscosity"]["p"], f4["viscosity"]["mu"], "o", color=ORANGE, mfc="white", ms=6,
            label="F-4 lab, 107 C (with 12.5 % mud, Pb 213)")
    ax.plot(sr["viscosity"]["p"], sr["viscosity"]["mu"], "o", color=BLUE, mfc="white", ms=6,
            label="19 SR lab, 106 C (Pb 274)")
    ax.set_xlim(100, 410)
    ax.set_ylim(0.4, 0.95)
    ax.set_xlabel("Pressure (bar)")
    ax.set_ylabel("Oil viscosity (cP)")
    ax.set_title("a) Oil viscosity: lab data and the two tables", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax = axs[1]
    xx = np.linspace(0, 190, 50)
    for (nm, (x_, y_)), col in zip(curves.items(), (ORANGE, BLUE)):
        ax.plot(x_, y_, "o", color=col, mfc="white", ms=6, label=nm)
    ax.plot(th_u[:, 0] - th_bot["pb_init"], th_u[:, 2] / th_u[0, 2], "--", color=ORANGE, lw=2,
            label=f"Whitson table (LBC), c_mu {cmu_t * 1e3:.2f}e-3 /bar")
    ax.plot(xx, np.exp(summary["cmu"] * xx), "--", color=BLUE, lw=2,
            label=f"ours (19 SR lab), c_mu {summary['cmu'] * 1e3:.2f}e-3 /bar")
    ax.plot(xx, np.exp(cmu_f4 * xx), ":", color=ORANGE, lw=1.4,
            label=f"F-4 lab fit, Pb to 332.8 bar, c_mu {cmu_f4 * 1e3:.2f}e-3 /bar")
    ax.axvline(dp, color=GREY, lw=1, ls="--")
    ax.text(dp, 1.005, f" Whitson's Pb to initial\n pressure: {dp:.0f} bar", fontsize=8, color=INK)
    ax.set_xlim(0, 190)
    ax.set_ylim(1.0, 1.32)
    ax.set_xlabel("Pressure above the bubble point (bar)")
    ax.set_ylabel("Viscosity / viscosity at the bubble point")
    ax.set_title("b) The pressure effect above Pb: how fast viscosity rises", loc="left", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.suptitle("Q5  Viscosity above the bubble point: Whitson's LBC rises faster than both lab curves",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "q5_viscosity.png", dpi=130)
    plt.close(fig)
    return q


# ----------------------------------------------------------------------------- main
def main():
    summary = json.loads((cp.OURS / "pvt_summary.json").read_text())
    comparison = json.loads((OUT / "comparison.json").read_text())
    th_bot = cp.their_bot()
    d = daily_production()
    res = dict(q1=q1_sample(d), q2=q2_engine(), q3=q3_oil(summary),
               q4=q4_field(d, summary, th_bot, comparison["rsi_matrix"]), q5=q5_viscosity(summary, th_bot))
    (OUT / "followup.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=lambda v: round(float(v), 4)))


if __name__ == "__main__":
    main()
