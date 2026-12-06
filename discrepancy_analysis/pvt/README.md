# PVT discrepancy analysis: our model against Whitson AS

**Compared:**
- **Ours:** the agent-built PVT, `output_data/pvt/`, from `src/pvt_model.py`, step 2 of the build.
- **Theirs:** Whitson AS, *Volve-Fluid-Model-Development*, a whitsonPVT model built from the 15/9-F-4 MDT sample
  6103-MA (`Volve-Fluid-Model-Development/`, github.com/WhitsonAS/Volve-Fluid-Model-Development, commit
  5e7298e).

**Contents:**
- Sections 1–5: the first comparison.
- Section 6: answers to the five follow-up questions, with one figure each.
- Section 7: what to do from our side, and what was done.
- Section 8: Whitson's report decks: where the 245 bar comes from.
- Section 9: the change log of this analysis.

> **⚠ Main open PVT question: the platform separator conditions**
>
> The separator process turns reservoir oil into the stock-tank oil and gas that the production data count. Our
> table uses the F-4 lab test (35 bar / 35 °C, then 1 atm / 15 °C), because no Volve data give the platform's own
> separator conditions. The PUD (2005) design process is 41 bara at about 73 °C, then 1.2 bara.
>
> | Base 19 SR oil, 107.7 °C | Pb | Rsi | Bo at Pb | STOIIP |
> |---|---|---|---|---|
> | F-4 lab test (our base) | 274.9 | 144.2 | 1.459 | – |
> | PUD process, 2nd stage 40 °C | 274.9 | 150.9 (+4.7 %) | 1.484 (+1.8 %) | −1.7 % |
> | PUD process, 2nd stage 60 °C | 274.9 | 156.3 (+8.4 %) | 1.505 (+3.2 %) | −3.1 % |
> | PUD process, 2nd stage 75 °C | 274.9 | 160.5 (+11.3 %) | 1.522 (+4.4 %) | −4.2 % |
>
> F-12's first four weeks (13 Feb – 9 Mar 2008, gauge 282–303 bar, above Pb) produced a GOR of **144.6**. That
> agrees with our base to 0.3 %, and is 4–11 % below what the same oil gives through the PUD process.
>
> **Is it important for the simulation?** It does not block the base case. It is one of the history-match
> uncertainties to carry.
> - **What it changes:** the simulated GOR, by 5–11 %, which the history match compares directly with the data.
>   STOIIP moves by only 2–4 %, smaller than the geological uncertainty.
> - **The pitfall:** the separator and the bubble point are coupled. The observed 144.6 fits two different
>   pictures equally well:
>   1. the F-4 test process with the 19 SR oil (Pb ≈ 275 bar);
>   2. the PUD process with a leaner oil (Pb ≈ 255–266 bar, §6.4).
>   GOR alone cannot tell them apart. Fixed wrongly, the history match would push the error into the bubble point,
>   the fluid regions or the gas relative permeability.
> - **How it gets settled:**
>   - No Volve separator measurements exist in the data village (searched, §7.1). It cannot be settled from data.
>   - Keep the F-4 test as the base. Carry the PUD process, together with the matching lower-Pb oil, as one
>     linked sensitivity.
>   - Let the pressure history decide: from 2008 the gauges read 225–270 bar, between the two bubble points.
>     With Pb 275, free gas forms near the wells and the GOR rises. With Pb about 260, it mostly does not.

**Reproduce:**
- `uv run discrepancy_analysis/pvt/compare_pvt.py` writes `results/pvt_comparison.png` and `results/comparison.json`.
- `uv run --with openpyxl discrepancy_analysis/pvt/followup_pvt.py` writes `results/q1_sample.png`,
  `q3_oil.png`, `q4_field_gor.png`, `q5_viscosity.png` and `followup.json`.

**The comparison is one-way.** Nothing from the Whitson repository went into our model or into resim:
- Our PVT was finished before this comparison, and it was not changed afterwards.
- All lab and field data used here come from the Volve data village, through `input_data/`:
  - the PVT reports;
  - the Volve PUD (2005);
  - production data, MDT pressures and well picks.
- The Whitson repository was read only for Whitson's own model outputs:
  - the Eclipse 300 EOS (`Reservoir Model.ecl`);
  - the Eclipse 100 black-oil table (`Extrapolated-BOT.ecl`);
  - the RSVD table (`ECL-RSVD-Data.inc`);
  - for the engine check of §6.2 only, their detailed model (`Detailed-Model.xlsx`) and its sample compositions
    (`Detailed-Slate-Sample-Compositions.xlsx`).

![comparison](results/pvt_comparison.png)

## 1. Headline numbers

| | Whitson AS | Ours |
|---|---|---|
| Sample | 15/9-F-4 MDT 6103-MA, 2,928.7 m TVD, oil-based mud 12.5 wt % (decontaminated by whitsonPVT) | 15/9-19 SR DST 1, 2,861–2,878 m TVDSS, separator and bottom-hole samples |
| Formation of the sample | **Heather sand** (their spreadsheet says Hugin; see §6.1) | Hugin |
| EOS | PR79, 8 components (lumped from a 72-component detailed model), LBC P4 tuned | PR78, 15 components |
| Temperature | 107.0 °C | 107.7 °C |
| Separator | 1 stage, 1 atm / 15.6 °C | 2 stages, 35 bar / 35 °C, then 1 atm / 15 °C (the F-4 report's test) |
| Initial pressure used | 332.8 bar at 2,928.7 m, measured in the Heather sand; the virgin Hugin pressure at that depth is 331.9 bar (§6.1) | 328 bar at 2,870 m (19 SR DST, Hugin, 1993) |
| Bubble point | 245.1 bar | 274.9 bar |
| Rsi | 127.6 Sm³/Sm³ | 144.2 Sm³/Sm³ |
| Bob | 1.396 | 1.459 |
| Oil viscosity at Pb | 0.549 cP (LBC) | 0.537 cP (lab curve) |
| co, Pb to initial pressure | 1.98e-4 /bar | 1.91e-4 /bar (19 SR CME) |
| cμ, Pb to initial pressure | 1.86e-3 /bar (LBC) | 1.21e-3 /bar (19 SR lab) |
| Stock-tank oil density | 880.8 kg/m³ | 869.8 kg/m³ |
| Surface gas density | 1.083 kg/m³ | 0.992 kg/m³ (two-stage gas) |

## 2. Engine check: their EOS run in our engine

I ran Whitson's 8-component EOS through `resim.fluids` with their:
- temperature;
- separator;
- LBC coefficients;
- viscosity critical volumes.

The comparison is with the values their software exported in the black-oil table.

| | whitsonPVT | resim.fluids, their 8-component EOS | Difference |
|---|---|---|---|
| Bubble point at 107 °C (bar) | 245.05 | 242.22 | −1.2 % |
| Rsi, 1 stage (Sm³/Sm³) | 127.62 | 126.82 | −0.6 % (0.2 % is our 15 °C standard against their 15.56 °C) |
| Bo at Pb | 1.3959 | 1.3951 | −0.05 % |
| Oil viscosity at Pb (cP) | 0.549 | 0.542 | −1.3 % |
| Stock-tank oil density (kg/m³) | 880.78 | 880.59 | −0.02 % |
| Surface gas density (kg/m³) | 1.0832 | 1.0819 | −0.1 % |

- **Volumes and densities agree.** The large differences in §1 come from the inputs (sample, separator,
  viscosity method), not from the code.
- **The 2.8-bar bubble-point gap is now explained (§6.2), and it is not our engine.**
  - Their black-oil table was generated from their 72-component detailed model.
  - Run in our engine, that model gives **245.04 bar** against their 245.05.
  - The gap is between their own detailed model and their 8-component lumped model.

## 3. Where the differences come from

**a) Different oil: different formation, different well.**
- The F-4 PVT report (ResLab 70-00286, Table 2.1.1, PDF p8) gives the sampling point as
  3,245.5 m MD / 2,928.7 m TVD, *Formation: Heather*.
- The Volve well picks put the sample inside the "Heather Fm. Sand VOLVE", 3.8 m above the Hugin top.
- The F-4 MDT run reads the Heather sand at virgin pressure, while the Hugin below it was already about 13 bar
  depleted (§6.1).
- Whitson's spreadsheet labels the sample "Hugin".

**b) Rsi split into fluid and separator.**

| Rsi (Sm³/Sm³) | 1 stage | 2 stages (F-4 test) |
|---|---|---|
| Whitson fluid (F-4, Heather) | 127.6 (126.8 in our engine) | 117.6 |
| Our fluid (19 SR, Hugin) | 155.1 | 144.2 |

- The **fluid** accounts for about 27 Sm³/Sm³.
- The **separator** accounts for about 10 Sm³/Sm³. A two-stage separator keeps more intermediates in the oil.
- Their single-stage 127.6 agrees with the F-4 lab's own decontaminated flash, 126.5 (report PDF p21).
- Our EOS, tuned only on 19 SR, predicts 127.9 for the F-4 composition blind (§6.3). The difference is the oil
  itself, not the decontamination or the EOS.

**c) Viscosity method.** Their table uses tuned LBC, which rises about 40 % faster above Pb than the lab curves
(§6.5).

## 4. Against data neither model was built on

**Solution GOR with depth** (single-stage flash, the basis of their RSVD):

| | Depth (m TVDSS) | Lab | Whitson RSVD | Ours (grading from 19 SR) |
|---|---|---|---|---|
| 15/9-19 SR DST 1 (Hugin) | 2,870 | 159.1 | 131.5 | 155.1 |
| 15/9-F-4 MDT (Heather sand), decontaminated | 2,929 | 126.5 | 127.6 | 150.5 |
| 15/9-19 A DST 2A (Hugin) | 3,076 | 111.8 | 123.2 (at 3,000 m, the end of their table) | 140.1 |

- Each model matches the sample it was built on. Neither matches the other wells.
- Isothermal gravity grading is −0.065 Sm³/Sm³ per m in theirs and −0.076 in ours. That is too weak to connect
  the samples in either model.
- Volve's oils differ between areas and formations by more than gravity explains. The Volve PUD (2005) says the
  same: "PVT egenskapene indikerer mest sannsynlig to systemer" (the PVT properties most likely indicate two
  systems).

**Field produced GOR:** see §6.4. That section replaces the monthly comparison made here at first, which did not
account for the platform process.

## 5. What it means for the simulation model

- **Initial oil in place:** their Bob is 4.3 % lower than ours (1.396 against 1.459). For the same pore volume,
  their stock-tank oil in place would be about 4.5 % higher.
- **Solution gas:** their Rsi is 11 % lower than ours. Their fluid cannot produce the field's GOR through any
  separator we can justify (§6.4).
- **Bubble point:** theirs is 30 bar lower (245 against 275 bar). In their fluid, gas comes out of solution
  later under depletion.
- **Initial pressure:** their 332.8 bar was measured in the Heather sand. The number is nevertheless close to the
  virgin Hugin pressure at that depth (331.9 bar; §6.1). The first version of this README called it "the wrong
  sand's pressure"; that was right about the sand but not about the number.

---

## 6. Follow-up questions

### 6.1 Q1: Why did Whitson use the Heather sand? Does it make sense against the Volve data?

![Q1](results/q1_sample.png)

**Their reason.** Whitson's repository never discusses the formation:
- Its README calls the work a *"single sample fluid model development"*, a demonstration of whitsonPVT.
- It chose bottle 6103-MA because that bottle has the full experiment set: CME, separator test and viscosity.
- That set exists because StatoilHydro had chosen 6103-MA, the bottle with the lower mud contamination, for
  further analysis (F-4 report PDF p3 and p7).
- Their spreadsheet labels the sample "Hugin". Nothing indicates that they knew it is from the Heather sand.

**Possible reason it was the only sample used (my inference, not stated anywhere):**
- It is the only Volve PVT report that is machine-readable and modern, with a composition to C36+.
- The 15/9-19 SR (1993) and 15/9-19 A (1998) reports are scanned images; text extraction returns only about
  400 characters from each.

I searched the Volve PDFs for the formation and pressure evidence:
- the F-4 PVT report;
- the PUD (*Plan for utbygging og drift av Volve*, February 2005);
- the F-4 completion report.

Findings:

1. **The sample is in the Heather sand, not the Hugin.**
   - F-4 report Table 2.1.1 (PDF p8) gives *Formation: Heather* at 3,245.5 m MD.
   - The Volve well picks (`Well_picks_Volve_v1.dat`) at F-4 are: Heather Fm. Sand VOLVE top 3,222.0 m MD,
     Hugin top 3,249.3 m MD. The sample is 3.8 m above the Hugin top, panel b.
   - The Heather sand is a mapped unit across the field, 1–31 m thick in the wells. It is not part of the
     reservoir as the PUD defines it ("Reservoaret utgjøres av Hugin-formasjonen") or as our grid builds it
     (Hugin top to base).
2. **The sand was not in pressure communication with the producing Hugin**, panel b.
   - The F-4 MDT run of 27 Feb 2008 came 15 days after F-12's first oil (12 Feb 2008).
   - The virgin pressure comes from the PUD's 340 bar at 3,060 m, with the oil gradient of the F-4 Hugin points
     (0.062 bar/m, 2,933–3,000 m). The 19 SR DST's 328.0 bar (1993) sits 0.25 bar from that line.
   - The **Heather sand reads 332.8 bar, 0.9 bar above virgin.**
   - The **Hugin 4 m below reads 318.7 bar, 13.4 bar below virgin.**
   - F-12 had produced 40,000 Sm³ of oil by then, panel c, and water injection only started on 23 Apr 2008.
   - The producing Hugin had depleted; the Heather sand had not.
   - The mobility agrees with a separate sand: 6.8 mD/cP at the sample point against a Hugin median of
     181 mD/cP.
3. **The PUD's design fluid comes from 19 SR and 19 A, not from F-4.**
   - The PUD (Table 4.2, PDF p21) lists 19 A and 19 SR: Pb 235.5 / 273.8 bar, GOR 111.8 / 159.1.
   - It states that "most likely two systems" were implemented in the reservoir model.
   - The F-4 sample (2008) came after the PUD.

**Does picking it make sense?**
- As a sample of *Volve oil*, yes:
  - It is good data, and the decontamination is consistent with the lab's.
  - Its GOR (126.5) falls between the two Hugin DSTs (159.1 and 111.8).
- As *the* fluid for a Hugin reservoir model, it is the weakest of the three samples:
  - It comes from a sand outside the reservoir that was not communicating with it.
  - The produced GOR of every Volve producer is above what it can give (§6.4).
- 19 SR is in the Hugin, 300 m from F-12, the first producer, and matches the early production best.
- Whitson's initial pressure (332.8 bar) is close to the virgin Hugin pressure, but only because the Heather sand
  had not been depleted.

### 6.2 Q2: The 2.8-bar bubble-point gap: can it be fixed later, and what causes it?

**Resolved: nothing to fix in our engine.** The steps were:

| Check | Pb (bar) | Rsi, 1 stage | Bo at Pb |
|---|---|---|---|
| Their black-oil table header (exported) | 245.05 | 127.62 | 1.3959 |
| Their 8-component lumped EOS, our engine, stability bisection | 242.22 | 126.82 | 1.3951 |
| Same, **direct saturation-pressure solve** (Σ zᵢKᵢ = 1, independent of the stability test) | 242.21 | | |
| **Their 72-component detailed model**, decontaminated 6103-MA, our engine | **245.04** | **127.38** | **1.3962** |
| Their detailed model, contaminated 6103-MA, our engine / **Volve lab** | 213.08 / **213.1** | 108.8 / **109.8** | |
| Their detailed model, contaminated 4720-EA, our engine / **Volve lab** | 215.70 / **215.4** | 109.3 / **117.9** | |

- **Cause.** Their black-oil table and their 8-component Eclipse 300 EOS are two different models.
  - Their black-oil table and its header come from the detailed model, the "Default whitsonPVT Model".
  - That model has 72 components, including mud pseudo-components C7M–C36M.
  - Their README says they lumped it to 8 components "without the need to re-tune". The lumping costs 2.8 bar of
    bubble point.
  - Our engine reproduces the detailed model's Pb to 0.01 bar, and Rsi and Bo to 0.2 % and 0.02 %. The Rsi
    residual is the 15 °C against 15.56 °C standard temperature.
- **Our bisection is not at fault.** A direct saturation solve agrees with it to 0.01 bar for the lumped model.
- **Side finding on their validation sample.**
  - Their README says bottle 4720-EA has "only a single CME".
  - The Volve report also has its single-stage flash (PDF p12, p33–37): 117.9 Sm³/Sm³ measured.
  - Their detailed model gives 109.3 for that bottle, 7 % low, while it matches the bottle's Pb (215.7 against
    215.4).
  - The two bottles were taken at the same point in the same run, yet their measured GOR differs by 8 Sm³/Sm³.
    After correction for mud, the lab gives 126.5 and 137.6.
- **What this does *not* show: that "an 8-component model achieves the same result".**
  - The 8-component model above is **Whitson's own lumped model**, not ours. It loses 2.8 bar against their
    72-component parent, so it does *not* reproduce the parent exactly.
  - **Our model has 15 components:** N2, CO2, C1–C6 as defined components, and five C7+ pseudo-components
    (C7–C9, C10–C13, C14–C19, C20–C29, C30+). It was characterised from the 19 SR composition, which stops at C20+.
  - The two models describe **different oils** (19 SR Hugin against decontaminated F-4 Heather), so their results
    are not meant to agree.
  - A fair statement:
    - Our 15-component EOS, tuned with five parameters, fits its own sample (19 SR): Pb 273.7 against 273.8, and
      the CME, DL and flash data at a weighted rms of 1.84 measurement tolerances.
    - It predicts the 19 A oil blind to 4.6 % on Pb and 2 % on GOR.
    - Whitson's 72-component model reproduces both contaminated F-4 bottles' Pb to 0.3 bar.
    - Each model fits its own data. Neither result shows that fewer components are better.
- **Possible later improvement (optional):** a resim regression test that the bisection Pb equals a direct
  saturation solve. It is not needed for our model.
- These detailed-model numbers were used only to explain the engine check. Nothing changed in our engine or
  model.

### 6.3 Q3: Decontamination is fine, but the oil differs. How?

![Q3](results/q3_oil.png)

All numbers below are from the Volve reports:
- 19 SR: PDF p6 and p8.
- F-4 corrected for mud: PDF p21–22, Table 4.3.6, now in `volve_pvt_lab.yaml` as `composition_corrected`.
- 19 A: PDF p9 and p12.

| | 19 SR (Hugin, 2,870 m) | F-4 corrected (Heather sand, 2,929 m) | 19 A (Hugin, 3,076 m) |
|---|---|---|---|
| Dissolved light gas N2+CO2+C1 (mol %) | **48.9** | **44.1** | 42.2 |
| CO2 (mol %) | 4.95 | 3.80 | 1.62 |
| C10+ (mol %) | 22.9 | 26.1 | 28.9 |
| Single-stage GOR, lab (Sm³/Sm³) | 159.1 | 126.5 (bottle 4720-EA: 137.6) | 111.8 |
| Stock-tank oil density (kg/m³) | 883.0 | 879.8 | 900.5 |
| Gas gravity | 0.885 | 0.879 | 0.856 |
| Pb, lab (bar) | 273.8 | not measured after decontamination (213.1 with mud) | 235.5 |

- **The stock-tank oil (the dead oil) of F-4 is the same kind as 19 SR's.**
  - The density is 880 against 883 kg/m³, and the gas gravity 0.879 against 0.885.
  - 19 A's is clearly heavier (900.5 kg/m³).
- **What differs is how much gas is dissolved in it.**
  - The F-4 oil carries 4.8 mol % less light gas: C1 −3.6, CO2 −1.2.
  - Its GOR is therefore 20 % lower (126.5 against 159.1).
  - It is an *undersaturated, gas-poorer version of the 19 SR oil*, between the two Hugin DSTs.
- **The difference is not the decontamination.**
  - Before any correction, the two F-4 bottles measured 109.8 and 117.9.
  - The lab's mud-corrected values are 126.5 and 137.6. Even the higher one is 21 Sm³/Sm³ below 19 SR.
- **It is not the EOS either.**
  - Our EOS, tuned on 19 SR alone, predicts the F-4 corrected composition blind at GOR 127.9 against lab 126.5,
    and stock-tank density 880.2 against 879.8.
  - Through the F-4 two-stage test it gives 116.9 against Whitson's 117.6.
  - Whose EOS you use does not matter: the oil is different.
- **Bubble point.** There is no lab value for the decontaminated F-4 oil:
  - Whitson's model gives 245.0 bar (6103-MA) and 251.2 bar (4720-EA).
  - Our EOS gives 238.3.
  - Our EOS over-predicts the 19 A lab Pb by 10.8 bar, so its F-4 value is uncertain by about that much.

### 6.4 Q4: The basis for "their fluid does not fit the produced GOR"

![Q4](results/q4_field_gor.png)

**The reasoning.** The produced GOR equals the oil's initial solution GOR, measured through the platform process,
only while no free gas flows. That needs the pressure around the well to be above the bubble point. The cleanest
window is F-12's first four weeks (13 Feb – 9 Mar 2008):
- **Downhole gauge 282–303 bar**, above both bubble points (Whitson 245, ours 275). The gauge sits above the
  perforations, so the sandface pressure is higher still.
- Water cut 0.05 %. Wellhead pressure 111 bar, so the well flowed naturally and needed no gas lift.
- **Produced GOR median 144.6 Sm³/Sm³, P10–P90 138.0–147.4.**

Every later producer starts in the same range (first 30 days, daily data):

| Well | F-12 | F-14 | F-11 | F-15 D | F-1 C | F-5 |
|---|---|---|---|---|---|---|
| First oil | Feb 2008 | Jul 2008 | Jul 2013 | Jan 2014 | Apr 2014 | Apr 2016 |
| GOR, first 30 days | 145.2 | 146.5 | 151.8 | 148.8 | 143.2 | 159.0 (water cut 34 %) |

**What each fluid gives through each plausible process.** All values are Rsi in Sm³/Sm³, for 19 SR (ours) and
F-4 (Whitson):

| Process | Ours | Whitson | Field (F-12, first 4 weeks) |
|---|---|---|---|
| F-4 report's two-stage test: 35 bar / 35 °C, then 1 atm / 15 °C (our table) | **144.2** | 117.6 | 144.6 |
| Single stage to 1 atm (their table) | 155.1 | 127.6 | 144.6 |
| **PUD platform design** (§7.4.3: 40 barg then 0.2 barg). Stage 1 at the 73 °C wellhead temperature, stage 2 at 40–75 °C (heating is fitted there; temperature not given) | 151–161 | 124–135 | 144.6 |

- **Whitson's fluid is below the field under every process**, by 10–27 Sm³/Sm³.
  - Its highest value, 134.5, is below F-12's P10 of 138.
  - In this window, free gas could not lift the GOR, because the pressure was above their bubble point.
- **Ours matches within 1 % through the F-4 test separator. Through the PUD design process it is 4–11 % high**
  (151–161 against 145).
- So the field data rule out the F-4 oil as the produced oil, and they favour a 19 SR-type oil. How exactly ours
  matches depends on the platform's separator conditions, which no Volve report we have read gives. That is the
  main open item from this analysis (§7).
- **Caveats.**
  - The daily gas is allocated: the flat stretches in panel a are test-separator GORs carried between monthly
    tests, which the PUD describes.
  - The PUD includes gas lift for start-ups. It was not needed in the window above (wellhead pressure 111 bar).
  - Over 2008–2009, F-12's gauge was below our bubble point on 88 % of days and below Whitson's on 34 %.
    So the later GOR (dip to 135 in 2009, rise to 150–155 from 2010) includes free-gas effects and cannot be
    read as Rsi.

### 6.5 Q5: What "overstates the pressure effect" on viscosity means

![Q5](results/q5_viscosity.png)

**What it means:**
- Above the bubble point the oil is single-phase. Raising the pressure only compresses it, and as the molecules
  are pushed closer together the viscosity rises.
- The rate is the **viscosibility**, cμ = d(ln μ)/dp: the fractional increase in viscosity per bar.
- A simulator uses it to compute the viscosity of undersaturated oil from the value at the bubble point.
- "Overstates" means Whitson's table makes the viscosity rise faster with pressure than the measurements do.

**The evidence (panel b, viscosity divided by its value at Pb, against the pressure above Pb):**

| Source | cμ (1/bar) | Rise over Whitson's Pb → initial pressure (88 bar) |
|---|---|---|
| Whitson table (tuned LBC correlation) | 1.86e-3 | +17.7 % |
| F-4 lab, the sample Whitson used (PDF p27; Pb 213.1 to 332.8 bar) | 1.32e-3 | +12.3 % |
| 19 SR lab (PDF p12) | 1.17e-3 to 360 bar | |
| Ours (19 SR lab, Pb to 328 bar) | 1.21e-3 | +11.2 % |

- Two independent lab curves, from different oils and labs, agree on 1.2–1.3e-3 /bar.
- The LBC correlation gives 1.86e-3, about 40 % steeper.
- LBC is a density correlation: viscosity follows a polynomial in reduced density. It is tuned here to the
  viscosity at and below Pb, which leaves the slope above Pb unconstrained.
- Caveat: the F-4 lab oil still contained 12.5 % mud filtrate. The clean 19 SR oil gives the same slope, so the
  LBC table is the outlier.
- Practical size: at the initial pressure, Whitson's oil viscosity is about 5 % higher than the lab trend. That
  matters little for flow and is the smallest of the five differences.
- We already use the lab curve, so nothing changes on our side.

## 7. What to do from our side, and what was done

All of these use Volve data only. None takes a number from Whitson. Status as of 2026-12-06.

1. **Separator process. Searched; no Volve data. Carried as a sensitivity.** See the callout at the top.
   - The four installation folders under `PI System Manager Sleipner/sensordata` hold Sleipner T, Sleipner B,
     Gudrun and Gina Krog tags, 2019–2021, after Volve shut down (Sep 2016). None is Volve.
   - `PI System Manager Sleipner/volve-to-osdu.pdf` *names* Volve tags: test separator 33-PI-3101 / 33-TI-3107,
     oil export 34-PI-3010 / 34-TI-3013, gas export 38-PI-3012. Their values are not in the data village.
     A full walk of the sensordata tree finds no `33-PI-310*` tag.
   - The production workbook has no separator columns. The only other file with "separator" in its name is the
     19 SR DST report (a well-test separator, not the platform).
   - Decision:
     - The F-4 lab test stays the base (`case_inputs.yaml` pvt_separator).
     - The PUD process, paired with a lower-Pb oil, is the linked sensitivity for the history match.
     - F-12's first four weeks (GOR 144.6) is the check.
2. **Initial pressure. Done.**
   - `case_inputs.yaml` initial_pressure: 340 bar at 3,060 m TVDSS (PUD p21).
   - `src/build_resim_case.py` now uses it for the case datum and the rock reference pressure, instead of the
     depleted F-4 Hugin MDT. The MDT stays in the build QC plot as a check.
   - The case was rebuilt: `config.yaml` has datum 3,060 m / 340 bar.
   - The rebuild needed two repairs of breakage left over from step 1, both in the builder:
     - `pm.trajectories` became `common.trajectories`;
     - a local palette replaces `pm.CAT`.
   - The builder still uses its old placeholder PVT. Switching it to `output_data/pvt` is step 6.
3. **Fluid regions. Done: the 19 A option now honours its lab Pb.**
   - Base: one region with 19 SR oil, unchanged; `pvt_oil.csv` and `pvt_gas.csv` are byte-identical.
   - `pvt_oil_19a.csv` and `pvt_gas_19a.csv`: only the C1–heavy interaction (Chueh-Prausnitz A 0.067 → 0.035) is
     refitted for that region. Everything else stays as tuned on 19 SR.

     | 19 A | Pb | GOR, 1 stage | Bo at Pb | CME misfit above / below Pb |
     |---|---|---|---|---|
     | lab (report 027) | 235.5 | 111.8 | 1.388 | |
     | blind EOS (before) | 246.3 | 114.1 | 1.3885 | 0.32 % / 0.98 % |
     | **region fit (now)** | **235.5** | 114.1 | 1.3906 | **0.17 % / 0.32 %** |
     | alternative tested: remove recombination gas | 235.5 | 107.1 | 1.370 | 0.23 % / 1.90 % |

   - Removing gas fits worse on GOR and Bo, so the interaction refit was kept.
   - The region table: Rsi 103.1, Bob 1.348.
   - It is a history-match option for the deep east block (`case_inputs.yaml` pvt_region_option).
4. **Heather sand. Done: excluded, with the evidence recorded** (`case_inputs.yaml` heather_sand).

   | Well | Heather sand gross (m MD) | Net | Oil (SW < 0.5) | Mean SW in net |
   |---|---|---|---|---|
   | F-4 (Volve CPI DLIS) | 27.3 | 15.1 | **3.4**, thin streaks; the MDT sample point is one | 0.79 |
   | 19 A | 24.5 | 8.5 | 0.2 | 0.87 |
   | 19 BT2 | 41.8 | 23.6 | 0.5 | 0.91 |
   | F-11 B (high angle) | 72.1 | 12.3 | 0.3 | 0.74 |
   | F-12 | 9.0 | 0.9 | 0.5 | 0.53 |
   | F-5 (Volve CPI DLIS) | 44.1 | 12.8 | 0 | 1.00 |
   | 19 SR, F-1 A, F-1 B, F-11 A, F-11 T2 | 1–16 | 0–3.9 | 0 | 0.98–1.00 |

   - F-14's CPI has no SW curve.
   - Oil in the Heather sand is a few metres of streaks at F-4, and a sub-metre trace elsewhere. Together with
     its separate pressure (§6.1), it stays out of the Hugin model.
5. **Engine.** No fix is needed. The bisection-against-direct-solve regression test remains optional (§6.2).
6. **Viscosity.** Keep the lab curve and lab viscosibility. Nothing changes.

## 8. Whitson's report decks: where the 245 bar comes from

Source: the six PDFs the user put in `tmp/`, read one by one. Read only for comparison; nothing feeds back into
`src/` or our inputs.

| File | What it is |
|---|---|
| `99-Volve-Fluid-Model-Development.pdf` | Full deck, 23 Jan 2025, 109 slides. Holds everything below. |
| `1730795223087.pdf` | 4 Nov 2024, part on method overview (a subset of the full deck) |
| `1730801025256.pdf` | 4 Nov 2024, part on C7+ specific-gravity modelling (subset) |
| `842555165-...-Part-5-....pdf` | 4 Nov 2024, part on oil-based-mud decontamination (subset) |
| `1031363570-...-Part-8-....pdf` and `1732871362481.pdf` | The same file twice: EOS tuning (subset) |
| `1732872172084.pdf` | 4 Nov 2024, part on phase envelopes (subset) |

Most slides are images; numbers read off plots are approximate (marked ≈).

**Two different Whitson studies.**
1. **The GitHub repository** (`Volve-Fluid-Model-Development/`) is a *single-sample* demonstration: F-4 bottle
   6103-MA, validated on 4720-EA (its README). Its black-oil table, Pb 245 bar, comes from that one oil.
2. **The report deck** is a *multi-sample* study. Slide 17 lists 15 samples from three wells:
   - 15/9-19 A: 50249-SEP (recombined) and others, with CCE, viscosity, swelling tests and slim tube;
   - 15/9-19 SR: TS-61-04 and TS-29-06 (bottom-hole), A-14629+TS-55-08 (recombined), with CCE, DLE,
     separator test and a TBP crude assay;
   - 15/9-F-4: 6103-MA and 4720-EA.
   - One detailed PR79 EOS (72 components) was tuned to all of them together (slides 55–73).

**What their multi-sample model gives** (slides 66–67, 75–80):
- 19 SR (TS-29-06): measured Pb ≈ 273 bar, matched.
- 19 A (50249-SEP): measured Pb ≈ 235 bar, matched. Their example black-oil table (slides 100–104) uses this
  sample at 106 °C, and the table's bubble point is 232.24 bar.
- F-4 6103-MA, decontaminated, at 107 °C:
  - ≈ 245 bar with the BIPs-only model ("Predictive EOS Parameters", stored as Primary, slide 89);
  - ≈ 230 bar with the BIPs + Pc model ("Adjusted Critical Pressure").
  - The lab measured only the contaminated oil: 213 bar.

**Why 245 bar.**
- No slide gives a field-wide bubble point or argues for 245.
- 245 is simply the decontaminated F-4 oil run through their Primary model. It is the repository's demo sample,
  not a choice made for the Hugin.
- It depends on the tuning choice: the alternative tuning gives about 230, a spread of about 15 bar. The 19 SR
  and 19 A values do not move between tunings, because they are measured.
- **Whitson's own full model agrees with ours on the Hugin oils: about 273 bar for 19 SR and about 235 bar for 19 A.**
  The 275-versus-245 gap is a sample choice, not an EOS disagreement.

**Other points from the deck.**
- Initial pressure: every case uses 332.8 bar, the F-4 Heather-sand MDT value (slides 75–80, 100). Our virgin
  line (§6.1) gives about 332 bar at the same depth. The difference is small, but their deck has no Hugin source.
- Separator: their example table uses 35 bara / 35 °C, then 1.0135 bara / 15.6 °C, labelled *"from PVT
  experiment (6103-EA)"*. That is the F-4 report's two-stage test, the same process as our base table.
- Mud fraction: 12.05 and 13.12 mass % for 6103-EA and 4720-EA, against the lab's 12.5 and 13.5 (slide 42).
- Viscosity: their LBC fits the 6103-MA and TS-29-06 viscosity data (slide 84).

**Pointers to Volve data we have not used yet** (to be found and read in Volve ourselves, not from the deck):
- 15/9-19 A swelling tests and slim tube on 50249-SEP (gas EOR experiments);
- TBP crude assays: A-15392 (19 SR) and 50257 (19 A);
- 19 SR recombined sample A-14629+TS-55-08 and bottom-hole sample TS-61-04.

## 9. Change log of this analysis

- **2026-12-06, first comparison:** §1–5.
- **2026-12-06, follow-up (§6–7):**
  - Engine gap explained (their lumping, not our engine).
  - Initial-pressure statement corrected: the Heather sand was at virgin pressure, and the Hugin at F-4 had
    depleted after F-12's first oil.
  - Field-GOR argument redone with daily data and the PUD's platform process. The result now depends on the
    separator assumption: ours is within 1 % through the F-4 test and 4–11 % high through the PUD design process.
  - F-4 corrected composition and the 4720-EA results added to `input_data/pvt_lab/volve_pvt_lab.yaml`, from the
    Volve report. `src/pvt_model.py` does not use them, so our PVT outputs are unchanged.
- **2026-12-06, Whitson report decks (§8):** read the six PDFs in `tmp/`. The 245 bar is the repository's
  single-sample demo (decontaminated F-4 oil, Primary tuning). Whitson's own multi-sample model reproduces the
  measured Hugin bubble points (about 273 bar for 19 SR, about 235 bar for 19 A). Nothing changes on our side.
- **2026-12-06, actions of §7:**
  - Separator callout added at the top.
  - §6.2 clarified: the 8-component model is Whitson's lump; ours has 15 components.
  - PI and production data searched: no Volve separator data.
  - Initial pressure from the PUD wired into the builder.
  - 19 A region refitted to its lab Pb.
  - Heather sand checked in the CPI logs and excluded.
  - The base PVT tables are unchanged.
