# output_data

One folder per step of the Volve build from raw data (to-do of 2026-12-06). Scripts in `src/` write here;
paths are set in `src/common.py`.

| Folder | Step | Written by |
|---|---|---|
| `static_model/` | 1. Grid from the 2014 horizons and fault polygons, properties kriged from the CPI logs | `src/build_grid.py`, `src/property_model.py` |
| `pvt/` | 2. Fluid model from the PVT reports (input_data/pvt_reports) | `src/pvt_model.py` |
| `scal/` | 3. Relative permeability, SWL, capillary pressure | (step 3) |
| `simulation/` | resim cases and runs; `2026-12-05_old_grid/` is last night's case on the rebuilt-2013 grid, superseded | `src/build_resim_case.py` |
| `web/` | files of the results artifact (3D viewer) | `src/export_web_model.py` |
| `benchmark/` | Volve's own 2013 model: figures, and the 2013 grid refitted to the 2014 horizons. Comparison only, never an input | `src/benchmark/*.py` |

The loose sample files at this level (LAS, CSV, XLSX) belong to the lasio / welly / striplog notebooks.
