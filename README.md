# Code for "Mechanistic Origins of Baseline Drift in Metal-Oxide Semiconductor Gas Sensors"

Authors: Alaa H. Jassim, Ameer J. Fadhl, Haneen Abd Alhussien Altaie, Mahdi F. Jawaad

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24570468.svg)](https://doi.org/10.5281/zenodo.24570468)

Python scripts that reproduce the original analyses in the review: the reanalysis of
two public datasets (Sections 9.6 and 9.7, Figures 6 and 7, Supplementary Tables S2-S7)
and the calculated Figures 1-5.

The raw datasets are NOT included. Download them from the original repositories
(both CC BY 4.0) and cite them:

| Analysis | Dataset | DOI |
|---|---|---|
| Section 9.6, Fig. 6, Tables S2-S5 | Woerner, Eimler, Pein-Hackelbusch, *Long-Term Drift Behavior of Electronic Nose* (v1), Zenodo 2025 | https://doi.org/10.5281/zenodo.15681119 |
| Section 9.7, Fig. 7, Tables S6-S7 | Arendes, Amann, Schuetze, Bur, *Lab calibrations of MOS gas sensors: Dataset to investigate drift compensation* (v1.0.0), Zenodo 2025 | https://doi.org/10.5281/zenodo.15423482 |

MD5 checksums of the files used:
- Woerner archive: `9937678cac4118c53287276009172a74`
- `Zenodo_First_Calibration.mat`: `0205135ec71cf52c9b33fe1215d61cd5`
- `Zenodo_Second_Calibration.mat`: `e0b15cfb6d3fffdefd3ac76ebdec379a`

## Requirements

Python 3.11 or later (tested with Python 3.13, NumPy 2.5, SciPy 1.18, pandas 3.0, Matplotlib 3.11).

    pip install -r requirements.txt

## How to run

### Section 9.6 (Woerner et al.)
1. Download and extract the archive. The extracted folder contains `Day 1` ... `Day 40`.
2. Run

       python woerner/run_all.py <extracted folder> [output folder]

   Steps: `parse.py` (session baselines, `baselines.csv`) -> `fit.py` (humidity and trend
   models, Table S4) -> `fit2.py` and `within.py` (further fits and within-session drift) ->
   `analyte.py` (within-session drift by analyte position, Table S5) -> `export.py`
   (Tables S2 and S3) -> `fig6.py` (Figure 6). See `run_all.py` for the exact order.

### Section 9.7 (Arendes et al.)
1. Download `Zenodo_First_Calibration.mat` and `Zenodo_Second_Calibration.mat`.
2. Run

       python arendes/run_arendes.py <first.mat> <second.mat> [output folder]

   Steps: `ar_features.py` (step features: mean of the last 2 s, i.e. 20 points at 10 Hz, of each step) ->
   `ar_fit.py` (regression within each calibration) -> `ar_summary.py` (Table S6) ->
   `ar_fig7.py` (Figure 7) -> `ar_arrhenius.py` (Table S7: split of the clean-air change
   into a constant part and a part linear in 1000/T; qualitative only, see Section 9.7).

The default output folder is `out/` next to the scripts.

### Figures 1-5

    python figures/make_figures.py

writes Figures 1-5 (PNG and PDF) next to the script. Figures 2 and 5 are calculated from
parameters given in the cited publications, as described in Supplementary Section S2.

## Outputs

| File | Content |
|---|---|
| `TableS2_woerner_daily_baselines.csv` | session baselines |
| `TableS3_woerner_regression_by_sensor.csv` | humidity and trend regression by sensor |
| `TableS4_woerner_model_comparison.csv` | model comparison with boundary flags |
| `TableS5_woerner_within_session_by_analyte.csv` | within-session drift by analyte position |
| `TableS6_arendes_calibration_comparison.csv` | baseline, sensitivity and drift-rate comparison by pixel and step |
| `TableS7_arrhenius.csv` | constant and 1/T terms of the clean-air change by pixel |
| `Figure6_*.png/.pdf`, `Figure7_*.png/.pdf` | figures as in the review |

Intermediate files: `baselines.csv` (Section 9.6), `ar_feat.npz` and `ar_fit.npz` (Section 9.7).

## Notes

- All numbers are the authors' calculations from the public data. They are not results
  reported by the dataset authors.
- The Arendes log conductance is in the dataset's own units, and no conversion to resistance is made.
- Treat downloaded archives as untrusted input. Extract them into their own folder and
  pass paths as arguments (for example, `python -I script.py <path>`).

## How to cite

Jassim, A.H.; Fadhl, A.J.; Altaie, H.A.A.; Jawaad, M.F. Analysis code for "Mechanistic Origins
of Baseline Drift in Metal-Oxide Semiconductor Gas Sensors" (v1.0.0). Zenodo 2026.
https://doi.org/10.5281/zenodo.24570468

## License

Code: MIT (see `LICENSE`). The datasets keep their own CC BY 4.0 licences.
