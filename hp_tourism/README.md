# Tourist Vehicle Movement in Himachal Pradesh: Segmentation, Anomaly Detection & Forecasting (Dissertation)

**Data disclosure:** the record-level data is **synthetic** (100,000 vehicle observations, 21 columns, 12 districts, Jan-2023 to Dec-2024).
It is generated from a latent-factor model and calibrated to published HP Tourism Department figures: state totals,
January-June totals, district shares, Lahaul & Spiti seasonality and the July-August 2023 monsoon disruption.

**Stack:** Python · pandas · scikit-learn (K-Means, Isolation Forest) · statsmodels (SARIMA / SARIMAX) · SciPy · Jupyter

## Pipeline
| Step | File |
|---|---|
| Calibration targets (published [P] vs assumed [A]) | `src/calibration.py` |
| Generator: latent factors → records, raking (IPF), raw defects, answer key, external tables | `src/generate_dataset.py` |
| 14-section analysis notebook (built + executed) | `src/build_notebook.py` → `notebooks/HP_Tourism_Analysis.ipynb` |
| Findings report | `src/build_report.py` → `report/HP_Tourist_Vehicle_Analysis_Report.pdf` |

## Results
* Calibration: state totals and Jan-Jun totals within about 1 %; Kullu 2024 share 19.7 % (published 19.6 %).
* Realistic correlations (max |r| 0.91, down from 0.99 in v1): speed ↔ congestion −0.45, speed ↔ risk −0.63.
* K-Means (k = 4): peak-season congestion · high-altitude high-risk · pilgrimage plains · bad-weather low season.
* Isolation Forest: 146/150 sensor glitches caught. Panel flags are all July-August 2023 flood months (or their 2024 mirror).
* SARIMA(1,0,1)(1,1,1)7 daily vehicle flow: MAPE 9.0-10.3 % for 1-7 days ahead vs 16 % for "same day last week".
* Monthly holdout fails (about 25 %) because July and August appear only once in training, during the flood. Reported, not tuned away.

## Run
```bash
pip install pandas numpy scikit-learn statsmodels scipy matplotlib nbformat nbclient ipykernel reportlab
python run_all.py
```
