# Himachal Pradesh Tourism Demand Forecasting

Where and when does tourist traffic build up in Himachal Pradesh, and how far ahead can it be forecast?

This dissertation project groups districts by travel pattern, detects unusual records and forecasts tourist traffic across all 12 districts from January 2023 to December 2024.

> **The vehicle records are synthetic.** The 100,000 observations were generated and calibrated to published HP Tourism Department figures, such as yearly totals and district shares. The findings show how the methods perform on this dataset, not real vehicle movements.

**Tools:** Python (pandas, scikit-learn, statsmodels, SciPy), Jupyter

![Daily forecast against actual values](hp_tourism/figures/13a_daily_sarima.png)

## Results

| Analysis | Method | Result |
|---|---|---|
| Daily forecast, 1 to 7 days ahead | SARIMA(1,0,1)(1,1,1)7 | 8.8% to 10.1% error, against about 16% for a same-day-last-week forecast |
| Monthly forecast | Seasonal naive and SARIMA | About 25% error, too high to rely on |
| District grouping | K-Means | 4 travel patterns |
| Faulty speed readings | Isolation Forest | 146 of 150 found |

Error is the mean absolute percentage error (MAPE) on data held back from training.

## Key findings

- **Daily traffic can be forecast a week ahead.** SARIMA beat the simple weekly forecast on every horizon.
- **Two years of data is too short for monthly forecasting.** July and August appear only once in the training data, during the 2023 floods.
- **Weekends are more congested.** The median congestion index was 46.4 at weekends and 37.5 on weekdays.
- **The risk score tracks accidents.** The accident rate rose from 0.24% in the lowest-risk quarter to 1.18% in the highest.
- **Road type made no significant difference to accident rates** (p = 0.26).

## Four travel patterns

![Segments by month](hp_tourism/figures/10b_segments.png)

| Pattern | Mostly seen in |
|---|---|
| Peak-season congestion | Solan, Kangra, Kullu, Mandi, Shimla, Chamba |
| Pilgrimage plains | Hamirpur, Una, Bilaspur, Sirmaur |
| High-altitude, high-risk | Lahaul & Spiti, Kinnaur |
| Bad-weather low season | Most districts in July and August |

## How it works

1. **Set targets:** collect published tourism figures and state the assumptions.
2. **Generate data:** create the vehicle records, then add realistic faults such as duplicates, missing speeds and inconsistent district names.
3. **Clean and test:** remove the faults, check the data against published totals and run four hypothesis tests.
4. **Model:** group districts, detect anomalies and forecast daily and monthly traffic.

The full analysis is in the [notebook](hp_tourism/notebooks/HP_Tourism_Analysis.ipynb).

## Run it

```bash
git clone https://github.com/Kumarvishal1225nn/hp-tourism-demand-forecasting.git
cd hp-tourism-demand-forecasting/hp_tourism
pip install pandas numpy scikit-learn statsmodels scipy matplotlib nbformat nbclient ipykernel
python run_all.py
```

Some forecast figures may change slightly with different library versions.

## Project structure

| Folder in `hp_tourism/` | Contents |
|---|---|
| `data/` | Raw records, calibration targets, district data and fault labels |
| `src/` | Data generator and notebook builder |
| `notebooks/` | Analysis notebook with results |
| `outputs/` | Result tables |
| `figures/` | Charts |

## Limitations

- Patterns in synthetic data partly reflect the assumptions used to create it.
- Isolation Forest found the faulty speed readings but missed all 40 faults in the tourist counts.
- The 2025 outlook uses the monthly model, so treat it as a rough guide with a 25% error band.
