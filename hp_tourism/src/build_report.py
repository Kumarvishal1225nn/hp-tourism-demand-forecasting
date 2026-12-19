"""Written findings report (dissertation summary).  Out: report/HP_Tourist_Vehicle_Analysis_Report.pdf"""
from pathlib import Path

import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, SimpleDocTemplate, Spacer

from pdfkit_helpers import H1, H2, P, box, bullets, code, flat, footer_fn, img, table

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / "outputs", ROOT / "figures"
(ROOT / "report").mkdir(exist_ok=True)
rd = lambda n, **k: pd.read_csv(OUT / f"{n}.csv", **k)
M = rd("key_metrics", index_col=0)["value"]
m = lambda k: M[k]
cal, cor, hyp = rd("calibration_check"), rd("correlation_validation"), rd("hypothesis_tests")
seg, mh, dbt, f25 = rd("segments_by_district", index_col=0), rd("monthly_holdout", index_col=0), rd("daily_backtest", index_col=0), rd("forecast_2025", index_col=0)
fmt = lambda v: f"{v:,.0f}" if v > 1000 else f"{v}"

story = [P("Data-Driven Analysis of Tourist Vehicle Movement in Himachal Pradesh", "title"), Spacer(1, 3 * mm),
         P("Segmentation, anomaly detection and demand forecasting for tourism planning and public safety: findings report", "sub"),
         P("Kumar Vishal · MS Data Science &amp; Management (IIT Ropar × IIM Amritsar) · Dissertation", "sub"), Spacer(1, 6 * mm),
         H2("Abstract"),
         P(f"Himachal Pradesh received about 1.8 crore tourists in 2024, concentrated in a few districts and months, on mountain roads "
           f"exposed to snow, fog and monsoon landslides. Ground-level vehicle data is not public, so this study builds a "
           f"{int(m('rows_clean')):,}-record <b>synthetic</b> tourist-vehicle dataset for 12 districts (2023-2024), calibrated to "
           "published Tourism Department figures. It then applies a 14-section analysis pipeline. K-Means separates four operational "
           "traffic segments. Isolation Forest isolates faulty sensor readings and the July-August 2023 monsoon collapse. A weekly-seasonal "
           f"SARIMA model forecasts daily vehicle flow 1-7 days ahead with {dbt.SARIMA_MAPE.iloc[0]}-{dbt.SARIMA_MAPE.iloc[-1]} % error, "
           f"against {dbt.SeasonalNaive_MAPE.iloc[0]} % for a seasonal-naive baseline. The report closes with recommendations for "
           "traffic management, road safety and disaster preparedness, and an explicit list of limitations."),
         box("<b>Disclosure.</b> All record-level data is synthetic. It reproduces published aggregate statistics and plausible "
             "relationships, but the findings describe the modelled system and demonstrate the methods. They are not official statistics."),
         H2("Contents"),
         *bullets(["1 Objectives · 2 Data generation &amp; calibration · 3 Data quality &amp; cleaning · 4 Integration &amp; features",
                   "5 Exploratory findings · 6 Correlations &amp; hypothesis tests · 7 K-Means segmentation · 8 Isolation Forest",
                   "9 Forecasting · 10 Recommendations · 11 Limitations · Sources"]),
         PageBreak(),
         H1("1. Objectives"),
         table(["#", "Research question", "Method"], [
             ["1", "Where and when does tourist traffic concentrate?", "EDA, district × month panel"],
             ["2", "What drives road-safety risk: volume, terrain or weather?", "Correlation analysis, hypothesis tests"],
             ["3", "Can district-months be grouped into operational traffic regimes?", "K-Means clustering"],
             ["4", "Can abnormal periods and faulty sensor readings be detected automatically?", "Isolation Forest"],
             ["5", "How accurately can tourist traffic be forecast for planning?", "ARIMA / SARIMA"],
         ], [0.05, 0.6, 0.35]),
         H1("2. Data generation &amp; calibration"),
         P("<b>Why synthetic:</b> vehicle-level checkpoint and sensor data for Himachal is not published. A generator was therefore "
           "designed so that the dataset behaves like real transport data at the record level and matches official figures in aggregate."),
         P("<b>Latent-factor design.</b> Six unobserved conditions per district and month (tourist demand, road condition, "
           "infrastructure, weather severity, terrain, driver behaviour), plus independent hazard and enforcement effects, generate "
           "every observed column. Speed, congestion and risk are therefore correlated because they <i>share causes</i>, not because "
           "one is a formula of another. The first version of the dataset defined features from each other and produced unrealistic "
           "correlations of ±0.99. Removing that was the main design fix."),
         code('''
congestion = f(demand, weekend, holiday, urban road, peak hour, infrastructure) + noise
speed      = base(road type) x vehicle factor x weather factor x (1 - 0.68 x congestion/100) x terrain x road condition + noise
risk       = logistic(weather + terrain + driver behaviour + speeding + congestion + night + road damage + hazard + noise)
accident   ~ Bernoulli(c x exp(3.2 x risk))          # calibrated to a 0.6 % base rate
'''),
         P("<b>Calibration</b> uses iterative proportional fitting (raking) so that expected arrivals simultaneously match the state "
           "totals, the January-June totals and the 2024 district shares. District seasonality uses profile curves (hill, pilgrimage, "
           "high-altitude). The high-altitude curve is anchored to Lahaul &amp; Spiti's published June peak and February trough. The "
           "July-August 2023 floods are modelled as district-specific demand collapses."),
         table(["Check", "Published", "Dataset", "Diff"], [[r.metric, fmt(r.published), fmt(r.dataset), f"{r['diff_%']:+.1f} %"] for _, r in cal.iterrows()],
               [0.45, 0.2, 0.2, 0.15]),
         P("Totals are within about 1 % (the remaining gap is deliberate reporting noise). Lahaul's June share overshoots (30.9 % vs 27.6 %) "
           "because the raking prioritises the state totals, a documented trade-off."),
         *img(FIG / "04_calibration.png", 1.0),
         PageBreak(),
         H1("3. Data quality &amp; cleaning"),
         P("The raw extract deliberately contains the defects real checkpoint data has:"),
         table(["Defect", "Found", "Treatment"], [
             ["Exact duplicate rows", int(m("duplicates_removed")), "Removed"],
             ["Inconsistent district labels ('KULLU', 'Kulu', 'Lahaul-Spiti', 'Simla', ...)", f"{int(m('district_labels_raw'))} labels for 12 districts", "Mapped to canonical names"],
             ["Speed missing (sensor Offline)", "873", "Median by road × vehicle × weather"],
             ["Impossible speeds 180-260 km/h with GPS = 0 (sensor glitch)", "150", "Set to missing, then imputed"],
             ["Zero occupants", "40", "Median by vehicle type"],
         ], [0.5, 0.2, 0.3]),
         P(f"Result: {int(m('rows_clean')):,} clean records, 12 districts, 0 missing cells. Speed was imputed for {int(m('speed_imputed')):,} "
           "rows (1 %), and a flag column keeps imputed values traceable."),
         H1("4. Integration &amp; feature engineering"),
         P("Records are aggregated to a <b>district × month panel</b> (12 × 24 = 288 rows) and joined with two further sources: Tourism "
           "Department arrivals and a district infrastructure table (population, infrastructure score, road density, trauma centres). "
           "Engineered features are ratios of independently measured quantities: accident rate per 1,000 vehicles, tourist-pressure "
           "index (arrivals per 100 residents), and weekend, night, bus, adventure, bad-weather and mountain-road shares."),
         PageBreak(),
         H1("5. Exploratory findings"),
         *img(FIG / "07a_speed_weather_road.png", 1.0),
         *bullets([f"Snow cuts average speed from {m('clear_speed')} to {m('snow_speed')} km/h. Rain and fog cut it by about a quarter.",
                   f"Four districts (Kullu, Shimla, Kangra, Solan) take {m('top4_share')} % of 2024 arrivals.",
                   "Traffic peaks at 10:00-13:00 and 16:00-18:00, and weekends carry visibly more vehicles."]),
         *img(FIG / "07c_districts.png", 1.0),
         P("Kinnaur and Lahaul &amp; Spiti combine low volume with the highest risk. Shimla and Kullu combine high volume with high "
           "risk, so they need both traffic management and safety measures."),
         PageBreak(),
         H1("6. Correlations &amp; hypothesis tests"),
         *img(FIG / "08_correlation_heatmap.png", 0.72),
         table(["Pair", "Pearson", "Spearman", "Plausible range", "Within?"],
               [[r.pair, r.pearson, r.spearman, r["plausible range"], "yes" if r.within else "no"] for _, r in cor.iterrows()],
               [0.38, 0.13, 0.13, 0.22, 0.14]),
         P("Six of eight pairs fall in their plausible range. Two don't, and both have explanations. <b>Vehicles ↔ arrivals</b> (0.91) is "
           "slightly high because both are driven by the same demand. <b>Infrastructure ↔ congestion</b> (0.07) is weak because the "
           "infrastructure score is a fixed district attribute, while congestion swings month to month with demand. Infrastructure "
           "does show up where expected: higher speed (r = 0.60) and lower risk (r = -0.59). The largest correlation between different "
           "variables is 0.91, so nothing looks engineered."),
         PageBreak(),
         table(["Hypothesis", "Test", "Result", "Decision"],
               [[r.hypothesis, r.test, r.statistic, r.decision] for _, r in hyp.iterrows()], [0.33, 0.22, 0.28, 0.17]),
         P(f"Road type <i>alone</i> is not associated with accidents (H3). Mountain roads are slower, which offsets their difficulty. "
           f"The risk score is strongly validated: accident rates climb from {m('q1_acc')} % in the lowest risk quartile to "
           f"{m('q4_acc')} % in the highest (H4). With 100,000 rows almost everything is 'significant', so effect sizes are reported alongside p-values."),
         H1("7. K-Means traffic segmentation"),
         *img(FIG / "10a_choose_k.png", 0.9),
         P(f"Elbow and silhouette both point to k = 4 (silhouette {m('silhouette_k')}, which indicates overlapping but usable segments)."),
         *img(FIG / "10b_segments.png", 1.0),
         PageBreak(),
         table(["District"] + list(seg.columns), [[d] + list(r.values) for d, r in seg.iterrows()], [0.24, 0.19, 0.19, 0.19, 0.19], font=7.6),
         table(["Segment", "Profile", "Planning action"], [
             ["Peak-season congestion", "Highest volume, high congestion, moderate risk (Kullu, Shimla, Solan, Kangra, Mandi)", "Traffic marshals, parking, shuttle services"],
             ["High-altitude, high-risk", "Adventure travel, slowest speeds, highest risk (Lahaul &amp; Spiti, Kinnaur in season)", "Speed enforcement, barriers, trauma care"],
             ["Pilgrimage plains", "Most buses and religious trips, fast roads, lowest risk (Una, Hamirpur, Bilaspur)", "Crowd management at shrines on festival days"],
             ["Bad-weather low season", "Monsoon and winter months, worst weather, highest accident rate", "Weather advisories, road closures, maintenance"],
         ], [0.24, 0.46, 0.3]),
         PageBreak(),
         H1("8. Isolation Forest anomaly detection"),
         P(f"<b>Record level (sensor faults).</b> On the raw extract, the model caught {int(m('iso_speed_caught'))} of {int(m('iso_speed_total'))} "
           f"speed/GPS glitches, but {int(m('iso_zero_caught'))} of 40 zero-occupant rows. A zero head-count looks normal in isolation, "
           "so it needs a business rule. Rules and ML are complementary."),
         P(f"<b>Panel level (abnormal district-months).</b> After removing each district's own seasonal pattern and growth, Isolation Forest "
           f"flagged {int(m('panel_flags'))} district-months. All of them are July-August 2023 monsoon months or their 2024 mirror images. "
           f"All {int(m('panel_collapse_flags'))} 'demand collapse' flags are genuine 2023 monsoon months, and {int(m('severe_caught'))} "
           f"of the {int(m('severe_cells'))} worst-hit cells (more than 55 % demand loss) were caught."),
         *img(FIG / "11_anomalies.png", 1.0),
         P("With two years of data, a collapse in 2023 also makes 2024 look like a surge. The residual's sign and external evidence "
           "(press reports of the floods) identify which year is the true anomaly. The flags are reused as intervention dummies in Section 9."),
         PageBreak(),
         H1("9. Forecasting"),
         *img(FIG / "12_timeseries.png", 1.0),
         P(f"Annual and weekly seasonality are both strong. The daily log series is borderline non-stationary (ADF p = {m('adf_level')}) "
           f"and stationary after weekly differencing (p &lt; 0.001), which sets D = 1, s = 7."),
         table(["Monthly model (train Jan-23 to Jun-24)", "MAPE Jul-Dec 2024"], [[i, f"{v} %"] for i, v in mh.iloc[:, 0].items()], [0.7, 0.3]),
         P("<b>Monthly forecasts fail the holdout.</b> In the training window, July and August were only seen during the 2023 flood, so no "
           "model can learn what a normal July looks like. This is a data limitation, not a modelling error. Tuning a model until the "
           "holdout looks good would hide it."),
         table(["Days ahead", "SARIMA MAPE", "Same-day-last-week MAPE", "80 % interval coverage"],
               [[h, f"{r.SARIMA_MAPE} %", f"{r.SeasonalNaive_MAPE} %", f"{r.Coverage80} %"] for h, r in dbt.iterrows()], [0.2, 0.25, 0.3, 0.25]),
         *img(FIG / "13a_daily_sarima.png", 1.0),
         P(f"<b>Daily vehicle flow</b> ({m('best_daily')} with holiday and annual Fourier terms, chosen by training AIC) cuts error "
           "roughly in half compared with 'same day last week', at every horizon from 1 to 7 days. Its 80 % intervals cover 95-99 % of "
           "outcomes, so they are conservative (too wide)."),
         *img(FIG / "13b_outlook_2025.png", 1.0),
         P(f"<b>2025 outlook</b> (ARIMAX with month effects, trend, July and August 2023 intervention dummies and AR(1) errors): "
           f"about {m('total_2025_crore')} crore arrivals vs {m('total_2024_crore')} crore in 2024. The estimated flood effects are "
           f"{m('flood_jul')} % (July 2023) and {m('flood_aug')} % (August 2023). The band shown is the empirical ±25 % holdout error, "
           "because the model's own interval (about ±1 %) is not credible with 15 parameters fitted to 24 points."),
         PageBreak(),
         H1("10. Recommendations"),
         table(["#", "Recommendation", "Evidence"], [
             ["1", "Traffic marshals, dynamic parking and shuttles in Kullu-Manali, Shimla and Solan on May-June weekends", f"Peak segment; weekend median congestion {m('we_cong')} vs {m('wd_cong')}"],
             ["2", "High-altitude safety package for Lahaul &amp; Spiti and Kinnaur: winter speed enforcement, crash barriers, trauma-centre coverage",
              f"Accidents {m('lahaul_acc')} vs {m('rest_acc')} per 1,000 observations; highest risk scores"],
             ["3", "Weather-triggered advisories and speed limits for snow and fog", f"Speed {m('snow_speed')} vs {m('clear_speed')} km/h; risk score validated (H4)"],
             ["4", "Use the 7-day daily SARIMA forecast to roster police and tourism staff, refreshed weekly", "MAPE about 9-10 % vs 16 %"],
             ["5", "Monsoon disruption protocol, with anomaly flags as triggers for advisories and alternative routes", "Isolation Forest isolated the 2023 collapse"],
             ["6", "Sensor-network maintenance and rule-based validation alongside ML checks", "146 of 150 glitches caught by ML, 0 of 40 zero-occupant rows"],
         ], [0.05, 0.55, 0.4]),
         H1("11. Limitations"),
         *bullets(["The data is synthetic. Relationships are plausible but assumed, and only aggregates are calibrated to official figures.",
                   "Two years of history: monthly forecasts can't be validated reliably, and anomaly detection can't tell which of two years is abnormal without external evidence.",
                   "The risk score is modelled, not measured. Accident counts are small per district-month (Poisson noise).",
                   "District shares other than Kullu and Lahaul &amp; Spiti, and the depth of the 2023 flood shock by district, are assumptions.",
                   "Next steps: real checkpoint or FASTag data, IMD weather feeds, a longer history, and conformal intervals for forecasts."]),
         H2("Sources for calibration"),
         *bullets(["HP Tourism Department figures as reported by Business Standard / DT Next (2023 total 1.60 crore; floods July-August 2023); "
                   "Tribune India (Jan-Jun 2024 total 1,00,87,440; Lahaul &amp; Spiti 2023-24 monthly peak and trough); "
                   "ETV Bharat / UNDP HDR 2025 (2024 total over 1.80 crore, Kullu 19.6 %, then Shimla and Solan).",
                   "Census 2011 district populations."])]

doc = SimpleDocTemplate(str(ROOT / "report" / "HP_Tourist_Vehicle_Analysis_Report.pdf"), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                        topMargin=16 * mm, bottomMargin=17 * mm, title="HP Tourist Vehicle Analysis - Findings Report", author="Kumar Vishal")
f = footer_fn("Tourist Vehicle Movement in Himachal Pradesh - Findings report")
doc.build(list(flat(story)), onFirstPage=f, onLaterPages=f)
print("report written")
