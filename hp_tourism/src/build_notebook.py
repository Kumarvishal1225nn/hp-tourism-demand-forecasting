"""Build notebooks/HP_Tourism_Analysis.ipynb (14 sections) and execute it end to end."""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
py = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Data-Driven Analysis of Tourist Vehicle Movement in Himachal Pradesh
**For tourism planning and public safety: segmentation, anomaly detection and demand forecasting**

Kumar Vishal · MS Data Science & Management (IIT Ropar × IIM Amritsar) · Dissertation analysis notebook

| # | Section | # | Section |
|---|---|---|---|
| 1 | Setup | 8 | Correlation analysis |
| 2 | Data loading | 9 | Hypothesis tests |
| 3 | Data quality & cleaning | 10 | K-Means traffic segmentation |
| 4 | Calibration check vs official statistics | 11 | Isolation Forest anomaly detection |
| 5 | Integration: district × month panel | 12 | Time-series preparation |
| 6 | Feature engineering | 13 | ARIMA / SARIMA forecasting |
| 7 | Exploratory data analysis | 14 | Conclusions & recommendations |

> **Data disclosure.** The vehicle-movement records are **synthetic** (100,000 rows), produced by a latent-factor generator
> (`src/generate_dataset.py`) calibrated to published HP Tourism Department figures: state totals, Jan-Jun totals, district
> shares, Lahaul & Spiti seasonality and the July-August 2023 monsoon disruption. Findings describe the *modelled* system
> and demonstrate the methods. They are not official statistics.
""")

md("## 1. Setup")
py("""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.simplefilter("ignore", ConvergenceWarning)

ROOT = Path.cwd().parent
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
SEED = 42
BLUE, ORANGE, AQUA, YELLOW, MAG, GREEN, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
CAT = [BLUE, ORANGE, AQUA, YELLOW, MAG, GREEN, VIOLET, RED]
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#cccccc", "axes.grid": True, "grid.color": "#eeeeee", "axes.axisbelow": True,
                     "axes.titlelocation": "left", "axes.titlesize": 11.5})
def save(name): plt.tight_layout(); plt.savefig(FIG / f"{name}.png", bbox_inches="tight"); plt.show()
print("ready")
""")

md("## 2. Data loading\nThree sources are integrated, mirroring the real planning setting:\n"
   "1. **Vehicle movement records** (sensor / checkpoint extract): one row per vehicle observation\n"
   "2. **Tourism Department arrivals**: district × month tourist arrivals\n"
   "3. **District infrastructure**: population, infrastructure score, road density, trauma centres")
py("""
raw = pd.read_csv(ROOT / "data/raw/hp_tourist_vehicles_raw.csv")
arrivals = pd.read_csv(ROOT / "data/external/hp_tourism_dept_arrivals.csv")
infra = pd.read_csv(ROOT / "data/external/district_infrastructure.csv")
print(f"vehicle records: {raw.shape[0]:,} rows x {raw.shape[1]} columns")
print(f"arrivals table : {arrivals.shape}, infrastructure table: {infra.shape}")
raw.head(3).T
""")
py("""
raw.dtypes.to_frame("dtype").assign(missing=raw.isna().sum(), unique=raw.nunique())
""")

md("## 3. Data quality assessment & cleaning")
py("""
dq = {
  "exact duplicate rows": int(raw.duplicated().sum()),
  "duplicate vehicle_id": int(raw.vehicle_id.duplicated().sum()),
  "distinct district labels (should be 12)": raw.district.nunique(),
  "missing speed_kmph": int(raw.speed_kmph.isna().sum()),
  "  of which sensor Offline": int(raw.loc[raw.speed_kmph.isna(), "sensor_status"].eq("Offline").sum()),
  "impossible speed > 140 km/h": int((raw.speed_kmph > 140).sum()),
  "gps_signal_strength = 0": int((raw.gps_signal_strength == 0).sum()),
  "tourist_count = 0": int((raw.tourist_count == 0).sum()),
}
pd.Series(dq, name="count").to_frame()
""")
py("""
print(sorted(raw.district.unique()))
""")
py("""
df = raw.drop_duplicates().copy()                                   # 1. exact duplicates
canon = {"kullu": "Kullu", "kulu": "Kullu", "lahaul & spiti": "Lahaul & Spiti", "lahaul and spiti": "Lahaul & Spiti",
         "lahaul-spiti": "Lahaul & Spiti", "kangra": "Kangra", "shimla": "Shimla", "simla": "Shimla"}
key = df.district.str.strip().str.lower()
df["district"] = key.map(canon).fillna(df.district.str.strip())     # 2. standardise district names
glitch = (df.speed_kmph > 140) | (df.gps_signal_strength == 0)       # 3. sensor glitches -> treat as missing
df.loc[glitch, "speed_kmph"] = np.nan
df.loc[df.gps_signal_strength == 0, "gps_signal_strength"] = np.nan
df["speed_imputed"] = df.speed_kmph.isna().astype(int)               # 4. impute speed by road x vehicle x weather median
df["speed_kmph"] = df.groupby(["road_type", "vehicle_type", "weather"]).speed_kmph.transform(lambda s: s.fillna(s.median()))
df["gps_signal_strength"] = df.gps_signal_strength.fillna(df.groupby("district").gps_signal_strength.transform("median"))
df.loc[df.tourist_count == 0, "tourist_count"] = np.nan              # 5. zero occupants is impossible
df["tourist_count"] = df.tourist_count.fillna(df.groupby("vehicle_type").tourist_count.transform("median")).astype(int)
df["timestamp"] = pd.to_datetime(df.timestamp)
df["date"] = df.timestamp.dt.normalize(); df["year"] = df.timestamp.dt.year; df["hour"] = df.timestamp.dt.hour
df["ym"] = df.timestamp.dt.to_period("M")
print(f"clean rows: {len(df):,} | districts: {df.district.nunique()} | missing cells: {int(df.isna().sum().sum())}")
print(f"speed imputed for {df.speed_imputed.sum():,} rows ({100*df.speed_imputed.mean():.1f} %)")
""")
md("*Why median imputation by road × vehicle × weather?* Speed depends strongly on those three, so a group median keeps the "
   "imputed values realistic. A single global median would pull mountain-road speeds up and highway speeds down.")

md("## 4. Calibration check vs official statistics\nThe generator's targets are checked against the integrated arrivals table.")
py("""
tot = arrivals.groupby("year").tourist_arrivals.sum()
h1 = arrivals[arrivals.month <= 6].groupby("year").tourist_arrivals.sum()
share24 = arrivals[arrivals.year == 2024].groupby("district").tourist_arrivals.sum() / tot[2024] * 100
calib = pd.DataFrame({
  "metric": ["Total arrivals 2023", "Total arrivals 2024", "Jan-Jun 2023", "Jan-Jun 2024", "Kullu share 2024 (%)",
             "Lahaul & Spiti 2024", "Lahaul & Spiti June share 2024 (%)"],
  "published": [16_000_000, 18_000_000, 10_006_000, 10_087_440, 19.6, 1_055_000, 27.6],
  "dataset": [tot[2023], tot[2024], h1[2023], h1[2024], round(share24["Kullu"], 1),
              arrivals.query("district=='Lahaul & Spiti' and year==2024").tourist_arrivals.sum(),
              round(100 * arrivals.query("district=='Lahaul & Spiti' and year==2024 and month==6").tourist_arrivals.sum()
                    / arrivals.query("district=='Lahaul & Spiti' and year==2024").tourist_arrivals.sum(), 1)]})
calib["diff_%"] = (100 * (calib.dataset / calib.published - 1)).round(1)
calib.to_csv(OUT / "calibration_check.csv", index=False); calib
""")
py("""
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
share24.sort_values().plot.barh(ax=ax[0], color=BLUE); ax[0].set_title("2024 share of arrivals by district (%)"); ax[0].set_xlabel("%")
st = arrivals.groupby(["year", "month"]).tourist_arrivals.sum().unstack(0) / 1e5
for y, c in zip(st.columns, [ORANGE, BLUE]): ax[1].plot(st.index, st[y], marker="o", color=c, lw=2, label=str(y))
ax[1].annotate("Jul-Aug 2023\\nmonsoon floods", (7.5, st.loc[7:8, 2023].mean()), xytext=(8.6, 6), fontsize=9, color="#555",
               arrowprops=dict(arrowstyle="-", color="#999"))
ax[1].set_xticks(range(1, 13)); ax[1].set_title("State tourist arrivals by month (lakh)"); ax[1].legend(frameon=False)
save("04_calibration")
""")

md("## 5. Integration: district × month panel\nVehicle records are aggregated to **12 districts × 24 months = 288 rows**, then joined "
   "to the arrivals and infrastructure tables.")
py("""
g = df.groupby(["district", "ym"])
panel = g.agg(vehicles=("vehicle_id", "size"), occupants=("tourist_count", "sum"), avg_speed=("speed_kmph", "mean"),
              avg_congestion=("congestion_index", "mean"), avg_risk=("tourist_safety_risk", "mean"),
              accidents=("accident_flag", "sum"), weekend_share=("weekend_flag", "mean"),
              night_share=("hour", lambda h: ((h >= 20) | (h <= 5)).mean()),
              bus_share=("vehicle_type", lambda s: (s == "Bus").mean()),
              adventure_share=("purpose", lambda s: (s == "Adventure").mean()),
              religious_share=("purpose", lambda s: (s == "Religious").mean()),
              bad_weather_share=("weather", lambda s: s.isin(["Rain", "Fog", "Snow"]).mean()),
              mountain_share=("road_type", lambda s: (s == "Mountain Road").mean()),
              offline_share=("sensor_status", lambda s: (s == "Offline").mean())).reset_index()
panel["year"], panel["month"] = panel.ym.dt.year, panel.ym.dt.month
panel = panel.merge(arrivals, on=["district", "year", "month"], how="left").merge(infra, on="district", how="left")
assert len(panel) == 288 and panel.tourist_arrivals.notna().all()
print(panel.shape); panel.head()
""")

md("## 6. Feature engineering")
py("""
panel["accident_rate_per_1k"] = 1000 * panel.accidents / panel.vehicles
panel["tourist_pressure_index"] = 100 * panel.tourist_arrivals / panel.population     # arrivals per 100 residents per month
panel["log_tpi"] = np.log(panel.tourist_pressure_index)
panel["log_arrivals"] = np.log(panel.tourist_arrivals)
panel["log_vehicles"] = np.log(panel.vehicles)
panel["peak_season"] = panel.month.isin([5, 6, 10, 12]).astype(int)
panel["monsoon"] = panel.month.isin([7, 8]).astype(int)
panel["date"] = panel.ym.dt.to_timestamp()
panel.to_csv(OUT / "district_month_panel.csv", index=False)
panel[["vehicles", "tourist_arrivals", "avg_speed", "avg_congestion", "avg_risk", "accident_rate_per_1k", "tourist_pressure_index",
       "infrastructure_score"]].describe().round(2)
""")
md("Every engineered feature is a ratio or share of **independently measured** quantities. None is defined as a formula of another "
   "feature, which was the cause of the ±0.99 correlations in the first version of this project.")

md("## 7. Exploratory data analysis")
py("""
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
order = ["Clear", "Cloudy", "Rain", "Fog", "Snow"]
sp = df.groupby("weather").speed_kmph.mean().reindex(order)
ax[0].bar(order, sp, color=[BLUE if w in ("Clear", "Cloudy") else ORANGE for w in order], width=0.6)
for i, v in enumerate(sp): ax[0].text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=9, color="#555")
ax[0].set_title("Average speed by weather (km/h)")
rk = df.groupby("road_type").agg(risk=("tourist_safety_risk", "mean"), acc=("accident_flag", "mean"))
ax[1].bar(rk.index, 1000 * rk.acc, color=BLUE, width=0.55)
for i, v in enumerate(1000 * rk.acc): ax[1].text(i, v + 0.1, f"{v:.1f}", ha="center", fontsize=9, color="#555")
ax[1].set_title("Accidents per 1,000 vehicle observations, by road type")
save("07a_speed_weather_road")
""")
py("""
hm = df.assign(dow=df.timestamp.dt.day_name().str[:3]).pivot_table(index="dow", columns="hour", values="vehicle_id", aggfunc="count")
hm = hm.reindex(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
fig, ax = plt.subplots(figsize=(12, 3.2))
im = ax.imshow(hm.values, aspect="auto", cmap="Blues"); ax.grid(False)
ax.set_yticks(range(7)); ax.set_yticklabels(hm.index); ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("Hour of day")
plt.colorbar(im, ax=ax, fraction=0.02).set_label("vehicle observations")
ax.set_title("When vehicles move: weekday × hour")
save("07b_weekday_hour")
""")
py("""
dsum = panel.groupby("district").agg(arrivals=("tourist_arrivals", "sum"), speed=("avg_speed", "mean"), risk=("avg_risk", "mean"),
                                     acc=("accident_rate_per_1k", "mean"), cong=("avg_congestion", "mean")).sort_values("arrivals")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].barh(dsum.index, dsum.arrivals / 1e5, color=BLUE); ax[0].set_title("Tourist arrivals 2023-24 (lakh)")
ax[1].scatter(dsum.cong, dsum.risk, s=dsum.arrivals / 1e5 * 6, color=ORANGE, alpha=.8, edgecolors="white")
for d, r in dsum.iterrows(): ax[1].annotate(d, (r.cong, r.risk), xytext=(5, 3), textcoords="offset points", fontsize=8, color="#555")
ax[1].set_xlabel("Average congestion index"); ax[1].set_ylabel("Average safety-risk score")
ax[1].set_title("Districts: congestion vs safety risk (bubble = arrivals)")
save("07c_districts")
dsum.round(3)
""")

md("## 8. Correlation analysis\nComputed on the 288-row panel. Each pair is checked against a plausible range taken from the "
   "transport-safety literature and domain reasoning.")
py("""
cols = {"vehicles": "Vehicles", "tourist_arrivals": "Arrivals", "avg_speed": "Speed", "avg_congestion": "Congestion",
        "avg_risk": "Safety risk", "accidents": "Accidents", "accident_rate_per_1k": "Accident rate", "log_tpi": "Tourist pressure (log)",
        "infrastructure_score": "Infrastructure", "bad_weather_share": "Bad weather"}
C = panel[list(cols)].rename(columns=cols)
pear, spear = C.corr(), C.corr(method="spearman")
fig, ax = plt.subplots(figsize=(8.8, 7))
from matplotlib.colors import LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list("div", ["#e76624", "#f2f2f2", "#1b64be"])
im = ax.imshow(pear.values, cmap=cm, vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(len(pear))); ax.set_xticklabels(pear.columns, rotation=45, ha="right"); ax.set_yticks(range(len(pear))); ax.set_yticklabels(pear.index)
for i in range(len(pear)):
    for j in range(len(pear)): ax.text(j, i, f"{pear.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
plt.colorbar(im, fraction=0.04); ax.set_title("Pearson correlation, district × month panel (n = 288)")
save("08_correlation_heatmap")
""")
py("""
targets = [("Vehicles", "Arrivals", 0.6, 0.9), ("Arrivals", "Accidents", 0.2, 0.7), ("Speed", "Congestion", -0.8, -0.4),
           ("Infrastructure", "Congestion", -0.7, -0.2), ("Safety risk", "Accident rate", 0.3, 0.8), ("Tourist pressure (log)", "Arrivals", 0.4, 0.8),
           ("Speed", "Safety risk", -0.8, -0.4), ("Bad weather", "Speed", -0.7, -0.2)]
val = pd.DataFrame([{"pair": f"{a} ↔ {b}", "pearson": round(pear.loc[a, b], 2), "spearman": round(spear.loc[a, b], 2),
                     "plausible range": f"{lo} to {hi}", "within": lo <= pear.loc[a, b] <= hi} for a, b, lo, hi in targets])
off = pear.where(~np.eye(len(pear), dtype=bool)).abs()
print("max |r| between different variables:", round(off.max().max(), 2), off.stack().idxmax())
val.to_csv(OUT / "correlation_validation.csv", index=False); val
""")

md("## 9. Hypothesis tests (record level, α = 0.05)")
py("""
res = []
groups = [g.speed_kmph.values for _, g in df.groupby("weather")]
h, p = stats.kruskal(*groups)
res.append(["H1: speed differs by weather", "Kruskal-Wallis", f"H = {h:,.0f}", p, "Non-normal speeds, 5 groups"])
we, wd = df.loc[df.weekend_flag == 1, "congestion_index"], df.loc[df.weekend_flag == 0, "congestion_index"]
u, p = stats.mannwhitneyu(we, wd, alternative="greater")
res.append(["H2: weekend congestion > weekday", "Mann-Whitney U (one-sided)", f"medians {we.median():.1f} vs {wd.median():.1f}", p, "Two independent groups"])
ct = pd.crosstab(df.road_type, df.accident_flag)
chi, p, dof, _ = stats.chi2_contingency(ct)
res.append(["H3: accident rate depends on road type", "Chi-square", f"χ² = {chi:.1f}, df = {dof}", p, "Categorical × binary"])
q = pd.qcut(df.tourist_safety_risk, 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
ct2 = pd.crosstab(q, df.accident_flag); chi2_, p2, _, _ = stats.chi2_contingency(ct2)
res.append(["H4: accidents rise with risk-score quartile", "Chi-square", f"χ² = {chi2_:.1f}; rates " +
            ", ".join(f"{100*r:.2f}%" for r in ct2[1] / ct2.sum(axis=1)), p2, "Validates the risk score"])
tests = pd.DataFrame(res, columns=["hypothesis", "test", "statistic", "p_value", "why this test"])
tests["decision"] = np.where(tests.p_value < 0.05, "Reject H0", "Fail to reject H0")
tests.to_csv(OUT / "hypothesis_tests.csv", index=False); tests
""")
md("With 100,000 rows, almost any difference is 'significant', so effect sizes matter more than p-values. For example, the "
   "accident rate in the highest-risk quartile is several times the lowest, which is a large, practically meaningful effect.")

md("## 10. K-Means traffic segmentation\nEach district-month is segmented on standardised traffic, safety and context features.")
py("""
FEATS = ["log_arrivals", "avg_speed", "avg_congestion", "avg_risk", "accident_rate_per_1k", "weekend_share", "bus_share",
         "adventure_share", "bad_weather_share", "log_tpi"]
Xk = StandardScaler().fit_transform(panel[FEATS])
ks = range(2, 9); inertia, sil = [], []
for k in ks:
    km = KMeans(k, n_init=20, random_state=SEED).fit(Xk)
    inertia.append(km.inertia_); sil.append(silhouette_score(Xk, km.labels_))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].plot(ks, inertia, marker="o", color=BLUE); ax[0].set_title("Elbow: within-cluster sum of squares"); ax[0].set_xlabel("k")
ax[1].plot(ks, sil, marker="o", color=ORANGE); ax[1].set_title("Silhouette score"); ax[1].set_xlabel("k")
save("10a_choose_k")
pd.DataFrame({"k": list(ks), "inertia": np.round(inertia, 1), "silhouette": np.round(sil, 3)})
""")
py("""
K = 4
km = KMeans(K, n_init=50, random_state=SEED).fit(Xk)
panel["segment"] = km.labels_
prof = panel.groupby("segment")[FEATS + ["tourist_arrivals", "vehicles"]].mean()
prof["n_district_months"] = panel.segment.value_counts().sort_index()
prof.round(2)
""")
py("""
prof["religious_share"] = panel.groupby("segment").religious_share.mean()
names, left = {}, set(prof.index)
def take(col, label, largest=True):
    s_ = prof.loc[sorted(left), col]; k = s_.idxmax() if largest else s_.idxmin()
    names[k] = label; left.discard(k)
take("adventure_share", "High-altitude, high-risk")       # most adventure travel, thin air, steep roads
take("log_arrivals", "Peak-season congestion")            # biggest volumes
take("bus_share", "Pilgrimage plains")                    # most buses / religious trips
for k in left:
    names[k] = "Bad-weather low season" if prof.loc[k, "bad_weather_share"] == prof.bad_weather_share.max() else "Off-peak / moderate"
panel["segment_name"] = panel.segment.map(names)
print(names)
print(f"silhouette at k={K}: {silhouette_score(Xk, km.labels_):.3f}  (best k by silhouette: {list(ks)[int(np.argmax(sil))]})")
seg_tab = pd.crosstab(panel.district, panel.segment_name)
seg_tab.to_csv(OUT / "segments_by_district.csv"); seg_tab
""")
py("""
pc = PCA(2, random_state=SEED).fit(Xk); Z = pc.transform(Xk)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for i, (s, nm) in enumerate(sorted(names.items())):
    m = panel.segment == s
    ax[0].scatter(Z[m, 0], Z[m, 1], s=22, color=CAT[i], label=nm, alpha=.85, edgecolors="white", lw=.5)
ax[0].legend(frameon=False, fontsize=8); ax[0].set_xlabel(f"PC1 ({100*pc.explained_variance_ratio_[0]:.0f} %)"); ax[0].set_ylabel(f"PC2 ({100*pc.explained_variance_ratio_[1]:.0f} %)")
ax[0].set_title("Segments in PCA space")
mt = pd.crosstab(panel.month, panel.segment_name, normalize="index")
bottom = np.zeros(12)
for i, (s, nm) in enumerate(sorted(names.items())):
    v = mt[nm].reindex(range(1, 13)).fillna(0).values
    ax[1].bar(range(1, 13), v, bottom=bottom, color=CAT[i], label=nm, width=.8, edgecolor="white", lw=1); bottom += v
ax[1].set_xticks(range(1, 13)); ax[1].set_title("Segment mix by calendar month"); ax[1].set_ylabel("share of districts")
save("10b_segments")
panel[["district", "year", "month", "segment_name"]].to_csv(OUT / "segments.csv", index=False)
""")
md("**Choosing k.** The elbow flattens after k = 4 and the silhouette score also peaks at k = 4 (0.27). A silhouette of 0.27 "
   "means the segments overlap, which is normal for traffic data where seasons blend into each other. The four segments map to "
   "distinct planning actions: traffic control in peak season, safety in high-altitude terrain, crowd management for "
   "pilgrimages, and hazard warnings in the bad-weather low season.")

md("## 11. Isolation Forest anomaly detection\n**(a) Record level:** can an unsupervised model find the faulty sensor readings "
   "in the *raw* extract? **(b) Panel level:** which district-months behave abnormally once district and seasonal effects are removed?")
py("""
r = raw.drop_duplicates().copy()
feat = r[["speed_kmph", "congestion_index", "gps_signal_strength", "occupancy", "tourist_count"]].copy()
feat["speed_kmph"] = feat.speed_kmph.fillna(feat.speed_kmph.median())
iso_r = IsolationForest(n_estimators=300, contamination=0.003, random_state=SEED).fit(feat)
r["iso_flag"] = iso_r.predict(feat) == -1
truth = (r.speed_kmph > 140) | (r.gps_signal_strength == 0) | (r.tourist_count == 0)
tp = int((r.iso_flag & truth).sum())
print(f"injected faults: {truth.sum()} | flagged: {r.iso_flag.sum()} | caught: {tp} "
      f"| recall {tp / truth.sum():.0%} | precision {tp / r.iso_flag.sum():.0%}")
spd = (r.speed_kmph > 140) | (r.gps_signal_strength == 0); zt = r.tourist_count == 0
print(f"  speed/GPS glitches caught: {int((r.iso_flag & spd).sum())} of {int(spd.sum())} | zero-occupant rows caught: {int((r.iso_flag & zt).sum())} of {int(zt.sum())}")
""")
py("""
# (b) panel: remove each district's own seasonal pattern and growth, then look for unusual district-months
P = panel.copy()
for c in ["log_arrivals", "log_vehicles", "avg_speed", "avg_congestion", "avg_risk"]:
    same_month = P.groupby(["district", "month"])[c].transform("mean")                 # district's own seasonal level
    yr = P.groupby(["district", "year"])[c].transform("mean") - P.groupby("district")[c].transform("mean")  # district growth
    P[c + "_res"] = P[c] - same_month - yr                                                # what is left = unusual for that district-month
RES = [c + "_res" for c in ["log_arrivals", "log_vehicles", "avg_speed", "avg_congestion", "avg_risk"]]
iso_p = IsolationForest(n_estimators=500, contamination=0.06, random_state=SEED).fit(P[RES])
P["anomaly_score"] = -iso_p.score_samples(P[RES]); P["anomaly"] = iso_p.predict(P[RES]) == -1
P["direction"] = np.where(P.log_arrivals_res < 0, "demand collapse", "demand surge")
flags = P[P.anomaly].sort_values("anomaly_score", ascending=False)[["district", "year", "month", "tourist_arrivals", "log_arrivals_res", "direction", "anomaly_score"]]
flags.to_csv(OUT / "panel_anomalies.csv", index=False)
flags.round(3)
""")
py("""
shock = pd.read_csv(ROOT / "data/_answer_key/shock_months.csv")
severe = shock[shock.multiplier <= 0.45]                      # districts that lost >= 55 % of demand
sev_key = set(zip(severe.district, severe.year, severe.month))
mirror_key = {(d, 2024, m) for d, y, m in sev_key}              # same district-month the following year
f = set(zip(flags.district, flags.year, flags.month))
caught = len(f & sev_key)
all_shock = {(d, 2023, m) for d in panel.district.unique() for m in (7, 8)}      # every district was hit in Jul-Aug 2023 (answer key)
col = flags[flags.direction == "demand collapse"]; cs = set(zip(col.district, col.year, col.month))
print(f"flags: {len(f)} | flood cell or its 2024 mirror: {len(f & (sev_key | mirror_key | all_shock | {(d, 2024, m) for d, y, m in all_shock}))}")
print(f"'demand collapse' flags: {len(cs)} | of which genuine Jul-Aug 2023 monsoon cells: {len(cs & all_shock)}")
print(f"severe flood cells (lost >= 55 % of demand): {len(sev_key)} | caught: {caught} ({caught/len(sev_key):.0%})")
""")
py("""
fig, ax = plt.subplots(figsize=(12, 4))
for i, d in enumerate(["Kullu", "Mandi", "Shimla", "Solan"]):
    s = P[P.district == d].sort_values("date")
    ax.plot(s.date, s.tourist_arrivals / 1e5, color=CAT[i], lw=1.8, label=d)
    a = s[s.anomaly]
    ax.scatter(a.date, a.tourist_arrivals / 1e5, s=90, facecolors="none", edgecolors=RED, lw=1.8)
ax.scatter([], [], s=90, facecolors="none", edgecolors=RED, lw=1.8, label="Isolation Forest flag")
ax.legend(frameon=False, ncol=5, fontsize=9); ax.set_ylabel("arrivals (lakh)")
ax.set_title("Monthly arrivals with anomalies flagged: the July-August 2023 collapse")
save("11_anomalies")
""")
md("**Interpretation.** Every flag is either a July-August 2023 monsoon month or its 2024 mirror image. With only two years of "
   "data, a month that is abnormally *low* in 2023 also makes the same month in 2024 look abnormally *high*, because each is "
   "measured against the average of both. The sign of the residual and external evidence (press "
   "reports of the 2023 floods) tell us which year is the real anomaly. These flags feed the intervention dummy in Section 13.")

md("## 12. Time-series preparation")
py("""
state = arrivals.groupby(["year", "month"]).tourist_arrivals.sum()
state.index = pd.period_range("2023-01", periods=24, freq="M").to_timestamp()
dec = seasonal_decompose(state, model="multiplicative", period=12, two_sided=True, extrapolate_trend="freq")
daily = df.groupby("date").size().asfreq("D", fill_value=0)
adf_level = adfuller(np.log(daily))[1]; adf_diff = adfuller(np.log(daily).diff(7).dropna())[1]
print(f"ADF p-value, log daily vehicles: {adf_level:.3f}  |  after weekly differencing: {adf_diff:.4f}")
fig, ax = plt.subplots(1, 3, figsize=(14, 3.4))
ax[0].plot(state.index, state / 1e5, color=BLUE, marker="o"); ax[0].set_title("State monthly arrivals (lakh)")
import matplotlib.dates as mdates
ax[0].xaxis.set_major_locator(mdates.MonthLocator([1, 7])); ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%b-%y"))
ax[1].bar(range(1, 13), dec.seasonal[:12], color=BLUE, width=.65); ax[1].axhline(1, color="#666", lw=.8)
ax[1].set_xticks(range(1, 13)); ax[1].set_title("Seasonal factor (multiplicative)")
plot_acf(np.log(daily), lags=35, ax=ax[2], color=BLUE); ax[2].set_title("ACF, log daily vehicles: weekly spikes")
save("12_timeseries")
""")
md("Two seasonal cycles matter: **annual** (May-June peak, monsoon trough, autumn and December recovery) and **weekly** "
   "(weekend surge, visible as ACF spikes at lags 7, 14, 21). The daily series becomes stationary after weekly differencing, "
   "which is the D = 1, s = 7 part of the SARIMA model.")

md("## 13. ARIMA / SARIMA forecasting\n### 13.1 Monthly arrivals: why a 6-month holdout fails with 24 months of history")
py("""
y = np.log(state); tr, te = y[:"2024-06"], y["2024-07":]
mape = lambda f: float((np.abs(np.exp(f) - np.exp(te)) / np.exp(te)).mean() * 100)
def fourier(idx, K=2):
    m = idx.month.values
    X = {f"s{k}": np.sin(2*np.pi*k*m/12) for k in range(1, K+1)} | {f"c{k}": np.cos(2*np.pi*k*m/12) for k in range(1, K+1)}
    return pd.DataFrame(X | {"trend": np.arange(len(idx))}, index=idx)
flood = pd.Series(0.0, index=y.index); flood[["2023-07-01", "2023-08-01"]] = 1.0      # from the Section 11 flags
growth = (tr["2024-01":] .values - tr[:"2023-06"].values).mean()
m_res = {"Seasonal naive (+ growth)": mape(y.shift(12)["2024-07":] + growth)}
r1 = SARIMAX(tr, order=(0, 0, 0), seasonal_order=(0, 1, 0, 12), trend="c").fit(disp=False)
m_res["SARIMA(0,0,0)(0,1,0)12 + drift"] = mape(r1.forecast(6))
X = fourier(y.index).assign(flood=flood.values)
r2 = SARIMAX(tr, exog=X[:"2024-06"], order=(0, 0, 0), trend="c").fit(disp=False)
m_res["Harmonic regression + flood intervention"] = mape(r2.forecast(6, exog=X["2024-07":]))
mon = pd.Series(m_res, name="MAPE % (Jul-Dec 2024)").round(1).to_frame(); mon.to_csv(OUT / "monthly_holdout.csv"); mon
""")
md("All monthly models miss badly. The reason isn't the model: in the 18 training months, July and August were only ever "
   "seen *during the 2023 flood*, so nothing in the training data says what a normal July looks like. The seasonal models copy "
   "the collapse into 2024, and the intervention model can't separate 'flood' from 'July' with a single example. "
   "**Lesson:** validate forecasts only where the history allows it, and fix the history problem with more data or "
   "an external prior. Don't tune the model until the holdout looks good.")
md("### 13.2 Daily vehicle flow: SARIMA with weekly seasonality, rolling 7-day backtest (Oct-Dec 2024)")
py("""
hol = df.groupby("date").holiday_flag.max().reindex(daily.index, fill_value=0)
doy = daily.index.dayofyear.values
XD = pd.DataFrame({"holiday": hol.values, "s1": np.sin(2*np.pi*doy/365.25), "c1": np.cos(2*np.pi*doy/365.25),
                   "s2": np.sin(4*np.pi*doy/365.25), "c2": np.cos(4*np.pi*doy/365.25)}, index=daily.index)
yd = np.log1p(daily); split = "2024-09-30"
grid = [((1, 0, 0), (0, 1, 1, 7)), ((1, 0, 1), (1, 1, 1, 7)), ((2, 0, 1), (1, 1, 1, 7)), ((1, 0, 1), (0, 1, 1, 7))]
fits = {}
for o, so in grid:
    fits[(o, so)] = SARIMAX(yd[:split], exog=XD[:split], order=o, seasonal_order=so).fit(disp=False)
aic = pd.Series({f"SARIMA{o}{so}": f.aic for (o, so), f in fits.items()}).round(1)
best = min(fits, key=lambda k: fits[k].aic)                      # chosen on TRAINING AIC, not on the test set
print(aic.to_string()); print("selected:", best)
""")
py("""
full = fits[best].apply(yd, exog=XD)
rows = []
idx = yd.index
for o in pd.date_range("2024-09-30", "2024-12-24"):
    p = idx.get_loc(o)
    fc = full.get_prediction(start=p + 1, end=p + 7, dynamic=True)
    mean, ci = fc.predicted_mean, fc.conf_int(alpha=0.2)
    for h in range(1, 8):
        t = idx[p + h]; a = daily[t]
        rows.append({"origin": o, "h": h, "date": t, "actual": a, "sarima": np.expm1(mean.iloc[h-1]),
                     "lo80": np.expm1(ci.iloc[h-1, 0]), "hi80": np.expm1(ci.iloc[h-1, 1]), "snaive": daily[t - pd.Timedelta(days=7)]})
bt = pd.DataFrame(rows)
bt["ape_sarima"] = (bt.sarima - bt.actual).abs() / bt.actual; bt["ape_snaive"] = (bt.snaive - bt.actual).abs() / bt.actual
bt["in80"] = bt.actual.between(bt.lo80, bt.hi80)
daily_res = bt.groupby("h").agg(SARIMA_MAPE=("ape_sarima", "mean"), SeasonalNaive_MAPE=("ape_snaive", "mean"), Coverage80=("in80", "mean"))
daily_res = (daily_res * 100).round(1); daily_res.to_csv(OUT / "daily_backtest.csv"); daily_res
""")
py("""
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
one = bt[bt.h == 1].set_index("date")
ax[0].fill_between(one.index, one.lo80, one.hi80, color=BLUE, alpha=.18, lw=0, label="80 % interval")
ax[0].plot(one.index, one.actual, color="#191919", lw=1.6, label="Actual")
ax[0].plot(one.index, one.sarima, color=BLUE, lw=1.6, ls="--", label="SARIMA, 1 day ahead")
ax[0].legend(frameon=False, ncol=3, fontsize=9); ax[0].set_title("Daily vehicle observations, Oct-Dec 2024 backtest")
ax[1].plot(daily_res.index, daily_res.SARIMA_MAPE, marker="o", color=BLUE, label="SARIMA")
ax[1].plot(daily_res.index, daily_res.SeasonalNaive_MAPE, marker="o", color="#9c9c9c", label="Same day last week")
ax[1].set_xlabel("days ahead"); ax[1].set_ylabel("MAPE %"); ax[1].legend(frameon=False); ax[1].set_title("Error by horizon")
save("13a_daily_sarima")
""")
md("### 13.3 2025 monthly outlook (model refit on all 24 months)\nARIMAX = month effects + trend + two intervention dummies "
   "(July and August 2023, from the Section 11 flags) + AR(1) errors. With both years in the sample, July-August is now seen in "
   "a normal year too, so the flood intervention becomes identifiable. **Uncertainty:** the model's own 80 % interval is about "
   "±1 %, which is not credible, because 15 parameters fitted to 24 points leave almost no residual noise. The plot therefore uses an "
   "empirical band equal to the holdout error measured in 13.1 (about ±25 %). The outlook is indicative only: two years of history "
   "is short, and the intervals are wide for that reason.")
py("""
idx36 = pd.date_range("2023-01-01", periods=36, freq="MS")
Xf = pd.get_dummies(pd.Series(idx36.month, index=idx36), prefix="m", drop_first=True).astype(float)   # month effects
Xf["trend"] = np.arange(36)
Xf["flood_jul23"] = (idx36 == "2023-07-01").astype(float); Xf["flood_aug23"] = (idx36 == "2023-08-01").astype(float)
r3 = SARIMAX(y, exog=Xf[:24], order=(1, 0, 0), trend="c").fit(disp=False, maxiter=500)   # ARIMAX: month effects + interventions + AR(1)
f3 = r3.get_forecast(12, exog=Xf[24:]); ci = f3.conf_int(alpha=0.2)
holdout_err = mon.iloc[:, 0].min() / 100                       # best monthly holdout MAPE from 13.1 (about 25 %)
fc = np.exp(f3.predicted_mean)
out25 = pd.DataFrame({"forecast_lakh": fc / 1e5, "model_lo80": np.exp(ci.iloc[:, 0]) / 1e5, "model_hi80": np.exp(ci.iloc[:, 1]) / 1e5,
                      "band_lo": fc * (1 - holdout_err) / 1e5, "band_hi": fc * (1 + holdout_err) / 1e5}).round(1)
out25.index = out25.index.strftime("%b-%Y"); out25.to_csv(OUT / "forecast_2025.csv")
print(f"flood effect: Jul-2023 {100*(np.exp(r3.params['flood_jul23'])-1):.0f} %, Aug-2023 {100*(np.exp(r3.params['flood_aug23'])-1):.0f} % | 2025 total: {out25.forecast_lakh.sum()/100:.2f} crore "
      f"(2024: {state['2024'].sum()/1e7:.2f} crore)")
fig, ax = plt.subplots(figsize=(12, 3.6))
ax.plot(state.index, state / 1e5, color="#191919", marker="o", lw=1.6, label="Actual (dataset)")
fi = pd.date_range("2025-01-01", periods=12, freq="MS")
ax.fill_between(fi, out25.band_lo, out25.band_hi, color=BLUE, alpha=.18, lw=0, label=f"±{holdout_err:.0%} empirical error band")
ax.plot(fi, out25.forecast_lakh, color=BLUE, marker="o", ls="--", label="2025 outlook")
ax.legend(frameon=False, ncol=3, fontsize=9); ax.set_ylabel("lakh"); ax.set_title("Monthly tourist arrivals and 2025 outlook")
save("13b_outlook_2025")
out25.T
""")

md("## 14. Conclusions & recommendations")
py("""
lah = panel[panel.district == "Lahaul & Spiti"]; rest = panel[panel.district != "Lahaul & Spiti"]
summary = {
  "Records analysed (after cleaning)": f"{len(df):,}",
  "Accident rate, Lahaul & Spiti vs rest (per 1,000 obs)": f"{lah.accidents.sum()/lah.vehicles.sum()*1000:.1f} vs {rest.accidents.sum()/rest.vehicles.sum()*1000:.1f}",
  "Snow vs clear speed (km/h)": f"{df[df.weather=='Snow'].speed_kmph.mean():.1f} vs {df[df.weather=='Clear'].speed_kmph.mean():.1f}",
  "Weekend vs weekday median congestion": f"{we.median():.1f} vs {wd.median():.1f}",
  "Highest-risk quartile accident rate vs lowest": f"{100*ct2.loc['Q4 high',1]/ct2.loc['Q4 high'].sum():.2f}% vs {100*ct2.loc['Q1 low',1]/ct2.loc['Q1 low'].sum():.2f}%",
  "Daily SARIMA MAPE (1 / 7 days ahead)": f"{daily_res.SARIMA_MAPE.iloc[0]} % / {daily_res.SARIMA_MAPE.iloc[-1]} %",
  "Seasonal naive MAPE (1 / 7 days)": f"{daily_res.SeasonalNaive_MAPE.iloc[0]} % / {daily_res.SeasonalNaive_MAPE.iloc[-1]} %",
  "Sensor faults caught by Isolation Forest": f"{tp} of {int(truth.sum())}",
}
metrics = {"rows_raw": len(raw), "rows_clean": len(df), "duplicates_removed": int(raw.duplicated().sum()),
           "district_labels_raw": int(raw.district.nunique()), "speed_imputed": int(df.speed_imputed.sum()),
           "iso_faults": int(truth.sum()), "iso_flagged": int(r.iso_flag.sum()), "iso_caught": tp,
           "iso_speed_caught": int((r.iso_flag & spd).sum()), "iso_speed_total": int(spd.sum()), "iso_zero_caught": int((r.iso_flag & zt).sum()),
           "panel_flags": len(f), "panel_collapse_flags": len(cs), "panel_collapse_genuine": len(cs & all_shock),
           "severe_cells": len(sev_key), "severe_caught": caught, "k": K, "silhouette_k": round(float(silhouette_score(Xk, km.labels_)), 3),
           "adf_level": round(adf_level, 3), "adf_diff": round(adf_diff, 4), "best_daily": f"SARIMA{best[0]}{best[1]}",
           "flood_jul": round(100 * (np.exp(r3.params["flood_jul23"]) - 1)), "flood_aug": round(100 * (np.exp(r3.params["flood_aug23"]) - 1)),
           "total_2025_crore": round(out25.forecast_lakh.sum() / 100, 2), "total_2024_crore": round(state["2024"].sum() / 1e7, 2),
           "lahaul_acc": round(lah.accidents.sum()/lah.vehicles.sum()*1000, 1), "rest_acc": round(rest.accidents.sum()/rest.vehicles.sum()*1000, 1),
           "snow_speed": round(df[df.weather=="Snow"].speed_kmph.mean(), 1), "clear_speed": round(df[df.weather=="Clear"].speed_kmph.mean(), 1),
           "we_cong": round(we.median(), 1), "wd_cong": round(wd.median(), 1),
           "q4_acc": round(100*ct2.loc["Q4 high",1]/ct2.loc["Q4 high"].sum(), 2), "q1_acc": round(100*ct2.loc["Q1 low",1]/ct2.loc["Q1 low"].sum(), 2),
           "top4_share": round(float(share24.sort_values().iloc[-4:].sum()), 1)}
pd.Series(metrics).to_csv(OUT / "key_metrics.csv", header=["value"])
pd.Series(summary, name="value").to_frame()
""")
md("""
**Key findings (modelled system)**
1. **Demand is extremely seasonal and concentrated.** Kullu, Shimla, Solan and Kangra take over 60 % of arrivals. May-June is the
   peak, and the July-August monsoon can wipe out demand (2023).
2. **Risk is driven by terrain and weather more than by volume.** Lahaul & Spiti has low volume but the highest risk and accident
   rate. Snow and fog cut speeds by more than 40 %.
3. **The safety-risk score is valid:** accident rates rise steeply across its quartiles (H4).
4. **Four operational segments** (peak-season congestion, high-altitude risk, pilgrimage plains, off-peak) support different interventions.
5. **Daily vehicle flow can be forecast 1-7 days ahead with about 10 % error** using weekly-seasonal SARIMA, a clear improvement on
   "same day last week". Monthly arrivals need more history before a reliable holdout is possible.

**Recommendations**
- Deploy traffic marshals and dynamic parking in Kullu-Manali, Shimla and Solan on **weekends in May-June** (peak segment).
- **High-altitude safety package** (Atal Tunnel-Keylong, Kinnaur): winter speed enforcement, crash barriers, trauma-centre coverage.
- Use the **daily SARIMA forecast** for 7-day staffing of police and tourism counters. Rerun it weekly.
- Build a **monsoon-disruption protocol** (advisories, alternative routes) using the anomaly flags as triggers.
- Fix the **sensor network**: Isolation Forest isolates faulty readings automatically, and Offline sensors cluster in high terrain.

**Limitations.** Synthetic data calibrated only to published aggregates; two years of history; risk score modelled, not measured.
""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "HP_Tourism_Analysis.ipynb"
out.parent.mkdir(exist_ok=True)
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(out.parent)}}).execute()
nbf.write(nb, out)
print("notebook executed and saved:", out)
