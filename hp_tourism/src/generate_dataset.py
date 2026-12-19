"""
Synthetic tourist-vehicle movement dataset for Himachal Pradesh, Jan-2023 .. Dec-2024.

Design: LATENT-FACTOR generator. Unobserved district/month conditions
  demand, road condition, infrastructure, weather severity, terrain, driver behaviour
drive every observed column, so correlations EMERGE from shared causes instead of being
written as formulas (the earlier version had r = +/-0.99 because columns were defined from
each other).

Calibration (iterative proportional fitting) makes the expected arrivals match:
  * state totals 2023 = 1.60 crore, 2024 = 1.80 crore             [published]
  * state Jan-Jun totals 2023 / 2024                              [published]
  * 2024 district shares (Kullu 19.6 %, ...)                      [published + assumed]
  * monthly seasonality per district type, Lahaul anchored to June-peak / Feb-trough [published]
  * Jul-Aug 2023 monsoon-flood collapse                           [published event, assumed depth]

Outputs
  data/raw/hp_tourist_vehicles_raw.csv     raw extract WITH realistic defects (for the cleaning section)
  data/calibration/expected_arrivals.csv   district x month expected arrivals after IPF
  data/_answer_key/*.csv                   injected defects + shock months (to score anomaly detection)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from calibration import COLS, DISTRICTS, HOTSPOTS, SEASON, SHOCKS, STATE_H1, STATE_TOTAL

SEED, N = 2024, 100_000
rng = np.random.default_rng(SEED)
ROOT = Path(__file__).resolve().parents[1]
for p in ["data/raw", "data/calibration", "data/_answer_key"]:
    (ROOT / p).mkdir(parents=True, exist_ok=True)

prof = pd.DataFrame.from_dict(DISTRICTS, orient="index", columns=COLS)
prof.index.name = "district"
months = pd.period_range("2023-01", "2024-12", freq="M")

# ------------------------------------------------------------------ 1. expected arrivals
rows = []
for d, r in prof.iterrows():
    w = np.array(SEASON[r.profile], float); w = w / w.sum()
    for p in months:
        share = r.share / 100
        if d == "Lahaul_Spiti" and p.year == 2023:
            share = 0.0514                                 # 8.23 lakh / 1.60 crore [published]
        a = share * w[p.month - 1]
        shock = SHOCKS.get((p.year, p.month))
        if shock:
            a *= shock.get(d, shock["_default"])
        rows.append({"district": d, "year": p.year, "month": p.month, "A": a})
E = pd.DataFrame(rows)

# raking / IPF: alternate the constraints until all hold
for it in range(200):
    for y in (2023, 2024):                                  # state H1 and H2 totals
        h1 = (E.year == y) & (E.month <= 6); h2 = (E.year == y) & (E.month > 6)
        E.loc[h1, "A"] *= STATE_H1[y] / E.loc[h1, "A"].sum()
        E.loc[h2, "A"] *= (STATE_TOTAL[y] - STATE_H1[y]) / E.loc[h2, "A"].sum()
    tgt = prof.share / prof.share.sum() * STATE_TOTAL[2024]  # 2024 district totals
    cur = E[E.year == 2024].groupby("district").A.sum()
    E.loc[E.year == 2024, "A"] *= E.loc[E.year == 2024, "district"].map(tgt / cur).values
err_share = (E[E.year == 2024].groupby("district").A.sum() / STATE_TOTAL[2024] * 100 - prof.share).abs().max()
err_h1 = max(abs(E[(E.year == y) & (E.month <= 6)].A.sum() / STATE_H1[y] - 1) for y in (2023, 2024))
err_tot = max(abs(E[E.year == y].A.sum() / STATE_TOTAL[y] - 1) for y in (2023, 2024))
E.to_csv(ROOT / "data/calibration/expected_arrivals.csv", index=False)

# ------------------------------------------------------------------ 2. vehicles per district-month
OCC = {"pilgrim": 5.2, "hill": 3.6, "hill_near": 3.4, "mixed": 3.8, "transit": 3.5, "high_alt": 3.0, "high_alt_mild": 3.1}
E = E.merge(prof[["profile", "veh_intensity"]], left_on="district", right_index=True)
transit = np.where((E.district == "Lahaul_Spiti") & E.month.between(6, 9), 1.35, 1.0)   # Manali-Leh through-traffic
E["V"] = E.A / E.profile.map(OCC) * E.veh_intensity * transit * rng.lognormal(0, 0.12, len(E))
E["n"] = rng.multinomial(N, (E.V / E.V.sum()).values)

# ------------------------------------------------------------------ 3. latent conditions per district-month
E["dem_z"] = (np.log(E.V) - np.log(E.V).mean()) / np.log(E.V).std()
monsoon = E.month.isin([7, 8]).astype(float) + 0.5 * E.month.isin([6, 9])
winter = E.month.isin([12, 1, 2]).astype(float) + 0.5 * E.month.isin([3, 11])
E = E.merge(prof[["elev", "road_q", "infra_q", "wx_sev", "terrain", "driver_risk"]], left_on="district", right_index=True)
E["road_cond"] = np.clip(E.road_q - 0.25 * monsoon * (1 + (E.year == 2023)) + rng.normal(0, 0.06, len(E)), 0.05, 1)
yr_invest = {(d, y): rng.normal(0, 0.07) + (0.04 if y == 2024 else 0) for d in prof.index for y in (2023, 2024)}
E["infra"] = np.clip(E.infra_q + [yr_invest[(d, y)] for d, y in zip(E.district, E.year)], 0.05, 1)
E["wx_lat"] = np.clip(E.wx_sev * (0.35 + 0.55 * winter * (E.elev > 1200) + 0.45 * monsoon) + rng.normal(0, 0.06, len(E)), 0, 1.3)
E["drv"] = np.clip(E.driver_risk + rng.normal(0, 0.05, len(E)), 0, 1)
# hazards that raise risk WITHOUT changing speed: enforcement gaps, landslide-prone stretches, tourist driver mix
enforce = {d: rng.normal(0, 0.35) for d in prof.index}
E["hazard"] = E.district.map(enforce) + rng.normal(0, 0.35, len(E)) + 0.4 * monsoon

R = E.loc[E.index.repeat(E.n)].reset_index(drop=True)
n = len(R)
R["vehicle_id"] = [f"HPV{100000 + i}" for i in rng.permutation(n)]

# ------------------------------------------------------------------ 4. time
HOLIDAYS = pd.to_datetime(["2023-01-26", "2023-03-08", "2023-04-07", "2023-04-22", "2023-08-15", "2023-10-02", "2023-10-24",
                           "2023-11-12", "2023-12-25", "2023-12-31", "2024-01-26", "2024-03-25", "2024-03-29", "2024-04-11",
                           "2024-08-15", "2024-10-02", "2024-10-12", "2024-10-31", "2024-11-01", "2024-12-25", "2024-12-31"])
ts = []
for (y, m), g in R.groupby(["year", "month"]):
    days = pd.date_range(f"{y}-{m:02d}-01", periods=pd.Period(f"{y}-{m}").days_in_month, freq="D")
    wgt = np.where(days.dayofweek >= 5, 1.6, 1.0) * np.where(days.isin(HOLIDAYS), 1.8, 1.0)
    dd = rng.choice(days, size=len(g), p=wgt / wgt.sum())
    hp = np.array([.4, .3, .2, .2, .3, .6, 1.2, 2.2, 3.4, 4.6, 5.6, 6.0, 6.0, 5.6, 5.2, 5.4, 5.8, 5.8, 5.0, 3.8, 2.6, 1.6, 1.0, .6])
    hrs = rng.choice(24, size=len(g), p=hp / hp.sum())
    ts.append(pd.Series(pd.to_datetime(dd) + pd.to_timedelta(hrs, "h") + pd.to_timedelta(rng.integers(0, 3600, len(g)), "s"), index=g.index))
R["timestamp"] = pd.concat(ts).sort_index()
R["weekend_flag"] = (R.timestamp.dt.dayofweek >= 5).astype(int)
R["holiday_flag"] = R.timestamp.dt.normalize().isin(HOLIDAYS).astype(int)
hour = R.timestamp.dt.hour
night = ((hour >= 20) | (hour <= 5)).astype(float)
peak = hour.isin([10, 11, 12, 16, 17, 18]).astype(float)


def pick(probs, labels):
    probs = np.asarray(probs, float)
    probs = probs / probs.sum(axis=1, keepdims=True)
    u = rng.random(len(probs))[:, None]
    return np.array(labels)[(u > probs.cumsum(axis=1)).sum(axis=1)]


# ------------------------------------------------------------------ 5. categorical attributes
is_m = R.month.values
snow_p = np.clip((R.elev.values - 1300) / 2500, 0, 1) * np.isin(is_m, [12, 1, 2, 3]) * 0.75 * R.wx_lat.values
rain_p = 0.06 + 0.5 * np.isin(is_m, [7, 8]) + 0.2 * np.isin(is_m, [6, 9])
fog_p = 0.04 + 0.18 * np.isin(is_m, [12, 1]) * (R.elev.values < 1300) + 0.05 * R.wx_lat.values
cloud_p = np.full(n, 0.18)
clear_p = np.clip(1 - snow_p - rain_p - fog_p - cloud_p, 0.05, None)
R["weather"] = pick(np.c_[clear_p, cloud_p, rain_p, fog_p, snow_p], ["Clear", "Cloudy", "Rain", "Fog", "Snow"])

mount = 0.15 + 0.75 * R.terrain.values
urban = 0.10 + 0.25 * R.infra.values * (1 - R.terrain.values)
R["road_type"] = pick(np.c_[np.clip(1 - mount - urban, 0.05, None), mount, urban], ["Highway", "Mountain Road", "Urban"])

VT = ["Car", "SUV", "Taxi", "Bus", "Bike"]
vt_by_prof = {"pilgrim": [.40, .12, .15, .18, .15], "hill": [.38, .22, .22, .06, .12], "hill_near": [.45, .18, .18, .07, .12],
              "mixed": [.40, .18, .18, .10, .14], "transit": [.36, .22, .18, .10, .14], "high_alt": [.12, .35, .20, .03, .30],
              "high_alt_mild": [.18, .35, .25, .05, .17]}
R["vehicle_type"] = pick(np.vstack(R.profile.map(vt_by_prof).values), VT)
PU = ["Leisure", "Family", "Religious", "Adventure", "Business"]
pu_by_prof = {"pilgrim": [.15, .25, .45, .03, .12], "hill": [.40, .25, .08, .17, .10], "hill_near": [.40, .30, .07, .08, .15],
              "mixed": [.30, .25, .22, .13, .10], "transit": [.30, .22, .10, .18, .20], "high_alt": [.30, .10, .07, .48, .05],
              "high_alt_mild": [.35, .15, .12, .33, .05]}
pp = np.vstack(R.profile.map(pu_by_prof).values)
pp[R.vehicle_type.values == "Bike", 3] *= 3.0             # bikers skew to adventure
pp[R.vehicle_type.values == "Bus", 2] *= 2.0              # buses skew to pilgrimage
R["purpose"] = pick(pp, PU)

vt = R.vehicle_type.values
cap = pd.Series(vt).map({"Bike": 2, "Car": 5, "SUV": 7, "Taxi": 6, "Bus": 45}).values
tc = np.select([vt == "Bike", vt == "Car", vt == "SUV", vt == "Taxi"],
               [1 + rng.binomial(1, .6, n), 1 + rng.poisson(2.2, n), 2 + rng.poisson(2.6, n), 2 + rng.poisson(2.0, n)],
               15 + rng.binomial(30, .55, n))
R["tourist_count"] = np.minimum(tc, cap)
R["occupancy"] = np.round(R.tourist_count / cap, 3)

# ------------------------------------------------------------------ 6. continuous outcomes (from latents + record conditions)
rt, wx = R.road_type.values, R.weather.values
urb = (rt == "Urban").astype(float)
cong = (22 + 14 * R.dem_z.values + 9 * R.weekend_flag + 8 * R.holiday_flag + 14 * urb + 9 * peak - 5 * night
        - 22 * (R.infra.values - 0.5) + 3 * (vt == "Bus") + rng.normal(0, 11, n))
R["congestion_index"] = np.clip(cong, 0, 100).round(1)
base = pd.Series(rt).map({"Highway": 55, "Mountain Road": 31, "Urban": 24}).values
vmul = pd.Series(vt).map({"Bike": 1.05, "Car": 1.0, "SUV": 1.02, "Taxi": 1.04, "Bus": 0.84}).values
wmul = pd.Series(wx).map({"Clear": 1.0, "Cloudy": .97, "Rain": .82, "Fog": .72, "Snow": .58}).values
spd = (base * vmul * wmul * (1 - 0.68 * R.congestion_index.values / 100) * (1 - 0.10 * (R.terrain.values - 0.5))
       * (1 + 0.2 * (R.drv.values - 0.5)) * (0.85 + 0.3 * R.road_cond.values) + rng.normal(0, 4.5, n))
R["speed_kmph"] = np.clip(spd, 4, 110).round(1)
safe = pd.Series(rt).map({"Highway": 50, "Mountain Road": 28, "Urban": 25}).values
wsev = pd.Series(wx).map({"Clear": 0, "Cloudy": .15, "Rain": .6, "Fog": .8, "Snow": 1.0}).values
logit = (-2.6 + 1.3 * wsev + 0.8 * R.terrain.values + 0.9 * R.drv.values + 0.03 * (R.speed_kmph.values - safe) + R.hazard.values
         + 0.009 * R.congestion_index.values + 0.5 * night + 0.9 * (1 - R.road_cond.values) + 0.3 * (vt == "Bike")
         + rng.normal(0, 0.5, n))
R["tourist_safety_risk"] = np.round(1 / (1 + np.exp(-logit)), 3)
lam = np.exp(3.2 * R.tourist_safety_risk.values)
c = 0.0062 / lam.mean()
R["accident_flag"] = rng.binomial(1, np.clip(c * lam, 0, 0.2))

gps = 88 - 22 * R.terrain.values - 9 * np.isin(wx, ["Snow", "Fog"]) - 4 * (R.elev.values / 1000) + rng.normal(0, 8, n)
R["gps_signal_strength"] = np.clip(gps, 30, 100).round(0).astype(int)
u = rng.random(n)
R["sensor_status"] = np.where((R.gps_signal_strength < 45) & (u < 0.55), "Offline",
                              np.where((R.gps_signal_strength < 62) & (u < 0.45), "Intermittent",
                                       np.where(u < 0.015, "Intermittent", "Active")))
R["event_type"] = rng.choice(["Entry", "Exit", "Parking", "Fuel Stop", "Tourist Spot Arrival"], n, p=[.22, .20, .20, .13, .25])

# GPS: around weighted hotspots
lat, lon = np.empty(n), np.empty(n)
for d, idx in R.groupby("district").groups.items():
    hs = HOTSPOTS[d]
    k = rng.choice(len(hs), size=len(idx), p=np.array([h[3] for h in hs]) / sum(h[3] for h in hs))
    lat[idx] = np.array([hs[i][1] for i in k]) + rng.normal(0, 0.035, len(idx))
    lon[idx] = np.array([hs[i][2] for i in k]) + rng.normal(0, 0.035, len(idx))
R["latitude"], R["longitude"] = lat.round(5), lon.round(5)
R["district"] = R.district.str.replace("_", " & ")

FINAL = ["vehicle_id", "timestamp", "district", "latitude", "longitude", "vehicle_type", "tourist_count", "purpose", "road_type",
         "weather", "speed_kmph", "congestion_index", "tourist_safety_risk", "occupancy", "month", "weekend_flag", "holiday_flag",
         "event_type", "gps_signal_strength", "sensor_status", "accident_flag"]
clean = R[FINAL].sort_values("timestamp").reset_index(drop=True)
clean.to_csv(ROOT / "data/_answer_key/clean_reference.csv", index=False)

# ------------------------------------------------------------------ 7. inject realistic raw-data defects
raw = clean.copy()
key = []
off = raw.index[raw.sensor_status == "Offline"]
miss = rng.choice(off, size=int(0.7 * len(off)), replace=False)
raw.loc[miss, "speed_kmph"] = np.nan; key += [("speed_missing_offline", i) for i in miss]
gl = rng.choice(raw.index.difference(miss), size=150, replace=False)
raw.loc[gl, "speed_kmph"] = rng.uniform(180, 260, len(gl)).round(1); raw.loc[gl, "gps_signal_strength"] = 0
key += [("sensor_glitch", i) for i in gl]
z = rng.choice(raw.index, size=40, replace=False)
raw.loc[z, "tourist_count"] = 0; key += [("zero_tourists", i) for i in z]
variants = {"Kullu": ["KULLU", "Kulu", " Kullu"], "Lahaul & Spiti": ["Lahaul and Spiti", "Lahaul-Spiti", "lahaul & spiti"],
            "Kangra": ["Kangra ", "KANGRA"], "Shimla": ["shimla", "Simla"]}
lab = rng.choice(raw.index[raw.district.isin(variants)], size=1100, replace=False)
raw.loc[lab, "district"] = [rng.choice(variants[d]) for d in raw.loc[lab, "district"]]
key += [("district_label_variant", i) for i in lab]
dups = raw.sample(400, random_state=SEED)
raw = pd.concat([raw, dups]).sample(frac=1, random_state=SEED).reset_index(drop=True)
raw["timestamp"] = pd.to_datetime(raw.timestamp).dt.strftime("%Y-%m-%d %H:%M:%S")
raw.to_csv(ROOT / "data/raw/hp_tourist_vehicles_raw.csv", index=False)
pd.DataFrame(key, columns=["defect", "clean_index"]).to_csv(ROOT / "data/_answer_key/injected_defects.csv", index=False)
shock_rows = [{"year": y, "month": m, "district": d.replace("_", " & "), "multiplier": v}
              for (y, m), dd in SHOCKS.items() for d, v in dd.items() if d != "_default"]
pd.DataFrame(shock_rows).to_csv(ROOT / "data/_answer_key/shock_months.csv", index=False)

print(f"clean rows {len(clean):,}  raw rows {len(raw):,}")
print(f"calibration: max |district share error| {err_share:.4f} pp, max H1 error {100*err_h1:.4f} %, max total error {100*err_tot:.4f} %")
print("accident rate", round(clean.accident_flag.mean() * 100, 3), "%")

# ------------------------------------------------------------------ 8. external tables (integrated in the analysis)
(ROOT / "data/external").mkdir(exist_ok=True)
arr = E[["district", "year", "month", "A"]].copy()
arr["district"] = arr.district.str.replace("_", " & ")
arr["tourist_arrivals"] = np.round(arr.A * rng.lognormal(0, 0.06, len(arr))).astype(int)   # registration / reporting noise
arr.drop(columns="A").to_csv(ROOT / "data/external/hp_tourism_dept_arrivals.csv", index=False)
inf = prof.reset_index()[["district", "pop_lakh", "infra_q", "road_q"]].copy()
inf["district"] = inf.district.str.replace("_", " & ")
inf["population"] = (inf.pop_lakh * 1e5).round().astype(int)
inf["infrastructure_score"] = np.clip(100 * (0.6 * inf.infra_q + 0.4 * inf.road_q) + rng.normal(0, 6, len(inf)), 10, 95).round(1)
inf["road_density_km_per_100sqkm"] = np.clip(20 + 90 * inf.road_q + rng.normal(0, 8, len(inf)), 5, None).round(1)
inf["trauma_centres"] = np.clip(np.round(1 + 6 * inf.infra_q * inf.pop_lakh / 6 + rng.normal(0, 0.7, len(inf))), 1, None).astype(int)
inf[["district", "population", "infrastructure_score", "road_density_km_per_100sqkm", "trauma_centres"]].to_csv(
    ROOT / "data/external/district_infrastructure.csv", index=False)
print("external tables written")
