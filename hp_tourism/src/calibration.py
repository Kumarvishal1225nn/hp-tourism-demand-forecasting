"""
Calibration targets for the synthetic Himachal Pradesh tourist-vehicle dataset.

PUBLISHED figures (HP Department of Tourism, as reported in the press) are marked [P].
ASSUMED values (not published at this granularity) are marked [A] and are reasoned
from geography / known tourism patterns - they must be disclosed as assumptions.
"""

# ---- state totals [P]
STATE_TOTAL = {2023: 16_000_000, 2024: 18_000_000}        # 1.60 crore (2023), "over 1.80 crore" (2024)
STATE_H1 = {2023: 10_006_000, 2024: 10_087_440}          # Jan-Jun: "1 crore 6 thousand" (2023), 1,00,87,440 (2024)

# ---- district profiles
# share_2024: Kullu 19.6 % [P]; Shimla 2nd, Solan 3rd [P]; Lahaul & Spiti 10.55 lakh / 1.80 cr = 5.9 % [P];
# the rest [A]. population (2011 census, lakh) is used for the tourist-pressure index.
DISTRICTS = {
    #               share  lat      lon      elev_m  pop_lakh profile        road  infra  wx_sev terrain drv_risk veh_intensity
    "Kullu":       (19.6, 31.9580, 77.1090, 1900, 4.37, "hill",        0.55, 0.60, 0.65, 0.75, 0.60, 1.00),
    "Shimla":      (15.0, 31.1048, 77.1734, 2100, 8.14, "hill",        0.65, 0.75, 0.55, 0.65, 0.45, 1.05),
    "Solan":       (13.0, 30.9045, 77.0967, 1500, 5.80, "hill_near",   0.75, 0.70, 0.35, 0.45, 0.50, 1.35),
    "Kangra":      (13.5, 32.0998, 76.2691, 1250, 15.10, "mixed",      0.70, 0.70, 0.40, 0.45, 0.50, 1.15),
    "Mandi":       (7.5,  31.7087, 76.9320, 1000, 9.99, "transit",     0.60, 0.55, 0.45, 0.60, 0.55, 1.45),
    "Chamba":      (5.5,  32.5534, 76.1258, 1000, 5.19, "hill",        0.45, 0.45, 0.55, 0.80, 0.50, 0.85),
    "Lahaul_Spiti": (5.9, 32.5700, 77.0300, 3300, 0.32, "high_alt",    0.30, 0.25, 0.95, 0.95, 0.65, 1.30),
    "Sirmaur":     (4.5,  30.5596, 77.2961, 900,  5.30, "mixed",       0.65, 0.55, 0.35, 0.50, 0.50, 1.00),
    "Bilaspur":    (4.5,  31.3390, 76.7600, 670,  3.82, "pilgrim",     0.75, 0.60, 0.25, 0.35, 0.55, 1.20),
    "Una":         (5.5,  31.4685, 76.2708, 400,  5.21, "pilgrim",     0.80, 0.65, 0.20, 0.20, 0.60, 1.25),
    "Kinnaur":     (2.5,  31.5892, 78.4140, 2800, 0.84, "high_alt_mild", 0.35, 0.35, 0.85, 0.95, 0.55, 1.10),
    "Hamirpur":    (2.5,  31.6862, 76.5213, 800,  4.54, "pilgrim",     0.80, 0.65, 0.25, 0.30, 0.50, 0.90),
}
COLS = ["share", "lat", "lon", "elev", "pop_lakh", "profile", "road_q", "infra_q", "wx_sev", "terrain", "driver_risk", "veh_intensity"]

# ---- monthly seasonality profiles (relative weights Jan..Dec)
# high_alt is anchored to Lahaul & Spiti 2024 [P]: June peak 2.91 lakh of 10.55 lakh (27.6 %), Feb lowest (5,213 = 0.5 %).
SEASON = {
    "hill":          [0.55, 0.55, 0.75, 1.00, 1.55, 1.70, 0.75, 0.60, 0.80, 1.05, 0.85, 1.10],
    "hill_near":     [0.70, 0.70, 0.85, 1.00, 1.40, 1.50, 0.85, 0.75, 0.85, 1.00, 0.85, 1.05],
    "mixed":         [0.65, 0.70, 0.95, 1.05, 1.35, 1.40, 0.85, 0.80, 0.90, 1.10, 0.95, 0.95],
    "transit":       [0.60, 0.60, 0.85, 1.05, 1.45, 1.60, 0.80, 0.70, 0.90, 1.10, 0.85, 0.95],
    "pilgrim":       [0.70, 0.75, 1.15, 1.20, 1.05, 1.10, 1.00, 1.05, 0.90, 1.25, 0.90, 0.80],
    "high_alt":      [1.0, 0.5, 1.5, 3.5, 12.0, 27.6, 16.0, 12.0, 10.0, 9.0, 4.0, 2.9],
    "high_alt_mild": [2.0, 1.5, 3.0, 6.0, 12.0, 18.0, 13.0, 11.0, 12.0, 11.0, 6.0, 4.5],
}

# ---- known disruptions
# July-Aug 2023: "tourist inflow completely stopped during the monsoon due to heavy rainfall, flash floods
# and landslides" [P]. Severity by district is [A] (Kullu-Manali and Mandi worst hit).
SHOCKS = {
    (2023, 7): {"Kullu": 0.12, "Mandi": 0.20, "Shimla": 0.30, "Solan": 0.40, "Chamba": 0.35, "Kinnaur": 0.25,
                "Lahaul_Spiti": 0.30, "Kangra": 0.55, "Sirmaur": 0.50, "_default": 0.65},
    (2023, 8): {"Kullu": 0.25, "Mandi": 0.30, "Shimla": 0.35, "Solan": 0.45, "Chamba": 0.45, "Kinnaur": 0.40,
                "Lahaul_Spiti": 0.45, "Kangra": 0.60, "Sirmaur": 0.60, "_default": 0.75},
    (2024, 8): {"Kullu": 0.80, "Mandi": 0.80, "Shimla": 0.85, "_default": 1.0},      # milder 2024 cloudbursts [A]
}

# Hotspots inside districts (approximate coordinates) used to place GPS points
HOTSPOTS = {
    "Kullu": [("Manali", 32.2432, 77.1892, .5), ("Kullu town", 31.9580, 77.1090, .25), ("Kasol", 32.0100, 77.3150, .25)],
    "Shimla": [("Shimla Ridge", 31.1048, 77.1734, .55), ("Kufri", 31.0980, 77.2650, .25), ("Narkanda", 31.2600, 77.4600, .2)],
    "Solan": [("Kasauli", 30.9000, 76.9650, .35), ("Solan town", 30.9045, 77.0967, .4), ("Chail", 30.9700, 77.2000, .25)],
    "Kangra": [("McLeod Ganj", 32.2426, 76.3213, .35), ("Dharamshala", 32.2190, 76.3234, .25), ("Bir Billing", 32.0430, 76.7200, .15), ("Jwalamukhi", 31.8760, 76.3240, .25)],
    "Mandi": [("Mandi town", 31.7087, 76.9320, .5), ("Rewalsar", 31.6330, 76.8330, .2), ("Pandoh", 31.6700, 77.0600, .3)],
    "Chamba": [("Dalhousie", 32.5387, 75.9710, .55), ("Khajjiar", 32.5470, 76.0590, .3), ("Chamba town", 32.5534, 76.1258, .15)],
    "Lahaul_Spiti": [("Atal Tunnel / Sissu", 32.4800, 77.1300, .5), ("Keylong", 32.5710, 77.0320, .25), ("Kaza", 32.2270, 78.0720, .25)],
    "Sirmaur": [("Paonta Sahib", 30.4380, 77.6240, .45), ("Renuka", 30.6100, 77.4580, .3), ("Nahan", 30.5596, 77.2961, .25)],
    "Bilaspur": [("Naina Devi", 31.3070, 76.5360, .6), ("Bilaspur town", 31.3390, 76.7600, .4)],
    "Una": [("Chintpurni", 31.8200, 75.9790, .65), ("Una town", 31.4685, 76.2708, .35)],
    "Kinnaur": [("Sangla / Chitkul", 31.4210, 78.2600, .45), ("Kalpa", 31.5370, 78.2580, .35), ("Nako", 31.8810, 78.6280, .2)],
    "Hamirpur": [("Deotsidh (Baba Balak Nath)", 31.5310, 76.4950, .6), ("Hamirpur town", 31.6862, 76.5213, .4)],
}
