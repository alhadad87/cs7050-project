# data/generate.py - creates synthetic scan data + hidden ground truth
import os
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from faker import Faker

SEED = 42
rng = np.random.default_rng(SEED)
random.seed(SEED)
fake = Faker()
Faker.seed(SEED)

N_DAYS, N_FAC, N_PLANTS = 90, 150, 3
START = datetime(2026, 6, 1)
STOP_STAGES = ["Pallet Load", "Origin Departure"]
PLANT_STAGES = ["Plant Arrival", "Offload", "Plant Departure"]
OUT = os.path.dirname(os.path.abspath(__file__))   # the data/ folder

# ---------- 1. Facilities ----------
fac = pd.DataFrame({
    "facility_id": [f"F{i:04d}" for i in range(N_FAC)],
    "facility_name": [f"{fake.city()} Post Office" for _ in range(N_FAC)],
    "state": [fake.state_abbr() for _ in range(N_FAC)],
    "facility_type": "Stop",
    "has_barcode": True,
    "no_barcode_reason": None,
})
no_bc = rng.choice(N_FAC, size=12, replace=False)
fac.loc[no_bc, "has_barcode"] = False
fac.loc[no_bc[:4], "no_barcode_reason"] = "new_site"
fac.loc[no_bc[4:], "no_barcode_reason"] = "no_barcode"

plants = pd.DataFrame({
    "facility_id": [f"P{i:02d}" for i in range(N_PLANTS)],
    "facility_name": [f"{fake.city()} Processing Plant" for _ in range(N_PLANTS)],
    "state": [fake.state_abbr() for _ in range(N_PLANTS)],
    "facility_type": "Plant",
    "has_barcode": True,
    "no_barcode_reason": None,
})
facilities = pd.concat([fac, plants], ignore_index=True)
fac_info = facilities.set_index("facility_id").to_dict("index")

# ---------- 2. Drivers ----------
types = ["abuser"] * 5 + ["careless"] * 10 + ["normal"] * 35
random.shuffle(types)
drivers = []
coverage = {f: 0 for f in fac.facility_id}
for i, t in enumerate(types):
    order = sorted(coverage, key=lambda f: (coverage[f], rng.random()))
    pool = order[:15]                    # least-visited facilities first
    for f in pool:
        coverage[f] += 1
    barcoded = [f for f in pool if fac_info[f]["has_barcode"]]
    targets = [str(f) for f in rng.choice(barcoded, size=4, replace=False)] if t == "abuser" else []
    drivers.append({
        "driver_id": f"D{i:03d}", "driver_name": fake.name(), "behavior": t,
        "home_plant": f"P{i % N_PLANTS:02d}", "pool": pool, "targets": targets,
    })

# ---------- 3. Behavior rules ----------
BASE_NOMSP = {"normal": 0.005, "careless": 0.05, "abuser": 0.01}

def decide(drv, fid):
    """One decision per facility visit -> (scan_type, true_reason)."""
    info = fac_info[fid]
    if not info["has_barcode"]:
        return "No MSP", info["no_barcode_reason"]
    if fid in drv["targets"] and rng.random() < 0.45:
        return "No MSP", "unjustified"
    if rng.random() < BASE_NOMSP[drv["behavior"]]:
        return "No MSP", ("damaged_barcode" if drv["behavior"] == "normal" else "unjustified")
    return "Physical", None

def note_category(drv, fid, reason):
    """What the note TEXT claims. Abusers lie 70% of the time at their targets."""
    if reason == "unjustified" and fid in drv["targets"] and rng.random() < 0.7:
        return random.choice(["no_barcode", "damaged_barcode"])
    return reason

# ---------- 4. Note text (ADD MORE: aim for 12+ per category) ----------
NOTES = {
    "new_site": [
        "new stop, no barcode installed yet", "site just added to route nothing to scan",
        "first week at this location no label on dock", "new customer, msp not set up",
        "brand new pickup point no scanner tag", "location added yesterday no barcode",
    ],
    "no_barcode": [
        "no barcode at dock", "couldnt find msp label anywhere", "barcode missing from wall",
        "no label posted at door", "msp sign gone", "nothing to scan at this stop",
    ],
    "damaged_barcode": [
        "barcode torn wouldnt scan", "label faded, scanner wont read it", "sticker peeling off",
        "bc wet wouldnt read", "label all scratched up", "barcode damaged tried 3 times",
    ],
    "unjustified": [
        "running late", "skipped, scanner slow", "ok", "forgot", "in a hurry", "",
    ],
}

NOTES["new_site"] += [
    "just started servicing this stop", "new route stop no msp yet", "site opened this week",
    "no barcode, location is new", "customer told me theyre new no label", "new dock not labeled",
    "added to my route today, nothing posted", "new pickup, barcode not installed",
]
NOTES["no_barcode"] += [
    "cant find the barcode", "no msp on site", "label not there", "looked everywhere no bc",
    "wall where barcode should be is empty", "barcode gone", "no scan tag at this location",
    "msp missing again",
]
NOTES["damaged_barcode"] += [
    "barcode cracked", "label smudged cant read", "scanner kept failing on label", "bc ripped in half",
    "barcode covered in dirt", "msp label bent wont scan", "half the barcode is missing",
    "label water damaged",
]
NOTES["unjustified"] += [
    "na", "busy", "had to go", "dock crowded", "will scan next time", "no time",
    "scanner battery low", "manager said skip",
]

def noisy(s):
    if rng.random() < 0.3:
        s = s.lower()
    if rng.random() < 0.2 and len(s) > 5:            # typo: drop one character
        i = int(rng.integers(1, len(s) - 1))
        s = s[:i] + s[i + 1:]
    if rng.random() < 0.15:
        s = s.replace("barcode", "bc").replace("scanner", "scnr")
    return s

# ---------- 5. Events ----------
rows, gt_notes, n = [], [], 0
for d in drivers:
    for day in range(N_DAYS):
        if rng.random() < 0.10:
            continue                                    # day off
        trip_id = f"T{d['driver_id'][1:]}-{day:03d}"
        t = START + timedelta(days=day, hours=5, minutes=int(rng.integers(0, 60)))
        stops = rng.choice(d["pool"], size=int(rng.integers(3, 11)), replace=False)
        legs = [(k, str(f), STOP_STAGES) for k, f in enumerate(stops, 1)]
        legs.append((len(stops) + 1, d["home_plant"], PLANT_STAGES))
        for leg, fid, stages in legs:
            scan_type, reason = decide(d, fid)
            for stage in stages:
                n += 1
                sid = f"S{n:07d}"
                note = None
                if scan_type == "No MSP":
                    cat = note_category(d, fid, reason)
                    note = noisy(random.choice(NOTES[cat]))
                    gt_notes.append({"scan_id": sid, "note_category": cat, "true_reason": reason})
                rows.append({
                    "Scan_ID": sid, "Trip_ID": trip_id, "Driver_ID": d["driver_id"],
                    "Facility_ID": fid, "Route_Leg": leg, "Timestamp": t,
                    "Checkpoint_Stage": stage, "Scan_Type": scan_type,
                    "Pallet_Count": int(rng.integers(1, 13)), "Driver_Notes": note,
                })
                t += timedelta(minutes=int(rng.integers(3, 25)))
            t += timedelta(minutes=int(rng.integers(15, 60)))   # drive to next stop

df = pd.DataFrame(rows)
df["Timestamp"] = df["Timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")

# ---------- 6. Inject dirty data (each row gets at most one defect) ----------
defects = []
available = set(df.index)

def pick(frac):
    idx = rng.choice(sorted(available), size=int(len(df) * frac), replace=False)
    available.difference_update(idx)
    return idx

def log(i, kind):
    defects.append({"scan_id": df.at[i, "Scan_ID"], "defect": kind})

for i in pick(0.02):                                   # bad ID format
    col = random.choice(["Driver_ID", "Facility_ID"])
    df.at[i, col] = f"  {df.at[i, col].lower()} "
    log(i, "bad_id_format")

VARIANTS = {"Physical": ["physical", "PHYSICAL", "Physical "],
            "No MSP": ["no msp", "NO_MSP", "NoMSP", "No  MSP"]}
for i in pick(0.03):                                   # Scan_Type spelling
    df.at[i, "Scan_Type"] = random.choice(VARIANTS[df.at[i, "Scan_Type"]])
    log(i, "scan_type_variant")

for i in pick(0.02):                                   # mixed timestamp format
    ts = datetime.strptime(df.at[i, "Timestamp"], "%Y-%m-%d %H:%M:%S")
    df.at[i, "Timestamp"] = ts.strftime("%m/%d/%Y %H:%M")
    log(i, "mixed_timestamp")

for i in pick(0.005):                                  # missing timestamp
    df.at[i, "Timestamp"] = None
    log(i, "missing_timestamp")

for i in pick(0.003):                                  # negative pallet count
    df.at[i, "Pallet_Count"] = -int(rng.integers(1, 13))
    log(i, "negative_pallets")

dup = df.loc[pick(0.01)]                               # duplicates (last)
defects += [{"scan_id": s, "defect": "duplicate"} for s in dup.Scan_ID]
df = pd.concat([df, dup]).sample(frac=1, random_state=SEED).reset_index(drop=True)

# ---------- 7. Write outputs ----------
df.to_csv(f"{OUT}/raw_scans.csv", index=False)

facilities.drop(columns=["has_barcode", "no_barcode_reason"]).to_csv(f"{OUT}/facilities.csv", index=False)
facilities[["facility_id", "has_barcode", "no_barcode_reason"]].to_csv(f"{OUT}/gt_facilities.csv", index=False)

drv = pd.DataFrame(drivers)
drv[["driver_id", "driver_name", "home_plant"]].to_csv(f"{OUT}/drivers.csv", index=False)
drv[["driver_id", "behavior"]].to_csv(f"{OUT}/gt_drivers.csv", index=False)

pairs = [{"driver_id": d["driver_id"], "facility_id": f} for d in drivers for f in d["targets"]]
pd.DataFrame(pairs).to_csv(f"{OUT}/gt_abuse_pairs.csv", index=False)
pd.DataFrame(gt_notes).to_csv(f"{OUT}/gt_notes.csv", index=False)
pd.DataFrame(defects).to_csv(f"{OUT}/gt_defects.csv", index=False)

# ---------- 8. Quick summary ----------
print(f"{len(df):,} rows written to raw_scans.csv")
print(df.Scan_Type.value_counts().head(6))
print(pd.DataFrame(defects).defect.value_counts())
