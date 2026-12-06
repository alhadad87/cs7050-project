# etl/etl.py - Extract raw CSV -> staging, Transform (clean), Load star schema, measure quality
import os
import time
import pandas as pd
from sqlalchemy import create_engine, text

DB_URL = os.environ.get("SCAN_DW_URL", "postgresql+psycopg2://alhadad@localhost:5432/scan_dw")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, RES = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
eng = create_engine(DB_URL)
t0 = time.time()

# ================= EXTRACT =================
# dtype=str + keep_default_na=False: keep every value exactly as written (a note "na" stays "na")
raw = pd.read_csv(f"{DATA}/raw_scans.csv", dtype=str, keep_default_na=False)
raw.to_sql("raw_scans", eng, schema="staging", if_exists="replace", index=False)
n_raw = len(raw)
print(f"Extracted {n_raw:,} rows into staging.raw_scans")

detected = []                                   # what OUR rules caught
def flag(mask, kind):
    detected.extend({"scan_id": s, "defect": kind} for s in raw.loc[mask, "Scan_ID"])

# ================= TRANSFORM =================
# Rule 1: IDs -> trim spaces + uppercase
bad = pd.Series(False, index=raw.index)
for col in ["Driver_ID", "Facility_ID"]:
    fixed = raw[col].str.strip().str.upper()
    bad |= fixed.ne(raw[col])
    raw[col] = fixed
flag(bad, "bad_id_format")

# Rule 2: Scan_Type -> map every spelling to 'Physical' or 'No MSP'
key = raw.Scan_Type.str.strip().str.lower().str.replace(r"[\s_]", "", regex=True)
st = key.map({"physical": "Physical", "nomsp": "No MSP"})
flag(st.ne(raw.Scan_Type), "scan_type_variant")
raw["Scan_Type"] = st

# Rule 3: Timestamps -> parse ISO, fall back to US format
iso = pd.to_datetime(raw.Timestamp, format="%Y-%m-%d %H:%M:%S", errors="coerce")
us = pd.to_datetime(raw.Timestamp, format="%m/%d/%Y %H:%M", errors="coerce")
flag(iso.isna() & us.notna(), "mixed_timestamp")
missing = raw.Timestamp.str.strip().eq("")
flag(missing, "missing_timestamp")
raw["ts"] = iso.fillna(us)

# Rule 4: Missing timestamp -> impute from the previous event in the same trip
STAGE_ORDER = {"Pallet Load": 1, "Origin Departure": 2, "Plant Arrival": 3,
               "Offload": 4, "Plant Departure": 5}
raw["Route_Leg"] = raw.Route_Leg.astype(int)
raw["stage_order"] = raw.Checkpoint_Stage.map(STAGE_ORDER)
raw = raw.sort_values(["Trip_ID", "Route_Leg", "stage_order"])
raw["ts"] = raw.groupby("Trip_ID").ts.transform(lambda s: s.ffill().bfill())
n_imputed = int(missing.sum())

# Rule 5: Negative pallet count -> NULL (never guess a value)
raw["Pallet_Count"] = pd.to_numeric(raw.Pallet_Count, errors="coerce")
neg = raw.Pallet_Count < 0
flag(neg, "negative_pallets")
raw.loc[neg, "Pallet_Count"] = None
raw["Pallet_Count"] = raw.Pallet_Count.astype("Int64")

# Rule 6: Duplicates -> keep the first copy of each Scan_ID
dup = raw.Scan_ID.duplicated(keep="first")
flag(dup, "duplicate")
n_dup = int(dup.sum())
raw = raw[~dup]

# Anything still unusable goes to a reject table with the reason kept
rej = raw.ts.isna() | raw.Scan_Type.isna()
raw[rej].to_sql("rejected_rows", eng, schema="staging", if_exists="replace", index=False)
n_rej = int(rej.sum())
clean = raw[~rej].copy()
clean["Driver_Notes"] = clean.Driver_Notes.where(clean.Driver_Notes.ne(""), None)
print(f"Transformed: {n_dup} duplicates removed, {n_imputed} timestamps imputed, {n_rej} rows rejected")

# ================= LOAD =================
with eng.begin() as c:   # makes the script safe to re-run
    c.execute(text("TRUNCATE dw.fact_postal_transit_lifecycle, dw.dim_route_leg, "
                   "dw.dim_driver, dw.dim_facility RESTART IDENTITY"))

drv = pd.read_csv(f"{DATA}/drivers.csv").rename(columns={"home_plant": "home_plant_id"})
drv.to_sql("dim_driver", eng, schema="dw", if_exists="append", index=False)

fac = pd.read_csv(f"{DATA}/facilities.csv", keep_default_na=False)
fac.to_sql("dim_facility", eng, schema="dw", if_exists="append", index=False)

legs = clean.groupby(["Trip_ID", "Route_Leg"]).Facility_ID.first().reset_index()
legs["total_legs"] = legs.groupby("Trip_ID").Route_Leg.transform("max")
legs["is_plant_leg"] = legs.Facility_ID.str.startswith("P")
legs = legs.rename(columns={"Trip_ID": "trip_id", "Route_Leg": "leg_number"})
legs[["trip_id", "leg_number", "total_legs", "is_plant_leg"]].to_sql(
    "dim_route_leg", eng, schema="dw", if_exists="append", index=False)

# Look up surrogate keys
k_drv = pd.read_sql("select driver_key, driver_id from dw.dim_driver", eng)
k_fac = pd.read_sql("select facility_key, facility_id from dw.dim_facility", eng)
k_leg = pd.read_sql("select route_leg_key, trip_id, leg_number from dw.dim_route_leg", eng)
k_cp = pd.read_sql("select checkpoint_key, stage_name from dw.dim_checkpoint", eng)

f = (clean.merge(k_drv, left_on="Driver_ID", right_on="driver_id", how="left")
          .merge(k_fac, left_on="Facility_ID", right_on="facility_id", how="left")
          .merge(k_leg, left_on=["Trip_ID", "Route_Leg"], right_on=["trip_id", "leg_number"], how="left")
          .merge(k_cp, left_on="Checkpoint_Stage", right_on="stage_name", how="left"))

fact = pd.DataFrame({
    "scan_id": f.Scan_ID,
    "driver_key": f.driver_key,
    "facility_key": f.facility_key,
    "date_key": f.ts.dt.strftime("%Y%m%d").astype(int),
    "checkpoint_key": f.checkpoint_key,
    "route_leg_key": f.route_leg_key,
    "scan_ts": f.ts,
    "is_physical": (f.Scan_Type == "Physical").astype(int),
    "pallet_count": f.Pallet_Count,
    "driver_note": f.Driver_Notes,
})
keys = ["driver_key", "facility_key", "checkpoint_key", "route_leg_key"]
assert fact[keys].notna().all().all(), "Some rows have no matching dimension key"
fact.to_sql("fact_postal_transit_lifecycle", eng, schema="dw", if_exists="append",
            index=False, method="multi", chunksize=5000)
runtime = round(time.time() - t0, 1)

# ================= MEASURE =================
gt = pd.read_csv(f"{DATA}/gt_defects.csv").drop_duplicates()
det = pd.DataFrame(detected).drop_duplicates()
m = gt.merge(det, on=["scan_id", "defect"], how="outer", indicator=True)
q = (pd.crosstab(m.defect, m._merge.astype(str))
       .reindex(columns=["both", "left_only", "right_only"], fill_value=0)
       .rename(columns={"both": "caught", "left_only": "missed", "right_only": "false_alarm"}))
q["recall"] = (q.caught / (q.caught + q.missed)).round(4)
q["precision"] = (q.caught / (q.caught + q.false_alarm)).round(4)
q.to_csv(f"{RES}/etl_quality.csv")

n_fact = int(pd.read_sql("select count(*) as n from dw.fact_postal_transit_lifecycle", eng).n[0])
recon = pd.DataFrame([{
    "raw_rows": n_raw, "duplicates_removed": n_dup, "rejected": n_rej,
    "timestamps_imputed": n_imputed, "fact_rows": n_fact,
    "balanced": n_raw - n_dup - n_rej == n_fact, "runtime_sec": runtime,
}])
recon.to_csv(f"{RES}/etl_reconciliation.csv", index=False)

print("\n=== ETL quality (vs planted defects) ===")
print(q)
print("\n=== Reconciliation ===")
print(recon.T.to_string(header=False))
