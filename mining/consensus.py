# mining/consensus.py - cross-driver consensus mining: who logs "No MSP" where others can scan?
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binom
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import precision_recall_curve, average_precision_score
from sqlalchemy import create_engine, text

DB_URL = os.environ.get("SCAN_DW_URL", "postgresql+psycopg2://alhadad@localhost:5432/scan_dw")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, RES = os.path.join(ROOT, "data"), os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
eng = create_engine(DB_URL)

# ---------- 1. Visits: one scan decision per facility visit ----------
with eng.begin() as c:
    c.execute(text("""
        CREATE OR REPLACE VIEW dw.v_visits AS
        SELECT r.trip_id, d.driver_id, fa.facility_id,
               MIN(f.is_physical) AS physical
        FROM dw.fact_postal_transit_lifecycle f
        JOIN dw.dim_driver d    USING (driver_key)
        JOIN dw.dim_facility fa USING (facility_key)
        JOIN dw.dim_route_leg r USING (route_leg_key)
        WHERE fa.facility_type = 'Stop'
        GROUP BY r.trip_id, d.driver_id, fa.facility_id"""))
v = pd.read_sql(text("SELECT * FROM dw.v_visits"), eng)
print(f"{len(v):,} facility visits")

# ---------- 2. Leave-one-out consensus per driver x facility ----------
fac = v.groupby("facility_id").physical.agg(fac_phys="sum", fac_n="count")
pair = (v.groupby(["driver_id", "facility_id"]).physical
          .agg(drv_phys="sum", drv_n="count").reset_index()
          .merge(fac, on="facility_id"))
others_n = pair.fac_n - pair.drv_n
others_phys = pair.fac_phys - pair.drv_phys
pair["consensus"] = others_phys / others_n                  # other drivers' physical-scan rate
pair["k_nomsp"] = pair.drv_n - pair.drv_phys                 # this driver's No MSP visits here
pair["drv_nomsp"] = pair.k_nomsp / pair.drv_n
pair["gap"] = pair.consensus - (1 - pair.drv_nomsp)          # how far below the crowd
pair["drv_overall"] = pair.driver_id.map(1 - v.groupby("driver_id").physical.mean())

# Ground truth (never used to build features - only to score)
gt_pairs = pd.read_csv(f"{DATA}/gt_abuse_pairs.csv").assign(truth=1)
pair = pair.merge(gt_pairs, on=["driver_id", "facility_id"], how="left")
pair["truth"] = pair.truth.fillna(0).astype(int)
gt_drv = pd.read_csv(f"{DATA}/gt_drivers.csv")
gt_fac = pd.read_csv(f"{DATA}/gt_facilities.csv")
no_bc_sites = set(gt_fac.loc[~gt_fac.has_barcode, "facility_id"])

# ---------- 3. Side result: infer which sites have no barcode ----------
fac["overall_phys"] = fac.fac_phys / fac.fac_n
fac["inferred_no_barcode"] = fac.overall_phys < 0.2
fc = fac.reset_index().merge(gt_fac, on="facility_id")
fc["actual_no_barcode"] = ~fc.has_barcode
bc_acc = (fc.inferred_no_barcode == fc.actual_no_barcode).mean()
print(f"Barcode inference: {fc.inferred_no_barcode.sum()} sites flagged as no-barcode, "
      f"{(fc.inferred_no_barcode & fc.actual_no_barcode).sum()} of {fc.actual_no_barcode.sum()} correct, "
      f"accuracy {bc_acc:.1%}")

# ---------- 4. Detectors ----------
# A. Threshold rule
pair["A_rule"] = ((pair.consensus >= 0.9) & (pair.drv_nomsp >= 0.2) & (pair.drv_n >= 5)).astype(int)

# B. Binomial test: is this driver's No MSP count unlikely given what others do here?
p0 = (others_n - others_phys + 1) / (others_n + 2)          # smoothed "others' No MSP rate"
pair["pval"] = binom.sf(pair.k_nomsp - 1, pair.drv_n, p0)
alpha = 0.05 / len(pair)                                     # Bonferroni correction
pair["B_binomial"] = (pair.pval < alpha).astype(int)
pair["B_score"] = -np.log10(pair.pval.clip(lower=1e-300))

# C. Isolation Forest (unsupervised outlier detection)
feats = ["gap", "drv_nomsp", "drv_overall", "consensus"]
Xc = StandardScaler().fit_transform(pair[feats])
iso = IsolationForest(contamination=0.03, random_state=42).fit(Xc)
pair["C_iforest"] = (iso.predict(Xc) == -1).astype(int)
pair["C_score"] = -iso.score_samples(Xc)

# D. DBSCAN outlier clustering: groups smaller than min_samples cannot form a cluster
Xd = StandardScaler().fit_transform(pair[["gap", "drv_nomsp"]])
MIN_SAMPLES, EPS = 25, 0.5
pair["D_dbscan"] = (DBSCAN(eps=EPS, min_samples=MIN_SAMPLES).fit_predict(Xd) == -1).astype(int)

# ---------- 5. Score everything ----------
def score(flags, truth):
    tp = int(((flags == 1) & (truth == 1)).sum())
    fp = int(((flags == 1) & (truth == 0)).sum())
    fn = int(((flags == 0) & (truth == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}

detectors = {"A_rule": "A. Threshold rule", "B_binomial": "B. Binomial test",
             "C_iforest": "C. Isolation Forest", "D_dbscan": "D. DBSCAN outliers"}
drv_truth = gt_drv.set_index("driver_id").behavior
rows = []

# Naive spreadsheet approach: the 5 drivers with the lowest overall compliance
overall = 1 - v.groupby("driver_id").physical.mean()
naive = overall.rank(ascending=False, method="first") <= 5
nt = drv_truth.reindex(overall.index)
rows.append({"detector": "Naive: 5 lowest-compliance drivers", "level": "driver",
             **score(naive.astype(int), (nt == "abuser").astype(int)),
             "careless_flagged": int((naive & (nt == "careless")).sum()), "no_barcode_site_flags": None})

for col, label in detectors.items():
    rows.append({"detector": label, "level": "pair", **score(pair[col], pair.truth),
                 "careless_flagged": None,
                 "no_barcode_site_flags": int(pair.loc[pair.facility_id.isin(no_bc_sites), col].sum())})
    flagged = pair.groupby("driver_id")[col].max()
    dt = drv_truth.reindex(flagged.index)
    rows.append({"detector": label, "level": "driver", **score(flagged, (dt == "abuser").astype(int)),
                 "careless_flagged": int(((flagged == 1) & (dt == "careless")).sum()),
                 "no_barcode_site_flags": None})

res = pd.DataFrame(rows)
res.to_csv(f"{RES}/detector_comparison.csv", index=False)
pair.to_csv(f"{RES}/pair_features.csv", index=False)        # used again in Step 7
print("\n=== Detector comparison ===")
print(res.to_string(index=False))

# ---------- 6. Figures ----------
pair["group"] = np.where(pair.truth == 1, "Planted abuse pair",
                np.where(pair.facility_id.isin(no_bc_sites), "Site with no barcode", "All other pairs"))
fig, ax = plt.subplots(figsize=(7.5, 5))
for g, c in [("All other pairs", "#b0b0b0"), ("Site with no barcode", "#1f77b4"), ("Planted abuse pair", "#d62728")]:
    s = pair[pair.group == g]
    ax.scatter(s.drv_nomsp, s.gap, s=20, c=c, label=f"{g} ({len(s)})", alpha=0.8)
ax.set_xlabel("Driver's No MSP rate at this facility")
ax.set_ylabel("Gap: other drivers' physical rate\nminus this driver's")
ax.set_title("Abuse pairs stand apart once each driver is compared with the crowd")
ax.legend()
plt.tight_layout()
plt.savefig(f"{RES}/consensus_scatter.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(6, 5))
for col, label in [("B_score", "Binomial test"), ("C_score", "Isolation Forest"), ("gap", "Gap score (rule)")]:
    p, r, _ = precision_recall_curve(pair.truth, pair[col])
    ax.plot(r, p, label=f"{label} (AP={average_precision_score(pair.truth, pair[col]):.2f})")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-recall by detector score")
ax.legend()
plt.tight_layout()
plt.savefig(f"{RES}/pr_curve.png", dpi=150)
plt.close()

dist = np.sort(NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(Xd).kneighbors(Xd)[0][:, -1])
plt.figure(figsize=(6, 4))
plt.plot(dist)
plt.axhline(EPS, ls="--", c="red", label=f"eps = {EPS}")
plt.xlabel("Pairs sorted by distance")
plt.ylabel(f"Distance to {MIN_SAMPLES}th neighbour")
plt.title("k-distance plot for choosing DBSCAN eps")
plt.legend()
plt.tight_layout()
plt.savefig(f"{RES}/dbscan_kdistance.png", dpi=150)
print("\nFigures saved: consensus_scatter.png, pr_curve.png, dbscan_kdistance.png")
