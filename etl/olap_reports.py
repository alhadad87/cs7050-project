# etl/olap_reports.py - run OLAP queries, save results, benchmark warehouse vs flat-file workflow
import os
import time
import statistics
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sqlalchemy import create_engine, text

DB_URL = os.environ.get("SCAN_DW_URL", "postgresql+psycopg2://alhadad@localhost:5432/scan_dw")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, RAW = os.path.join(ROOT, "results"), os.path.join(ROOT, "data", "raw_scans.csv")
os.makedirs(RES, exist_ok=True)
eng = create_engine(DB_URL)

# ---------- 1. Load the named queries ----------
sql_text = open(os.path.join(ROOT, "sql", "olap.sql")).read()
queries = {}
for block in sql_text.split("-- name: ")[1:]:
    name, body = block.split("\n", 1)
    queries[name.strip()] = body.strip().rstrip(";")

# ---------- 2. Run each report and save it ----------
for name, q in queries.items():
    out = pd.read_sql(text(q), eng)
    out.to_csv(f"{RES}/olap_{name}.csv", index=False)
    print(f"{name:26s} {len(out):6,} rows -> results/olap_{name}.csv")

# The 'non-compliant drivers' view (proposal milestone 2)
with eng.begin() as c:
    c.execute(text("CREATE OR REPLACE VIEW dw.v_noncompliant_drivers AS " + queries["rollup_quarter_month"]))
    c.execute(text("DROP MATERIALIZED VIEW IF EXISTS dw.mv_quarterly"))
    c.execute(text("CREATE MATERIALIZED VIEW dw.mv_quarterly AS " + queries["rollup_quarter_month"]))

# ---------- 3. Benchmark ----------
def timeit(fn, n=10):
    runs = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        runs.append(time.perf_counter() - t)
    return statistics.median(runs)

def flat():
    """What an analyst does with the raw export: open it, fix spellings, compute."""
    df = pd.read_csv(RAW)
    df["Driver_ID"] = df.Driver_ID.str.strip().str.upper()
    df["phys"] = df.Scan_Type.str.strip().str.lower().eq("physical")
    df["ts"] = pd.to_datetime(df.Timestamp, format="mixed", errors="coerce")
    return df

def pd_quarterly():
    df = flat()
    df.groupby(["Driver_ID", df.ts.dt.quarter, df.ts.dt.month]).phys.mean()

def pd_weekly():
    df = flat()
    df.groupby(["Driver_ID", df.ts.dt.isocalendar().week]).phys.mean()

def pd_pivot():
    df = flat()
    df.pivot_table(index="Driver_ID", columns="Checkpoint_Stage", values="phys", aggfunc="mean")

def sql(name):
    return lambda: pd.read_sql(text(queries[name]), eng)

bench = [
    ("Quarterly roll-up", sql("rollup_quarter_month"), pd_quarterly),
    ("Weekly report", sql("weekly_grouping_sets"), pd_weekly),
    ("Stage pivot", sql("pivot_by_stage"), pd_pivot),
]
rows = []
for label, wh, fl in bench:
    w, p = timeit(wh), timeit(fl)
    rows.append({"report": label, "warehouse_sec": round(w, 4), "flat_file_sec": round(p, 4),
                 "speedup_x": round(p / w, 1)})
mv = timeit(lambda: pd.read_sql(text("SELECT * FROM dw.mv_quarterly"), eng))
rows.append({"report": "Quarterly (materialized view)", "warehouse_sec": round(mv, 4),
             "flat_file_sec": rows[0]["flat_file_sec"],
             "speedup_x": round(rows[0]["flat_file_sec"] / mv, 1)})
b = pd.DataFrame(rows)
b.to_csv(f"{RES}/benchmark.csv", index=False)
print("\n=== Benchmark (median of 10 runs) ===")
print(b.to_string(index=False))

# ---------- 4. Chart ----------
ax = b.set_index("report")[["warehouse_sec", "flat_file_sec"]].plot.barh(figsize=(8, 4))
ax.set_xlabel("Seconds (median of 10 runs, lower is better)")
ax.set_ylabel("")
ax.legend(["Data warehouse (PostgreSQL)", "Flat file (pandas on raw CSV)"])
plt.tight_layout()
plt.savefig(f"{RES}/benchmark.png", dpi=150)
print("\nChart saved -> results/benchmark.png")
