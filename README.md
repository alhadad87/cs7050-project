# Logistics Scan Compliance Data Mart & Anomaly Detection System

**CS 7050 Data Warehousing and Data Mining, Kennesaw State University**
Mufaq Alhadad, Section W01

Postal truck drivers must scan a barcode at every stop. When they log "No MSP" instead, compliance teams cannot easily tell a genuinely missing barcode from a driver who skips scans on purpose. This project builds a PostgreSQL data warehouse for scan events, runs multi-period OLAP compliance reports, and detects false "No MSP" overrides by comparing each driver with every other driver at the same facility. A local Llama model classifies the drivers' free-text notes.

## Pipeline

1. `data/generate.py` creates about 65,000 synthetic scan events (50 drivers, 153 facilities, 90 days), injects 6 types of dirty data, and writes a hidden ground-truth answer key.
2. `sql/schema.sql` creates the star schema: one fact table (one row per scan event) and 5 dimensions (driver, facility, date, checkpoint, route leg).
3. `etl/etl.py` extracts the raw CSV into `staging`, applies one cleaning rule per defect type, loads the star schema, and scores itself against the planted defects.
4. `etl/olap_reports.py` runs the OLAP suite in `sql/olap.sql` (roll-up, grouping sets, pivot, slice, dice, drill-down) and benchmarks the warehouse against a flat-file pandas workflow.
5. `mining/consensus.py` computes leave-one-driver-out consensus per facility and compares 4 anomaly detectors with a naive ranking baseline.
6. `llm/prepare_and_baseline.py` builds leakage-free note datasets and a TF-IDF baseline; `llm/classify_llm.py` classifies notes with Llama 3.2 (3B) and Llama 3.1 (8B) running locally through Ollama.

## Results

**ETL quality:** 100% recall and precision on all 6 planted defect types. 65,463 raw rows, 648 duplicates removed, 324 timestamps imputed, 64,815 fact rows loaded, reconciliation balanced, runtime 7.5 s.

**OLAP benchmark** (median of 10 runs):

| Report | Warehouse | Flat file (pandas) | Speedup |
| --- | --- | --- | --- |
| Quarterly roll-up | 0.024 s | 0.062 s | 2.6x |
| Weekly report | 0.028 s | 0.063 s | 2.3x |
| Stage pivot | 0.013 s | 0.064 s | 4.8x |
| Quarterly (materialized view) | 0.001 s | 0.062 s | 59.4x |

**Anomaly detection** (5 planted abusers, 20 abuse pairs):

| Detector | Pair F1 | Abusers caught | Wrong drivers flagged |
| --- | --- | --- | --- |
| Naive: 5 lowest-compliance drivers | n/a | 1 of 5 | 4 |
| A. Threshold rule | 0.947 | 5 of 5 | 0 |
| B. Binomial test | 1.000 | 5 of 5 | 0 |
| C. Isolation Forest | 0.372 | 4 of 5 | 12 |
| D. DBSCAN outliers | 0.930 | 5 of 5 | 3 |

Consensus also identified all 12 facilities that have no barcode.

**Note classification** (macro-F1):

| Method | In-template test (209) | New phrasings (24) |
| --- | --- | --- |
| TF-IDF + LogReg | 0.987 | 0.779 |
| Llama 3.2 3B zero-shot | 0.683 | 0.825 |
| Llama 3.2 3B few-shot | 0.717 | 0.779 |
| Llama 3.1 8B zero-shot | 0.825 | 0.698 |
| Llama 3.1 8B few-shot | 0.937 | 1.000 |

All figures and tables are in `results/`.

## How to run

Requirements: macOS or Linux, Python 3.11+, PostgreSQL 16, and optionally Ollama for the LLM step.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
createdb scan_dw
psql scan_dw -c "CREATE SCHEMA IF NOT EXISTS staging;"
export SCAN_DW_URL="postgresql+psycopg2://$USER@localhost:5432/scan_dw"
./run_all.sh
ollama pull llama3.1:8b && python3 llm/classify_llm.py llama3.1:8b
```

The data is synthetic and regenerates identically from a fixed seed, so the CSV files in `data/` are not committed.

## Limitations

The data is synthetic, so real scans would be noisier. The ETL rules were written knowing which defects were planted. Pandas stands in for the manual Excel workflow. The new-phrasings test set has only 24 notes. The LLM ran locally on Apple Silicon instead of the NRP GPU cluster.
