#!/bin/bash
# Run the whole pipeline in order. Stops at the first error.
set -e
cd "$(dirname "$0")"
echo "== 1. Generate synthetic data =="
python3 data/generate.py
echo "== 2. Create star schema =="
psql scan_dw -f sql/schema.sql
echo "== 3. ETL =="
python3 etl/etl.py
echo "== 4. OLAP reports + benchmark =="
python3 etl/olap_reports.py
echo "== 5. Consensus mining =="
python3 mining/consensus.py
echo "== 6. Note datasets + TF-IDF baseline =="
python3 llm/prepare_and_baseline.py
echo "Done. Optional LLM step (needs Ollama): python3 llm/classify_llm.py llama3.1:8b"
