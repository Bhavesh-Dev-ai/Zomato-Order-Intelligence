#!/usr/bin/env bash
set -e

python data/generate_data.py
python src/part_a_data_audit.py
python src/part_b_modeling.py
python src/part_c_unsupervised.py
python src/part_d_support_assistant.py
python src/part_e_monitor.py

echo "All pipeline stages complete. Starting FastAPI on http://127.0.0.1:8000 ..."
uvicorn app.main:app --host 0.0.0.0 --port 8000