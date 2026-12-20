# FIREGUARD AI (SIH26162) - working core
Windows PowerShell, inside the project folder:
    python -m venv .venv ; .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    copy .env.example .env
    python backend\app.py        # open http://127.0.0.1:5000  (DEMO mode, synthetic data)
    python -m pytest -q          # tests
Live NASA data: get a free MAP_KEY at https://firms.modaps.eosdis.nasa.gov/api/map_key/ , put it in .env as FIRMS_MAP_KEY=... and set DATA_MODE=live.
Risk score = investigation priority, not fire probability. All weights/thresholds are prototype rules (ml/pipeline.py).
