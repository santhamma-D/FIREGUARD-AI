
import os
import sqlite3
import logging
import sys

import numpy as np
import pandas as pd

from flask import Flask, jsonify, request, send_from_directory
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.pipeline import analyse
from services.demo import make_demo, INDUSTRIAL
from services.firms import fetch_firms
from services.osm import nearby

load_dotenv()
logging.basicConfig(level=logging.INFO)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Vercel project folders are read-only.
# /tmp is writable during a Vercel function invocation.
if os.getenv("VERCEL"):
    DATA_DIR = "/tmp/fireguard_ai"
else:
    DATA_DIR = os.path.join(ROOT, "data")

os.makedirs(DATA_DIR, exist_ok=True)

DB = os.path.join(DATA_DIR, "alerts.db")
HIST = os.path.join(DATA_DIR, "history.csv")

app = Flask(
    __name__,
    static_folder=os.path.join(ROOT, "frontend"),
    static_url_path=""
)

STATE = {
    "df": None,
    "mode": "demo",
    "updated": None,
    "note": "Waiting for data initialization."
}


def db():
    """Open SQLite database in a writable directory."""
    os.makedirs(DATA_DIR, exist_ok=True)

    connection = sqlite3.connect(DB, timeout=10)
    connection.row_factory = sqlite3.Row

    connection.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id TEXT PRIMARY KEY,
            status TEXT DEFAULT 'New'
        )
    """)

    connection.commit()
    return connection


def empty_dataframe():
    """Return an empty dataframe with dashboard-required columns."""
    columns = [
        "id", "latitude", "longitude", "acq_date",
        "acq_time", "satellite", "frp", "confidence",
        "risk_score", "risk_category", "event_hint",
        "reasons", "missing", "ai_explanation",
        "recommendation", "state", "status"
    ]

    return pd.DataFrame(columns=columns)


def get_saved_statuses():
    """Read saved alert statuses safely."""
    connection = None

    try:
        connection = db()
        rows = connection.execute(
            "SELECT id, status FROM alerts"
        ).fetchall()

        return {row["id"]: row["status"] for row in rows}

    except Exception as error:
        logging.warning("Could not read alert statuses: %s", error)
        return {}

    finally:
        if connection:
            connection.close()


def save_alerts(df):
    """Save high and medium risk alerts."""
    connection = None

    try:
        connection = db()

        for alert_id in df[df["risk_score"] >= 40]["id"]:
            connection.execute(
                "INSERT OR IGNORE INTO alerts(id) VALUES(?)",
                (alert_id,)
            )

        connection.commit()

    except Exception as error:
        logging.error("Could not save alerts: %s", error)

    finally:
        if connection:
            connection.close()


def refresh():
    """Fetch satellite data and prepare dashboard data."""

    key = os.getenv("FIRMS_MAP_KEY")
    mode = os.getenv("DATA_MODE", "demo").lower()

    sites = [(name, lat, lon) for name, lat, lon, _ in INDUSTRIAL]

    try:
        if mode == "live" and key:

            logging.info("Fetching live NASA FIRMS data...")

            raw = fetch_firms(key, days=5)

            if raw is None or raw.empty:
                raise RuntimeError("NASA FIRMS returned no hotspot rows.")

            # Combine previously stored history when available.
            if os.path.exists(HIST):
                try:
                    old = pd.read_csv(HIST)

                    raw = pd.concat(
                        [old, raw],
                        ignore_index=True
                    ).drop_duplicates(
                        [
                            "latitude",
                            "longitude",
                            "acq_date",
                            "acq_time",
                            "satellite"
                        ]
                    )

                except Exception as error:
                    logging.warning(
                        "Could not read history file: %s", error
                    )

            # History is stored in writable storage.
            try:
                raw.to_csv(HIST, index=False)
            except Exception as error:
                logging.warning(
                    "Could not save history: %s", error
                )

            STATE["mode"] = "live"
            STATE["note"] = (
                "Live NASA FIRMS satellite data. "
                "Industrial proximity is not included in this live analysis."
            )

            # Keep the existing live-mode industrial setting.
            sites = None

        else:
            raise RuntimeError(
                "Live mode is not configured. Check FIRMS_MAP_KEY and DATA_MODE."
            )

    except Exception as error:

        logging.warning(
            "Using demo data because live data was unavailable: %s",
            error
        )

        raw = make_demo()
        STATE["mode"] = "demo"
        STATE["note"] = (
            "DEMO DATA: synthetic observations, not real satellite detections. "
            "Live data may be unavailable or not configured."
        )

    # Analyse the selected dataset.
    try:
        df = analyse(raw, sites)

        if df is None:
            raise RuntimeError("Analysis returned no dataframe.")

        if not isinstance(df, pd.DataFrame):
            raise RuntimeError("Analysis returned an invalid result.")

    except Exception as error:

        logging.exception("Analysis failed: %s", error)

        # If live analysis fails, try demo analysis.
        if STATE["mode"] == "live":

            logging.warning("Retrying analysis with demo data.")

            raw = make_demo()
            df = analyse(raw, [(n, la, lo) for n, la, lo, _ in INDUSTRIAL])

            STATE["mode"] = "demo"
            STATE["note"] = (
                "DEMO DATA: live analysis failed; "
                "synthetic observations are being displayed."
            )

        else:
            raise

    if df is None or df.empty:
        df = empty_dataframe()

    else:
        df = df.copy()

        if "state" not in df.columns:
            df["state"] = "N/A"

        if "risk_category" not in df.columns:
            df["risk_category"] = "LOW"

        if "risk_score" not in df.columns:
            df["risk_score"] = 0

        if "event_hint" not in df.columns:
            df["event_hint"] = "Unclassified thermal anomaly"

        if "acq_date" not in df.columns:
            df["acq_date"] = ""

        if "satellite" not in df.columns:
            df["satellite"] = "Unknown"

        if "frp" not in df.columns:
            df["frp"] = 0

        df["id"] = (
            "FG-"
            + df.index.astype(str).str.zfill(4)
            + "-"
            + df["acq_date"].astype(str).str.replace("-", "", regex=False)
        )

    # Restore previously saved alert statuses.
    saved_statuses = get_saved_statuses()

    if not df.empty:
        save_alerts(df)

        df["status"] = df["id"].map(
            lambda alert_id: saved_statuses.get(alert_id, "New")
        )
    else:
        df["status"] = pd.Series(dtype=str)

    STATE["df"] = df
    STATE["updated"] = pd.Timestamp.utcnow().isoformat()

    logging.info(
        "Dashboard initialized: mode=%s, rows=%s",
        STATE["mode"],
        len(df)
    )


def ensure_loaded():
    """Initialize data when a serverless function starts."""
    if STATE["df"] is None:
        logging.info("First request: initializing FIREGUARD AI data.")
        refresh()


def clean_json(df):
    """Convert dataframe values safely to JSON-compatible values."""
    safe_df = df.astype(object).where(pd.notna(df), None)
    return safe_df.to_dict("records")


def filtered():
    ensure_loaded()

    df = STATE["df"].copy()

    for column, argument in (
        ("risk_category", "risk"),
        ("satellite", "satellite"),
        ("state", "state"),
        ("acq_date", "date")
    ):
        value = request.args.get(argument)

        if value and column in df.columns:
            df = df[df[column].astype(str) == value]

    return df


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/hotspots")
def hotspots():
    df = filtered()

    if df.empty:
        return jsonify([])

    return jsonify(
        clean_json(
            df.sort_values("risk_score", ascending=False)
        )
    )


@app.get("/api/summary")
def summary():
    ensure_loaded()

    df = STATE["df"]

    if df.empty:
        return jsonify(
            total=0,
            high=0,
            medium=0,
            low=0,
            industrial=0,
            updated=STATE["updated"],
            mode=STATE["mode"],
            note=STATE["note"],
            states=[],
            satellites=[]
        )

    counts = df["risk_category"].value_counts()

    industrial_count = (
        df["event_hint"]
        .fillna("")
        .astype(str)
        .str.startswith("Industrial")
        .sum()
    )

    return jsonify(
        total=len(df),
        high=int(counts.get("HIGH", 0)),
        medium=int(counts.get("MEDIUM", 0)),
        low=int(counts.get("LOW", 0)),
        industrial=int(industrial_count),
        updated=STATE["updated"],
        mode=STATE["mode"],
        note=STATE["note"],
        states=sorted(df["state"].dropna().unique().tolist()),
        satellites=sorted(df["satellite"].dropna().unique().tolist())
    )


@app.get("/api/context")
def context():
    lat = request.args.get("lat", type=float)
    lon = request.args.get("lon", type=float)

    if (
        lat is None
        or lon is None
        or not (-90 <= lat <= 90 and -180 <= lon <= 180)
    ):
        return jsonify(error="Valid latitude and longitude required."), 400

    try:
        return jsonify(nearby(lat, lon))

    except Exception as error:
        logging.exception("Context lookup failed: %s", error)
        return jsonify(error="Context lookup is temporarily unavailable."), 500


@app.get("/api/trend")
def trend():
    ensure_loaded()

    df = STATE["df"]

    if df.empty:
        return jsonify([])

    result = (
        df.groupby("acq_date")
        .agg(
            count=("frp", "size"),
            mean_frp=("frp", "mean")
        )
        .round(2)
        .reset_index()
    )

    return jsonify(clean_json(result))


@app.get("/api/alerts")
def alerts():
    ensure_loaded()

    df = STATE["df"]

    if df.empty:
        return jsonify([])

    result = df[df["risk_score"] >= 40].sort_values(
        "risk_score",
        ascending=False
    )

    columns = [
        "id",
        "latitude",
        "longitude",
        "state",
        "acq_date",
        "risk_score",
        "risk_category",
        "event_hint",
        "reasons",
        "satellite",
        "status"
    ]

    available = [column for column in columns if column in result.columns]

    return jsonify(clean_json(result[available]))


@app.patch("/api/alerts/<aid>")
def set_status(aid):
    ensure_loaded()

    status = (request.get_json(silent=True) or {}).get("status")

    if status not in ("New", "Under investigation", "Resolved"):
        return jsonify(error="Invalid status."), 400

    connection = None

    try:
        connection = db()

        connection.execute(
            "INSERT OR REPLACE INTO alerts(id, status) VALUES(?, ?)",
            (aid, status)
        )

        connection.commit()

        df = STATE["df"]

        if not df.empty:
            df.loc[df["id"] == aid, "status"] = status

        return jsonify(id=aid, status=status)

    except Exception as error:
        logging.exception("Could not update alert: %s", error)
        return jsonify(error="Could not update alert status."), 500

    finally:
        if connection:
            connection.close()


@app.post("/api/refresh")
def do_refresh():
    try:
        refresh()

        return jsonify(
            ok=True,
            mode=STATE["mode"],
            total=len(STATE["df"]),
            note=STATE["note"]
        )

    except Exception as error:
        logging.exception("Refresh failed: %s", error)

        return jsonify(
            ok=False,
            error="Data refresh failed. Check deployment logs."
        ), 500


if __name__ == "__main__":
    refresh()
    app.run(port=5000, debug=False)
