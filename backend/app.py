import os, sqlite3, logging, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from dotenv import load_dotenv
from ml.pipeline import analyse
from services.demo import make_demo, INDUSTRIAL
from services.firms import fetch_firms
from services.osm import nearby
load_dotenv(); logging.basicConfig(level=logging.INFO)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB = os.path.join(ROOT, "data", "alerts.db"); HIST = os.path.join(ROOT, "data", "history.csv")
app = Flask(__name__, static_folder=os.path.join(ROOT, "frontend"), static_url_path="")
STATE = {"df": None, "mode": "demo", "updated": None, "note": ""}
def db():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row
    c.execute("CREATE TABLE IF NOT EXISTS alerts(id TEXT PRIMARY KEY,status TEXT DEFAULT 'New')"); return c
def refresh():
    key, mode = os.getenv("FIRMS_MAP_KEY"), os.getenv("DATA_MODE","demo")
    sites = [(n,la,lo) for n,la,lo,_ in INDUSTRIAL]
    try:
        if mode == "live" and key:
            new = fetch_firms(key, days=5)
            if os.path.exists(HIST): new = pd.concat([pd.read_csv(HIST), new]).drop_duplicates(["latitude","longitude","acq_date","acq_time","satellite"])
            new.to_csv(HIST, index=False); raw, STATE["mode"], sites = new, "live", None
            STATE["note"] = "Live NASA FIRMS data. Industrial proximity needs /api/context (OSM)."
        else: raise RuntimeError("demo")
    except Exception as e:
        if mode == "live": logging.warning("Live fetch failed (%s); using DEMO data", e)
        raw, STATE["mode"], STATE["note"] = make_demo(), "demo", "DEMO DATA: synthetic, not real satellite observations."
    df = analyse(raw, sites)
    df["id"] = "FG-" + df.index.astype(str).str.zfill(4) + "-" + df.acq_date.str.replace("-","")
    st = {r["id"]: r["status"] for r in db().execute("SELECT * FROM alerts")}
    with db() as c:
        for i in df[df.risk_score >= 40].id: c.execute("INSERT OR IGNORE INTO alerts(id) VALUES(?)", (i,))
    df["status"] = df.id.map(lambda i: st.get(i, "New"))
    if "state" not in df: df["state"] = "N/A"
    STATE["df"], STATE["updated"] = df, pd.Timestamp.utcnow().isoformat()
def clean_json(df):
    return df.replace({np.nan: None}).to_dict("records")
def filtered():
    df = STATE["df"]
    for col, arg in (("risk_category","risk"),("satellite","satellite"),("state","state"),("acq_date","date")):
        v = request.args.get(arg)
        if v: df = df[df[col] == v]
    return df
@app.get("/")
def index(): return send_from_directory(app.static_folder, "index.html")
@app.get("/api/hotspots")
def hotspots(): return jsonify(clean_json(filtered().sort_values("risk_score", ascending=False)))
@app.get("/api/summary")
def summary():
    df = STATE["df"]; c = df.risk_category.value_counts()
    return jsonify(total=len(df), high=int(c.get("HIGH",0)), medium=int(c.get("MEDIUM",0)), low=int(c.get("LOW",0)),
        industrial=int((df.event_hint.str.startswith("Industrial")).sum()), updated=STATE["updated"], mode=STATE["mode"], note=STATE["note"],
        states=sorted(df.state.dropna().unique().tolist()), satellites=sorted(df.satellite.unique().tolist()))
@app.get("/api/context")
def context():
    lat, lon = request.args.get("lat", type=float), request.args.get("lon", type=float)
    if lat is None or lon is None or not (-90<=lat<=90 and -180<=lon<=180): return jsonify(error="valid lat/lon required"), 400
    return jsonify(nearby(lat, lon))
@app.get("/api/trend")
def trend():
    df = STATE["df"]; return jsonify(df.groupby("acq_date").agg(count=("frp","size"), mean_frp=("frp","mean")).round(2).reset_index().to_dict("records"))
@app.get("/api/alerts")
def alerts():
    df = STATE["df"]; return jsonify(clean_json(df[df.risk_score >= 40].sort_values("risk_score", ascending=False)[
        ["id","latitude","longitude","state","acq_date","risk_score","risk_category","event_hint","reasons","satellite","status"]]))
@app.patch("/api/alerts/<aid>")
def set_status(aid):
    s = (request.get_json(silent=True) or {}).get("status")
    if s not in ("New","Under investigation","Resolved"): return jsonify(error="invalid status"), 400
    with db() as c: c.execute("INSERT OR REPLACE INTO alerts(id,status) VALUES(?,?)", (aid, s))
    STATE["df"].loc[STATE["df"].id == aid, "status"] = s; return jsonify(id=aid, status=s)
@app.post("/api/refresh")
def do_refresh(): refresh(); return jsonify(ok=True, mode=STATE["mode"])
if __name__ == "__main__":
    refresh(); app.run(port=5000, debug=False)
