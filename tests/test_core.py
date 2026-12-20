"""All data here is SYNTHETIC (services/demo.py)."""
import pandas as pd, pytest
from ml.pipeline import haversine, analyse, category
from services.demo import make_demo, INDUSTRIAL
from services.firms import clean
from backend.app import app, refresh
def test_haversine(): assert abs(haversine(28.61,77.21,19.07,72.88)-1153) < 15
def test_category(): assert (category(10),category(40),category(70)) == ("LOW","MEDIUM","HIGH")
def test_clean_rejects_bad_schema():
    with pytest.raises(ValueError): clean(pd.DataFrame({"a":[1]}))
def test_clean_dedupes():
    d = pd.DataFrame([dict(latitude=1,longitude=2,frp=3,acq_date="2024-01-01",acq_time=1,satellite="N",confidence="h")]*2)
    assert len(clean(d)) == 1
def test_pipeline():
    out = analyse(make_demo(), [(n,a,b) for n,a,b,_ in INDUSTRIAL])
    assert out.risk_score.between(0,100).all() and out.anomaly_score.between(0,1).all() and out.is_anomaly.any()
def test_api():
    refresh(); c = app.test_client()
    assert c.get("/api/summary").json["total"] > 0
    assert c.get("/api/hotspots?risk=HIGH").status_code == 200
    assert c.get("/api/context?lat=999&lon=0").status_code == 400
    assert c.patch("/api/alerts/x", json={"status":"bad"}).status_code == 400
