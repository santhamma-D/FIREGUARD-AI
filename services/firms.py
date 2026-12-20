"""NASA FIRMS client. Get a free MAP_KEY: https://firms.modaps.eosdis.nasa.gov/api/map_key/"""
import io, logging, requests, pandas as pd
log = logging.getLogger(__name__)
INDIA = "68,6,98,37.5"  # west,south,east,north
REQUIRED = ["latitude","longitude","frp","acq_date","acq_time","satellite","confidence"]
def fetch_firms(map_key, source="VIIRS_NOAA21_NRT", days=3, area=INDIA, timeout=30):
    if not map_key: raise ValueError("FIRMS_MAP_KEY missing")
    days = max(1, min(int(days), 5))  # API allows 1-5 days per call
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{map_key}/{source}/{area}/{days}"
    r = requests.get(url, timeout=timeout); r.raise_for_status()
    return clean(pd.read_csv(io.StringIO(r.text)))
def clean(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing: raise ValueError(f"Unexpected FIRMS schema, missing {missing}; got {list(df.columns)}")
    if "bright_ti4" not in df.columns: df["bright_ti4"] = df.get("brightness")
    if "instrument" not in df.columns: df["instrument"] = "UNKNOWN"
    if "daynight" not in df.columns: df["daynight"] = ""
    df = df.dropna(subset=["latitude","longitude","frp"]).copy()
    df = df[df.latitude.between(-90,90) & df.longitude.between(-180,180) & (df.frp >= 0)]
    df["confidence"] = df["confidence"].astype(str).str.lower()
    return df.drop_duplicates(subset=["latitude","longitude","acq_date","acq_time","satellite"]).reset_index(drop=True)
