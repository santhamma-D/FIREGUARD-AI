"""OpenStreetMap Overpass context for one hotspot (on demand, to avoid excessive requests)."""
import requests
from ml.pipeline import haversine
def nearby(lat, lon, radius=3000, timeout=25):
    q = f"""[out:json][timeout:20];(nwr["industrial"](around:{radius},{lat},{lon});nwr["man_made"~"works|petroleum_well|chimney"](around:{radius},{lat},{lon});
nwr["power"="plant"](around:{radius},{lat},{lon});nwr["landuse"~"farmland|forest|residential"](around:{radius},{lat},{lon}););out center 60;"""
    try:
        r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q}, timeout=timeout); r.raise_for_status()
    except Exception as e:
        return {"available": False, "error": str(e), "features": []}
    out = []
    for el in r.json().get("elements", []):
        c = el.get("center") or el
        if "lat" not in c: continue
        t = el["tags"]; kind = t.get("landuse") or t.get("power") or t.get("man_made") or "industrial"
        out.append({"type": kind, "name": t.get("name",""), "km": round(haversine(lat,lon,c["lat"],c["lon"]),2)})
    return {"available": True, "features": sorted(out, key=lambda x: x["km"])[:20]}
