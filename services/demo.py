"""SYNTHETIC DEMO DATA - NOT real satellite observations."""
import numpy as np, pandas as pd
INDUSTRIAL = [("Jamnagar Refinery",22.35,70.05,"Gujarat"),("Korba Power Plant",22.35,82.68,"Chhattisgarh"),
 ("Haldia Complex",22.03,88.06,"West Bengal"),("Mathura Refinery",27.40,77.68,"Uttar Pradesh"),
 ("Bokaro Steel",23.67,86.15,"Jharkhand"),("Vizag Steel",17.62,83.17,"Andhra Pradesh")]
FIELDS = [("Punjab",30.9,75.8),("Haryana",29.4,76.3),("Uttar Pradesh",26.8,80.9),("Madhya Pradesh",23.2,77.4),
 ("Uttarakhand",30.1,79.2),("Odisha",20.5,84.3),("Karnataka",14.8,75.6),("Maharashtra",19.7,75.3)]
def make_demo(days=10, seed=42):
    rng = np.random.default_rng(seed); rows = []
    end = pd.Timestamp.today().normalize()
    sites = [(n,la,lo,st,True) for n,la,lo,st in INDUSTRIAL] + [(f"field-{i}",la,lo,st,False) for i,(st,la,lo) in enumerate(FIELDS)]
    for n,la,lo,st,ind in sites:
        base = rng.uniform(15,40) if ind else rng.uniform(5,20)
        la += rng.normal(0,.003); lo += rng.normal(0,.003)
        for d in range(days):
            if not ind and d < days-1 and rng.random() < .7: continue
            frp = rng.normal(base, base*.1)
            if d == days-1 and n in ("Korba Power Plant","Haldia Complex","Mathura Refinery") : frp = base*rng.uniform(3,4)
            if d == days-1 and not ind: frp = base*rng.uniform(1,3)
            rows.append(dict(latitude=la,longitude=lo,frp=max(frp,.5),bright_ti4=330+frp,confidence=rng.choice(["n","h"]),
              acq_date=(end-pd.Timedelta(days=days-1-d)).strftime("%Y-%m-%d"),acq_time=int(rng.choice([530,1015,1845])),
              satellite="N",instrument="VIIRS",daynight="D",state=st,site=n if ind else ""))
    return pd.DataFrame(rows)
