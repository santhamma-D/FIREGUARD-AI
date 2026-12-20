
"""FIREGUARD AI - Baseline, Isolation Forest and Explainable Risk Scoring."""

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


# Prototype risk weights
WEIGHTS = {
    "ai_anomaly": 30,
    "frp_deviation": 25,
    "persistence": 10,
    "industrial": 15,
    "frp_level": 10,
    "confidence": 10
}

LOW_MAX = 39
MED_MAX = 69
MIN_HISTORY = 3

FEATURES = [
    "frp",
    "hist_mean",
    "deviation",
    "hist_days",
    "persistence",
    "industrial_km",
    "conf"
]


def haversine(lat1, lon1, lat2, lon2):

    p1 = np.radians(lat1)
    p2 = np.radians(lat2)

    dl = np.radians(lon2 - lon1)
    dp = p2 - p1

    a = (
        np.sin(dp / 2) ** 2
        + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    )

    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


def nearest_km(lat, lon, sites):

    if not sites:
        return np.nan

    return float(
        min(
            haversine(lat, lon, s[1], s[2])
            for s in sites
        )
    )


def category(score):

    if score <= LOW_MAX:
        return "LOW"

    elif score <= MED_MAX:
        return "MEDIUM"

    return "HIGH"


def build_baseline(df, sites=None):

    df = df.copy()

    if df.empty:
        return df

    df["acq_date"] = pd.to_datetime(
        df["acq_date"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["acq_date", "latitude", "longitude", "frp"]
    ).copy()

    if df.empty:
        return df

    df["cell"] = (
        df.latitude.round(2).astype(str)
        + ","
        + df.longitude.round(2).astype(str)
    )

    latest = df.acq_date.max()

    span = max(
        (latest - df.acq_date.min()).days,
        1
    )

    hist = df[df.acq_date < latest].groupby("cell").agg(
        hist_mean=("frp", "mean"),
        hist_max=("frp", "max"),
        hist_std=("frp", "std"),
        hist_days=("acq_date", "nunique")
    )

    cur = df[df.acq_date == latest].merge(
        hist,
        left_on="cell",
        right_index=True,
        how="left"
    )

    cur["hist_days"] = cur["hist_days"].fillna(0)

    cur["persistence"] = (
        cur["hist_days"] / span
    ).clip(0, 1)

    ok = cur["hist_days"] >= MIN_HISTORY

    cur["insufficient_history"] = ~ok

    cur["deviation"] = np.where(
        ok,
        (
            cur.frp - cur.hist_mean
        ) / (
            cur.hist_std.fillna(0)
            + 0.1 * cur.hist_mean.fillna(1)
            + 1
        ),
        np.nan
    )

    cur["hist_mean"] = np.where(
        ok,
        cur.hist_mean,
        np.nan
    )

    if sites:

        cur["industrial_km"] = [
            nearest_km(a, b, sites)
            for a, b in zip(
                cur.latitude,
                cur.longitude
            )
        ]

    else:
        cur["industrial_km"] = np.nan

    cmap = {
        "l": 0.3,
        "n": 0.6,
        "h": 1.0
    }

    cur["conf"] = cur.confidence.map(
        lambda c: cmap.get(
            str(c).lower(),
            float(c) / 100
            if str(c).replace(".", "").isdigit()
            else np.nan
        )
    )

    return cur.reset_index(drop=True)


def run_isolation_forest(
    cur,
    contamination=0.1,
    seed=0
):

    cur = cur.copy()

    if cur.empty:

        cur["anomaly_score"] = pd.Series(dtype=float)
        cur["is_anomaly"] = pd.Series(dtype=bool)

        return cur

    X = cur[FEATURES].astype(float)

    X = X.loc[:, X.notna().any()]

    if X.shape[1] == 0 or len(X) < 2:

        cur["anomaly_score"] = 0.0
        cur["is_anomaly"] = False

        return cur

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=seed
        )
    )

    model.fit(X)

    raw = -model.score_samples(X)

    cur["anomaly_score"] = (
        (raw - raw.min())
        / (raw.max() - raw.min() + 1e-9)
    )

    cur["is_anomaly"] = (
        model.predict(X) == -1
    )

    return cur


def score_risk(r):

    comp = {}
    reasons = []
    missing = []
    explanation = []

    # 1. AI anomaly
    comp["ai_anomaly"] = float(r.anomaly_score)

    if r.anomaly_score > 0.6:

        reasons.append(
            "Isolation Forest detected an unusual pattern"
        )

        explanation.append(
            "Thermal pattern is different from other detected hotspots."
        )

    else:

        explanation.append(
            "No strong AI anomaly detected."
        )

    # 2. Historical FRP comparison
    if pd.isna(r.deviation):

        comp["frp_deviation"] = None

        missing.append(
            "Insufficient historical data for baseline comparison"
        )

    else:

        comp["frp_deviation"] = float(
            np.clip(r.deviation / 4, 0, 1)
        )

        explanation.append(
            f"Current FRP: {r.frp:.2f} MW. "
            f"Historical average: {r.hist_mean:.2f} MW."
        )

        if r.deviation > 1:

            reasons.append(
                "FRP is above its historical baseline"
            )

    # 3. Persistence
    comp["persistence"] = float(r.persistence)

    if r.persistence > 0.5:

        reasons.append(
            "Repeated hotspot detections observed"
        )

    # 4. Industrial proximity
    if pd.isna(r.industrial_km):

        comp["industrial"] = None

        missing.append(
            "Industrial proximity unavailable"
        )

    else:

        comp["industrial"] = float(
            np.clip(
                1 - r.industrial_km / 10,
                0,
                1
            )
        )

        explanation.append(
            f"Nearest industrial site distance: "
            f"{r.industrial_km:.2f} km."
        )

        if r.industrial_km < 3:

            reasons.append(
                f"Industrial site {r.industrial_km:.2f} km away"
            )

    # 5. FRP level
    comp["frp_level"] = float(
        np.clip(r.frp / 100, 0, 1)
    )

    # 6. Confidence
    comp["confidence"] = (
        None
        if pd.isna(r.conf)
        else float(r.conf)
    )

    if comp["confidence"] is None:

        missing.append(
            "Confidence unavailable"
        )

    missing.extend([
        "Land cover not integrated",
        "Weather not integrated"
    ])

    # Weighted risk calculation
    use = {
        k: v
        for k, v in comp.items()
        if v is not None
    }

    score = round(
        100 * sum(
            WEIGHTS[k] * v
            for k, v in use.items()
        ) / sum(
            WEIGHTS[k]
            for k in use
        ),
        1
    )

    level = category(score)

    # Investigation recommendation
    if level == "HIGH":

        recommendation = (
            "Prioritize investigation and verify "
            "with ground observations."
        )

    elif level == "MEDIUM":

        recommendation = (
            "Monitor this location and collect "
            "additional evidence."
        )

    else:

        recommendation = (
            "Continue routine satellite monitoring."
        )

    return pd.Series({

        "risk_score": score,

        "risk_category": level,

        "reasons": (
            reasons
            if reasons
            else ["No strong anomaly indicators"]
        ),

        "missing": missing,

        "event_hint": "Unclassified thermal anomaly",

        "ai_explanation": explanation,

        "recommendation": recommendation

    })


def analyse(df, sites=None):

    if df.empty:
        return pd.DataFrame()

    cur = build_baseline(df, sites)

    if cur.empty:
        return pd.DataFrame()

    cur = run_isolation_forest(cur)

    out = pd.concat(
        [
            cur,
            cur.apply(score_risk, axis=1)
        ],
        axis=1
    )

    out["acq_date"] = (
        out.acq_date.dt.strftime("%Y-%m-%d")
    )

    return out
