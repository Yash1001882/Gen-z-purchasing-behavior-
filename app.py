"""
Gen Z Social Commerce — Purchase Impact Analyser
"""
import os
import sys
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
SEARCH_DIRS = [BASE / "outputs", BASE / "models", BASE / "data", BASE]

app = Flask(__name__)


# ─────────────────────────────────────────────────────────────
# File discovery — finds artefacts wherever they live
# ─────────────────────────────────────────────────────────────
def find(filename):
    for d in SEARCH_DIRS:
        p = d / filename
        if p.exists():
            return p
    return None


def read_csv(filename, **kw):
    p = find(filename)
    if p is None:
        return pd.DataFrame()
    try:
        return pd.read_csv(p, **kw)
    except Exception as e:
        print(f"  ! could not read {filename}: {e}")
        return pd.DataFrame()


def read_json(filename):
    p = find(filename)
    if p is None:
        return {}
    try:
        with open(p) as f:
            return json.load(f)
    except Exception as e:
        print(f"  ! could not read {filename}: {e}")
        return {}


def load_artefacts():
    a = {"ok": True, "errors": [], "found": []}

    for key, fname in [("model", "best_model.joblib"),
                       ("seg_scaler", "segment_scaler.joblib"),
                       ("kmeans", "kmeans.joblib")]:
        p = find(fname)
        if p is None:
            a["ok"] = False
            a["errors"].append(f"missing {fname}")
            continue
        try:
            a[key] = joblib.load(p)
            a["found"].append(fname)
        except Exception as e:
            a["ok"] = False
            a["errors"].append(f"{fname}: {e}")

    a["cols"] = read_json("feature_columns.json")
    a["metrics"] = read_json("metrics.json")
    if not a["cols"]:
        a["ok"] = False
        a["errors"].append("missing feature_columns.json")
    if not a["metrics"]:
        a["errors"].append("missing metrics.json (page will still render)")

    a["odds"] = read_csv("odds_ratios_composite.csv")
    a["lr"] = read_csv("nested_lr_tests.csv")
    a["cmp2"] = read_csv("model_comparison_d2.csv")
    a["cmp1"] = read_csv("model_comparison_d1.csv")
    a["perm"] = read_csv("permutation_importance.csv")
    a["shap"] = read_csv("shap_importance.csv")
    a["ablation"] = read_csv("feature_set_ablation.csv")
    a["reliability"] = read_csv("reliability_table.csv")
    a["seg"] = read_csv("segment_profiles.csv", index_col=0)
    return a


print("Loading artefacts…")
for d in SEARCH_DIRS:
    if d.exists():
        print(f"  searching {d}")
ART = load_artefacts()
print(f"  loaded models: {', '.join(ART['found']) or 'none'}")
if ART["errors"]:
    print("  warnings:", *ART["errors"], sep="\n    ")

FEATS = ART["cols"].get("model_features", [])
SEGF = ART["cols"].get("segment_features", [])
THRESH = float(ART["cols"].get("threshold", 0.5))
MET = ART["metrics"]


# ─────────────────────────────────────────────────────────────
# Questionnaire schema — mirrors the survey instrument
# ─────────────────────────────────────────────────────────────
ORD3 = [[1, "Low / none"], [2, "Moderate"], [3, "High"]]
YN = [[0, "No"], [1, "Yes"]]

GROUPS = [
    {"id": "cred", "title": "Influencer credibility", "accent": "cred", "icon": "badge",
     "blurb": "Expert endorsement and influencer recommendation.",
     "fields": [
         ["Ad_ndorsers_specialized", "Endorser is a specialist in the product area", ORD3],
         ["SM_Influencers_Recommendations", "Recommendation from an influencer you follow", ORD3]]},

    {"id": "pop", "title": "Popularity and exposure", "accent": "pop", "icon": "megaphone",
     "blurb": "Reach, repetition and campaign scale.",
     "fields": [
         ["Ad_Endorsers_Not_Specialized", "Endorser is famous but not a specialist", ORD3],
         ["Repeated_Exposure", "Seeing the same advertisement repeatedly", ORD3],
         ["SM_Marketing_Campaigns", "Large social media marketing campaigns", ORD3]]},

    {"id": "trust", "title": "Consumer trust", "accent": "trust", "icon": "shield",
     "blurb": "Peer recommendation, and the risks that hold you back.",
     "fields": [
         ["SM_Users_Recommendations", "Recommendations from other shoppers", ORD3],
         ["Lack_Reviews", "Concern: not enough reviews", ORD3],
         ["Unavailability_COD", "Concern: no cash on delivery", ORD3],
         ["Hard_Return_Service", "Concern: returns are difficult", ORD3],
         ["Shipping_Cost", "Concern: shipping cost", ORD3],
         ["Delivery_Time", "Concern: delivery time", ORD3]]},

    {"id": "eng", "title": "Engagement behaviour", "accent": "engage", "icon": "pulse",
     "blurb": "What you do when an advertisement appears in your feed.",
     "fields": [
         ["Take_Glance", "Glance at it", YN],
         ["Check_Ad", "Check what it is", YN],
         ["Look_For_More_Info", "Search for more information", YN],
         ["Post_Comments", "Post a comment", YN],
         ["Share_ad", "Share it", YN],
         ["Ignore_ad", "Ignore it", YN]]},

    {"id": "content", "title": "Advertisement content", "accent": "content", "icon": "layers",
     "blurb": "Which parts of an advertisement carry weight.",
     "fields": [
         ["Product_Features", "Product features are explained", ORD3],
         ["Using_product_Results", "Results of using the product are shown", ORD3],
         ["Compared_with_Alternatives", "Compared against alternatives", ORD3],
         ["Product_Price", "Price is stated clearly", ORD3],
         ["Offers_Phrases", "Offer and discount phrasing", ORD3],
         ["Scarcity_phrases", "Scarcity phrasing, such as limited stock", ORD3],
         ["English", "Advertisement in English", ORD3],
         ["Standard_Arabic", "Advertisement in Standard Arabic", ORD3],
         ["Local_Dialect", "Advertisement in local dialect", ORD3]]},

    {"id": "you", "title": "About you", "accent": "neutral", "icon": "person",
     "blurb": "Background details used as model controls.",
     "fields": [
         ["Gender", "Gender", [[1, "Male"], [2, "Female"]]],
         ["Education", "Education", [[1, "School"], [2, "Diploma"],
                                     [3, "Bachelor"], [4, "Postgraduate"]]],
         ["Marital_status", "Marital status", [[1, "Single"], [2, "Married"]]],
         ["Number_of_children", "Children", [[1, "None"], [2, "One"],
                                             [3, "Two"], [4, "Three or more"]]],
         ["Monthly_Income", "Income band", [[i, f"Band {i}"] for i in range(1, 7)]],
         ["Location", "Region", [[1, "Central"], [2, "Eastern"], [3, "Western"],
                                 [4, "Northern"], [5, "Southern"]]],
         ["Daily_H_Using_Phone", "Hours on phone daily", [[1, "Under 2"], [2, "2 to 4"],
                                                          [3, "5 to 7"], [4, "Over 7"]]],
         ["Monthly_Online_Shopping", "How often you shop online",
          [[1, "Never"], [2, "Rarely"], [3, "Sometimes"], [4, "Often"], [5, "Always"]]]]},
]

DEFAULTS = {f[0]: (f[2][0][0] if len(f[2]) == 2 else f[2][len(f[2]) // 2][0])
            for g in GROUPS for f in g["fields"]}

BARRIERS = ["Lack_Reviews", "Unavailability_COD", "Hard_Return_Service",
            "Shipping_Cost", "Delivery_Time"]


# ─────────────────────────────────────────────────────────────
# Construct derivation and prediction
# ─────────────────────────────────────────────────────────────
def derive(r):
    active = r["Post_Comments"] + r["Share_ad"] + r["Look_For_More_Info"]
    passive = r["Take_Glance"] + r["Check_Ad"]
    return {
        "engagement_index": active + passive + (1 - r["Ignore_ad"]),
        "engagement_active": active,
        "engagement_passive": passive,
        "credibility": float(np.mean([r["Ad_ndorsers_specialized"],
                                      r["SM_Influencers_Recommendations"]])),
        "popularity": float(np.mean([r["Ad_Endorsers_Not_Specialized"],
                                     r["Repeated_Exposure"],
                                     r["SM_Marketing_Campaigns"]])),
        "risk_perception": float(np.mean([r[b] for b in BARRIERS])),
        "platform_assurance": 4 - float(np.mean([r[b] for b in BARRIERS])),
        "trust_ewom": r["SM_Users_Recommendations"],
        "content_appeal": float(np.mean([r["Product_Features"], r["Using_product_Results"],
                                         r["Compared_with_Alternatives"], r["Product_Price"]])),
        "persuasive_language": float(np.mean([r["Offers_Phrases"], r["Scarcity_phrases"]])),
        "language_fit": float(np.mean([r["English"], r["Standard_Arabic"], r["Local_Dialect"]])),
        "platform_count": 3,
    }


def run_prediction(raw):
    if "model" not in ART:
        raise RuntimeError(
            "Model file not found. Place best_model.joblib inside the outputs folder.")

    row = {k: float(v) for k, v in raw.items()}
    d = derive(row)
    d["consumer_trust"] = (d["platform_assurance"] + d["trust_ewom"]) / 2
    full = {**row, **d}

    missing = [c for c in FEATS if c not in full]
    if missing:
        raise RuntimeError(f"Model expects features not produced by the form: {missing[:5]}")

    X = pd.DataFrame([[float(full[c]) for c in FEATS]], columns=FEATS)
    prob = float(ART["model"].predict_proba(X)[0, 1])

    seg_id, seg_name = None, None
    if SEGF and "kmeans" in ART and "seg_scaler" in ART:
        try:
            S = pd.DataFrame([[float(full.get(c, 0.0)) for c in SEGF]], columns=SEGF)
            seg_id = int(ART["kmeans"].predict(ART["seg_scaler"].transform(S))[0])
            if not ART["seg"].empty and "Persona" in ART["seg"].columns:
                seg_name = str(ART["seg"].loc[seg_id, "Persona"])
            else:
                seg_name = f"Segment {seg_id}"
        except Exception as e:
            print(f"  segment assignment skipped: {e}")

    cred, pop = d["credibility"], d["popularity"]
    return {
        "probability": round(prob * 100, 1),
        "label": int(prob >= THRESH),
        "verdict": "Likely to respond positively" if prob >= THRESH
                   else "Unlikely to respond positively",
        "threshold": round(THRESH * 100, 1),
        "segment_id": seg_id,
        "segment_name": seg_name,
        "credibility_gap": round(cred - pop, 2),
        "radar": {
            "labels": ["Credibility", "Popularity", "Trust", "Engagement", "Content"],
            "values": [round(cred, 2), round(pop, 2), round(d["consumer_trust"], 2),
                       round(d["engagement_index"] / 2, 2), round(d["content_appeal"], 2)],
        },
    }


# ─────────────────────────────────────────────────────────────
# Page payload
# ─────────────────────────────────────────────────────────────
def rows(df, n=None, sort=None, asc=False):
    if df is None or df.empty:
        return []
    d = df.sort_values(sort, ascending=asc) if sort and sort in df.columns else df
    d = d.head(n) if n else d
    return json.loads(d.round(5).to_json(orient="records"))


def headline():
    odds, out = ART["odds"], {}
    keys = [("cred", "Influencer Credibility"), ("pop", "Popularity / Exposure"),
            ("trust", "Consumer Trust"), ("engage", "Engagement Intensity")]
    for key, var in keys:
        out[key] = None
        if odds.empty or "Variable" not in odds.columns:
            continue
        r = odds[odds["Variable"] == var]
        if len(r):
            out[key] = {"or": round(float(r["OR"].values[0]), 3),
                        "p": float(r["p"].values[0]),
                        "lo": round(float(r["CI_low"].values[0]), 3),
                        "hi": round(float(r["CI_high"].values[0]), 3)}
    return out


def segments_payload():
    seg, out = ART["seg"], []
    if seg.empty:
        return out
    for i, r in seg.iterrows():
        try:
            out.append({
                "id": int(i),
                "persona": str(r.get("Persona", f"Segment {i}")),
                "n": int(r.get("n", 0)),
                "positive": round(float(r.get("dm_positive", 0)) * 100, 1),
                "credibility": round(float(r.get("credibility", 0)), 2),
                "popularity": round(float(r.get("popularity", 0)), 2),
                "engagement": round(float(r.get("engagement_index", 0)), 2),
                "trust": round(float(r.get("trust_ewom", 0)), 2),
                "content": round(float(r.get("content_appeal", 0)), 2),
            })
        except Exception:
            continue
    return out


def payload():
    shap_df = ART["shap"]
    if not shap_df.empty and "MeanAbsSHAP" in shap_df.columns:
        shap_rows = rows(shap_df.nlargest(12, "MeanAbsSHAP"))
    else:
        shap_rows = []
    return {
        "head": headline(),
        "odds": rows(ART["odds"]),
        "lr": rows(ART["lr"]),
        "cmp2": rows(ART["cmp2"], sort="ROC_AUC"),
        "cmp1": rows(ART["cmp1"], sort="ROC_AUC"),
        "perm": rows(ART["perm"], 12, sort="Importance"),
        "shap": shap_rows,
        "ablation": rows(ART["ablation"]),
        "reliability": rows(ART["reliability"]),
        "segments": segments_payload(),
        "metrics": MET,
        "groups": GROUPS,
        "defaults": DEFAULTS,
        "ok": ART["ok"],
        "errors": ART["errors"],
    }


# ─────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", D=payload())


@app.route("/api/predict", methods=["POST"])
def api_predict():
    body = request.get_json(silent=True) or {}
    raw = {k: body.get(k, v) for k, v in DEFAULTS.items()}
    try:
        return jsonify(run_prediction(raw))
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/health")
def health():
    return jsonify({
        "ok": ART["ok"],
        "errors": ART["errors"],
        "models_loaded": ART["found"],
        "n_model_features": len(FEATS),
        "n_segment_features": len(SEGF),
        "threshold": THRESH,
        "best_model": MET.get("best_model"),
        "tables": {k: (0 if ART[k].empty else len(ART[k]))
                   for k in ["odds", "lr", "cmp1", "cmp2", "perm", "shap", "seg"]},
    })


@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Not found", "routes": ["/", "/api/predict", "/api/health"]}), 404


if __name__ == "__main__":
    print("\n" + "─" * 58)
    print("  Gen Z Social Commerce — Purchase Impact Analyser")
    print("─" * 58)
    print(f"  Best model      : {MET.get('best_model', 'not loaded')}")
    print(f"  Model features  : {len(FEATS)}")
    print(f"  Threshold       : {THRESH}")
    print(f"  Segments        : k = {MET.get('segments', {}).get('k', '—')}")
    print(f"  Status          : {'ready' if ART['ok'] else 'DEGRADED — see warnings above'}")
    print("─" * 58)
    if not ART["ok"]:
        print("  The page will still load; the analyser will show an error banner.")
        print("  Check /api/health for details.\n")
    app.run(debug=True, port=5000, use_reloader=False)