import io
import logging
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
from flask import Flask, jsonify, render_template, request, send_file

MODEL_PATH = Path(__file__).with_name("model.joblib")
if not MODEL_PATH.exists():
    raise SystemExit("model.joblib not found. Run: python train.py")
B = joblib.load(MODEL_PATH)  # only load model files you created yourself
B["model"]["model"].n_jobs = 1

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
logging.basicConfig(level=logging.INFO)

LABELS = {
    "longitude": "Longitude", "latitude": "Latitude",
    "housing_median_age": "Median house age (years)",
    "total_rooms": "Total rooms in block", "total_bedrooms": "Total bedrooms in block",
    "population": "Block population", "households": "Households in block",
    "median_income": "Median income (×$10,000)",
}

def parse(data):
    """Validate one record. Returns (frame, warnings); raises ValueError."""
    row, warnings = {}, []
    for col in B["numeric"]:
        try:
            value = float(data.get(col, ""))
        except (TypeError, ValueError):
            raise ValueError(f"{LABELS.get(col, col)}: enter a number.")
        if not math.isfinite(value) or (col != "longitude" and value < 0):
            raise ValueError(f"{LABELS.get(col, col)}: enter a valid value.")
        s = B["stats"][col]
        if not s["min"] <= value <= s["max"]:
            warnings.append(f"{LABELS.get(col, col)} is outside the training range "
                            f"({s['min']:g} to {s['max']:g}), so the estimate is less reliable.")
        row[col] = value
    if data.get("ocean_proximity") not in B["categories"]:
        raise ValueError("Choose a listed ocean proximity.")
    row["ocean_proximity"] = data["ocean_proximity"]
    return pd.DataFrame([row])[B["features"]], warnings

def estimate(frame):
    model = B["model"]
    X = model["prep"].transform(frame)
    trees = [t.predict(X)[0] for t in model["model"].estimators_]
    low, high = np.percentile(trees, [10, 90])
    return {"price": float(np.mean(trees)), "low": float(low), "high": float(high)}

def chart(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10))
    return fig.to_html(full_html=False, include_plotlyjs="cdn",
                       config={"responsive": True, "displaylogo": False})

@app.route("/", methods=["GET", "POST"])
def predict():
    values = {c: B["stats"][c]["median"] for c in B["numeric"]}
    values["ocean_proximity"] = B["categories"][0]
    result, error, warnings = None, None, []
    if request.method == "POST":
        values.update(request.form)
        try:
            frame, warnings = parse(request.form)
            result = estimate(frame)
        except ValueError as exc:
            error = str(exc)
    return render_template("index.html", values=values, labels=LABELS, result=result,
                           error=error, warnings=warnings, categories=B["categories"],
                           numeric=B["numeric"]), 400 if error else 200

@app.route("/insights")
def insights():
    imp = pd.Series(B["importance"]).sort_values()
    test = B["test"].sample(min(1500, len(B["test"])), random_state=1)
    charts = {
        "Where prices are high": chart(px.scatter(
            B["map"], x="longitude", y="latitude", color="median_house_value",
            opacity=0.6, color_continuous_scale="Viridis")),
        "What drives the estimate": chart(px.bar(x=imp.values, y=imp.index, orientation="h",
                                                 labels={"x": "Importance", "y": ""})),
        "Actual and predicted prices (test set)": chart(px.scatter(
            test, x="actual", y="predicted", opacity=0.45)),
        "Model comparison (5-fold CV error, lower is better)": chart(px.bar(
            x=list(B["cv"]), y=list(B["cv"].values()), labels={"x": "", "y": "RMSE ($)"})),
    }
    return render_template("insights.html", m=B["metrics"], charts=charts)

@app.route("/batch", methods=["GET", "POST"])
def batch():
    error = None
    if request.method == "POST":
        try:
            file = request.files.get("file")
            if not file or not file.filename.lower().endswith(".csv"):
                raise ValueError("Choose a .csv file.")
            df = pd.read_csv(file)
            missing = [c for c in B["features"] if c not in df.columns]
            if missing:
                raise ValueError("Missing columns: " + ", ".join(missing))
            if df.empty:
                raise ValueError("The file has no rows.")
            X = df[B["features"]].copy()
            X[B["numeric"]] = (X[B["numeric"]].apply(pd.to_numeric, errors="coerce")
                               .replace([np.inf, -np.inf], np.nan))
            df["predicted_house_value"] = B["model"].predict(X).round(0)
            out = io.BytesIO(df.to_csv(index=False).encode())
            return send_file(out, mimetype="text/csv", as_attachment=True,
                             download_name="predictions.csv")
        except (ValueError, UnicodeDecodeError) as exc:
            error = str(exc)
    return render_template("batch.html", error=error,
                           columns=B["features"]), 400 if error else 200

@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object."), 400
    try:
        frame, warnings = parse(data)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(**estimate(frame), warnings=warnings)

@app.errorhandler(413)
def too_large(_):
    return render_template("batch.html", error="File is larger than 5 MB.",
                           columns=B["features"]), 413

@app.after_request
def secure(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response

if __name__ == "__main__":
    from waitress import serve
    print("Open http://127.0.0.1:8000")
    serve(app, host="127.0.0.1", port=8000)
