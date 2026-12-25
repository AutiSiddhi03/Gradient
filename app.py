import pickle
import pandas as pd
from flask import Flask, jsonify, render_template, request
from pathlib import Path

app = Flask(__name__)
with open(Path(__file__).parent / "Gradient.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    try:
        row = {c: float(data[c]) for c in model.feature_names_in_}
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Fill in every field with a number."), 400
    p = float(model.predict_proba(pd.DataFrame([row]))[0][1])
    return jsonify(label=int(p >= 0.5), probability=p)

if __name__ == "__main__":
    app.run(debug=True)