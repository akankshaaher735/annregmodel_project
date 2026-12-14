"""
Car Price Predictor - Flask web app for a trained Keras ANN regression model.

Model file : annregmodel.pkl  (pickled Keras 3 Sequential: 7 -> 6 (ReLU) -> 5 (ReLU) -> 1 (linear))
Input order: Make, Model, Year, Engine Size, Mileage, Fuel Type, Transmission
Output     : estimated price, shown as a whole number in rupees

The pickle is NOT unpickled (no code execution). The embedded .keras archive is extracted
and its trained weights are read directly, then the exact same network is evaluated with
NumPy. This keeps deployment light (no TensorFlow needed) and independent of Keras versions.
"""

import io
import json
import math
import os
import pickletools
import re
import threading
import zipfile

import h5py
import numpy as np
from flask import Flask, Response, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "annregmodel.pkl"))

# --------------------------------------------------------------------------
# Feature configuration (exact training order)
# --------------------------------------------------------------------------
FEATURES = ["Make", "Model", "Year", "Engine Size", "Mileage", "Fuel Type", "Transmission"]

# Label encodings. Values marked CONF. were read from your df.head() screenshots;
# the rest follow the same alphabetical LabelEncoder order. Verify yours with:
#   dict(zip(le.classes_, le.transform(le.classes_)))
MAKE_MAP = {"Audi": 0, "BMW": 1, "Ford": 2, "Honda": 3, "Tesla": 4, "Toyota": 5}
#            inferred  CONF.  CONF.  CONF.   inferred  inferred
MODEL_MAP = {"Model A": 0, "Model B": 1, "Model C": 2}
#             inferred      CONF.        CONF.
FUEL_MAP = {"Diesel": 0, "Electric": 1, "Petrol": 2}
#            inferred    CONF.        CONF.
TRANSMISSION_MAP = {"Automatic": 0, "Manual": 1}  # both CONF.

# Input limits
YEAR_RANGE = (1980, 2030)
ENGINE_RANGE = (0.5, 10.0)
MILEAGE_RANGE = (0, 1_000_000)

app = Flask(__name__)


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------
def _activation(name):
    table = {
        "relu": lambda x: np.maximum(x, 0.0),
        "linear": lambda x: x,
        "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
        "tanh": np.tanh,
    }
    if name not in table:
        raise ValueError(f"Unsupported activation '{name}' in model.")
    return table[name]


def _layer_sort_key(name):
    match = re.fullmatch(r"dense(?:_(\d+))?", name)
    return int(match.group(1)) if match and match.group(1) else 0


class AnnModel:
    """Exact forward pass of the trained Keras Sequential Dense network."""

    def __init__(self, layers, input_dim):
        self.layers = layers  # list of (W, b, activation_fn)
        self.input_dim = input_dim

    @classmethod
    def from_pickle(cls, path):
        with open(path, "rb") as fh:
            raw = fh.read()

        archive = None
        for opcode, arg, _ in pickletools.genops(raw):
            if opcode.name in ("BINBYTES", "SHORT_BINBYTES", "BINBYTES8") and arg[:2] == b"PK":
                archive = arg
                break
        if archive is None:
            raise ValueError("No Keras model archive was found inside the pickle file.")

        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            config = json.loads(zf.read("config.json"))
            weights_blob = zf.read("model.weights.h5")

        dense_cfgs = [
            layer["config"]
            for layer in config["config"]["layers"]
            if layer.get("class_name") == "Dense"
        ]
        if not dense_cfgs:
            raise ValueError("The model has no Dense layers.")

        layers = []
        with h5py.File(io.BytesIO(weights_blob), "r") as hf:
            names = sorted(hf["layers"].keys(), key=_layer_sort_key)
            names = [n for n in names if "vars" in hf["layers"][n]]
            if len(names) != len(dense_cfgs):
                raise ValueError("Weight layers do not match the model configuration.")
            for name, cfg in zip(names, dense_cfgs):
                group = hf["layers"][name]["vars"]
                kernel = np.asarray(group["0"][()], dtype=np.float32)
                bias = np.asarray(group["1"][()], dtype=np.float32)
                if kernel.shape[1] != cfg["units"]:
                    raise ValueError("Layer sizes do not match the model configuration.")
                layers.append((kernel, bias, _activation(cfg["activation"])))

        input_dim = layers[0][0].shape[0]
        if input_dim != len(FEATURES):
            raise ValueError(
                f"Model expects {input_dim} inputs but the app defines {len(FEATURES)} features."
            )
        return cls(layers, input_dim)

    def predict(self, x):
        out = np.asarray(x, dtype=np.float32).reshape(-1, self.input_dim)
        for kernel, bias, act in self.layers:
            out = act(out @ kernel + bias)
        return out


_model = None
_model_error = None
_lock = threading.Lock()


def load_model():
    global _model, _model_error
    if _model is not None:
        return _model
    with _lock:
        if _model is not None:
            return _model
        if not os.path.isfile(MODEL_PATH):
            _model_error = (
                "Model file 'annregmodel.pkl' was not found. Place it in the same folder "
                "as app.py and redeploy."
            )
            return None
        try:
            _model = AnnModel.from_pickle(MODEL_PATH)
            _model_error = None
        except Exception as exc:  # noqa: BLE001
            _model = None
            _model_error = f"Model file could not be loaded: {exc}"
    return _model


load_model()


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------
def parse_number(data, key, label, low, high, integer=False):
    raw = data.get(key)
    if raw is None or str(raw).strip() == "":
        raise ValueError(f"{label} is required.")
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a valid number.")
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"{label} must be a valid number.")
    if integer and value != int(value):
        raise ValueError(f"{label} must be a whole number.")
    if value < low or value > high:
        raise ValueError(f"{label} must be between {low:,.10g} and {high:,.10g}.")
    return int(value) if integer else value


def parse_choice(data, key, label, mapping):
    raw = str(data.get(key, "")).strip()
    if raw == "":
        raise ValueError(f"{label} is required.")
    if raw not in mapping:
        raise ValueError(f"Please choose a valid option for {label}.")
    return mapping[raw]


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def index():
    options = {
        "make": list(MAKE_MAP),
        "model": list(MODEL_MAP),
        "fuel": list(FUEL_MAP),
        "transmission": list(TRANSMISSION_MAP),
        "year": list(YEAR_RANGE),
        "engine": list(ENGINE_RANGE),
        "mileage": list(MILEAGE_RANGE),
    }
    html = PAGE.replace("__OPTIONS_JSON__", json.dumps(options))
    return Response(html, mimetype="text/html")


@app.route("/health")
def health():
    ok = load_model() is not None
    return jsonify(status="ok" if ok else "model_missing", detail=_model_error), (200 if ok else 503)


@app.route("/predict", methods=["POST"])
def predict():
    model = load_model()
    if model is None:
        return jsonify(success=False, error=_model_error or "Model is not available."), 503

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(success=False, error="Invalid request. Please submit the form again."), 400

    try:
        row = [
            parse_choice(data, "make", "Make", MAKE_MAP),
            parse_choice(data, "model", "Model", MODEL_MAP),
            parse_number(data, "year", "Year", *YEAR_RANGE, integer=True),
            parse_number(data, "engine", "Engine size", *ENGINE_RANGE),
            parse_number(data, "mileage", "Mileage", *MILEAGE_RANGE, integer=True),
            parse_choice(data, "fuel", "Fuel type", FUEL_MAP),
            parse_choice(data, "transmission", "Transmission", TRANSMISSION_MAP),
        ]
    except ValueError as exc:
        return jsonify(success=False, error=str(exc)), 400

    try:
        value = float(model.predict([row])[0][0])
        if math.isnan(value) or math.isinf(value):
            raise ValueError("The model returned an invalid value.")
        price = max(0, int(round(value)))
    except Exception as exc:  # noqa: BLE001
        return jsonify(success=False, error=f"Prediction failed: {exc}"), 500

    return jsonify(success=True, price=price)


# --------------------------------------------------------------------------
# Frontend (HTML + CSS + JS embedded)
# --------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Car Price Predictor | ANN Powered Valuation</title>
<meta name="description" content="Estimate a car's selling price in rupees with a trained Artificial Neural Network.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Rajdhani:wght@500;600;700&display=swap" rel="stylesheet">
<script>
(function () {
  try {
    var t = localStorage.getItem("cpp-theme");
    if (t !== "light" && t !== "dark") {
      t = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    }
    document.documentElement.setAttribute("data-theme", t);
  } catch (e) {}
})();
</script>
<style>
:root {
  --primary: #0B132B;
  --secondary: #1C2541;
  --blue: #3A86FF;
  --teal: #5BC0BE;
  --bg: #F8FAFC;
  --text: #0B132B;
  --muted: #5b6785;
  --card: rgba(255,255,255,.72);
  --card-border: rgba(11,19,43,.1);
  --input-bg: rgba(255,255,255,.95);
  --shadow: 0 18px 50px rgba(11,19,43,.12);
  --sky: linear-gradient(180deg, #dbeafe 0%, #eef6ff 55%, #F8FAFC 100%);
  --road: #1C2541;
  --bg-grad: radial-gradient(900px 500px at 0% -10%, rgba(58,134,255,.18), transparent 60%),
             radial-gradient(800px 500px at 100% 0%, rgba(91,192,190,.2), transparent 60%),
             linear-gradient(180deg, #F8FAFC, #eef3fa);
  --accent-grad: linear-gradient(135deg, #3A86FF 0%, #5BC0BE 100%);
  --danger: #c62828;
  --success: #1b8a6b;
}
[data-theme="dark"] {
  --text: #e8eefc;
  --muted: #9aa8cc;
  --bg: #070d1f;
  --card: rgba(20,30,64,.66);
  --card-border: rgba(91,192,190,.16);
  --input-bg: rgba(8,14,36,.8);
  --shadow: 0 18px 50px rgba(0,0,0,.55);
  --sky: linear-gradient(180deg, #4BB8FA 0%, #101a3b 60%, #070d1f 100%);
  --road: #0a1124;
  --bg-grad: radial-gradient(900px 500px at 0% -10%, rgba(58,134,255,.22), transparent 60%),
             radial-gradient(800px 500px at 100% 0%, rgba(91,192,190,.14), transparent 60%),
             linear-gradient(180deg, #070d1f, #4BB8FA);
  --danger: #ff8a80;
  --success: #5BC0BE;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html { scroll-behavior: smooth; scroll-padding-top: 80px; }
body {
  font-family: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  color: var(--text); background: var(--bg-grad) fixed; background-color: var(--bg);
  min-height: 100vh; line-height: 1.55; overflow-x: hidden;
  transition: background-color .4s ease, color .4s ease;
}
body, .card, .field input, .field select, .navbar, .btn, .toast, .history-item, .hero-scene, .stat {
  transition: background-color .4s ease, color .4s ease, border-color .4s ease, box-shadow .3s ease, transform .25s ease;
}
.container { width: min(1140px, 92%); margin: 0 auto; }
h1, h2, h3, .brand { font-family: "Rajdhani", "Inter", sans-serif; letter-spacing: .01em; }

/* Navbar */
.navbar { position: sticky; top: 0; z-index: 60; background: var(--card); border-bottom: 1px solid var(--card-border); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); }
.nav-inner { display: flex; align-items: center; justify-content: space-between; padding: 12px 0; gap: 14px; }
.brand { display: flex; align-items: center; gap: 10px; font-size: 1.5rem; font-weight: 700; color: var(--text); text-decoration: none; }
.brand-logo { width: 40px; height: 40px; border-radius: 12px; background: var(--accent-grad); display: grid; place-items: center; color: #fff; box-shadow: 0 8px 18px rgba(58,134,255,.4); }
.nav-right { display: flex; align-items: center; gap: 18px; }
.nav-links { display: flex; gap: 22px; }
.nav-links a { color: var(--muted); text-decoration: none; font-weight: 500; font-size: .95rem; position: relative; }
.nav-links a::after { content: ""; position: absolute; left: 0; bottom: -4px; width: 0; height: 2px; background: var(--accent-grad); transition: width .3s ease; }
.nav-links a:hover { color: var(--blue); }
.nav-links a:hover::after { width: 100%; }
.menu-btn { display: none; background: none; border: 1px solid var(--card-border); border-radius: 10px; width: 40px; height: 40px; color: var(--text); cursor: pointer; place-items: center; }

.theme-toggle { position: relative; width: 62px; height: 32px; border-radius: 999px; border: 1px solid var(--card-border); background: linear-gradient(135deg, #bfdbfe, #e0f2fe); cursor: pointer; padding: 0; flex-shrink: 0; }
[data-theme="dark"] .theme-toggle { background: linear-gradient(135deg, #1C2541, #4BB8FA); }
.theme-toggle .knob { position: absolute; top: 3px; left: 3px; width: 24px; height: 24px; border-radius: 50%; background: #f59e0b; color: #fff; display: grid; place-items: center; transition: transform .35s cubic-bezier(.68,-.3,.27,1.3), background .3s ease; box-shadow: 0 3px 8px rgba(0,0,0,.3); }
[data-theme="dark"] .theme-toggle .knob { transform: translateX(30px); background: #5BC0BE; color: #0B132B; }
.theme-toggle svg { width: 15px; height: 15px; }
.theme-toggle .moon { display: none; }
[data-theme="dark"] .theme-toggle .sun { display: none; }
[data-theme="dark"] .theme-toggle .moon { display: block; }

/* Hero */
.hero { padding: 54px 0 0; text-align: center; }
.badge { display: inline-block; padding: 6px 16px; border-radius: 999px; background: var(--card); border: 1px solid var(--card-border); color: var(--blue); font-weight: 600; font-size: .8rem; letter-spacing: .08em; margin-bottom: 16px; }
.hero h1 { font-size: clamp(2.5rem, 6.5vw, 4.6rem); line-height: 1.04; font-weight: 700; }
.hero h1 span { background: var(--accent-grad); -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero p { max-width: 690px; margin: 14px auto 0; color: var(--muted); font-size: 1.08rem; }
.hero-cta { margin-top: 26px; display: flex; gap: 12px; justify-content: center; flex-wrap: wrap; }

/* Scenes: road + car */
.scene { position: relative; overflow: hidden; }
.hero-scene { margin-top: 34px; height: 190px; background: var(--sky); border-radius: 26px 26px 0 0; border: 1px solid var(--card-border); border-bottom: none; }
.skyline { position: absolute; left: 0; bottom: 56px; width: 200%; height: 90px; opacity: .55; animation: parallax 38s linear infinite; }
.skyline svg { width: 50%; height: 100%; float: left; }
.skyline use { fill: var(--secondary); opacity: .35; }
[data-theme="dark"] .skyline use { fill: #3A86FF; opacity: .22; }
@keyframes parallax { from { transform: translateX(0); } to { transform: translateX(-50%); } }
.road { position: absolute; left: 0; right: 0; bottom: 0; height: 58px; background: var(--road); }
.road::before { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 4px; background: var(--accent-grad); opacity: .85; }
.road-lines { position: absolute; left: 0; right: 0; top: 27px; height: 5px; background-image: repeating-linear-gradient(90deg, #f8fafc 0 38px, transparent 38px 84px); background-size: 84px 5px; animation: lines .7s linear infinite; opacity: .9; }
@keyframes lines { to { background-position-x: -84px; } }
.car { position: absolute; bottom: 20px; width: 230px; left: -260px; animation: drive 9s linear infinite; will-change: left; filter: drop-shadow(0 10px 8px rgba(0,0,0,.35)); }
.car svg { width: 100%; height: auto; display: block; animation: bounce .5s ease-in-out infinite alternate; }
@keyframes drive { from { left: -260px; } to { left: 100%; } }
@keyframes bounce { from { transform: translateY(0); } to { transform: translateY(-2px); } }
.wheel-spin { transform-box: fill-box; transform-origin: center; animation: spin .55s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
.speed-lines { position: absolute; inset: 0; pointer-events: none; }
.speed-lines i { position: absolute; height: 2px; width: 70px; border-radius: 2px; background: linear-gradient(90deg, transparent, rgba(91,192,190,.7)); animation: whoosh 2.2s linear infinite; }
.speed-lines i:nth-child(1) { top: 40px; animation-delay: 0s; }
.speed-lines i:nth-child(2) { top: 72px; animation-delay: .8s; width: 100px; }
.speed-lines i:nth-child(3) { top: 104px; animation-delay: 1.4s; }
@keyframes whoosh { from { left: 110%; opacity: 0; } 15% { opacity: 1; } to { left: -20%; opacity: 0; } }

/* Stats */
.stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-top: -1px; padding: 22px 0 8px; }
.stat { background: var(--card); border: 1px solid var(--card-border); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px); border-radius: 18px; padding: 16px 18px; box-shadow: var(--shadow); text-align: left; }
.stat:hover { transform: translateY(-4px); }
.stat b { display: block; font-family: "Rajdhani", sans-serif; font-size: 1.7rem; line-height: 1.1; color: var(--blue); }
.stat span { color: var(--muted); font-size: .85rem; }

/* Layout */
.section { padding: 34px 0 6px; }
.grid { display: grid; grid-template-columns: 1.2fr .8fr; gap: 26px; align-items: start; }
.card { background: var(--card); border: 1px solid var(--card-border); border-radius: 24px; padding: 30px; backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px); box-shadow: var(--shadow); }
.card h2 { font-size: 1.8rem; font-weight: 700; color: var(--text); line-height: 1.15; }
.card .sub { color: var(--muted); font-size: .93rem; margin: 4px 0 22px; }

/* Form */
.form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
.field { display: flex; flex-direction: column; gap: 6px; }
.field.wide { grid-column: 1 / -1; }
.field label { font-weight: 600; font-size: .87rem; }
.field input[type="number"], .field select {
  width: 100%; padding: 12px 14px; border-radius: 14px; border: 1.5px solid var(--card-border);
  background: var(--input-bg); color: var(--text); font: inherit; font-size: .97rem; outline: none;
}
.field select { appearance: none; -webkit-appearance: none; cursor: pointer; padding-right: 38px;
  background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='14' height='14' viewBox='0 0 24 24' fill='none' stroke='%233A86FF' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'><polyline points='6 9 12 15 18 9'/></svg>");
  background-repeat: no-repeat; background-position: right 14px center; }
.field select option { color: #0B132B; background: #fff; }
.field input:focus, .field select:focus { border-color: var(--blue); box-shadow: 0 0 0 4px rgba(58,134,255,.18); }
.field.invalid input, .field.invalid select { border-color: var(--danger); }
.combo { display: grid; grid-template-columns: 1fr 112px; gap: 12px; align-items: center; }
input[type="range"] { -webkit-appearance: none; appearance: none; width: 100%; height: 8px; border-radius: 99px; background: var(--card-border); outline: none; }
input[type="range"]::-webkit-slider-thumb { -webkit-appearance: none; width: 22px; height: 22px; border-radius: 50%; background: var(--accent-grad); border: 3px solid #fff; box-shadow: 0 3px 10px rgba(58,134,255,.5); cursor: pointer; }
input[type="range"]::-moz-range-thumb { width: 18px; height: 18px; border-radius: 50%; background: #3A86FF; border: 3px solid #fff; cursor: pointer; }
.hint { font-size: .76rem; color: var(--muted); }
.err { font-size: .78rem; color: var(--danger); display: none; }
.field.invalid .err { display: block; }
.actions { display: flex; gap: 12px; margin-top: 24px; flex-wrap: wrap; }
.btn { border: none; cursor: pointer; font: inherit; font-weight: 600; border-radius: 14px; padding: 14px 26px; display: inline-flex; align-items: center; justify-content: center; gap: 10px; text-decoration: none; }
.btn-primary { background: var(--accent-grad); color: #fff; box-shadow: 0 10px 24px rgba(58,134,255,.38); position: relative; overflow: hidden; }
.btn-primary::after { content: ""; position: absolute; top: 0; left: -80%; width: 50%; height: 100%; background: linear-gradient(90deg, transparent, rgba(255,255,255,.4), transparent); transform: skewX(-20deg); transition: left .6s ease; }
.btn-primary:hover:not(:disabled)::after { left: 130%; }
.btn-primary:hover:not(:disabled) { transform: translateY(-2px); box-shadow: 0 14px 30px rgba(58,134,255,.5); }
.btn-primary:disabled { opacity: .75; cursor: wait; }
.btn-ghost { background: transparent; color: var(--text); border: 1.5px solid var(--card-border); }
.btn-ghost:hover { border-color: var(--blue); color: var(--blue); transform: translateY(-2px); }
.btn-lg { padding: 16px 32px; font-size: 1.02rem; }
.form-actions-main { flex: 1; min-width: 190px; }

/* Loader section */
.loader-section { display: none; margin-top: 26px; padding: 0; overflow: hidden; }
.loader-section.show { display: block; animation: pop .45s ease; }
.loader-scene { height: 170px; background: var(--sky); }
.loader-scene .car { width: 210px; animation-duration: 3.2s; bottom: 18px; }
.loader-scene .skyline { animation-duration: 12s; }
.loader-scene .road { height: 52px; }
.loader-scene .road-lines { top: 24px; animation-duration: .35s; }
.loader-scene .wheel-spin { animation-duration: .3s; }
.loader-text { padding: 20px 26px 26px; text-align: center; }
.loader-text h3 { font-size: 1.45rem; min-height: 1.8rem; transition: opacity .3s ease; }
.loader-text p { color: var(--muted); font-size: .9rem; margin-top: 4px; }
.dots { display: flex; gap: 8px; justify-content: center; margin-top: 14px; }
.dots i { width: 9px; height: 9px; border-radius: 50%; background: var(--blue); animation: dot 1.1s ease-in-out infinite; }
.dots i:nth-child(2) { animation-delay: .15s; background: var(--teal); }
.dots i:nth-child(3) { animation-delay: .3s; }
@keyframes dot { 0%, 80%, 100% { transform: scale(.6); opacity: .5; } 40% { transform: scale(1.25); opacity: 1; } }

/* Result */
.result-empty { text-align: center; color: var(--muted); padding: 26px 6px; }
.result-empty .icon { width: 150px; height: auto; margin: 0 auto 14px; display: block; opacity: .9; }
.result-box { display: none; text-align: center; }
.result-box.show { display: block; animation: pop .5s ease; }
@keyframes pop { from { opacity: 0; transform: translateY(14px) scale(.97); } to { opacity: 1; transform: none; } }
.result-car { width: 70px; height: 70px; margin: 0 auto 6px; color: var(--teal); display: block; }
.result-label { font-size: .82rem; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); font-weight: 600; }
.result-value { font-family: "Rajdhani", sans-serif; font-size: clamp(2.6rem, 6vw, 3.6rem); font-weight: 700; line-height: 1.1; margin: 6px 0 4px; background: var(--accent-grad); -webkit-background-clip: text; background-clip: text; color: transparent; word-break: break-word; }
.result-note { color: var(--muted); font-size: .82rem; margin-bottom: 16px; }
.chips { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; margin-bottom: 20px; }
.chip { padding: 6px 12px; border-radius: 999px; background: rgba(58,134,255,.12); color: var(--blue); font-size: .78rem; font-weight: 600; border: 1px solid rgba(58,134,255,.25); }

/* History */
.history-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
.history-list { display: grid; gap: 12px; }
.history-item { display: grid; grid-template-columns: auto 1fr auto; gap: 14px; align-items: center; padding: 14px 18px; border-radius: 16px; background: var(--input-bg); border: 1px solid var(--card-border); animation: pop .4s ease; }
.history-item:hover { transform: translateX(4px); border-color: var(--blue); }
.h-num { width: 36px; height: 36px; border-radius: 10px; background: var(--accent-grad); color: #fff; display: grid; place-items: center; font-weight: 700; font-size: .88rem; }
.h-info { font-size: .84rem; color: var(--muted); }
.h-info b { color: var(--text); display: block; font-size: .95rem; }
.h-val { font-family: "Rajdhani", sans-serif; font-weight: 700; color: var(--blue); font-size: 1.35rem; }
.history-empty { color: var(--muted); text-align: center; padding: 18px; }

/* About */
.about-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-top: 18px; }
.about-item { padding: 18px; border-radius: 18px; background: var(--input-bg); border: 1px solid var(--card-border); }
.about-item:hover { transform: translateY(-3px); border-color: var(--teal); }
.about-item h4 { font-family: "Rajdhani", sans-serif; font-size: 1.15rem; color: var(--blue); margin-bottom: 4px; }
.about-item p { font-size: .87rem; color: var(--muted); }
.arch { display: flex; align-items: center; justify-content: center; gap: 8px; flex-wrap: wrap; margin-top: 20px; }
.arch .node { padding: 10px 16px; border-radius: 14px; background: var(--accent-grad); color: #fff; font-weight: 600; font-size: .85rem; text-align: center; line-height: 1.25; }
.arch .node small { display: block; font-weight: 500; opacity: .85; font-size: .72rem; }
.arch .arrow { color: var(--muted); font-weight: 700; }

/* Toasts */
.toasts { position: fixed; top: 78px; right: 18px; z-index: 100; display: grid; gap: 10px; width: min(360px, calc(100% - 36px)); }
.toast { padding: 14px 16px; border-radius: 16px; background: var(--card); border: 1px solid var(--card-border); border-left: 5px solid var(--success); box-shadow: var(--shadow); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); animation: slide .4s ease; font-size: .9rem; }
.toast.error { border-left-color: var(--danger); }
.toast b { display: block; }
.toast.hide { opacity: 0; transform: translateX(30px); }
@keyframes slide { from { opacity: 0; transform: translateX(40px); } to { opacity: 1; transform: none; } }

footer { margin-top: 44px; border-top: 1px solid var(--card-border); background: var(--card); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px); padding: 30px 0; text-align: center; color: var(--muted); font-size: .88rem; }
footer b { color: var(--text); }
footer p + p { margin-top: 4px; }

@media (max-width: 960px) {
  .grid { grid-template-columns: 1fr; }
  .stats { grid-template-columns: repeat(2, 1fr); }
  .about-grid { grid-template-columns: 1fr; }
}
@media (max-width: 760px) {
  .menu-btn { display: grid; }
  .nav-links { display: none; position: absolute; top: 100%; left: 0; right: 0; flex-direction: column; gap: 0; background: var(--card); border-bottom: 1px solid var(--card-border); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); padding: 8px 4%; }
  .nav-links.open { display: flex; }
  .nav-links a { padding: 12px 0; }
}
@media (max-width: 560px) {
  .form-grid { grid-template-columns: 1fr; }
  .combo { grid-template-columns: 1fr 96px; }
  .card { padding: 22px; border-radius: 20px; }
  .hero { padding-top: 38px; }
  .hero-scene { height: 160px; }
  .car { width: 170px; bottom: 16px; }
  .history-item { grid-template-columns: auto 1fr; }
  .h-val { grid-column: 1 / -1; }
}
@media (prefers-reduced-motion: reduce) {
  .car, .skyline, .road-lines, .speed-lines i, .wheel-spin { animation-duration: 30s !important; }
}
</style>
</head>
<body>

<!-- Reusable car illustration -->
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <defs>
    <linearGradient id="bodyG" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#3A86FF"/><stop offset="1" stop-color="#1C2541"/>
    </linearGradient>
    <linearGradient id="glassG" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#bfe9e8"/><stop offset="1" stop-color="#5BC0BE"/>
    </linearGradient>
    <symbol id="carSym" viewBox="0 0 320 112">
      <!-- BMW-style sedan: long hood, short deck, Hofmeister kink -->
      <path d="M10 82 L10 68 Q10 60 20 58 L54 54 L88 30 Q96 23 108 23 L186 23 Q198 23 206 30 L232 49 L286 54 Q304 57 308 68 L308 82 Z" fill="url(#bodyG)"/>
      <path d="M10 66 L52 62 L90 38 L200 38 L236 58 L300 62 L308 68 L308 74 L10 74 Z" fill="#ffffff" opacity=".07"/>
      <path d="M108 33 L184 33 Q192 33 198 38 L216 50 L100 50 Q102 42 108 33 Z" fill="url(#glassG)" opacity=".93"/>
      <path d="M108 33 Q99 41 98 50" fill="none" stroke="#0B132B" stroke-width="2.4" opacity=".6"/>
      <path d="M150 33 L152 50" stroke="#0B132B" stroke-width="3" opacity=".55"/>
      <path d="M14 76 L304 76" stroke="#0B132B" stroke-width="2.5" opacity=".45"/>
      <path d="M62 60 L286 58" stroke="#cfe4ff" stroke-width="1.6" opacity=".45"/>
      <rect x="164" y="56" width="14" height="3" rx="1.5" fill="#cfe4ff" opacity=".85"/>
      <rect x="116" y="56" width="14" height="3" rx="1.5" fill="#cfe4ff" opacity=".85"/>
      <path d="M284 56 L304 59 L306 64 L288 62 Z" fill="#ffe9a8"/>
      <rect x="301" y="66" width="7" height="8" rx="2" fill="#0B132B" opacity=".75"/>
      <rect x="9" y="60" width="9" height="7" rx="2" fill="#ff4d4d"/>
      <path d="M12 58 L24 56" stroke="#0B132B" stroke-width="3" stroke-linecap="round" opacity=".5"/>
      <g transform="translate(274 66)">
        <circle r="6.2" fill="#0B132B"/>
        <circle r="5" fill="#ffffff"/>
        <path d="M0 0 L0 -5 A5 5 0 0 1 5 0 Z" fill="#3A86FF"/>
        <path d="M0 0 L0 5 A5 5 0 0 1 -5 0 Z" fill="#3A86FF"/>
      </g>
      <g>
        <circle cx="78" cy="84" r="23" fill="#0B132B"/>
        <g class="wheel-spin"><circle cx="78" cy="84" r="14" fill="#cbd5e1"/><path d="M78 72 V96 M66 84 H90 M69.5 75.5 L86.5 92.5 M86.5 75.5 L69.5 92.5" stroke="#1C2541" stroke-width="3" stroke-linecap="round"/></g>
        <circle cx="78" cy="84" r="4" fill="#3A86FF"/>
      </g>
      <g>
        <circle cx="244" cy="84" r="23" fill="#0B132B"/>
        <g class="wheel-spin"><circle cx="244" cy="84" r="14" fill="#cbd5e1"/><path d="M244 72 V96 M232 84 H256 M235.5 75.5 L252.5 92.5 M252.5 75.5 L235.5 92.5" stroke="#1C2541" stroke-width="3" stroke-linecap="round"/></g>
        <circle cx="244" cy="84" r="4" fill="#3A86FF"/>
      </g>
    </symbol>
    <symbol id="skylineSym" viewBox="0 0 600 90" preserveAspectRatio="none">
      <path d="M0 90 V50 H30 V30 H55 V58 H80 V20 H110 V64 H140 V40 H170 V56 H205 V12 H235 V48 H262 V70 H295 V34 H325 V58 H355 V24 H385 V62 H420 V44 H450 V16 H480 V54 H515 V38 H545 V66 H575 V46 H600 V90 Z"/>
    </symbol>
  </defs>
</svg>

<nav class="navbar">
  <div class="container nav-inner">
    <a class="brand" href="#top">
      <span class="brand-logo">
        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 17H3v-5l2-5a2 2 0 0 1 2-1.5h10A2 2 0 0 1 19 7l2 5v5h-2"/><path d="M3 12h18"/><circle cx="7.5" cy="17" r="2"/><circle cx="16.5" cy="17" r="2"/><path d="M9.5 17h5"/></svg>
      </span>
      Car Price Predictor
    </a>
    <div class="nav-right">
      <div class="nav-links" id="navLinks">
        <a href="#top">Home</a>
        <a href="#predict">Predict</a>
        <a href="#history">History</a>
        <a href="#about">About Model</a>
      </div>
      <button id="themeToggle" class="theme-toggle" type="button" aria-label="Toggle light and dark mode" title="Toggle theme">
        <span class="knob">
          <svg class="sun" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4.5"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>
          <svg class="moon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>
        </span>
      </button>
      <button id="menuBtn" class="menu-btn" type="button" aria-label="Open menu">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="M4 7h16M4 12h16M4 17h16"/></svg>
      </button>
    </div>
  </div>
</nav>

<header class="hero container" id="top">
  <span class="badge">ARTIFICIAL NEURAL NETWORK &middot; REGRESSION</span>
  <h1>Car <span>Price</span> Predictor</h1>
  <p>Enter your car's details and an ANN trained on real vehicle data will estimate its selling price in rupees, instantly.</p>
  <div class="hero-cta">
    <a class="btn btn-primary btn-lg" href="#predict">Predict Now</a>
    <a class="btn btn-ghost btn-lg" href="#about">About the Model</a>
  </div>

  <div class="scene hero-scene" aria-hidden="true">
    <div class="skyline"><svg><use href="#skylineSym"/></svg><svg><use href="#skylineSym"/></svg></div>
    <div class="speed-lines"><i></i><i></i><i></i></div>
    <div class="road"><div class="road-lines"></div></div>
    <div class="car"><svg viewBox="0 0 320 112"><use href="#carSym"/></svg></div>
  </div>

  <div class="stats">
    <div class="stat"><b>7</b><span>Input features</span></div>
    <div class="stat"><b>6 &rarr; 5</b><span>Hidden neurons (ReLU)</span></div>
    <div class="stat"><b>Adam</b><span>Optimizer</span></div>
    <div class="stat"><b>MSE</b><span>Loss function</span></div>
  </div>
</header>

<main class="container">
  <section class="section" id="predict">
    <div class="grid">
      <div class="card">
        <h2>Car Details</h2>
        <p class="sub">Fill in all seven details to estimate the selling price.</p>
        <form id="form" novalidate>
          <div class="form-grid">
            <div class="field" data-field="make">
              <label for="make">Make</label>
              <select id="make" name="make"></select>
              <span class="err"></span>
            </div>
            <div class="field" data-field="model">
              <label for="model">Model</label>
              <select id="model" name="model"></select>
              <span class="err"></span>
            </div>
            <div class="field wide" data-field="year">
              <label for="year">Year of manufacture</label>
              <div class="combo">
                <input id="yearRange" type="range" aria-label="Year slider">
                <input id="year" name="year" type="number" inputmode="numeric" step="1" placeholder="e.g. 2015">
              </div>
              <span class="hint" id="yearHint"></span>
              <span class="err"></span>
            </div>
            <div class="field wide" data-field="engine">
              <label for="engine">Engine size (litres)</label>
              <div class="combo">
                <input id="engineRange" type="range" aria-label="Engine size slider">
                <input id="engine" name="engine" type="number" inputmode="decimal" step="0.1" placeholder="e.g. 2.5">
              </div>
              <span class="hint" id="engineHint"></span>
              <span class="err"></span>
            </div>
            <div class="field wide" data-field="mileage">
              <label for="mileage">Mileage (km driven)</label>
              <div class="combo">
                <input id="mileageRange" type="range" aria-label="Mileage slider">
                <input id="mileage" name="mileage" type="number" inputmode="numeric" step="1" placeholder="e.g. 75000">
              </div>
              <span class="hint" id="mileageHint"></span>
              <span class="err"></span>
            </div>
            <div class="field" data-field="fuel">
              <label for="fuel">Fuel type</label>
              <select id="fuel" name="fuel"></select>
              <span class="err"></span>
            </div>
            <div class="field" data-field="transmission">
              <label for="transmission">Transmission</label>
              <select id="transmission" name="transmission"></select>
              <span class="err"></span>
            </div>
          </div>
          <div class="actions">
            <button id="predictBtn" class="btn btn-primary form-actions-main" type="submit">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14M13 6l6 6-6 6"/></svg>
              <span id="btnText">Predict Price</span>
            </button>
            <button id="resetBtn" class="btn btn-ghost" type="button">Clear Form</button>
          </div>
        </form>
      </div>

      <div class="card" id="resultCard">
        <h2>Estimated Price</h2>
        <p class="sub">Your valuation appears here.</p>
        <div id="resultEmpty" class="result-empty">
          <svg class="icon" viewBox="0 0 320 112"><use href="#carSym"/></svg>
          <div>Fill in the car details and press <b>Predict Price</b>.</div>
        </div>
        <div id="resultBox" class="result-box">
          <svg class="result-car" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M5 17H3v-5l2-5a2 2 0 0 1 2-1.5h10A2 2 0 0 1 19 7l2 5v5h-2"/><path d="M3 12h18"/><circle cx="7.5" cy="17" r="2"/><circle cx="16.5" cy="17" r="2"/><path d="M9.5 17h5"/></svg>
          <div class="result-label">Estimated selling price</div>
          <div id="resultValue" class="result-value">&#8377;0</div>
          <div class="result-note">Estimate from a trained neural network, not an official valuation.</div>
          <div id="resultChips" class="chips"></div>
          <button id="againBtn" class="btn btn-ghost" type="button">Predict Another Car</button>
        </div>
      </div>
    </div>

    <!-- Driving-car loader -->
    <div class="card loader-section" id="loader" role="status" aria-live="polite">
      <div class="scene loader-scene" aria-hidden="true">
        <div class="skyline"><svg><use href="#skylineSym"/></svg><svg><use href="#skylineSym"/></svg></div>
        <div class="speed-lines"><i></i><i></i><i></i></div>
        <div class="road"><div class="road-lines"></div></div>
        <div class="car"><svg viewBox="0 0 320 112"><use href="#carSym"/></svg></div>
      </div>
      <div class="loader-text">
        <h3 id="loaderText">Analyzing car details...</h3>
        <p>The neural network is working on your prediction.</p>
        <div class="dots"><i></i><i></i><i></i></div>
      </div>
    </div>
  </section>

  <section class="section" id="history">
    <div class="card">
      <div class="history-head">
        <div>
          <h2>Prediction History</h2>
          <p class="sub" style="margin-bottom:0">Predictions made during this session.</p>
        </div>
        <button id="clearHistory" class="btn btn-ghost" type="button">Clear History</button>
      </div>
      <div id="historyList" class="history-list"></div>
    </div>
  </section>

  <section class="section" id="about">
    <div class="card">
      <h2>About the Model</h2>
      <p class="sub" style="margin-bottom:0">A feed-forward Artificial Neural Network (Keras Sequential) trained for regression. It is loaded exactly as trained; the app never retrains it.</p>
      <div class="arch">
        <div class="node">Input<small>7 features</small></div><span class="arrow">&rarr;</span>
        <div class="node">Dense 6<small>ReLU</small></div><span class="arrow">&rarr;</span>
        <div class="node">Dense 5<small>ReLU</small></div><span class="arrow">&rarr;</span>
        <div class="node">Output 1<small>Linear</small></div>
      </div>
      <div class="about-grid">
        <div class="about-item"><h4>Input features</h4><p>Make, Model, Year, Engine Size, Mileage, Fuel Type and Transmission, in the same order used during training.</p></div>
        <div class="about-item"><h4>Training setup</h4><p>Adam optimizer with Mean Squared Error loss and Mean Absolute Error tracked as a metric.</p></div>
        <div class="about-item"><h4>Output</h4><p>A single estimated selling price, rounded to a whole number and shown in rupees (&#8377;).</p></div>
      </div>
    </div>
  </section>
</main>

<footer>
  <div class="container">
    <p><b>Car Price Predictor</b> &middot; ANN-based car valuation</p>
    <p>Built with Flask, NumPy and a trained Keras neural network &middot; Deployed on Render</p>
    <p>Predictions are estimates for educational purposes only.</p>
  </div>
</footer>

<div id="toasts" class="toasts" aria-live="polite"></div>

<script>
(function () {
  "use strict";

  var OPT = __OPTIONS_JSON__;
  var $ = function (id) { return document.getElementById(id); };

  var form = $("form"), btn = $("predictBtn"), btnText = $("btnText");
  var loader = $("loader"), loaderText = $("loaderText");
  var resultEmpty = $("resultEmpty"), resultBox = $("resultBox");
  var resultValue = $("resultValue"), resultChips = $("resultChips");
  var historyList = $("historyList"), clearHistoryBtn = $("clearHistory");
  var toasts = $("toasts");

  var history = [];
  try { history = JSON.parse(sessionStorage.getItem("cpp-history") || "[]"); } catch (e) { history = []; }
  if (!Array.isArray(history)) history = [];

  /* ---------- Theme & nav ---------- */
  $("themeToggle").addEventListener("click", function () {
    var root = document.documentElement;
    var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("cpp-theme", next); } catch (e) {}
  });
  $("menuBtn").addEventListener("click", function () { $("navLinks").classList.toggle("open"); });
  $("navLinks").addEventListener("click", function (e) {
    if (e.target.tagName === "A") $("navLinks").classList.remove("open");
  });

  /* ---------- Populate controls from server options ---------- */
  function fillSelect(id, values, placeholder) {
    var sel = $(id);
    var first = document.createElement("option");
    first.value = ""; first.textContent = placeholder;
    sel.appendChild(first);
    values.forEach(function (v) {
      var o = document.createElement("option");
      o.value = v; o.textContent = v;
      sel.appendChild(o);
    });
  }
  fillSelect("make", OPT.make, "Select make");
  fillSelect("model", OPT.model, "Select model");
  fillSelect("fuel", OPT.fuel, "Select fuel type");
  fillSelect("transmission", OPT.transmission, "Select transmission");

  function linkSlider(rangeId, numId, hintId, min, max, step, startValue, hint) {
    var r = $(rangeId), n = $(numId);
    r.min = min; r.max = max; r.step = step; r.value = startValue;
    n.min = min; n.max = max;
    $(hintId).textContent = hint;
    r.addEventListener("input", function () { n.value = r.value; n.dispatchEvent(new Event("input", { bubbles: true })); });
    n.addEventListener("input", function () {
      var v = parseFloat(n.value);
      if (isFinite(v)) r.value = Math.min(max, Math.max(min, v));
    });
  }
  var yearMax = Math.min(OPT.year[1], new Date().getFullYear() + 1);
  linkSlider("yearRange", "year", "yearHint", OPT.year[0], yearMax, 1, 2015, "Whole year, " + OPT.year[0] + " to " + yearMax);
  linkSlider("engineRange", "engine", "engineHint", OPT.engine[0], OPT.engine[1], 0.1, 2.5, "Between " + OPT.engine[0] + " and " + OPT.engine[1] + " litres");
  linkSlider("mileageRange", "mileage", "mileageHint", OPT.mileage[0], 300000, 500, 75000, "Whole kilometres, 0 to " + OPT.mileage[1].toLocaleString("en-IN"));

  /* ---------- Toasts ---------- */
  function toast(title, message, type) {
    var el = document.createElement("div");
    el.className = "toast" + (type === "error" ? " error" : "");
    var b = document.createElement("b"); b.textContent = title;
    var s = document.createElement("span"); s.textContent = message;
    el.appendChild(b); el.appendChild(s);
    toasts.appendChild(el);
    setTimeout(function () {
      el.classList.add("hide");
      setTimeout(function () { if (el.parentNode) el.parentNode.removeChild(el); }, 400);
    }, 4500);
  }

  /* ---------- Validation ---------- */
  function setError(name, msg) {
    var f = form.querySelector('[data-field="' + name + '"]');
    f.classList.add("invalid");
    f.querySelector(".err").textContent = msg;
  }
  function clearErrors() {
    var fs = form.querySelectorAll(".field");
    for (var i = 0; i < fs.length; i++) {
      fs[i].classList.remove("invalid");
      fs[i].querySelector(".err").textContent = "";
    }
  }
  function num(name, label, lo, hi, integer) {
    var raw = form.elements[name].value.trim();
    if (raw === "") { setError(name, label + " is required."); return null; }
    var v = Number(raw);
    if (!isFinite(v)) { setError(name, label + " must be a valid number."); return null; }
    if (integer && Math.floor(v) !== v) { setError(name, label + " must be a whole number."); return null; }
    if (v < lo || v > hi) { setError(name, label + " must be between " + lo + " and " + hi + "."); return null; }
    return v;
  }
  function choice(name, label) {
    var v = form.elements[name].value;
    if (!v) { setError(name, "Please select " + label + "."); return null; }
    return v;
  }
  function validate() {
    clearErrors();
    var d = {
      make: choice("make", "a make"),
      model: choice("model", "a model"),
      year: num("year", "Year", OPT.year[0], yearMax, true),
      engine: num("engine", "Engine size", OPT.engine[0], OPT.engine[1], false),
      mileage: num("mileage", "Mileage", OPT.mileage[0], OPT.mileage[1], true),
      fuel: choice("fuel", "a fuel type"),
      transmission: choice("transmission", "a transmission")
    };
    for (var k in d) { if (d[k] === null) return null; }
    return d;
  }

  /* ---------- Formatting ---------- */
  function rupees(n) { return "\u20B9" + Math.round(n).toLocaleString("en-IN"); }
  function describe(e) { return e.make + " " + e.model + " \u00B7 " + e.year; }

  /* ---------- Loader ---------- */
  var MESSAGES = ["Analyzing car details...", "Processing vehicle information...", "Calculating estimated market value...", "Generating your prediction..."];
  var msgTimer = null, msgIndex = 0;
  function startLoader() {
    msgIndex = 0;
    loaderText.textContent = MESSAGES[0];
    loaderText.style.opacity = 1;
    loader.classList.add("show");
    clearInterval(msgTimer);
    msgTimer = setInterval(function () {
      msgIndex = (msgIndex + 1) % MESSAGES.length;
      loaderText.style.opacity = 0;
      setTimeout(function () { loaderText.textContent = MESSAGES[msgIndex]; loaderText.style.opacity = 1; }, 220);
    }, 1300);
    setTimeout(function () { loader.scrollIntoView({ behavior: "smooth", block: "center" }); }, 60);
  }
  function stopLoader() {
    clearInterval(msgTimer);
    loader.classList.remove("show");
  }

  /* ---------- Result ---------- */
  function animatePrice(target) {
    var start = null, dur = 1100;
    function step(ts) {
      if (start === null) start = ts;
      var p = Math.min(1, (ts - start) / dur);
      var eased = 1 - Math.pow(1 - p, 3);
      resultValue.textContent = rupees(target * eased);
      if (p < 1) requestAnimationFrame(step); else resultValue.textContent = rupees(target);
    }
    requestAnimationFrame(step);
  }
  function showResult(e) {
    resultEmpty.style.display = "none";
    resultBox.classList.remove("show");
    void resultBox.offsetWidth;
    resultChips.innerHTML = "";
    [e.make, e.model, String(e.year), e.engine + " L", e.mileage.toLocaleString("en-IN") + " km", e.fuel, e.transmission].forEach(function (t) {
      var c = document.createElement("span"); c.className = "chip"; c.textContent = t; resultChips.appendChild(c);
    });
    resultBox.classList.add("show");
    animatePrice(e.price);
    $("resultCard").scrollIntoView({ behavior: "smooth", block: "center" });
  }

  /* ---------- History ---------- */
  function saveHistory() { try { sessionStorage.setItem("cpp-history", JSON.stringify(history)); } catch (e) {} }
  function renderHistory() {
    historyList.innerHTML = "";
    if (!history.length) {
      var empty = document.createElement("div");
      empty.className = "history-empty";
      empty.textContent = "No predictions yet. Your results will be listed here.";
      historyList.appendChild(empty);
      clearHistoryBtn.style.display = "none";
      return;
    }
    clearHistoryBtn.style.display = "";
    history.forEach(function (e, i) {
      var item = document.createElement("div"); item.className = "history-item";
      var n = document.createElement("div"); n.className = "h-num"; n.textContent = history.length - i;
      var info = document.createElement("div"); info.className = "h-info";
      var b = document.createElement("b"); b.textContent = describe(e);
      var s = document.createElement("span");
      s.textContent = e.engine + " L \u00B7 " + e.mileage.toLocaleString("en-IN") + " km \u00B7 " + e.fuel + " \u00B7 " + e.transmission + " \u00B7 " + e.time;
      info.appendChild(b); info.appendChild(s);
      var v = document.createElement("div"); v.className = "h-val"; v.textContent = rupees(e.price);
      item.appendChild(n); item.appendChild(info); item.appendChild(v);
      historyList.appendChild(item);
    });
  }

  /* ---------- Submit ---------- */
  function setBusy(on) {
    btn.disabled = on;
    btnText.textContent = on ? "Predicting..." : "Predict Price";
  }
  var MIN_LOADER_MS = 1800; // lets the driving animation play; the price shown is always the model's real output

  form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    var data = validate();
    if (!data) { toast("Check your inputs", "Please fix the highlighted fields and try again.", "error"); return; }
    setBusy(true);
    startLoader();
    var began = Date.now();

    fetch("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) })
      .then(function (res) { return res.json().catch(function () { return { success: false, error: "Unexpected server response." }; }); })
      .catch(function () { return { success: false, error: "Could not reach the server. Please try again." }; })
      .then(function (out) {
        var wait = Math.max(0, MIN_LOADER_MS - (Date.now() - began));
        setTimeout(function () {
          stopLoader();
          setBusy(false);
          if (!out.success) { toast("Prediction failed", out.error || "Something went wrong.", "error"); return; }
          var entry = {
            make: data.make, model: data.model, year: data.year, engine: data.engine, mileage: data.mileage,
            fuel: data.fuel, transmission: data.transmission, price: out.price,
            time: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
          };
          history.unshift(entry);
          if (history.length > 20) history.pop();
          saveHistory();
          renderHistory();
          showResult(entry);
          toast("Prediction ready", "Estimated price: " + rupees(entry.price), "success");
        }, wait);
      });
  });

  /* ---------- Reset / clear ---------- */
  function resetForm(silent) {
    form.reset();
    $("yearRange").value = 2015; $("engineRange").value = 2.5; $("mileageRange").value = 75000;
    clearErrors();
    resultBox.classList.remove("show");
    resultEmpty.style.display = "";
    if (!silent) toast("Form cleared", "You can enter new car details now.", "success");
  }
  $("resetBtn").addEventListener("click", function () { resetForm(false); });
  $("againBtn").addEventListener("click", function () {
    resetForm(true);
    $("predict").scrollIntoView({ behavior: "smooth", block: "start" });
  });
  clearHistoryBtn.addEventListener("click", function () {
    history = []; saveHistory(); renderHistory();
    toast("History cleared", "Session history has been removed.", "success");
  });
  form.addEventListener("input", function (ev) {
    var f = ev.target.closest(".field");
    if (f) f.classList.remove("invalid");
  });
  form.addEventListener("change", function (ev) {
    var f = ev.target.closest(".field");
    if (f) f.classList.remove("invalid");
  });

  renderHistory();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
