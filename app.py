"""
DiaNova - AI Diabetes Prediction Web Application
-------------------------------------------------
Loads the existing, already-trained ANN model (`annmodel (1).pkl`) with pickle
and predicts whether a person is "Diabetic" or "Not Diabetic".  Nothing is
retrained and the model file is never modified.

What the model file contains (inspected and tested, not assumed):
  * Model type : Keras 3.15.1 Sequential neural network
                 Input(8) -> Dense(8, relu) -> Dense(7, relu) -> Dense(1, sigmoid)
  * Output     : one sigmoid value = probability of class 1 (Diabetic)
  * Inputs     : 8 features, in this exact order (from the training dataset):
                 gender, age, hypertension, heart_disease, smoking_history,
                 bmi, HbA1c_level, blood_glucose_level
  * Preprocessing: the model works on RAW values. Tests show that standardised
                 inputs make it predict "Not Diabetic" for everyone, while raw
                 values give sensible, monotonic results. So NO scaler is used.
                 Categorical columns are label-encoded numbers (see below).
  * Valid ranges: taken from the training dataset's min / max values.

!! IMPORTANT - check the category codes in section 1 !!
The dataset summary only shows numbers (gender 0-2, smoking_history 0-5).
The names below follow the usual alphabetical label-encoding. Make sure they
match the encoder you used in training and edit the lists if they differ.

Run locally :  python app.py
Render start:  gunicorn app:app --workers 1 --threads 2 --timeout 120
"""

import os

# Keras 3 needs a backend. The light "numpy" backend is enough for prediction
# (no TensorFlow needed), so the app fits on Render's free plan.
# These MUST be set before keras is imported.
os.environ.setdefault("KERAS_BACKEND", "numpy")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import json
import logging
import math
import pickle
import threading

import numpy as np
from flask import Flask, Response, jsonify, request

# --------------------------------------------------------------------------
# 1. Configuration
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = "annmodel (1).pkl"                     # exact file name of your model
MODEL_PATH = os.path.join(BASE_DIR, MODEL_FILE)

EXPECTED_FEATURES = 8
THRESHOLD = 0.5            # sigmoid output >= 0.5  ->  class 1 (Diabetic)

# Meaningful names for the model's output classes.
CLASS_INFO = {
    1: {"key": "diabetic", "name": "Diabetic"},
    0: {"key": "not_diabetic", "name": "Not Diabetic"},
}

# Categorical columns: what the user SEES (name) -> what the model RECEIVES (code).
# >>> Please confirm these codes match your label encoding from training. <<<
GENDER_OPTIONS = [
    {"id": "female", "name": "Female", "icon": "♀️", "code": 0},
    {"id": "male", "name": "Male", "icon": "♂️", "code": 1},
    {"id": "other", "name": "Other", "icon": "⚧️", "code": 2},
]
YES_NO_OPTIONS = [
    {"id": "no", "name": "No", "icon": "✖️", "code": 0},
    {"id": "yes", "name": "Yes", "icon": "✔️", "code": 1},
]
SMOKING_OPTIONS = [
    {"id": "no_info", "name": "No Info", "icon": "❔", "code": 0},
    {"id": "current", "name": "Current", "icon": "🚬", "code": 1},
    {"id": "ever", "name": "Ever", "icon": "🕘", "code": 2},
    {"id": "former", "name": "Former", "icon": "🌤️", "code": 3},
    {"id": "never", "name": "Never", "icon": "🌿", "code": 4},
    {"id": "not_current", "name": "Not Current", "icon": "🍃", "code": 5},
]

# The 8 model inputs IN THE MODEL'S ORDER.  min / max come from the dataset.
#   kind "category" -> shown as choices      kind "float" -> number with unit
FIELDS = [
    {"key": "gender", "label": "Gender", "icon": "🧑", "section": "About you",
     "kind": "category", "options": GENDER_OPTIONS},
    {"key": "age", "label": "Age", "icon": "🎂", "section": "About you",
     "kind": "float", "unit": "years", "min": 0.08, "max": 80, "step": 0.01,
     "slider_min": 1, "slider_max": 80, "slider_step": 1, "placeholder": "e.g. 45"},
    {"key": "hypertension", "label": "Hypertension", "icon": "🩺", "section": "Medical history",
     "kind": "category", "options": YES_NO_OPTIONS, "compact": True},
    {"key": "heart_disease", "label": "Heart Disease", "icon": "❤️", "section": "Medical history",
     "kind": "category", "options": YES_NO_OPTIONS, "compact": True},
    {"key": "smoking_history", "label": "Smoking History", "icon": "🚭", "section": "Medical history",
     "kind": "category", "options": SMOKING_OPTIONS},
    {"key": "bmi", "label": "BMI", "icon": "⚖️", "section": "Body & lab results",
     "kind": "float", "unit": "kg/m²", "min": 10.01, "max": 95.69, "step": 0.01,
     "slider_min": 10.1, "slider_max": 60, "slider_step": 0.1, "placeholder": "e.g. 27.3"},
    {"key": "HbA1c_level", "label": "HbA1c Level", "icon": "🩸", "section": "Body & lab results",
     "kind": "float", "unit": "%", "min": 3.5, "max": 9.0, "step": 0.1,
     "slider_min": 3.5, "slider_max": 9, "slider_step": 0.1, "placeholder": "e.g. 5.7"},
    {"key": "blood_glucose_level", "label": "Blood Glucose", "icon": "🍬", "section": "Body & lab results",
     "kind": "float", "unit": "mg/dL", "min": 80, "max": 300, "step": 1,
     "slider_min": 80, "slider_max": 300, "slider_step": 1, "placeholder": "e.g. 140"},
]
FIELD_BY_KEY = {f["key"]: f for f in FIELDS}

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("dianova")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024      # requests are tiny

# --------------------------------------------------------------------------
# 2. Model loading (safe: the app still starts if the file is missing/broken)
# --------------------------------------------------------------------------
model = None
model_error = None            # friendly reason shown to the user if loading fails
predict_lock = threading.Lock()


def load_model():
    """Load the pickled Keras model and verify it has the expected 8 inputs."""
    global model, model_error

    if not os.path.exists(MODEL_PATH):
        model_error = f"The model file '{MODEL_FILE}' was not found on the server."
        log.error(model_error)
        return

    try:
        with open(MODEL_PATH, "rb") as file:
            loaded = pickle.load(file)
    except ModuleNotFoundError as exc:
        model_error = "A required library for the model is not installed on the server."
        log.error("Model loading failed (missing library): %s", exc)
        return
    except Exception as exc:  # noqa: BLE001 - catch any loading problem
        model_error = "The model file could not be loaded. It may be corrupted or incompatible."
        log.error("Model loading failed: %s", exc)
        return

    if not hasattr(loaded, "predict"):
        model_error = "The loaded file is not a valid prediction model."
        log.error(model_error)
        return

    try:
        n_inputs = int(loaded.input_shape[-1])
    except Exception:  # noqa: BLE001
        n_inputs = None
    if n_inputs != EXPECTED_FEATURES or len(FIELDS) != EXPECTED_FEATURES:
        model_error = "The model's input size does not match this application."
        log.error("Model expects %s inputs, app provides %s", n_inputs, len(FIELDS))
        return

    model = loaded
    log.info("Model loaded: %s | input_shape=%s | output_shape=%s",
             type(model).__name__, model.input_shape, model.output_shape)


load_model()

# --------------------------------------------------------------------------
# 3. Input validation
# --------------------------------------------------------------------------


def parse_number(raw, field):
    """Validate one numeric field. Raises ValueError with a friendly message."""
    label, low, high, unit = field["label"], field["min"], field["max"], field.get("unit", "")
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        raise ValueError(f"Please enter {label}.")
    if isinstance(raw, bool):
        raise ValueError(f"{label} must be a number.")
    try:
        if isinstance(raw, str):
            raw = raw.strip().replace(",", ".")        # allow "5,7" as 5.7
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a valid number.") from None
    if math.isnan(value) or math.isinf(value):
        raise ValueError(f"{label} must be a valid number.")
    if value < low or value > high:
        raise ValueError(f"{label} must be between {low:g} and {high:g} {unit}.".replace(" .", "."))
    return value


def parse_category(raw, field):
    """Validate a categorical field and return the matching option."""
    label = field["label"]
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        raise ValueError(f"Please choose {label}.")
    if not isinstance(raw, str):
        raise ValueError(f"{label} is not valid. Please choose one of the options.")
    for option in field["options"]:
        if raw.strip() == option["id"]:
            return option
    raise ValueError(f"{label} is not valid. Please choose one of the options.")


def extract_inputs(payload):
    """Validate every field. Returns {key: float-or-option}."""
    values = {}
    for field in FIELDS:
        raw = payload.get(field["key"])
        if field["kind"] == "category":
            values[field["key"]] = parse_category(raw, field)
        else:
            values[field["key"]] = parse_number(raw, field)
    return values


# --------------------------------------------------------------------------
# 4. Prediction
# --------------------------------------------------------------------------


def predict(values):
    """Run the ANN on validated values and return the result dictionary."""
    row = []
    for field in FIELDS:                                   # the model's order
        value = values[field["key"]]
        row.append(value["code"] if field["kind"] == "category" else value)
    features = np.array([row], dtype="float32")             # raw values, no scaler

    with predict_lock:
        output = model.predict(features, verbose=0)
    probability = float(np.asarray(output).ravel()[0])      # P(Diabetic)
    if math.isnan(probability) or math.isinf(probability):
        raise ValueError("The model returned an invalid value.")
    probability = min(max(probability, 0.0), 1.0)

    label = 1 if probability >= THRESHOLD else 0
    info = CLASS_INFO[label]
    confidence = probability if label == 1 else 1.0 - probability

    # "Your input" recap shown on the result card (categories shown by NAME).
    recap = []
    for field in FIELDS:
        value = values[field["key"]]
        if field["kind"] == "category":
            shown = f'{value["icon"]} {value["name"]}'
        else:
            shown = f'{value:g} {field["unit"]}'
        recap.append({"label": field["label"], "icon": field["icon"], "value": shown})

    return {
        "category": info["name"],
        "category_key": info["key"],
        "diabetic_probability": round(probability * 100, 1),
        "confidence": round(confidence * 100, 1),
        "inputs": recap,
    }


# --------------------------------------------------------------------------
# 5. Routes & error handling
# --------------------------------------------------------------------------
@app.route("/")
def home():
    # Send the field setup to the page (the model codes are never sent).
    public_fields = []
    for f in FIELDS:
        item = {k: v for k, v in f.items() if k != "options"}
        if f["kind"] == "category":
            item["options"] = [{"id": o["id"], "name": o["name"], "icon": o["icon"]} for o in f["options"]]
        public_fields.append(item)
    page = PAGE.replace("/*__CONFIG__*/null", json.dumps(public_fields))
    return Response(page, mimetype="text/html")


@app.route("/predict", methods=["POST"])
def predict_route():
    if model is None:
        return jsonify({"error": f"{model_error or 'The model is not available.'} Please try again later."}), 503

    payload = request.get_json(silent=True)
    if payload is None and request.form:
        payload = request.form.to_dict()
    if not isinstance(payload, dict):
        return jsonify({"error": "Unexpected input format. Please fill in the form and try again."}), 400

    try:
        values = extract_inputs(payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        return jsonify(predict(values))
    except Exception as exc:  # noqa: BLE001
        log.exception("Prediction failed: %s", exc)
        return jsonify({"error": "Sorry, the prediction could not be completed. Please try again."}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok" if model is not None else "model_unavailable", "app": "DiaNova"})


def friendly_error(message, code):
    """Friendly JSON error (Python tracebacks are never shown to users)."""
    return jsonify({"error": message}), code


@app.errorhandler(404)
def not_found(_):
    return friendly_error("That page does not exist. Please go back to the home page.", 404)


@app.errorhandler(405)
def not_allowed(_):
    return friendly_error("That action is not allowed here.", 405)


@app.errorhandler(413)
def too_large(_):
    return friendly_error("The submitted data is too large.", 413)


@app.errorhandler(Exception)
def server_error(exc):
    code = getattr(exc, "code", 500)
    if not isinstance(code, int) or code < 400:
        code = 500
    if code >= 500:
        log.exception("Unhandled server error: %s", exc)
        return friendly_error("Something went wrong on our side. Please try again in a moment.", 500)
    return friendly_error("The request could not be processed.", code)


# --------------------------------------------------------------------------
# 6. Front-end (single page: HTML + CSS + JavaScript)
# --------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DiaNova - AI Diabetes Prediction</title>
<meta name="description" content="DiaNova is an AI healthcare dashboard that predicts diabetes from health and lab values using a trained neural network.">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'%3E%3Ctext y='.9em' font-size='90'%3E%F0%9F%A9%B8%3C/text%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;700&display=swap" rel="stylesheet">
<style>
:root{
  --primary:#9FA1FF;     /* primary: buttons, highlights */
  --secondary:#B5BAFF;   /* secondary: cards, gradients */
  --accent:#AEE2FF;      /* accent: glows, gauges */
  --bg:#D9F9DF;          /* background */
  --ink:#23265c;         /* dark text */
  --ink-soft:#5a5e9a;
  --glass:rgba(255,255,255,.55);
}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{
  font-family:'Outfit',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;
  color:var(--ink);min-height:100vh;position:relative;overflow-x:hidden;
  background:linear-gradient(140deg,#D9F9DF 0%,#AEE2FF 38%,#B5BAFF 72%,#D9F9DF 100%);
  background-size:300% 300%;animation:bgFlow 22s ease infinite;
}
@keyframes bgFlow{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}

/* ---------- floating decorative layer ---------- */
.sky{position:fixed;inset:0;z-index:0;pointer-events:none;overflow:hidden}
.blob{position:absolute;border-radius:50%;filter:blur(60px);opacity:.6;animation:drift 18s ease-in-out infinite}
.b1{width:380px;height:380px;background:#9FA1FF;top:-120px;left:-100px}
.b2{width:340px;height:340px;background:#AEE2FF;bottom:-110px;right:-90px;animation-delay:-7s}
.b3{width:260px;height:260px;background:#D9F9DF;top:42%;left:48%;animation-delay:-11s}
@keyframes drift{0%,100%{transform:translate(0,0) scale(1)}50%{transform:translate(36px,-40px) scale(1.12)}}
.drop{position:absolute;bottom:-70px;width:var(--s);height:calc(var(--s)*1.35);opacity:0;
  background:linear-gradient(160deg,#fff,#AEE2FF 45%,#9FA1FF);
  border-radius:50% 50% 50% 50% / 62% 62% 38% 38%;
  box-shadow:0 0 18px rgba(174,226,255,.95),inset -3px -4px 8px rgba(159,161,255,.5);
  animation:floatUp var(--d) linear infinite;animation-delay:var(--dl)}
@keyframes floatUp{0%{transform:translateY(0) translateX(0);opacity:0}12%{opacity:.8}50%{transform:translateY(-55vh) translateX(26px)}90%{opacity:.6}100%{transform:translateY(-118vh) translateX(-18px);opacity:0}}
.hex{position:absolute;width:var(--s);height:var(--s);opacity:.5;animation:spinSlow var(--d) linear infinite,pulseHex 5s ease-in-out infinite;animation-delay:var(--dl)}
.hex svg{width:100%;height:100%}
@keyframes spinSlow{to{transform:rotate(360deg)}}
@keyframes pulseHex{0%,100%{opacity:.25}50%{opacity:.7}}

/* ---------- layout ---------- */
.wrap{position:relative;z-index:1;max-width:1240px;margin:0 auto;padding:22px 20px 50px}
.topbar{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-bottom:20px;animation:slideDown .8s cubic-bezier(.2,.8,.2,1) both}
@keyframes slideDown{from{opacity:0;transform:translateY(-26px)}to{opacity:1;transform:none}}
.brand{display:flex;align-items:center;gap:14px}
.logo{width:60px;height:60px;border-radius:20px;display:grid;place-items:center;background:linear-gradient(135deg,#9FA1FF,#AEE2FF);box-shadow:0 10px 28px rgba(159,161,255,.65),0 0 30px rgba(174,226,255,.95);animation:bob 3.4s ease-in-out infinite}
.logo svg{width:36px;height:36px}
@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-8px)}}
h1{font-family:'Space Grotesk','Outfit',sans-serif;font-size:clamp(2rem,5vw,2.9rem);font-weight:700;letter-spacing:.5px;line-height:1;color:var(--ink);
  text-shadow:0 0 18px rgba(174,226,255,1),0 0 38px rgba(159,161,255,.8),0 3px 0 rgba(255,255,255,.7)}
h1 span{background:linear-gradient(90deg,#6f72f0,#9FA1FF,#5fb8ee,#9FA1FF,#6f72f0);background-size:250% auto;-webkit-background-clip:text;background-clip:text;color:transparent;animation:shine 5s linear infinite;text-shadow:none;filter:drop-shadow(0 0 10px rgba(174,226,255,1))}
@keyframes shine{to{background-position:250% center}}
.tag{font-size:.88rem;font-weight:600;color:var(--ink-soft);margin-top:4px}
.pills{display:flex;gap:9px;flex-wrap:wrap}
.pill{padding:8px 15px;border-radius:999px;font-size:.8rem;font-weight:700;color:var(--ink);background:rgba(255,255,255,.55);border:1px solid rgba(255,255,255,.85);backdrop-filter:blur(8px);transition:.3s}
.pill:hover{transform:translateY(-3px);box-shadow:0 8px 20px rgba(159,161,255,.45);background:#fff}

/* hero strip with live ECG line */
.hero{position:relative;overflow:hidden;border-radius:28px;padding:26px 28px;margin-bottom:22px;display:flex;align-items:center;gap:22px;flex-wrap:wrap;
  background:linear-gradient(120deg,rgba(255,255,255,.6),rgba(181,186,255,.55));backdrop-filter:blur(16px);border:1.5px solid rgba(255,255,255,.8);
  box-shadow:0 18px 48px rgba(159,161,255,.35);animation:rise .9s .1s cubic-bezier(.2,.8,.2,1) both}
.hero-gif{width:104px;height:104px;object-fit:contain;filter:drop-shadow(0 8px 16px rgba(159,161,255,.6));animation:bob 3s ease-in-out infinite}
.hero-fb{display:none;font-size:80px;animation:bob 3s ease-in-out infinite}
.hero-text{flex:1 1 280px;position:relative;z-index:1}
.hero-text h2{font-family:'Space Grotesk',sans-serif;font-size:clamp(1.3rem,3.2vw,1.85rem);color:var(--ink);text-shadow:0 0 16px rgba(174,226,255,.95)}
.hero-text p{margin-top:6px;font-weight:500;color:var(--ink-soft);max-width:560px}
.ecg{position:absolute;left:0;right:0;bottom:6px;height:64px;opacity:.75;pointer-events:none}
.ecg path{fill:none;stroke:#9FA1FF;stroke-width:3;stroke-linecap:round;stroke-linejoin:round;stroke-dasharray:1400;stroke-dashoffset:1400;
  filter:drop-shadow(0 0 6px rgba(159,161,255,.95));animation:ecg 4.6s linear infinite}
@keyframes ecg{0%{stroke-dashoffset:1400}70%{stroke-dashoffset:0}100%{stroke-dashoffset:0;opacity:.15}}
@keyframes rise{from{opacity:0;transform:translateY(36px) scale(.97)}to{opacity:1;transform:none}}

.dash{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(0,1fr);gap:22px;align-items:start}
.panel{background:var(--glass);backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);border:1.5px solid rgba(255,255,255,.8);border-radius:30px;padding:26px;
  box-shadow:0 20px 54px rgba(159,161,255,.35),0 4px 14px rgba(174,226,255,.4),inset 0 0 0 1px rgba(181,186,255,.35);transition:transform .4s,box-shadow .4s;animation:rise .9s .2s cubic-bezier(.2,.8,.2,1) both}
.panel:hover{box-shadow:0 28px 64px rgba(159,161,255,.5),0 0 40px rgba(174,226,255,.85)}
.panel h3.title{font-family:'Space Grotesk',sans-serif;font-size:1.3rem;color:var(--ink);text-shadow:0 0 14px rgba(174,226,255,.9);margin-bottom:4px}
.panel .sub{color:var(--ink-soft);font-weight:500;font-size:.9rem;margin-bottom:18px}
.side{position:sticky;top:16px;display:flex;flex-direction:column;gap:22px}

.banner{display:none;margin-bottom:16px;padding:13px 16px;border-radius:16px;background:rgba(255,255,255,.8);border:1.5px solid var(--primary);color:var(--ink);font-weight:600;font-size:.92rem}
.banner.show{display:block;animation:shake .45s}
@keyframes shake{25%{transform:translateX(-7px)}50%{transform:translateX(7px)}75%{transform:translateX(-4px)}}

/* ---------- form ---------- */
.section-title{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:.95rem;letter-spacing:.4px;color:var(--ink);margin:20px 0 10px;display:flex;align-items:center;gap:10px}
.section-title:first-child{margin-top:0}
.section-title::after{content:"";flex:1;height:2px;border-radius:2px;background:linear-gradient(90deg,#9FA1FF,transparent)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:13px}
.field{background:rgba(255,255,255,.6);border:1.5px solid rgba(181,186,255,.7);border-radius:20px;padding:14px 16px;transition:.3s}
.field:hover,.field:focus-within{border-color:var(--primary);background:rgba(255,255,255,.88);box-shadow:0 0 0 4px rgba(159,161,255,.22),0 0 26px rgba(174,226,255,.95)}
.field.bad{border-color:#e0607e;box-shadow:0 0 0 4px rgba(224,96,126,.16)}
.field.wide{grid-column:1 / -1}
.row{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.field label,.field .lbl{font-weight:700;color:var(--ink);font-size:.95rem;display:flex;align-items:center;gap:7px}
.numwrap{display:flex;align-items:baseline;gap:6px}
.num{width:96px;padding:7px 9px;border-radius:12px;border:2px solid var(--secondary);background:#fff;font:700 1.12rem 'Outfit',sans-serif;color:var(--ink);text-align:center;outline:none;transition:.25s}
.num:focus{border-color:var(--primary);box-shadow:0 0 0 4px rgba(159,161,255,.3),0 0 18px rgba(174,226,255,1)}
.unit{font-weight:600;color:var(--ink-soft);font-size:.82rem}
input[type=range]{-webkit-appearance:none;appearance:none;width:100%;height:9px;border-radius:99px;margin-top:13px;outline:none;cursor:pointer;
  background:linear-gradient(90deg,#9FA1FF var(--p,0%),rgba(181,186,255,.4) var(--p,0%))}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:25px;height:25px;border-radius:50%;background:radial-gradient(circle at 35% 30%,#fff,#AEE2FF);border:3px solid var(--primary);box-shadow:0 0 14px rgba(174,226,255,1),0 3px 8px rgba(159,161,255,.6);transition:.2s}
input[type=range]::-webkit-slider-thumb:hover{transform:scale(1.18)}
input[type=range]::-moz-range-thumb{width:21px;height:21px;border-radius:50%;background:#AEE2FF;border:3px solid var(--primary);box-shadow:0 0 14px rgba(174,226,255,1)}
.range{margin-top:5px;font-size:.72rem;font-weight:600;color:var(--ink-soft)}

.choices{display:flex;flex-wrap:wrap;gap:8px;margin-top:11px}
.choice input{position:absolute;opacity:0;pointer-events:none}
.choice span{display:inline-flex;align-items:center;gap:7px;padding:9px 15px;border-radius:999px;cursor:pointer;font-weight:700;font-size:.9rem;color:var(--ink);
  background:rgba(255,255,255,.9);border:2px solid rgba(181,186,255,.9);box-shadow:0 3px 10px rgba(159,161,255,.25);transition:.25s}
.choice span:hover{transform:translateY(-3px);box-shadow:0 8px 18px rgba(159,161,255,.45)}
.choice input:focus-visible+span{outline:3px solid var(--primary);outline-offset:2px}
.choice input:checked+span{background:linear-gradient(135deg,#9FA1FF,#AEE2FF);border-color:var(--primary);box-shadow:0 8px 22px rgba(159,161,255,.6),0 0 20px rgba(174,226,255,1);transform:translateY(-2px)}

.actions{display:flex;gap:12px;flex-wrap:wrap;margin-top:24px}
.btn{position:relative;overflow:hidden;border:none;cursor:pointer;font:700 1.05rem 'Outfit',sans-serif;letter-spacing:.3px;padding:15px 30px;border-radius:999px;transition:.3s;color:var(--ink)}
.btn-main{flex:1 1 220px;background:linear-gradient(135deg,#9FA1FF,#B5BAFF 45%,#AEE2FF);background-size:220% 220%;
  box-shadow:0 10px 28px rgba(159,161,255,.65);animation:btnFlow 5s ease infinite,glow 2.6s ease-in-out infinite;display:flex;align-items:center;justify-content:center;gap:10px}
.btn-main::after{content:"";position:absolute;top:0;left:-120%;width:55%;height:100%;background:linear-gradient(90deg,transparent,rgba(255,255,255,.85),transparent);transform:skewX(-20deg);transition:.7s}
.btn-main:hover::after{left:140%}
.btn-main:hover{transform:translateY(-3px) scale(1.02);box-shadow:0 16px 38px rgba(159,161,255,.8),0 0 32px rgba(174,226,255,1)}
.btn-main:active{transform:scale(.98)}
.btn-main:disabled{cursor:not-allowed;animation:none;opacity:.9}
.spin-dot{display:none;width:18px;height:18px;border-radius:50%;border:3px solid rgba(35,38,92,.25);border-top-color:var(--ink);animation:spin .8s linear infinite}
.btn-main.loading .spin-dot{display:inline-block}
.btn-ghost{background:rgba(255,255,255,.75);border:2px solid var(--secondary);color:var(--ink)}
.btn-ghost:hover{background:#fff;transform:translateY(-3px);box-shadow:0 10px 24px rgba(159,161,255,.4)}
@keyframes btnFlow{0%,100%{background-position:0% 50%}50%{background-position:100% 50%}}
@keyframes glow{0%,100%{box-shadow:0 10px 28px rgba(159,161,255,.6)}50%{box-shadow:0 10px 42px rgba(159,161,255,.85),0 0 30px rgba(174,226,255,1)}}
@keyframes spin{to{transform:rotate(360deg)}}

/* ---------- loader ---------- */
.loader{display:none;text-align:center;padding:26px 8px 6px}
.loader.show{display:block;animation:rise .5s both}
.pulse-wrap{width:130px;height:70px;margin:0 auto 10px}
.pulse-wrap svg{width:100%;height:100%}
.pulse-wrap path{fill:none;stroke:#9FA1FF;stroke-width:4;stroke-linecap:round;stroke-linejoin:round;stroke-dasharray:260;stroke-dashoffset:260;filter:drop-shadow(0 0 6px rgba(159,161,255,1));animation:beat 1.3s linear infinite}
@keyframes beat{to{stroke-dashoffset:-260}}
.loader p{font-weight:700;color:var(--ink)}
.dots span{animation:blink 1.4s infinite both}.dots span:nth-child(2){animation-delay:.2s}.dots span:nth-child(3){animation-delay:.4s}
@keyframes blink{0%,80%,100%{opacity:.15}40%{opacity:1}}

/* ---------- live snapshot (stat cards) ---------- */
.stats{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.stat{position:relative;cursor:pointer;background:rgba(255,255,255,.7);border:1.5px solid rgba(255,255,255,.95);border-radius:22px;padding:14px 15px 13px;box-shadow:0 8px 22px rgba(159,161,255,.25);transition:.3s;overflow:hidden}
.stat:hover{transform:translateY(-4px);box-shadow:0 14px 30px rgba(159,161,255,.45),0 0 24px rgba(174,226,255,.95)}
.stat .k{font-size:.72rem;font-weight:800;letter-spacing:1.1px;text-transform:uppercase;color:var(--ink-soft);display:flex;align-items:center;gap:6px}
.stat .v{font-family:'Space Grotesk',sans-serif;font-size:1.55rem;font-weight:700;margin-top:4px;color:var(--ink)}
.stat .v small{font-size:.72rem;font-weight:600;color:var(--ink-soft);margin-left:3px}
.stat .zone{display:inline-block;margin-top:3px;font-size:.74rem;font-weight:800;padding:3px 10px;border-radius:999px;background:#D9F9DF;color:var(--ink);transition:.3s}
.zone.mid{background:#AEE2FF}.zone.high{background:#9FA1FF}.zone.none{background:rgba(181,186,255,.35)}
.meter{position:relative;height:9px;border-radius:99px;margin-top:11px;display:flex;overflow:visible}
.meter i{flex:1;display:block}
.meter i:nth-child(1){background:#D9F9DF;border-radius:99px 0 0 99px}
.meter i:nth-child(2){background:#AEE2FF}
.meter i:nth-child(3){background:#9FA1FF;border-radius:0 99px 99px 0}
.meter b{position:absolute;top:-5px;width:6px;height:19px;border-radius:4px;background:var(--ink);box-shadow:0 0 10px rgba(35,38,92,.6);left:0;transition:left .7s cubic-bezier(.2,.8,.2,1);opacity:0}
.meter b.on{opacity:1}
.stat .tip{max-height:0;opacity:0;overflow:hidden;font-size:.76rem;font-weight:500;color:var(--ink-soft);transition:.4s}
.stat.open .tip{max-height:90px;opacity:1;margin-top:9px}
.hint{margin-top:12px;font-size:.74rem;font-weight:500;color:var(--ink-soft)}

/* ---------- result ---------- */
.result{display:none}
.result.show{display:block}
.res{position:relative;overflow:hidden;text-align:center;padding:26px 20px 22px;border-radius:26px;animation:pop .75s cubic-bezier(.2,1.3,.4,1) both}
@keyframes pop{from{opacity:0;transform:scale(.7) translateY(30px)}to{opacity:1;transform:none}}
.res::before{content:"";position:absolute;inset:-60%;background:conic-gradient(from 0deg,transparent,rgba(255,255,255,.5),transparent 26%);animation:spin 8s linear infinite}
.res>*{position:relative}
.res.not_diabetic{background:linear-gradient(140deg,#D9F9DF,#AEE2FF);box-shadow:0 16px 44px rgba(174,226,255,.95),0 0 50px rgba(217,249,223,1)}
.res.diabetic{background:linear-gradient(140deg,#9FA1FF,#B5BAFF);box-shadow:0 16px 44px rgba(159,161,255,.85),0 0 50px rgba(181,186,255,1)}
.res.diabetic .res-gif,.res.diabetic .res-fb{animation:bob 2.4s ease-in-out infinite,alertPulse 1.8s ease-in-out infinite}
@keyframes alertPulse{0%,100%{filter:drop-shadow(0 0 0 rgba(255,255,255,0))}50%{filter:drop-shadow(0 0 16px rgba(255,255,255,1))}}
.res-gif{width:104px;height:104px;object-fit:contain;filter:drop-shadow(0 8px 14px rgba(35,38,92,.25));animation:bob 2.4s ease-in-out infinite}
.res-fb{display:none;font-size:80px;line-height:1.2;animation:bob 2.4s ease-in-out infinite}
.kicker{font-size:.75rem;font-weight:800;letter-spacing:2px;text-transform:uppercase;opacity:.85;margin-top:2px}
.verdict{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:clamp(2rem,5vw,2.7rem);margin-top:2px;text-shadow:0 2px 14px rgba(255,255,255,.9)}
.ring-row{display:flex;align-items:center;justify-content:center;gap:16px;margin-top:14px;flex-wrap:wrap}
.ring{position:relative;width:104px;height:104px}
.ring svg{width:100%;height:100%;transform:rotate(-90deg)}
.ring circle{fill:none;stroke-width:10;stroke-linecap:round}
.ring .bgc{stroke:rgba(255,255,255,.65)}
.ring .fg{stroke:var(--ink);stroke-dasharray:289;stroke-dashoffset:289;transition:stroke-dashoffset 1.3s cubic-bezier(.2,.8,.2,1);filter:drop-shadow(0 0 6px rgba(255,255,255,.9))}
.ring .num-in{position:absolute;inset:0;display:grid;place-items:center;font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:1.3rem}
.ring-cap{text-align:left;font-size:.82rem;font-weight:600;max-width:180px}
.ring-cap b{display:block;font-size:.72rem;letter-spacing:1.2px;text-transform:uppercase;opacity:.8}
.msg{margin-top:14px;padding:13px 15px;border-radius:18px;background:rgba(255,255,255,.6);font-weight:600;font-size:.9rem;line-height:1.5}
.recap{margin-top:14px;background:rgba(255,255,255,.7);border:1.5px solid rgba(255,255,255,.95);border-radius:22px;padding:15px;box-shadow:0 8px 22px rgba(159,161,255,.25)}
.recap h4{font-size:.74rem;letter-spacing:1.3px;text-transform:uppercase;color:var(--ink-soft);margin-bottom:10px}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chip{padding:7px 12px;border-radius:14px;background:linear-gradient(135deg,#fff,#D9F9DF);border:1.5px solid rgba(159,161,255,.5);font-weight:700;font-size:.85rem;box-shadow:0 3px 9px rgba(159,161,255,.25);transition:.25s}
.chip:hover{transform:translateY(-2px) scale(1.03);box-shadow:0 8px 18px rgba(159,161,255,.45)}
.chip small{display:block;font-size:.64rem;font-weight:700;color:var(--ink-soft);letter-spacing:.7px;text-transform:uppercase}
.notes{margin-top:12px;list-style:none;display:flex;flex-direction:column;gap:7px}
.notes li{font-size:.83rem;font-weight:500;padding:8px 12px;border-radius:12px;background:rgba(255,255,255,.65);border-left:4px solid var(--primary)}
.notes li.ok{border-left-color:#7fd6a0}
.caveat{margin-top:11px;font-size:.72rem;font-weight:500;color:var(--ink-soft)}

.disclaimer{margin-top:22px;display:flex;gap:14px;align-items:flex-start;padding:16px 20px;border-radius:22px;background:rgba(255,255,255,.55);border:1.5px solid rgba(255,255,255,.85);backdrop-filter:blur(12px);font-size:.84rem;font-weight:500;color:var(--ink-soft);animation:rise .9s .35s both}
.disclaimer b{color:var(--ink)}
.disclaimer .ic{font-size:1.6rem;line-height:1}
footer{text-align:center;margin-top:22px;font-weight:600;font-size:.84rem;color:var(--ink-soft)}
footer b{color:var(--ink)}

@media (max-width:960px){
  .dash{grid-template-columns:1fr}
  .side{position:static}
}
@media (max-width:560px){
  .wrap{padding:16px 12px 40px}
  .panel{padding:20px 15px;border-radius:24px}
  .hero{padding:20px 18px}
  .btn{width:100%}
  .grid{grid-template-columns:1fr}
  .stats{grid-template-columns:1fr 1fr}
  .stat .v{font-size:1.3rem}
}
@media (prefers-reduced-motion:reduce){
  *,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}
}
</style>
</head>
<body>
<div class="sky" id="sky" aria-hidden="true">
  <div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>
</div>

<div class="wrap">
  <div class="topbar">
    <div class="brand">
      <div class="logo" aria-hidden="true">
        <svg viewBox="0 0 48 48"><path d="M24 4C24 4 9 20 9 30a15 15 0 0030 0C39 20 24 4 24 4z" fill="#fff" fill-opacity=".95"/><path d="M13 29h7l3-6 4 11 3-5h5" fill="none" stroke="#9FA1FF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>
      </div>
      <div>
        <h1>Dia<span>Nova</span></h1>
        <div class="tag">AI healthcare insight &middot; diabetes prediction</div>
      </div>
    </div>
    <div class="pills">
      <span class="pill">&#129504; Neural network</span>
      <span class="pill">&#9889; Instant result</span>
      <span class="pill">&#128274; Nothing is stored</span>
    </div>
  </div>

  <section class="hero">
    <img class="hero-gif" alt="" src="https://fonts.gstatic.com/s/e/notoemoji/latest/1fa78/512.gif"
         onerror="this.style.display='none';this.nextElementSibling.style.display='block'">
    <div class="hero-fb">&#129656;</div>
    <div class="hero-text">
      <h2>Understand your diabetes risk in seconds</h2>
      <p>Enter your health details and lab values. DiaNova&rsquo;s trained neural network will classify the profile as <b>Diabetic</b> or <b>Not Diabetic</b>.</p>
    </div>
    <svg class="ecg" viewBox="0 0 1000 64" preserveAspectRatio="none" aria-hidden="true">
      <path d="M0 40 H120 L150 40 L170 12 L195 58 L215 40 H380 L405 40 L425 8 L452 60 L475 40 H640 L665 40 L685 14 L710 56 L732 40 H1000"/>
    </svg>
  </section>

  <div class="dash">
    <!-- ============ left: the form ============ -->
    <main class="panel">
      <h3 class="title">Health details</h3>
      <p class="sub">Fill in all 8 fields. Value ranges follow the data the model was trained on.</p>
      <div class="banner" id="banner" role="alert"></div>

      <form id="form" novalidate>
        <div id="fields"></div>
        <div class="actions">
          <button type="submit" class="btn btn-main" id="go"><span class="spin-dot"></span><span id="goText">&#10024; Predict Diabetes Risk</span></button>
          <button type="button" class="btn btn-ghost" id="reset">&#8635; Reset</button>
        </div>
      </form>

      <div class="loader" id="loader" aria-live="polite">
        <div class="pulse-wrap"><svg viewBox="0 0 130 70"><path d="M0 38 H34 L44 38 L52 12 L64 62 L74 38 H130"/></svg></div>
        <p>DiaNova is analysing<span class="dots"><span>.</span><span>.</span><span>.</span></span></p>
      </div>
    </main>

    <!-- ============ right: result + live snapshot ============ -->
    <aside class="side">
      <section class="panel result" id="result" aria-live="polite" style="animation:none">
        <div class="res" id="res">
          <img class="res-gif" id="resGif" alt="" src="">
          <div class="res-fb" id="resFb"></div>
          <div class="kicker">Prediction</div>
          <div class="verdict" id="verdict"></div>
          <div class="ring-row">
            <div class="ring">
              <svg viewBox="0 0 100 100"><circle class="bgc" cx="50" cy="50" r="46"/><circle class="fg" id="ringFg" cx="50" cy="50" r="46"/></svg>
              <div class="num-in" id="ringNum">0%</div>
            </div>
            <div class="ring-cap"><b>Model confidence</b><span id="ringCap"></span></div>
          </div>
          <div class="msg" id="msg"></div>
        </div>
        <div class="recap">
          <h4>Your profile</h4>
          <div class="chips" id="chips"></div>
          <ul class="notes" id="notes"></ul>
          <p class="caveat">Confidence is the model&rsquo;s own score, not a medical probability. Profile notes use general reference ranges and are not part of the model.</p>
        </div>
      </section>

      <section class="panel" style="animation-delay:.3s">
        <h3 class="title">Live health snapshot</h3>
        <p class="sub">Updates as you type. Tap a card for more.</p>
        <div class="stats" id="stats"></div>
        <p class="hint">Reference zones are general guidelines (BMI classes; HbA1c and fasting glucose thresholds) for education only.</p>
      </section>
    </aside>
  </div>

  <div class="disclaimer">
    <div class="ic">&#9877;&#65039;</div>
    <div><b>Healthcare disclaimer:</b> DiaNova is an educational AI tool. Its result is a prediction from a machine learning model and is <b>not a medical diagnosis</b>. Please consult a qualified healthcare professional for testing, diagnosis and treatment.</div>
  </div>
  <footer>Made with &#128153; &mdash; <b>DiaNova</b> &middot; AI Diabetes Prediction</footer>
</div>

<script>
(function(){
  var $ = function(id){ return document.getElementById(id); };
  var FIELDS = /*__CONFIG__*/null;      /* filled in by the server */
  var BY = {}; FIELDS.forEach(function(f){ BY[f.key]=f; });

  function rnd(a,b){ return a+Math.random()*(b-a); }
  function esc(s){ var d=document.createElement('div'); d.textContent=String(s); return d.innerHTML; }
  var GIF = function(c){ return 'https://fonts.gstatic.com/s/e/notoemoji/latest/'+c+'/512.gif'; };
  var LOOK = {
    not_diabetic:{gif:GIF('1f60a'), emoji:'\uD83D\uDE0A', cls:'not_diabetic'},
    diabetic:    {gif:GIF('1fa7a'), emoji:'\uD83E\uDE7A', cls:'diabetic'}
  };

  /* ---- floating droplets & hexagon molecules ---- */
  var sky=$('sky'), i, el;
  for(i=0;i<16;i++){
    el=document.createElement('div'); el.className='drop';
    el.style.left=rnd(0,100)+'%';
    el.style.setProperty('--s',rnd(10,26)+'px'); el.style.setProperty('--d',rnd(14,28)+'s'); el.style.setProperty('--dl',(-rnd(0,26))+'s');
    sky.appendChild(el);
  }
  var HEX='<svg viewBox="0 0 100 100"><polygon points="50,6 90,28 90,72 50,94 10,72 10,28" fill="none" stroke="#9FA1FF" stroke-width="5"/><circle cx="50" cy="50" r="9" fill="#AEE2FF" stroke="#9FA1FF" stroke-width="3"/></svg>';
  for(i=0;i<7;i++){
    el=document.createElement('div'); el.className='hex'; el.innerHTML=HEX;
    el.style.left=rnd(2,96)+'%'; el.style.top=rnd(4,92)+'%';
    el.style.setProperty('--s',rnd(34,76)+'px'); el.style.setProperty('--d',rnd(30,60)+'s'); el.style.setProperty('--dl',(-rnd(0,30))+'s');
    sky.appendChild(el);
  }

  /* ---- build the form from the server's field list ---- */
  var holder=$('fields'), banner=$('banner'), lastSection=null, grid=null;
  function paint(r){ r.style.setProperty('--p',((r.value-r.min)/(r.max-r.min)*100)+'%'); }
  function clearBad(){ banner.classList.remove('show'); document.querySelectorAll('.field').forEach(function(f){ f.classList.remove('bad'); }); }
  var SEC_ICON={'About you':'\uD83D\uDC64','Medical history':'\uD83E\uDE7A','Body & lab results':'\uD83E\uDDEA'};

  FIELDS.forEach(function(f){
    if(f.section!==lastSection){
      var t=document.createElement('div'); t.className='section-title';
      t.textContent=(SEC_ICON[f.section]||'\uD83D\uDC99')+' '+f.section; holder.appendChild(t);
      grid=document.createElement('div'); grid.className='grid'; holder.appendChild(grid); lastSection=f.section;
    }
    var box=document.createElement('div'); box.className='field'; box.id='f_'+f.key;
    if(f.kind==='category'){
      if(!f.compact){ box.className+=' wide'; }
      var h='<div class="lbl">'+f.icon+' '+esc(f.label)+'</div><div class="choices" role="radiogroup" aria-label="'+esc(f.label)+'">';
      f.options.forEach(function(o){
        h+='<label class="choice"><input type="radio" name="'+f.key+'" value="'+esc(o.id)+'"><span>'+o.icon+' '+esc(o.name)+'</span></label>';
      });
      box.innerHTML=h+'</div>';
      box.addEventListener('change',function(){ clearBad(); updateStats(); });
    } else {
      box.innerHTML=
        '<div class="row"><label for="'+f.key+'">'+f.icon+' '+esc(f.label)+'</label>'+
        '<div class="numwrap"><input class="num" id="'+f.key+'" type="number" inputmode="decimal" min="'+f.min+'" max="'+f.max+'" step="'+f.step+'" placeholder="'+esc(f.placeholder||'')+'">'+
        '<span class="unit">'+esc(f.unit)+'</span></div></div>'+
        '<input type="range" id="'+f.key+'_r" min="'+f.slider_min+'" max="'+f.slider_max+'" step="'+f.slider_step+'" value="'+f.slider_min+'" aria-label="'+esc(f.label)+' slider">'+
        '<div class="range">Valid range: '+f.min+' &ndash; '+f.max+' '+esc(f.unit)+'</div>';
    }
    grid.appendChild(box);
    if(f.kind!=='category'){
      var n=$(f.key), r=$(f.key+'_r'); paint(r);
      r.addEventListener('input',function(){ n.value=parseFloat(r.value).toString(); paint(r); clearBad(); updateStats(); });
      n.addEventListener('input',function(){
        var v=parseFloat(n.value);
        if(!isNaN(v)){ r.value=Math.min(f.slider_max,Math.max(f.slider_min,v)); paint(r); }
        clearBad(); updateStats();
      });
    }
  });

  /* ---- live health snapshot (general reference zones, NOT the model) ---- */
  var STATS=[
    {id:'bmi', key:'bmi', icon:'\u2696\uFE0F', title:'BMI', unit:'kg/m\u00B2', lo:10, hi:50, cuts:[18.5,25,30],
      zones:function(v){ return v<18.5?['Underweight','mid']:v<25?['Healthy range','']:v<30?['Overweight','mid']:['Obesity range','high']; },
      tip:'BMI classes: under 18.5 underweight, 18.5\u201324.9 healthy, 25\u201329.9 overweight, 30+ obesity.'},
    {id:'a1c', key:'HbA1c_level', icon:'\uD83E\uDE78', title:'HbA1c', unit:'%', lo:3.5, hi:9, cuts:[5.7,6.5],
      zones:function(v){ return v<5.7?['Normal range','']:v<6.5?['Prediabetes range','mid']:['Diabetes range','high']; },
      tip:'HbA1c reflects average blood sugar over ~3 months: under 5.7% normal, 5.7\u20136.4% prediabetes range, 6.5%+ diabetes range.'},
    {id:'glu', key:'blood_glucose_level', icon:'\uD83C\uDF6C', title:'Glucose', unit:'mg/dL', lo:80, hi:300, cuts:[100,126],
      zones:function(v){ return v<100?['Normal (fasting)','']:v<126?['Elevated (fasting)','mid']:['High (fasting)','high']; },
      tip:'Fasting reference: under 100 mg/dL normal, 100\u2013125 elevated, 126+ in the diabetes range. Non-fasting values run higher.'},
    {id:'rf', key:null, icon:'\uD83E\uDEC0', title:'Risk factors', unit:'of 2', lo:0, hi:2, cuts:[1,2],
      zones:function(v){ return v===0?['None reported','']:v===1?['1 reported','mid']:['2 reported','high']; },
      tip:'Counts hypertension and heart disease marked "Yes". Both are common conditions linked with diabetes.'}
  ];
  var sg=$('stats');
  STATS.forEach(function(s){
    var d=document.createElement('div'); d.className='stat'; d.id='st_'+s.id; d.tabIndex=0;
    d.innerHTML='<div class="k">'+s.icon+' '+s.title+'</div><div class="v" id="v_'+s.id+'">&mdash;<small>'+esc(s.unit)+'</small></div>'+
      '<span class="zone none" id="z_'+s.id+'">Waiting for input</span>'+
      '<div class="meter"><i></i><i></i><i></i><b id="m_'+s.id+'"></b></div><div class="tip">'+esc(s.tip)+'</div>';
    d.addEventListener('click',function(){ d.classList.toggle('open'); });
    d.addEventListener('keydown',function(e){ if(e.key==='Enter'||e.key===' '){ e.preventDefault(); d.classList.toggle('open'); } });
    sg.appendChild(d);
  });
  function radio(key){ var c=document.querySelector('input[name="'+key+'"]:checked'); return c?c.value:null; }
  function numVal(key){ var raw=$(key).value.trim().replace(',','.'); if(raw==='') return null; var v=Number(raw); return isFinite(v)?v:null; }
  function setStat(s,v,text){
    var vEl=$('v_'+s.id), z=$('z_'+s.id), m=$('m_'+s.id);
    if(v===null){ vEl.innerHTML='&mdash;<small>'+esc(s.unit)+'</small>'; z.textContent='Waiting for input'; z.className='zone none'; m.classList.remove('on'); return; }
    vEl.innerHTML=esc(text)+'<small>'+esc(s.unit)+'</small>';
    var zz=s.zones(v); z.textContent=zz[0]; z.className='zone '+zz[1];
    var pct=Math.min(100,Math.max(0,(v-s.lo)/(s.hi-s.lo)*100));
    m.style.left='calc('+pct+'% - 3px)'; m.classList.add('on');
  }
  function updateStats(){
    STATS.forEach(function(s){
      if(s.key){ var v=numVal(s.key); setStat(s,v,v===null?'':String(Math.round(v*100)/100)); }
      else {
        var h=radio('hypertension'), c=radio('heart_disease');
        if(h===null && c===null){ setStat(s,null,''); }
        else { var n=(h==='yes'?1:0)+(c==='yes'?1:0); setStat(s,n,String(n)); }
      }
    });
  }
  updateStats();

  /* ---- helpers ---- */
  function showBanner(msg){ banner.textContent='\uD83D\uDC99 '+msg; banner.classList.remove('show'); void banner.offsetWidth; banner.classList.add('show'); banner.scrollIntoView({behavior:'smooth',block:'center'}); }
  function bad(f,msg,focusEl){ $('f_'+f.key).classList.add('bad'); if(focusEl){ focusEl.focus({preventScroll:true}); } return {error:msg}; }

  /* client-side checks (the server validates everything again) */
  function validate(){
    var out={};
    for(var k=0;k<FIELDS.length;k++){
      var f=FIELDS[k];
      if(f.kind==='category'){
        var chosen=document.querySelector('input[name="'+f.key+'"]:checked');
        if(!chosen){ return bad(f,'Please choose '+f.label+'.',document.querySelector('input[name="'+f.key+'"]')); }
        out[f.key]=chosen.value; continue;
      }
      var inp=$(f.key), raw=inp.value.trim();
      if(raw===''){ return bad(f,'Please enter '+f.label+'.',inp); }
      var v=Number(raw.replace(',','.'));
      if(!isFinite(v)){ return bad(f,f.label+' must be a valid number.',inp); }
      if(v<f.min||v>f.max){ return bad(f,f.label+' must be between '+f.min+' and '+f.max+' '+f.unit+'.',inp); }
      out[f.key]=v;
    }
    return {values:out};
  }

  /* personalised notes from general reference ranges (not model output) */
  function notesFor(v){
    var n=[], a=v.HbA1c_level, g=v.blood_glucose_level, b=v.bmi;
    n.push([a>=6.5?'HbA1c of '+a+'% is in the diabetes range (6.5% or higher).':a>=5.7?'HbA1c of '+a+'% is in the prediabetes range (5.7\u20136.4%).':'HbA1c of '+a+'% is in the normal range (below 5.7%).', a<5.7]);
    n.push([g>=126?'Glucose of '+g+' mg/dL is high by fasting standards (126 or more).':g>=100?'Glucose of '+g+' mg/dL is slightly elevated by fasting standards (100\u2013125).':'Glucose of '+g+' mg/dL is in the normal fasting range (under 100).', g<100]);
    n.push([b>=30?'BMI of '+b+' is in the obesity range (30 or more).':b>=25?'BMI of '+b+' is in the overweight range (25\u201329.9).':b>=18.5?'BMI of '+b+' is in the healthy range (18.5\u201324.9).':'BMI of '+b+' is below the healthy range (under 18.5).', b>=18.5&&b<25]);
    return n;
  }

  function render(d, sent){
    var look=LOOK[d.category_key]||LOOK.diabetic;
    var res=$('res'); res.className='res '+look.cls;
    var g=$('resGif'), fb=$('resFb');
    fb.textContent=look.emoji; fb.style.display='none'; g.style.display='inline-block';
    g.onerror=function(){ g.style.display='none'; fb.style.display='block'; };
    g.src=look.gif;
    $('verdict').textContent=d.category;
    var diabetic=d.category_key==='diabetic';
    $('msg').textContent=diabetic
      ? 'The model sees a higher likelihood of diabetes for this profile. This is not a diagnosis. Please talk to a doctor and consider a confirmatory blood test.'
      : 'The model sees a low likelihood of diabetes for this profile. Keep up healthy habits, and have regular check-ups, especially if you have symptoms or a family history.';
    $('ringCap').textContent=diabetic?('Diabetes score: '+d.diabetic_probability+'%'):('Diabetes score: '+d.diabetic_probability+'% (low)');
    var fg=$('ringFg'); fg.style.strokeDashoffset=289;
    $('ringNum').textContent='0%';
    var html=''; d.inputs.forEach(function(x){ html+='<div class="chip"><small>'+esc(x.icon)+' '+esc(x.label)+'</small>'+esc(x.value)+'</div>'; });
    $('chips').innerHTML=html;
    var nh=''; notesFor(sent).forEach(function(x){ nh+='<li class="'+(x[1]?'ok':'')+'">'+esc(x[0])+'</li>'; }); $('notes').innerHTML=nh;
    $('result').classList.add('show');
    setTimeout(function(){
      fg.style.strokeDashoffset=289*(1-d.confidence/100);
      var t0=performance.now();
      (function tick(t){ var p=Math.min(1,(t-t0)/1200); $('ringNum').textContent=(d.confidence*p).toFixed(1)+'%'; if(p<1){ requestAnimationFrame(tick); } })(t0);
    },120);
    setTimeout(function(){ $('result').scrollIntoView({behavior:'smooth',block:'start'}); },150);
  }

  /* ---- submit ---- */
  $('form').addEventListener('submit',function(e){
    e.preventDefault(); clearBad();
    var chk=validate();
    if(chk.error){ showBanner(chk.error); return; }
    $('result').classList.remove('show');
    $('loader').classList.add('show');
    var go=$('go'); go.disabled=true; go.classList.add('loading'); $('goText').textContent='Analysing...';
    var t0=Date.now();

    fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(chk.values)})
      .then(function(r){ return r.json().then(function(j){ return {ok:r.ok,data:j}; },function(){ return {ok:false,data:{error:'Unexpected response from the server.'}}; }); })
      .then(function(res){
        setTimeout(function(){
          $('loader').classList.remove('show');
          if(res.ok){ render(res.data, chk.values); } else { showBanner(res.data.error||'Something went wrong. Please try again.'); }
        },Math.max(0,1000-(Date.now()-t0)));
      })
      .catch(function(){
        $('loader').classList.remove('show');
        showBanner('Could not reach the server. Please check your connection and try again.');
      })
      .then(function(){ setTimeout(function(){ go.disabled=false; go.classList.remove('loading'); $('goText').innerHTML='\u2728 Predict Diabetes Risk'; },1050); });
  });

  $('reset').addEventListener('click',function(){
    FIELDS.forEach(function(f){
      if(f.kind==='category'){ document.querySelectorAll('input[name="'+f.key+'"]').forEach(function(r){ r.checked=false; }); }
      else { $(f.key).value=''; $(f.key+'_r').value=f.slider_min; paint($(f.key+'_r')); }
    });
    clearBad(); $('result').classList.remove('show'); updateStats(); window.scrollTo({top:0,behavior:'smooth'});
  });
})();
</script>
</body>
</html>
"""

# --------------------------------------------------------------------------
# 7. Entry point (Render provides PORT; production uses gunicorn, see top)
# --------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port, debug=False)
