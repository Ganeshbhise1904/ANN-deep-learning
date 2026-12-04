"""
ANN Prediction App (Flask) - ready for Render deployment.

Uses your EXISTING pickled Keras ANN model. No training happens here.

>>> EDIT ONLY THE "CONFIG" SECTION BELOW <<<
"""

import os

# Must be set BEFORE anything imports keras / tensorflow
os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import logging
import pickle

import numpy as np
from flask import Flask, jsonify, render_template_string, request

# =============================================================================
# CONFIG  (edit this section to match your trained model)
# =============================================================================

APP_TITLE = "ANN Prediction App"
APP_SUBTITLE = "Enter the details below to get a prediction from the trained model."

# --- Pickle files -------------------------------------------------------------
MODEL_PATH = "ANN.pkl"      # your Keras ANN model (found in your upload)
SCALER_PATH = None          # e.g. "scaler.pkl" if you saved one, else keep None

# --- Output -------------------------------------------------------------------
THRESHOLD = 0.5             # prob >= THRESHOLD  -> class 1
LABEL_0 = "Class 0"         # e.g. "Will Not Churn"
LABEL_1 = "Class 1"         # e.g. "Will Churn"

# --- Input features (EXACT ORDER used in training; model expects 10) ----------
# Numeric feature:
#   {"name": "age", "label": "Age", "type": "number", "step": "1", "min": 0, "max": 120}
# Categorical feature (the number is what the model was trained on):
#   {"name": "gender", "label": "Gender", "type": "select",
#    "options": {"Male": 0, "Female": 1}}
FEATURES = [
    {"name": "feature_1",  "label": "Feature 1",  "type": "number", "step": "any"},
    {"name": "feature_2",  "label": "Feature 2",  "type": "number", "step": "any"},
    {"name": "feature_3",  "label": "Feature 3",  "type": "number", "step": "any"},
    {"name": "feature_4",  "label": "Feature 4",  "type": "number", "step": "any"},
    {"name": "feature_5",  "label": "Feature 5",  "type": "number", "step": "any"},
    {"name": "feature_6",  "label": "Feature 6",  "type": "number", "step": "any"},
    {"name": "feature_7",  "label": "Feature 7",  "type": "number", "step": "any"},
    {"name": "feature_8",  "label": "Feature 8",  "type": "number", "step": "any"},
    {"name": "feature_9",  "label": "Feature 9",  "type": "number", "step": "any"},
    {"name": "feature_10", "label": "Feature 10", "type": "number", "step": "any"},
]

# =============================================================================
# END OF CONFIG
# =============================================================================

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ann-app")

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL = None
SCALER = None
LOAD_ERROR = None


def _load_pickle(filename):
    path = filename if os.path.isabs(filename) else os.path.join(BASE_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {filename}")
    with open(path, "rb") as f:
        return pickle.load(f)


def load_artifacts():
    """Load the saved model (and optional scaler) once at startup."""
    global MODEL, SCALER, LOAD_ERROR
    try:
        MODEL = _load_pickle(MODEL_PATH)
        log.info("Model loaded from %s", MODEL_PATH)

        expected = getattr(MODEL, "input_shape", None)
        if expected and expected[-1] and expected[-1] != len(FEATURES):
            raise ValueError(
                f"Model expects {expected[-1]} input features but FEATURES "
                f"lists {len(FEATURES)}. Fix the FEATURES list in app.py."
            )

        if SCALER_PATH:
            SCALER = _load_pickle(SCALER_PATH)
            log.info("Scaler loaded from %s", SCALER_PATH)
        LOAD_ERROR = None
    except Exception as exc:  # keep the app alive so the page can show the problem
        LOAD_ERROR = f"{type(exc).__name__}: {exc}"
        log.exception("Failed to load model files")


def parse_inputs(form):
    """Validate form values and return (values_list, errors_dict)."""
    values, errors = [], {}
    for feat in FEATURES:
        name, label = feat["name"], feat["label"]
        raw = (form.get(name) or "").strip()
        if raw == "":
            errors[name] = f"{label} is required."
            continue
        try:
            if feat["type"] == "select":
                if raw not in feat["options"]:
                    raise ValueError("invalid choice")
                value = float(feat["options"][raw])
            else:
                value = float(raw)
                if not np.isfinite(value):
                    raise ValueError("not finite")
                if "min" in feat and value < feat["min"]:
                    errors[name] = f"{label} must be at least {feat['min']}."
                    continue
                if "max" in feat and value > feat["max"]:
                    errors[name] = f"{label} must be at most {feat['max']}."
                    continue
            values.append(value)
        except (ValueError, TypeError):
            errors[name] = f"Enter a valid value for {label}."
    return values, errors


def run_prediction(values):
    """Apply the saved preprocessing, then predict with the saved ANN."""
    x = np.array(values, dtype="float64").reshape(1, -1)
    if SCALER is not None:
        x = SCALER.transform(x)
    x = np.asarray(x, dtype="float32")
    raw = MODEL.predict(x, verbose=0)
    prob = float(np.ravel(raw)[0])
    label_id = int(prob >= THRESHOLD)
    return {
        "label": LABEL_1 if label_id == 1 else LABEL_0,
        "class_id": label_id,
        "probability": prob,
        "confidence": prob if label_id == 1 else 1.0 - prob,
    }


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<style>
  :root {
    --bg:#f4f6fb; --card:#ffffff; --text:#1c2333; --muted:#667085;
    --border:#d9deea; --accent:#4f46e5; --accent-h:#4338ca;
    --ok:#067647; --ok-bg:#ecfdf3; --bad:#b42318; --bad-bg:#fef3f2;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg:#0e1117; --card:#171b24; --text:#e7eaf2; --muted:#98a2b3;
      --border:#2a3040; --accent:#6366f1; --accent-h:#818cf8;
      --ok:#6ce9a6; --ok-bg:#0b2a1c; --bad:#fda29b; --bad-bg:#2d1210;
    }
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
         background:var(--bg); color:var(--text); }
  .wrap { max-width:760px; margin:0 auto; padding:32px 16px 48px; }
  h1 { margin:0 0 6px; font-size:1.7rem; }
  .sub { margin:0 0 24px; color:var(--muted); }
  .card { background:var(--card); border:1px solid var(--border);
          border-radius:14px; padding:24px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:16px; }
  label { display:block; font-size:.85rem; font-weight:600; margin-bottom:6px; }
  input, select { width:100%; padding:10px 12px; border-radius:8px;
                  border:1px solid var(--border); background:var(--bg);
                  color:var(--text); font-size:1rem; }
  input:focus, select:focus { outline:2px solid var(--accent); border-color:transparent; }
  .err { color:var(--bad); font-size:.8rem; margin-top:4px; }
  .actions { margin-top:22px; display:flex; gap:12px; }
  button { padding:11px 22px; border:0; border-radius:8px; font-size:1rem;
           font-weight:600; cursor:pointer; background:var(--accent); color:#fff; }
  button:hover { background:var(--accent-h); }
  button.ghost { background:transparent; color:var(--text); border:1px solid var(--border); }
  .banner { padding:12px 14px; border-radius:10px; margin-bottom:18px;
            background:var(--bad-bg); color:var(--bad); font-size:.95rem; }
  .result { margin-top:22px; padding:18px; border-radius:12px;
            background:var(--ok-bg); color:var(--ok); }
  .result h2 { margin:0 0 6px; font-size:1.3rem; }
  .result p { margin:2px 0; }
  .bar { height:8px; border-radius:6px; background:var(--border); margin-top:10px; overflow:hidden; }
  .bar > span { display:block; height:100%; background:var(--accent); }
</style>
</head>
<body>
<div class="wrap">
  <h1>{{ title }}</h1>
  <p class="sub">{{ subtitle }}</p>

  <div class="card">
    {% if load_error %}
      <div class="banner"><strong>Model could not be loaded.</strong><br>{{ load_error }}</div>
    {% endif %}
    {% if error %}
      <div class="banner">{{ error }}</div>
    {% endif %}

    <form method="post" action="/predict" novalidate>
      <div class="grid">
        {% for f in features %}
        <div>
          <label for="{{ f.name }}">{{ f.label }}</label>
          {% if f.type == "select" %}
            <select id="{{ f.name }}" name="{{ f.name }}" required>
              <option value="" disabled {% if not form.get(f.name) %}selected{% endif %}>Select…</option>
              {% for opt in f.options %}
                <option value="{{ opt }}" {% if form.get(f.name) == opt %}selected{% endif %}>{{ opt }}</option>
              {% endfor %}
            </select>
          {% else %}
            <input id="{{ f.name }}" name="{{ f.name }}" type="number" required
                   step="{{ f.get('step', 'any') }}"
                   {% if 'min' in f %}min="{{ f.min }}"{% endif %}
                   {% if 'max' in f %}max="{{ f.max }}"{% endif %}
                   value="{{ form.get(f.name, '') }}">
          {% endif %}
          {% if field_errors.get(f.name) %}<div class="err">{{ field_errors[f.name] }}</div>{% endif %}
        </div>
        {% endfor %}
      </div>
      <div class="actions">
        <button type="submit">Predict</button>
        <button type="button" class="ghost" onclick="window.location='/'">Reset</button>
      </div>
    </form>

    {% if result %}
      <div class="result">
        <h2>Prediction: {{ result.label }}</h2>
        <p>Probability of {{ label_1 }}: {{ "%.2f"|format(result.probability * 100) }}%</p>
        <p>Model confidence: {{ "%.2f"|format(result.confidence * 100) }}%</p>
        <div class="bar"><span style="width: {{ '%.1f'|format(result.probability * 100) }}%"></span></div>
      </div>
    {% endif %}
  </div>
</div>
</body>
</html>
"""


def render_page(form=None, result=None, error=None, field_errors=None, status=200):
    # Jinja needs plain lists of option names for selects
    feats = []
    for f in FEATURES:
        item = dict(f)
        if f["type"] == "select":
            item["options"] = list(f["options"].keys())
        feats.append(item)
    html = render_template_string(
        PAGE,
        title=APP_TITLE,
        subtitle=APP_SUBTITLE,
        features=feats,
        form=form or {},
        result=result,
        error=error,
        field_errors=field_errors or {},
        load_error=LOAD_ERROR,
        label_1=LABEL_1,
    )
    return html, status


@app.route("/", methods=["GET"])
def index():
    return render_page()


@app.route("/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return render_page(form=request.form, error="The model is not available.", status=503)

    values, field_errors = parse_inputs(request.form)
    if field_errors:
        return render_page(form=request.form, field_errors=field_errors,
                           error="Please fix the highlighted fields.", status=400)
    try:
        result = run_prediction(values)
        return render_page(form=request.form, result=result)
    except Exception as exc:
        log.exception("Prediction failed")
        return render_page(form=request.form,
                           error=f"Prediction failed: {type(exc).__name__}: {exc}",
                           status=500)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON API: POST {"feature_1": 1, ...} -> prediction."""
    if MODEL is None:
        return jsonify(error="Model not loaded", detail=LOAD_ERROR), 503
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object."), 400
    values, field_errors = parse_inputs({k: str(v) for k, v in payload.items()})
    if field_errors:
        return jsonify(error="Invalid input", fields=field_errors), 400
    try:
        return jsonify(run_prediction(values))
    except Exception as exc:
        log.exception("API prediction failed")
        return jsonify(error=f"{type(exc).__name__}: {exc}"), 500


@app.route("/health", methods=["GET"])
def health():
    ok = MODEL is not None
    return jsonify(status="ok" if ok else "error", model_loaded=ok, detail=LOAD_ERROR), (200 if ok else 503)


# Load once at import time so gunicorn workers have the model ready
load_artifacts()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
