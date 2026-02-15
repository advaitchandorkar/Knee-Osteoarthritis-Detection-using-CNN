from pathlib import Path

from flask import Flask, render_template, request
import tensorflow as tf
import yaml

from koa.data.classes import load_classes
from koa.data.transforms import preprocess_for_inference

PROJECT_ROOT = Path(__file__).resolve().parents[3]
TEMPLATES_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"

app = Flask(__name__, template_folder=str(TEMPLATES_DIR), static_folder=str(STATIC_DIR))


def _load_infer_config():
    cfg_path = PROJECT_ROOT / "configs" / "infer.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_model_path(raw_path: str) -> Path:
    candidate = PROJECT_ROOT / raw_path
    if candidate.exists():
        return candidate

    latest_txt = PROJECT_ROOT / "artifacts" / "runs" / "LATEST.txt"
    if latest_txt.exists():
        run_path = Path(latest_txt.read_text(encoding="utf-8").strip())
        best = run_path / "model_best.keras"
        if best.exists():
            return best

    fallback_h5 = PROJECT_ROOT / "model.h5"
    if fallback_h5.exists():
        return fallback_h5

    raise FileNotFoundError(f"No model found for configured path: {raw_path}")


INFER_CFG = _load_infer_config()
CLASSES = load_classes(str(PROJECT_ROOT / INFER_CFG["classes_json"]))
IMG_SIZE = int(INFER_CFG["image_size"])
MODEL = tf.keras.models.load_model(_resolve_model_path(INFER_CFG["model_path"]))

UPLOAD_DIR = PROJECT_ROOT / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def predict_label(img_path: str) -> str:
    x = preprocess_for_inference(img_path, image_size=IMG_SIZE)
    probs = MODEL.predict(x, verbose=0)
    pred_idx = int(probs.argmax(axis=-1)[0])
    return CLASSES[pred_idx]


def perform_sentiment_analysis(q1, q2, q3):
    result = {}

    if q1 >= 5:
        result["q1"] = "Your knee pain is severe. It's advisable to consult a doctor."
    else:
        result["q1"] = "Your knee pain is within a manageable range."

    if "often" in q2.lower():
        result["q2"] = "You are experiencing knee stiffness frequently. Consider consulting a doctor."
    else:
        result["q2"] = "Your knee stiffness seems manageable."

    if "difficulty" in q3.lower() or "affecting" in q3.lower():
        result["q3"] = "Knee osteoarthritis is significantly impacting your daily activities. Regular exercise and consulting a doctor are advisable."
    else:
        result["q3"] = "Your knee osteoarthritis does not seem to severely affect your daily activities."

    return result


@app.route("/", methods=["GET", "POST"])
def main():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def upload():
    if request.method == "POST":
        img = request.files["file"]
        img_path = str(UPLOAD_DIR / img.filename)
        img.save(img_path)
        p = predict_label(img_path)
        return str(p).upper()


@app.route("/questionnaire", methods=["GET", "POST"])
def questionnaire():
    if request.method == "POST":
        q1 = int(request.form["q1"])
        q2 = request.form["q2"]
        q3 = request.form["q3"]
        result = perform_sentiment_analysis(q1, q2, q3)
        return render_template("questions.html", result=result)
    return render_template("questions.html", result=None)


if __name__ == "__main__":
    app.run(debug=True)
