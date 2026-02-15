import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import yaml

from koa.data.classes import load_classes
from koa.data.transforms import preprocess_for_inference


def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_model_path(cfg):
    model_path = Path(cfg["model_path"])
    if model_path.exists():
        return model_path

    latest_txt = Path("artifacts/runs/LATEST.txt")
    if latest_txt.exists():
        run_path = Path(latest_txt.read_text(encoding="utf-8").strip())
        candidate = run_path / "model_best.keras"
        if candidate.exists():
            return candidate

    raise FileNotFoundError(f"Model not found: {model_path}")


def predict_path(model, img_path: Path, classes, image_size):
    x = preprocess_for_inference(str(img_path), image_size=image_size)
    p = model.predict(x, verbose=0)
    idx = int(np.argmax(p, axis=-1)[0])
    return {
        "image_path": str(img_path),
        "pred_idx": idx,
        "pred_label": classes[idx],
        "confidence": float(np.max(p)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    classes = load_classes(cfg["classes_json"])
    model = tf.keras.models.load_model(resolve_model_path(cfg))

    input_path = Path(args.input)
    image_size = int(cfg["image_size"])

    if input_path.is_file():
        print(predict_path(model, input_path, classes, image_size))
        return

    rows = []
    for p in sorted(input_path.rglob("*")):
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
            rows.append(predict_path(model, p, classes, image_size))

    df = pd.DataFrame(rows)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
