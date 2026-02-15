# Knee OA Project (TensorFlow/Keras + Flask)

## Run Flask Demo
```bash
python app.py
```

## Train
```bash
python -m koa.training.train --config configs/train_baseline.yaml
```

## Infer
```bash
python -m koa.inference.infer --config configs/infer.yaml --input <image_or_folder>
```

## Notes on Splits and Leakage
- Splits are saved to `data/metadata/splits.csv`.
- If filename patient-like tokens are detected (`patient123`, `pt_45`, `id-77`), group split is used.
- If no patient-like tokens are found, stratified image-level split is used.
- Disclaimer: without true patient IDs, patient-level leakage cannot be guaranteed.

## Class Order Source of Truth
- Class order is stored in `data/metadata/classes.json`.
- Training, inference, and Flask all load classes from this file.
