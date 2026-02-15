import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
import yaml
from sklearn.metrics import accuracy_score

from koa.data.classes import infer_classes_from_dataset, load_classes, save_classes
from koa.data.splits import create_splits_csv, load_splits_csv
from koa.data.transforms import tf_preprocess_from_path
from koa.utils.latest import update_latest_copy, update_latest_symlink


def build_datasets(df, split, image_size, batch_size):
    sdf = df[df["split"] == split].copy()
    paths = sdf["filepath"].astype(str).to_list()
    labels = sdf["label"].astype(np.int32).to_numpy()

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if split == "train":
        ds = ds.shuffle(len(paths), seed=42, reshuffle_each_iteration=True)
    ds = ds.map(
        lambda p, l: tf_preprocess_from_path(p, l, image_size=image_size),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(input_shape, num_classes):
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Conv2D(128, (3, 3), input_shape=input_shape))
    model.add(tf.keras.layers.Activation("relu"))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2, 2)))

    model.add(tf.keras.layers.Conv2D(64, (3, 3)))
    model.add(tf.keras.layers.Activation("relu"))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2, 2)))

    model.add(tf.keras.layers.Conv2D(32, (3, 3)))
    model.add(tf.keras.layers.Activation("relu"))
    model.add(tf.keras.layers.MaxPooling2D(pool_size=(2, 2)))

    model.add(tf.keras.layers.Flatten())
    model.add(tf.keras.layers.Dropout(0.2))
    model.add(tf.keras.layers.Dense(128, activation="relu"))
    model.add(tf.keras.layers.Dropout(0.1))
    model.add(tf.keras.layers.Dense(64, activation="relu"))
    model.add(tf.keras.layers.Dense(num_classes, activation="softmax"))
    return model


def _save_metrics(metrics_dict, out_prefix):
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    with (out_prefix.with_suffix(".json")).open("w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=2)

    headers = list(metrics_dict.keys())
    values = [metrics_dict[k] for k in headers]
    with (out_prefix.with_suffix(".csv")).open("w", encoding="utf-8") as f:
        f.write(",".join(headers) + "\n")
        f.write(",".join(str(v) for v in values) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tf.keras.utils.set_random_seed(cfg["run"]["seed"])

    data_root = cfg["data"]["root_dir"]
    classes_json = cfg["data"]["classes_json"]
    splits_csv = cfg["data"]["splits_csv"]

    if not Path(classes_json).exists():
        inferred = infer_classes_from_dataset(data_root)
        save_classes(classes_json, inferred)
    classes = load_classes(classes_json)

    if not Path(splits_csv).exists():
        create_splits_csv(
            data_root=data_root,
            out_csv=splits_csv,
            val_size=cfg["data"]["val_size"],
            test_size=cfg["data"]["test_size"],
            seed=cfg["run"]["seed"],
        )

    df = load_splits_csv(splits_csv)
    class_to_idx = {name: i for i, name in enumerate(classes)}
    df["label"] = df["class_name"].map(class_to_idx)

    image_size = cfg["data"]["image_size"]
    channels = cfg["data"]["channels"]
    batch_size = cfg["train"]["batch_size"]

    train_ds = build_datasets(df, "train", image_size=image_size, batch_size=batch_size)
    val_ds = build_datasets(df, "val", image_size=image_size, batch_size=batch_size)
    test_ds = build_datasets(df, "test", image_size=image_size, batch_size=batch_size)

    model = build_model((image_size, image_size, channels), num_classes=len(classes))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg["train"]["learning_rate"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg["artifacts"]["runs_root"]) / f"{ts}_{cfg['run']['name']}"
    run_dir.mkdir(parents=True, exist_ok=True)

    with (run_dir / "config_snapshot.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    callbacks = [
        tf.keras.callbacks.TensorBoard(log_dir=str(run_dir / "logs")),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(run_dir / "model_best.keras"),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=cfg["train"]["early_stopping_patience"],
            restore_best_weights=True,
        ),
        tf.keras.callbacks.CSVLogger(str(run_dir / "history.csv")),
    ]

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg["train"]["epochs"],
        callbacks=callbacks,
        verbose=1,
    )

    model.save(run_dir / "model_last.keras")

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)

    # explicit metrics export
    _save_metrics(
        {"loss": float(val_loss), "accuracy": float(val_acc)},
        Path(cfg["reports"]["metrics_dir"]) / "val",
    )
    _save_metrics(
        {"loss": float(test_loss), "accuracy": float(test_acc)},
        Path(cfg["reports"]["metrics_dir"]) / "test",
    )

    # train accuracy on final model for report parity
    y_true = []
    y_pred = []
    for batch_x, batch_y in train_ds:
        probs = model.predict(batch_x, verbose=0)
        pred = np.argmax(probs, axis=1)
        y_true.extend(batch_y.numpy().tolist())
        y_pred.extend(pred.tolist())
    _save_metrics(
        {"accuracy": float(accuracy_score(y_true, y_pred))},
        Path(cfg["reports"]["metrics_dir"]) / "train",
    )

    if not update_latest_symlink(cfg["artifacts"]["runs_root"]):
        update_latest_copy(cfg["artifacts"]["runs_root"])


if __name__ == "__main__":
    main()
