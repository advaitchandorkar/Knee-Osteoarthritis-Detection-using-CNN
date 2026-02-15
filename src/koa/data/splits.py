import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

PATTERN = re.compile(r"(patient[_-]?\d+|pt[_-]?\d+|id[_-]?\d+)", re.IGNORECASE)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _infer_group_id(filepath: str):
    stem = Path(filepath).stem
    match = PATTERN.search(stem)
    return match.group(1).lower() if match else None


def create_splits_csv(
    data_root: str,
    out_csv: str = "data/metadata/splits.csv",
    val_size: float = 0.2,
    test_size: float = 0.1,
    seed: int = 42,
):
    data_root = Path(data_root)
    class_dirs = sorted([p for p in data_root.iterdir() if p.is_dir()])
    class_to_idx = {d.name: i for i, d in enumerate(class_dirs)}

    rows = []
    for d in class_dirs:
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                rows.append(
                    {
                        "filepath": str(p),
                        "class_name": d.name,
                        "label": class_to_idx[d.name],
                        "group_id": _infer_group_id(str(p)),
                    }
                )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No images found under {data_root}")

    has_group_tokens = df["group_id"].notna().any()

    if has_group_tokens:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        trva_idx, test_idx = next(gss.split(df, df["label"], groups=df["group_id"]))
        trva_df, test_df = df.iloc[trva_idx].copy(), df.iloc[test_idx].copy()

        val_rel = val_size / (1.0 - test_size)
        gss2 = GroupShuffleSplit(n_splits=1, test_size=val_rel, random_state=seed)
        tr_idx, va_idx = next(
            gss2.split(trva_df, trva_df["label"], groups=trva_df["group_id"])
        )
        train_df, val_df = trva_df.iloc[tr_idx].copy(), trva_df.iloc[va_idx].copy()
    else:
        trva_df, test_df = train_test_split(
            df, test_size=test_size, stratify=df["label"], random_state=seed
        )
        val_rel = val_size / (1.0 - test_size)
        train_df, val_df = train_test_split(
            trva_df,
            test_size=val_rel,
            stratify=trva_df["label"],
            random_state=seed,
        )

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    out_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return out_df


def load_splits_csv(path: str = "data/metadata/splits.csv"):
    return pd.read_csv(path)
