import json
from pathlib import Path
from typing import List


def infer_classes_from_dataset(root_dir: str) -> List[str]:
    root = Path(root_dir)
    classes = sorted([p.name for p in root.iterdir() if p.is_dir()])
    return classes


def save_classes(path: str, classes: List[str]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(classes, f, indent=2)


def load_classes(path: str) -> List[str]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
        raise ValueError("classes.json must be a JSON list of class name strings")
    return data
