import os
from pathlib import Path
from shutil import copy2


def _list_run_dirs(runs_root: Path):
    return sorted(
        [d for d in runs_root.iterdir() if d.is_dir() and d.name != "latest"],
        key=lambda d: d.stat().st_mtime,
    )


def update_latest_symlink(runs_root: str) -> bool:
    root = Path(runs_root)
    root.mkdir(parents=True, exist_ok=True)
    run_dirs = _list_run_dirs(root)
    if not run_dirs:
        return False

    newest = run_dirs[-1]
    latest = root / "latest"

    try:
        if latest.exists() or latest.is_symlink():
            if latest.is_symlink() or latest.is_file():
                latest.unlink()
            else:
                for p in latest.iterdir():
                    if p.is_file() or p.is_symlink():
                        p.unlink()
                latest.rmdir()
        os.symlink(newest.resolve(), latest, target_is_directory=True)
        (root / "LATEST.txt").write_text(str(newest.resolve()), encoding="utf-8")
        return True
    except OSError:
        return False


def update_latest_copy(runs_root: str) -> str:
    root = Path(runs_root)
    root.mkdir(parents=True, exist_ok=True)
    run_dirs = _list_run_dirs(root)
    if not run_dirs:
        raise ValueError(f"No run directories found in {runs_root}")

    newest = run_dirs[-1]
    latest_txt = root / "LATEST.txt"
    latest_txt.write_text(str(newest.resolve()), encoding="utf-8")

    src_best = newest / "model_best.keras"
    dst_best = root / "latest_model_best.keras"
    if src_best.exists():
        copy2(src_best, dst_best)

    return str(newest.resolve())
