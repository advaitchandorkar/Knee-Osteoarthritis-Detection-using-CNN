from pathlib import Path

_pkg_dir = Path(__file__).resolve().parent
_src_koa = _pkg_dir.parent / "src" / "koa"

if _src_koa.exists():
    __path__.append(str(_src_koa))
