"""Static website build (GitHub Pages).

The site is a React + ECharts app (``web/``) on precomputed JSON, with the Rust strategy
engine compiled to WebAssembly for in-browser what-ifs (``core/f1core-wasm``):

    python -m f1strat site            # -> site/  (export data, build wasm + app, copy)

Steps: ``python -m f1strat web`` (data + grids) → ``wasm-pack build`` (engine) →
``npm run build`` (app) → copy ``web/dist`` to ``site/`` with ``.nojekyll`` and a 404 page.
The Streamlit app (``streamlit run app.py``) remains the local workbench.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from . import config

WEB = config.ROOT / "web"
WASM_CRATE = config.ROOT / "core" / "f1core-wasm"


def _run(cmd: list[str], cwd: Path) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True, shell=(cmd[0] in ("npm", "npx")))


def build_site(out_dir: Path, data: bool = True, wasm: bool = True) -> Path:
    out_dir = Path(out_dir)
    if data:
        from .webexport import build_web_data
        build_web_data()
    if wasm:
        _run(["wasm-pack", "build", "--target", "web", "--release", "--out-dir", "../../web/src/engine/pkg", "--no-pack"],
             WASM_CRATE)
    if not (WEB / "node_modules").exists():
        _run(["npm", "install", "--no-audit", "--no-fund"], WEB)
    _run(["npm", "run", "build"], WEB)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(WEB / "dist", out_dir)
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    # hash routing means every page is index.html; send stray paths home
    (out_dir / "404.html").write_text(
        "<!doctype html><meta charset='utf-8'><script>"
        "var p=location.pathname.split('/');"
        "location.replace(location.hostname.endsWith('github.io') ? '/' + p[1] + '/' : '/');"
        "</script>", encoding="utf-8")
    size = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file()) / 1e6
    print(f"built {out_dir} ({size:.0f} MB incl. data)")
    return out_dir
