"""Assemble the static project site into _site/ (used locally and by .github/workflows/pages.yml).

Copies site/ (HTML, CSS, js/, data/) and figures/*.png, then fills in the {{REPO_URL}} and
{{BUILD_DATE}} placeholders. Standard library only, so CI needs no Python dependencies.

    python scripts/build_site.py                 # repo URL from $GITHUB_REPOSITORY or a default
    python -m http.server 8765 --directory _site # then open http://localhost:8765
"""
from __future__ import annotations

import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "site"
OUT = ROOT / "_site"
DEFAULT_REPO = "PelgyeDorji/spin-ml"


def build() -> Path:
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns("tests"))
    (OUT / "figures").mkdir(exist_ok=True)
    for png in sorted((ROOT / "figures").glob("*.png")):
        shutil.copy2(png, OUT / "figures" / png.name)

    repo_url = f"https://github.com/{os.environ.get('GITHUB_REPOSITORY', DEFAULT_REPO)}"
    build_date = datetime.now(timezone.utc).strftime("%d %b %Y")
    index = OUT / "index.html"
    html = index.read_text(encoding="utf-8")
    html = html.replace("{{REPO_URL}}", repo_url).replace("{{BUILD_DATE}}", build_date)
    if "{{" in html:
        raise SystemExit("build_site: unreplaced placeholder left in index.html")
    index.write_text(html, encoding="utf-8")
    (OUT / ".nojekyll").touch()
    return OUT


if __name__ == "__main__":
    out = build()
    n = sum(1 for p in out.rglob("*") if p.is_file())
    print(f"built {out.relative_to(ROOT)} ({n} files)")
