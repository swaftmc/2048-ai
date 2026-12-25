"""Bundle the web app into ONE self-contained html file (works offline, double-click to open).

    python tools/build_web.py                       # dist/2048.html, no neural net bundled
    python tools/build_web.py runs/a/model.json     # ...with that model bundled
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build(model: str | None, out: str) -> Path:
    web = ROOT / "web"
    html = (web / "index.html").read_text()
    css = f"<style>\n{(web / 'style.css').read_text()}\n</style>"
    html = re.sub(r"<!--STYLE-->.*?<!--/STYLE-->", lambda m: css, html, flags=re.S)
    parts = []
    if model:
        parts.append(f"<script>window.AI2048_MODEL = {Path(model).read_text().strip()};</script>")
    for name in ("game.js", "search.js", "nn.js", "ntuple.js", "app.js"):
        parts.append(f"<script>\n{(web / name).read_text()}\n</script>")
    scripts = "\n".join(parts)
    html = re.sub(r"<!--SCRIPTS-->.*?<!--/SCRIPTS-->", lambda m: scripts, html, flags=re.S)
    tag = hashlib.sha256(html.encode()).hexdigest()[:6]  # shown on the page: tells an old copy from a new one
    html = html.replace("<!--BUILD-->", f"Page build {tag}.")
    dest = Path(out) if Path(out).is_absolute() else ROOT / out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(html)
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="model.json to bundle (optional)")
    ap.add_argument("--out", default="dist/2048.html")
    a = ap.parse_args()
    d = build(a.model, a.out)
    print(f"wrote {d} ({d.stat().st_size / 1024:.0f} KB)")
