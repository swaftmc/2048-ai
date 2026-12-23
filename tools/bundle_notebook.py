"""Pack this repo's code into a Kaggle notebook, so the run needs no access to GitHub.

    python tools/bundle_notebook.py notebooks/kaggle_distill.ipynb out.ipynb

The notebook's `git clone` line is replaced by unpacking an embedded copy of the local code.
"""
import base64
import io
import json
import re
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIRS = ("ai2048", "ntuple", "tools", "web", "tests", "notebooks")
SUFFIXES = {".py", ".cpp", ".js", ".html", ".css", ".ipynb"}
CLONE = re.compile(r"^(\s*)subprocess\.run\(\['git', 'clone'.*$", re.M)


def archive() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for d in DIRS:
            for f in sorted((ROOT / d).rglob("*")):
                if f.is_file() and f.suffix in SUFFIXES:
                    tar.add(f, f.relative_to(ROOT).as_posix())
    return base64.b64encode(buf.getvalue()).decode()


def bundle(src: str, dst: str) -> None:
    nb = json.loads(Path(src).read_text(encoding="utf-8"))
    code = archive()
    found = 0
    for cell in nb["cells"]:
        text = "".join(cell["source"])
        if cell["cell_type"] != "code" or not CLONE.search(text):
            continue
        unpack = (
            r"\1import base64, io, tarfile\n"
            r"\1tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode='r:gz')"
            r".extractall('/kaggle/working/2048-ai')"
        )
        cell["source"] = (f"CODE = '{code}'\n" + CLONE.sub(unpack, text)).splitlines(True)
        found += 1
    assert found == 1, f"expected one git clone line in {src}, found {found}"
    Path(dst).write_text(json.dumps(nb, indent=1), encoding="utf-8")


if __name__ == "__main__":
    bundle(*sys.argv[1:])
