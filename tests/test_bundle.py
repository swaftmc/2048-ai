import base64
import io
import json
import re
import tarfile

import pytest

from tools.bundle_notebook import bundle


@pytest.mark.parametrize("name", ["kaggle_distill", "kaggle_ntuple", "kaggle_train"])
def test_bundled_notebook_carries_the_code(tmp_path, name):
    out = tmp_path / "n.ipynb"
    bundle(f"notebooks/{name}.ipynb", str(out))
    text = "\n".join("".join(c["source"]) for c in json.loads(out.read_text())["cells"])
    assert "'git', 'clone'" not in text
    code = re.search(r"CODE = '([^']+)'", text).group(1)
    names = tarfile.open(fileobj=io.BytesIO(base64.b64decode(code)), mode="r:gz").getnames()
    assert {"ai2048/distill.py", "ntuple/ntuple.cpp", "web/app.js", "tools/build_web.py"} <= set(names)
