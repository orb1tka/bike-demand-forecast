"""Fetch the original UCI archive once, or verify a local copy."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SHA256 = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"


def archive():
    path = ROOT / "data" / "bike.zip"
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(URL, timeout=180) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError(f"Unexpected data in {path.name}. Check the UCI release.")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
    return path
