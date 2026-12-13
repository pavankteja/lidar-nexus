"""Download the exported PointPillars ONNX model into models/."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASE = "https://github.com/pavankteja/lidar-nexus/releases/download/v1.0"
FILES = {
    "pointpillars.onnx": "33607d5d066c2cef91c782efe9643d2ddf49197f9c5f097009caab03fb70799d",
    "pointpillars.json": "a3d95cf8feab3c95c6d58b99580e46c1ece64c9ac6d10d3fd1e65930c53f88f7",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=RELEASE)
    args = ap.parse_args()

    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    for name, digest in FILES.items():
        dest = models / name
        if dest.exists() and sha256(dest) == digest:
            print(f"{name} ok")
            continue
        print(f"downloading {name}")
        urllib.request.urlretrieve(f"{args.base_url}/{name}", dest)
        if sha256(dest) != digest:
            dest.unlink()
            raise SystemExit(f"{name}: checksum mismatch")
        print(f"{name} ok")


if __name__ == "__main__":
    main()

