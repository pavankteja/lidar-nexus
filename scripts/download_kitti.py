"""Download a KITTI raw drive and arrange it for the NEXUS loader."""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
S3 = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", default="2011_09_26_drive_0009")
    args = ap.parse_args()

    seq = args.drive.rsplit("_", 1)[-1]
    raw_dir = ROOT / "data" / "kitti_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for suffix in ("sync", "tracklets"):
        url = f"{S3}/{args.drive}/{args.drive}_{suffix}.zip"
        zip_path = raw_dir / f"{args.drive}_{suffix}.zip"
        if not zip_path.exists():
            print(f"downloading {url} …")
            try:
                urllib.request.urlretrieve(url, zip_path)
            except OSError as exc:
                if suffix == "sync":
                    raise
                print(f"no tracklet annotations for {args.drive} ({exc}); GT disabled")
                continue
        print(f"extracting {zip_path.name} …")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(raw_dir)

    date = args.drive.rsplit("_drive_", 1)[0]
    drive_dir = raw_dir / date / f"{args.drive}_sync"
    velo_src = drive_dir / "velodyne_points" / "data"
    seq_dir = ROOT / "data" / "kitti" / "sequences" / seq
    velo_dst = seq_dir / "velodyne"
    seq_dir.mkdir(parents=True, exist_ok=True)
    if velo_dst.exists():
        shutil.rmtree(velo_dst)
    shutil.copytree(velo_src, velo_dst)

    oxts_src = drive_dir / "oxts" / "data"
    if oxts_src.is_dir():
        oxts_dst = seq_dir / "oxts"
        if oxts_dst.exists():
            shutil.rmtree(oxts_dst)
        shutil.copytree(oxts_src, oxts_dst)
        print("ego-motion (oxts) installed")

    labels_src = drive_dir / "tracklet_labels.xml"
    if labels_src.is_file():
        shutil.copy2(labels_src, seq_dir / "tracklet_labels.xml")
        print("ground-truth tracklets installed")

    n = len(list(velo_dst.glob("*.bin")))
    print(f"done: scene kitti_{seq} with {n} frames")


if __name__ == "__main__":
    main()

