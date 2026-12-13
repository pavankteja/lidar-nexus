"""Export a pretrained OpenPCDet PointPillars (KITTI) model to ONNX."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("NEXUS_MODELS_DIR", ROOT / "models"))

VOXEL_SIZE = [0.16, 0.16, 4.0]
PC_RANGE = [0.0, -39.68, -3.0, 69.12, 39.68, 1.0]
EXPECTED_CLASSES = ["Car", "Pedestrian", "Cyclist"]


def _find_cfg() -> Path:
    """Locate OpenPCDet's KITTI pointpillar.yaml inside the installed package."""
    import pcdet

    base = Path(pcdet.__file__).resolve().parent.parent
    cfg = base / "tools" / "cfgs" / "kitti_models" / "pointpillar.yaml"
    if not cfg.is_file():
        raise FileNotFoundError(
            f"could not find pointpillar.yaml under {base}; pass --cfg explicitly")
    return cfg


def _build_wrapper(model):
    """Wrap OpenPCDet PointPillars: (pillar_features, coords) -> raw head maps."""
    import torch

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.vfe = m.vfe
            self.scatter = m.map_to_bev_module
            self.backbone = m.backbone_2d
            self.head = m.dense_head

        def forward(self, pillar_features, coords):
            feats = pillar_features.squeeze(0)
            P, max_pts = feats.shape[0], feats.shape[1]
            for pfn in self.vfe.pfn_layers:
                x = feats.reshape(P * max_pts, feats.shape[-1])
                x = pfn.linear(x)
                if pfn.use_norm:
                    x = pfn.norm(x)
                x = torch.relu(x)
                x = x.reshape(P, max_pts, -1)
                feats = x.max(dim=1)[0] if pfn.last_vfe else x
            pillar_feats = feats

            batch = {
                "pillar_features": pillar_feats,
                "voxel_coords": coords,
                "batch_size": 1,
            }
            batch = self.scatter(batch)
            batch = self.backbone(batch)
            cls = self.head.conv_cls(batch["spatial_features_2d"])
            box = self.head.conv_box(batch["spatial_features_2d"])
            dir_out = self.head.conv_dir_cls(batch["spatial_features_2d"]) \
                if self.head.conv_dir_cls is not None else None
            cls = cls.permute(0, 2, 3, 1).contiguous()
            box = box.permute(0, 2, 3, 1).contiguous()
            if dir_out is not None:
                dir_out = dir_out.permute(0, 2, 3, 1).contiguous()
                return cls, box, dir_out
            return cls, box

    return Wrapper(model)


def _write_sidecar(cfg) -> None:
    """Persist grid + anchor config consumed by pipeline.pillars.decode_boxes."""
    ag = cfg.MODEL.DENSE_HEAD.ANCHOR_GENERATOR_CONFIG
    by_name = {a["class_name"]: a for a in ag}
    sizes, bottoms = [], []
    for name in EXPECTED_CLASSES:
        a = by_name[name]
        sizes.append([float(v) for v in a["anchor_sizes"][0]])
        bottoms.append(float(a["anchor_bottom_heights"][0]))
    rotations = [float(r) for r in ag[0]["anchor_rotations"]]
    dir_cfg = cfg.MODEL.DENSE_HEAD
    sidecar = {
        "grid": {"voxel_size": VOXEL_SIZE, "pc_range": PC_RANGE,
                 "max_points_per_pillar": 32},
        "head": {
            "class_names": [c.lower() for c in EXPECTED_CLASSES],
            "anchor_sizes": sizes,
            "anchor_bottom_heights": bottoms,
            "anchor_rotations": rotations,
            "feature_map_stride": int(ag[0].get("feature_map_stride", 2)),
            "dir_offset": float(getattr(dir_cfg, "DIR_OFFSET", 0.78539)),
            "dir_limit_offset": float(getattr(dir_cfg, "DIR_LIMIT_OFFSET", 0.0)),
            "num_dir_bins": int(getattr(dir_cfg, "NUM_DIR_BINS", 2)),
            "nms_iou_threshold": float(cfg.MODEL.POST_PROCESSING
                                       .NMS_CONFIG.NMS_THRESH),
        },
        "io": {"inputs": ["pillar_features", "coords"],
               "outputs": ["cls_preds", "box_preds", "dir_preds"]},
    }
    out = MODELS_DIR / "pointpillars.json"
    out.write_text(json.dumps(sidecar, indent=2))
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=os.environ.get("NEXUS_PP_CKPT"),
                    help="path to OpenPCDet pretrained PointPillars .pth")
    ap.add_argument("--cfg", default=None, help="override path to pointpillar.yaml")
    ap.add_argument("--out", default=str(MODELS_DIR / "pointpillars.onnx"))
    args = ap.parse_args()
    if not args.ckpt:
        ap.error("supply --ckpt (or NEXUS_PP_CKPT): the OpenPCDet weights are not redistributed")

    ckpt_path = Path(args.ckpt).resolve()
    out_path = Path(args.out).resolve()

    import numpy as np
    import torch
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.models import build_network
    from pcdet.utils import common_utils

    cfg_path = Path(args.cfg) if args.cfg else _find_cfg()
    tools_dir = cfg_path.parents[2]
    prev_cwd = os.getcwd()
    os.chdir(tools_dir)
    try:
        cfg_from_yaml_file(str(cfg_path), cfg)
    finally:
        os.chdir(prev_cwd)
    assert cfg.CLASS_NAMES == EXPECTED_CLASSES, \
        f"class order mismatch: {cfg.CLASS_NAMES} != {EXPECTED_CLASSES}"

    logger = common_utils.create_logger()

    class _DatasetStub:
        def __init__(self):
            self.class_names = cfg.CLASS_NAMES
            self.voxel_size = VOXEL_SIZE
            self.point_cloud_range = np.array(PC_RANGE, dtype=np.float32)
            grid = (self.point_cloud_range[3:6] - self.point_cloud_range[0:3]) \
                / np.array(VOXEL_SIZE)
            self.grid_size = np.round(grid).astype(np.int64)
            self.depth_downsample_factor = None
            self.point_feature_encoder = type(
                "PFE", (), {"num_point_features": 4})()

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES),
                          dataset=_DatasetStub())
    model.load_params_from_file(filename=str(ckpt_path), logger=logger, to_cpu=True)
    model.eval()

    wrapper = _build_wrapper(model).eval()

    p = 8000
    pillar_features = torch.zeros(1, p, 32, 10, dtype=torch.float32)
    coords = torch.zeros(p, 4, dtype=torch.int32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_names = ["cls_preds", "box_preds", "dir_preds"]
    torch.onnx.export(
        wrapper, (pillar_features, coords), str(out_path),
        input_names=["pillar_features", "coords"],
        output_names=out_names,
        dynamic_axes={"pillar_features": {1: "P"}, "coords": {0: "P"}},
        opset_version=16, do_constant_folding=True)
    print(f"exported ONNX -> {out_path}")
    _write_sidecar(cfg)
    print("done. The NEXUS auto chain will now resolve to the 'onnx' backend.")


if __name__ == "__main__":
    main()

