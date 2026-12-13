"""Build a TensorRT FP16 engine from models/pointpillars.onnx (optional)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("NEXUS_MODELS_DIR", ROOT / "models"))

sys.path.insert(0, str(ROOT))
from pipeline.pillars import MAX_POINTS_PER_PILLAR, N_PILLAR_CHANNELS  # noqa: E402


def build_with_trtexec(args: argparse.Namespace) -> None:
    def shapes(n: int) -> str:
        return (f"pillar_features:1x{n}x{MAX_POINTS_PER_PILLAR}x{N_PILLAR_CHANNELS},"
                f"coords:{n}x4")

    cmd = [
        args.trtexec, f"--onnx={args.onnx}", f"--saveEngine={args.engine}",
        f"--minShapes={shapes(args.min_pillars)}",
        f"--optShapes={shapes(args.opt_pillars)}",
        f"--maxShapes={shapes(args.max_pillars)}",
    ]
    if not args.fp32:
        cmd.append("--fp16")
    print(" ".join(cmd))
    rc = subprocess.call(cmd)
    if rc != 0:
        sys.exit(f"trtexec failed (exit {rc})")


def _onnx_as_fp16(onnx_path: str | Path) -> bytes:
    """Cast the FP32 ONNX graph to FP16 weights/activations, keeping FP32 I/O."""
    import onnx
    from onnxconverter_common import float16

    model = onnx.load(str(onnx_path))
    model16 = float16.convert_float_to_float16(model, keep_io_types=True)
    return model16.SerializeToString()


def build_with_python_api(args: argparse.Namespace) -> None:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    if args.fp32:
        network = builder.create_network()
        onnx_bytes = Path(args.onnx).read_bytes()
    else:
        flag = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        network = builder.create_network(flag)
        onnx_bytes = _onnx_as_fp16(args.onnx)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_bytes):
        for i in range(parser.num_errors):
            print(parser.get_error(i), file=sys.stderr)
        sys.exit("ONNX parse failed")

    config = builder.create_builder_config()
    profile = builder.create_optimization_profile()
    pts, ch = MAX_POINTS_PER_PILLAR, N_PILLAR_CHANNELS
    profile.set_shape("pillar_features",
                      (1, args.min_pillars, pts, ch),
                      (1, args.opt_pillars, pts, ch),
                      (1, args.max_pillars, pts, ch))
    profile.set_shape("coords",
                      (args.min_pillars, 4), (args.opt_pillars, 4),
                      (args.max_pillars, 4))
    config.add_optimization_profile(profile)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)

    print(f"building engine with TensorRT {trt.__version__} Python API "
          f"(this can take several minutes)...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        sys.exit("engine build failed")
    Path(args.engine).write_bytes(serialized)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--onnx", default=str(MODELS_DIR / "pointpillars.onnx"))
    ap.add_argument("--engine",
                    default=str(MODELS_DIR / f"pointpillars_fp16.{sys.platform}.engine"))
    ap.add_argument("--trtexec", default=shutil.which("trtexec"))
    ap.add_argument("--fp32", action="store_true", help="disable FP16")
    ap.add_argument("--min-pillars", type=int, default=1)
    ap.add_argument("--opt-pillars", type=int, default=8000)
    ap.add_argument("--max-pillars", type=int, default=16000)
    args = ap.parse_args()

    if not Path(args.onnx).is_file():
        sys.exit(f"{args.onnx} not found — run `make export-model` first")

    if args.trtexec:
        build_with_trtexec(args)
    else:
        build_with_python_api(args)
    print(f"built engine -> {args.engine}")
    print("the NEXUS auto chain will now resolve to the 'tensorrt' backend.")


if __name__ == "__main__":
    main()

