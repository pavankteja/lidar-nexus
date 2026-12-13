# LiDAR Nexus

Real-time 3D perception for LiDAR: detection, multi-object tracking, motion forecasting and collision risk, streamed to a browser console.

<p align="center"><a href="https://nexus.pavankteja.com"><b>Live demo</b></a></p>

<p align="center"><img src="docs/media/demo.gif" alt="LiDAR Nexus replaying a KITTI drive" width="800"></p>

## Architecture

<p align="center"><img src="docs/media/architecture.gif" alt="Frames flowing through the pipeline"></p>

| Stage | Implementation |
|---|---|
| Preprocess | C++ (pybind11) range filter, RANSAC ground removal, voxel grid |
| Detect | PointPillars on TensorRT FP16 or ONNX Runtime, clustering fallback without weights |
| Track | ByteTrack association over a 3D Kalman filter, ego-motion compensated |
| Forecast | Constant-velocity rollout with covariance, 3 s horizon |
| Risk | Time to first contact between each object box and the ego box, allowing for the ego to drift sideways |
| Stream | FastAPI, binary WebSocket frames (header + float32 points + JSON) |
| Console | React + Three.js, preallocated GPU buffers |

| Collision risk | Bird's-eye view |
|---|---|
| ![Risk](docs/media/risk.jpg) | ![BEV](docs/media/bev.jpg) |

## Quick start

### 1. Code, model and data

```bash
git clone https://github.com/pavankteja/lidar-nexus
cd lidar-nexus
python -m scripts.fetch_model       # PointPillars ONNX from the v1.0 release (~75 MB)
python -m scripts.download_kitti    # KITTI raw drive 0009 (~1.7 GB)
```

Both steps are optional: without the model the detector falls back to clustering, and without KITTI the server streams a synthetic scene (leave out `NEXUS_LIVE_SCENE` below).

### 2. Run

Any machine, CPU only:

```bash
NEXUS_LIVE_SCENE=kitti_0009 NEXUS_DETECTOR=cluster docker compose up -d --build
```

NVIDIA GPU:

```bash
NEXUS_LIVE_SCENE=kitti_0009 docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
docker compose exec backend python -m scripts.build_engine   # optional, builds the TensorRT engine for this GPU
docker compose restart backend
```

Open http://localhost:5173.

Without Docker:

```bash
pip install -e ".[cpu-inference,dev]"
make build-cpp
NEXUS_LIVE_SCENE=kitti_0009 uvicorn server.main:app --port 8000 --ws-per-message-deflate false
cd frontend && npm install && npm run dev
```

| Setting | Values |
|---|---|
| `NEXUS_LIVE_SCENE` | `synth_000`, `kitti_0009` |
| `NEXUS_DETECTOR` | `auto` (TensorRT → ONNX → clustering), `tensorrt`, `onnx`, `cluster` |
| `NEXUS_SURROUND` | `0` front + near rear, `1` full 360° |

## Model

`pointpillars.onnx` is the pretrained [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) PointPillars KITTI checkpoint (`pointpillar_7728`) exported to ONNX, with `pointpillars.json` holding its grid and anchor settings. No training is needed.

| Runtime | Hardware | Speed | How |
|---|---|---|---|
| ONNX Runtime CPU | any x86-64 machine | a few seconds per frame | `NEXUS_DETECTOR=onnx` |
| ONNX Runtime CUDA | NVIDIA GPU, CUDA 12 + cuDNN 9 | ~30 ms network, ~9 FPS end to end | GPU compose file |
| TensorRT FP16 | NVIDIA GPU | ~14 ms network, ~9 FPS end to end | `scripts.build_engine` on that machine |

- The ONNX file is portable and the same file runs everywhere.
- A TensorRT engine only loads on the GPU architecture and TensorRT version that built it, so it is not distributed. Build it once per machine. If it no longer matches, the server logs the reason and falls back to ONNX.
- The model expects KITTI-like input: a Velodyne HDL-64 at roof height, points in metres (x forward, y left, z up), 0–69 m ahead and ±40 m to the sides. It detects cars, pedestrians and cyclists in that forward region. Behind the vehicle, clustering covers the gap.

## Results

KITTI raw drive 0009, 447 frames, scored against tracklet labels. RTX 3050 Ti laptop.

| Detector | Detect p50 | FPS | Car AP@0.5 | MOTA |
|---|---|---|---|---|
| Clustering | 20.5 ms | 28.9 | 0.145 | −0.43 |
| PointPillars, ONNX (CUDA) | 97.2 ms | 8.7 | 0.336 | +0.07 |
| PointPillars, TensorRT FP16 | 90.9 ms | 9.2 | 0.336 | +0.06 |

| Network forward only | p50 |
|---|---|
| ONNX Runtime (CUDA) | 29.7 ms |
| TensorRT FP16 | 13.8 ms |

The rest of the detect stage is host-side pillar encoding (28 ms) and box decoding.

| Collision alerts | Red frames | Amber frames |
|---|---|---|
| Box contact with ego drift allowance | 16% | 44% |

| Preprocess (synthetic scene, 200 frames) | p50 | End-to-end p50 |
|---|---|---|
| numpy | 7.09 ms | 10.5 ms |
| C++ | 1.38 ms | 5.8 ms |

Raw results are in [benchmarks/](benchmarks/). Reproduce:

```bash
make benchmark-matrix
python -m eval.detection_eval --scenes kitti_0009 --frames 447
python -m eval.tracking_eval --scenes kitti_0009 --frames 447
pytest tests/
```

## Repository

```
pipeline/   preprocess, detectors, tracker, risk, wire format
server/     FastAPI streaming server
frontend/   live console
demo/       static replay of baked pipeline output (the hosted demo)
eval/       detection, tracking and latency evaluation
scripts/    model fetch, KITTI download, ONNX export, TensorRT build
tests/      pytest suite
```

## Credits

- [KITTI](https://www.cvlibs.net/datasets/kitti/) raw data (Geiger et al.), CC BY-NC-SA 3.0. Only the downsampled demo frames are included here.
- [PointPillars](https://arxiv.org/abs/1812.05784) (Lang et al., 2019) and the [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) KITTI checkpoint (Apache-2.0).
- [ByteTrack](https://arxiv.org/abs/2110.06864) (Zhang et al., 2022).

MIT licensed. See [LICENSE](LICENSE).
