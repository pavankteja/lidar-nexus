.PHONY: setup model data up up-gpu down install build-cpp test lint benchmark benchmark-matrix evaluate server frontend export-model build-engine

setup: model data

model:
	python -m scripts.fetch_model

data:
	python -m scripts.download_kitti

up:
	NEXUS_LIVE_SCENE=kitti_0009 docker compose up -d --build

up-gpu:
	NEXUS_LIVE_SCENE=kitti_0009 docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build

down:
	docker compose down

install:
	pip install -e ".[cpu-inference,dev]"
	cd frontend && npm install

build-cpp:
	cmake -S pipeline/cpp -B pipeline/cpp/build -DCMAKE_BUILD_TYPE=Release
	cmake --build pipeline/cpp/build --config Release

test:
	pytest tests/ -v

lint:
	ruff check pipeline server eval tests scripts
	mypy pipeline server

benchmark:
	python -m eval.benchmark_pipeline --scene kitti_0009 --frames 447 --out benchmarks/latency_kitti_v1.json
	python -m eval.detection_eval --scenes kitti_0009 --frames 447 --out benchmarks/detection_kitti_v1.json
	python -m eval.tracking_eval --scenes kitti_0009 --frames 447 --out benchmarks/tracking_kitti_v1.json

benchmark-matrix:
	python -m eval.backend_matrix --scene kitti_0009 --frames 447 --out benchmarks/backend_matrix_v2.json

evaluate:
	python -m scripts.evaluate_kitti --scene kitti_0009 --frames 447

server:
	uvicorn server.main:app --env-file .env --host 0.0.0.0 --port 8000 --ws-per-message-deflate false

frontend:
	cd frontend && npm run dev

CKPT ?= models/pointpillar_7728.pth
export-model:
	docker build -f docker/export.Dockerfile -t nexus-export .
	docker run --rm --gpus all -v "$(CURDIR)":/workspace nexus-export --ckpt $(CKPT)

build-engine:
	python -m scripts.build_engine
