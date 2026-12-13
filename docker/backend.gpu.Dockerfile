FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common curl \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-dev \
    build-essential cmake git \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12 \
    && ln -sf /usr/bin/python3.12 /usr/local/bin/python \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --no-cache-dir "numpy>=2,<3" scipy fastapi "uvicorn[standard]" \
    redis pybind11 "onnxruntime-gpu==1.22.0"

ARG WITH_TENSORRT=1
RUN if [ "$WITH_TENSORRT" = "1" ]; then \
    pip install --no-cache-dir tensorrt-cu12 cuda-python onnx onnxconverter-common; \
    fi

COPY pipeline/ pipeline/
COPY server/ server/
COPY scripts/ scripts/
COPY eval/ eval/
COPY benchmarks/ benchmarks/

RUN cmake -S pipeline/cpp -B /tmp/build -DCMAKE_BUILD_TYPE=Release \
        -Dpybind11_DIR=$(python -m pybind11 --cmakedir) \
        -DPython_EXECUTABLE=$(which python) \
    && cmake --build /tmp/build -j \
    || echo "C++ build skipped, numpy fallback active"

HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 \
    CMD curl -sf http://localhost:8000/health || exit 1

EXPOSE 8000
CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--ws-per-message-deflate", "false"]
