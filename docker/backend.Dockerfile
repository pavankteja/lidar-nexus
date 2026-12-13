FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir "numpy>=2,<3" scipy fastapi "uvicorn[standard]" redis pybind11 \
    "onnxruntime==1.22.0"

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
CMD ["sh", "-c", "uvicorn server.main:app --host 0.0.0.0 --port ${PORT:-8000} --ws-per-message-deflate false"]
