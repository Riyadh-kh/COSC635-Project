FROM python:3.12-slim-bookworm

ARG TORCH_EXTRA=cpu
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    PATH=/opt/venv/bin:$PATH

RUN python -m pip install --no-cache-dir uv==0.13.5
WORKDIR /workspace
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --extra ${TORCH_EXTRA}
COPY common.py preprocess.py train.py evaluate.py inference.py ./
COPY backbones/ backbones/
COPY configs/ configs/
COPY app/ app/
CMD ["python", "inference.py", "--help"]
