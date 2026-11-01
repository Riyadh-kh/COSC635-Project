FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /workspace
COPY backbones/ backbones/
COPY configs/ configs/
COPY preprocess.py train.py evaluate.py inference.py ./
CMD ["python", "evaluate.py", "--help"]
