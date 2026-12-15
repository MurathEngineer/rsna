FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    OPENBLAS_NUM_THREADS=2 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    RSNA_DATA_DIR=/data \
    RSNA_OUT_DIR=/artifacts \
    TORCH_HOME=/app/.cache/torch

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first (keeps image small & fast to build on Railway)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

COPY requirements.txt /app/
RUN grep -vE '^(torch|torchvision|kaggle)' requirements.txt > /tmp/req_nocuda.txt \
    && pip install --no-cache-dir -r /tmp/req_nocuda.txt \
    && rm -f /tmp/req_nocuda.txt

# Pre-cache ConvNeXt-Tiny weights during build so cold-start is instant
RUN python -c "from torchvision import models; models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)"

COPY AGENTS.md /app/
COPY src /app/src
COPY scripts /app/scripts
COPY web_portal /app/web_portal
COPY deploy_artifacts /artifacts
COPY W13_Akademik_Bildiri_MSD_Format.pdf W13_RSNA_Knee_MRI_EDA_Dokumani.pdf W13_CV_Gorsel_Galeri_ve_Leaderboard_Raporu.html /app/

EXPOSE 8000
CMD ["sh", "-c", "uvicorn rsna_w13.deploy.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
