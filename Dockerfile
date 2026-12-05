FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    RSNA_DATA_DIR=/data \
    RSNA_OUT_DIR=/artifacts

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

COPY AGENTS.md /app/
COPY src /app/src
COPY scripts /app/scripts

EXPOSE 8000
CMD ["uvicorn", "rsna_w13.deploy.app:app", "--host", "0.0.0.0", "--port", "8000"]
