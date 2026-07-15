FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ && rm -rf /var/lib/apt/lists/*

COPY ./worker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY ./api /app/api
COPY ./worker /app/worker
COPY ./shared /app/shared
COPY ./README.md /app/README.md

ENV PYTHONPATH=/app

CMD ["celery", "-A", "worker.app.main:app", "worker", "--loglevel=info", "-n", "worker@%h"]
