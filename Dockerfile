# One image for three services: docker-compose.yml starts the gateway (the command below), the UI and the
# one-shot bootstrap run from it. It holds no setting and no secret: compose gives each container its own.
FROM python:3.12-slim

# OpenCV, which reads the lab-report images, loads these two system libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# The service user may write its home folder and the models folder only. A volume is mounted on the models folder
# and on the cache folder, and a new volume takes the owner its folder has here.
RUN useradd --create-home --uid 1000 aegis \
    && mkdir -p models /home/aegis/.cache \
    && chown aegis:aegis models /home/aegis/.cache

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    FASTEMBED_CACHE_PATH=/home/aegis/.cache/fastembed

COPY src ./src
COPY ui ./ui
COPY scripts/bootstrap.py ./scripts/bootstrap.py
COPY data ./data

USER aegis
EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "--factory", "src.api.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
