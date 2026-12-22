# CPU image of the backend. Build from the repository root:
#   docker build -f backend/Dockerfile -t thermal-backend .
#   docker run -p 8000:8000 -v thermal-weights:/app/models/weights -v thermal-data:/app/data -e API_KEY=change-me thermal-backend
# The model is downloaded on first start (models/download.py checks its SHA-256) into the weights volume; MODEL_FILES
# names other files from models/manifest.json. Builds on x86-64 and on 64-bit ARM (Raspberry Pi).
FROM python:3.11-slim

# OpenCV needs these shared libraries even without a display
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/backend
# CPU torch first (the tracker imports it); otherwise pip pulls the multi-GB CUDA build
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY backend/requirements.txt .
RUN sed 's/^onnxruntime-gpu/onnxruntime/' requirements.txt > requirements-cpu.txt \
    && pip install --no-cache-dir -r requirements-cpu.txt

COPY backend/app app
COPY frontend /app/frontend
COPY models/download.py models/manifest.json /app/models/

# not root; the volumes mounted on these folders inherit this owner when first created
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/models/weights /app/data \
    && chown -R app:app /app/models /app/data
USER app

# every setting can be overridden with -e. HOST listens outside the container, so production mode is the default:
# the server refuses to start without API_KEY rather than open the API to the network
ENV HOST=0.0.0.0 PORT=8000 PROVIDER=cpu PRECISION=fp32 APP_ENV=production
EXPOSE 8000
# the prefix is tidied exactly as Settings does (app/config.py), so any accepted API_PREFIX works
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}{(\"/\" + os.environ.get(\"API_PREFIX\", \"/api/v1\").strip(\"/\")).rstrip(\"/\")}/health')"
CMD ["sh", "-c", "python /app/models/download.py $MODEL_FILES && python -m app"]
