# --- 1. Build the React frontend -------------------------------------------
FROM node:22-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- 2. Python app serving the API and the built frontend -------------------
FROM python:3.12-slim
WORKDIR /app

# CPU-only PyTorch keeps the image much smaller than the default CUDA build.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[postgres]"
COPY --from=frontend /frontend/dist ./frontend/dist

ENV INSPECTOR_MODELS_DIR=/models \
    INSPECTOR_DATA_DIR=/data \
    INSPECTOR_STATIC_DIR=/app/frontend/dist

# Trained <category>.pt files are mounted at /models; history is kept in /data.
VOLUME ["/models", "/data"]
EXPOSE 8000

CMD ["inspector", "serve", "--host", "0.0.0.0", "--port", "8000"]
