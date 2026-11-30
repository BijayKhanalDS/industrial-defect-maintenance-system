FROM python:3.12-slim

WORKDIR /app

# CPU-only PyTorch keeps the image much smaller than the default CUDA build.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .

# Trained <category>.pt files are mounted here at run time.
VOLUME ["/models"]
EXPOSE 8000

CMD ["inspector", "serve", "--models", "/models", "--host", "0.0.0.0", "--port", "8000"]
