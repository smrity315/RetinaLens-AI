# ---------- Stage 1: build the React frontend ----------
FROM node:20-slim AS frontend
WORKDIR /fe
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
# Same-origin API: the backend serves this build, so no VITE_API_URL is needed
RUN npm run build

# ---------- Stage 2: Python backend with ONNX Runtime (serves API + built frontend) ----------
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Run as a non-root user
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    ORT_THREADS=1 \
    PORT=7860 \
    HOST=0.0.0.0 \
    FRONTEND_DIST=/home/user/app/frontend_dist

WORKDIR /home/user/app
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user backend/ ./backend/
COPY --chown=user --from=frontend /fe/dist ./frontend_dist

USER user
WORKDIR /home/user/app/backend
EXPOSE 7860
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
