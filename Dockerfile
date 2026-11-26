# Single-container demo: builds the React UI and serves it from FastAPI.
FROM node:22-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY backend/ backend/
COPY experiments/ experiments/
COPY data/ data/
COPY results/ results/
COPY --from=ui /ui/dist frontend/dist
WORKDIR /app/backend
ENV SIGNALWATCH_DATABASE_URL=sqlite:////data/signalwatch.db SIGNALWATCH_CACHE_DIR=/data/cache
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
