FROM node:22-slim AS frontend
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PAPERPILOT_DATA_DIR=/app/data/platform
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN groupadd --gid 10001 pilot && useradd --uid 10001 --gid pilot --create-home pilot
COPY --chown=pilot:pilot research/ research/
COPY --chown=pilot:pilot server/ server/
COPY --chown=pilot:pilot catalog/ catalog/
COPY --from=frontend --chown=pilot:pilot /web/dist /app/web/dist
RUN mkdir -p /app/data && chown pilot:pilot /app/data
USER pilot
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4)"
CMD ["python", "-m", "uvicorn", "server.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
