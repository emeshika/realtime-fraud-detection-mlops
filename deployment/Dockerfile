FROM python:3.12.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GIT_PYTHON_REFRESH=quiet

WORKDIR /opt/fraud
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && pip check \
    && groupadd --gid 10001 fraud \
    && useradd --uid 10001 --gid fraud --create-home fraud \
    && install -d -o fraud -g fraud /var/lib/mlflow /var/lib/mlflow/artifacts

COPY api api
COPY config config
USER fraud

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
