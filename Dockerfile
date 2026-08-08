FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN useradd --create-home --uid 10001 modeluser
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serve]"
USER modeluser
EXPOSE 8000
CMD ["uvicorn", "fintone.api:app", "--host", "0.0.0.0", "--port", "8000"]

