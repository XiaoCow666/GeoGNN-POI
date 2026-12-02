FROM python:3.11-slim

WORKDIR /app

# Create non-root user for least-privilege execution
RUN groupadd -r webapp && useradd -r -g webapp webapp

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN chown -R webapp:webapp /app

USER webapp
EXPOSE 8000

CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
