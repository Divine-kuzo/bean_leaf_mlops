FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV TF_CPP_MIN_LOG_LEVEL=2
ENV PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    nginx \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN sed -i 's/\r$//' deploy/start.sh && chmod +x deploy/start.sh

# Render injects $PORT (default 10000); nginx listens there.
EXPOSE 10000

# docker-compose overrides this command per service; Render uses it as-is.
CMD ["/app/deploy/start.sh"]
