FROM python:3.11.9-slim
WORKDIR /app
COPY requirements.txt .
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /app/*.whl && rm -rf /var/lib/apt/lists/* && pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONHASHSEED=0 PYTHONPATH=/app/src
CMD ["make", "run"]
