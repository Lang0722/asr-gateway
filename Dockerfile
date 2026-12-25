FROM python:3.13-slim
WORKDIR /app
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock
COPY config.yaml .
COPY gateway gateway
RUN useradd --no-create-home asr
USER asr
ENV ASR_HOST=0.0.0.0 PYTHONUNBUFFERED=1
EXPOSE 9000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:9000/live', timeout=3)"
CMD ["python", "-m", "gateway.server"]
