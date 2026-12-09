# Production-ish image for the Streamlit research desk.
# Build: docker build -t arxiv-ai-assistant .
# Run:   docker run --rm -p 8501:8501 --env-file .env -v "$PWD/data:/app/data" arxiv-ai-assistant

FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    RA_LOG_LEVEL=INFO

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app_pages/ app_pages/
COPY research_assistant/ research_assistant/
COPY streamlit_app.py .
COPY .streamlit/ .streamlit/

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
