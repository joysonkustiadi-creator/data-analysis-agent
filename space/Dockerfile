# Hugging Face Space (Docker SDK) for the replay app. Built by scripts/build_space.py.
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY demo_runs/ ./demo_runs/

# Spaces run the container as a non-root user: keep Streamlit's files in a writable place.
ENV DSAGENT_DEMO_DIR=/app/demo_runs \
    HOME=/tmp \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
ENTRYPOINT ["streamlit", "run", "src/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
