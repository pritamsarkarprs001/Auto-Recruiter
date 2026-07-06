# ============================================================
# AutoRecruiter Dockerfile (OPTIONAL)
# ============================================================
# Beginner note: Docker packages your app + all its dependencies
# into one "container" that runs the same way on any computer.
# THIS IS OPTIONAL — if you're a total beginner, skip this file
# and just follow the normal pip/venv setup in README.md.
#
# Note: Ollama itself is NOT included here — it should run on your
# HOST machine (or a separate container) since it needs GPU/CPU
# access to run models. This Dockerfile only packages the Streamlit
# app, which then talks to Ollama over the network.
#
# Build:  docker build -t autorecruiter .
# Run:    docker run -p 8501:8501 --add-host=host.docker.internal:host-gateway autorecruiter
# (Then set OLLAMA_HOST=http://host.docker.internal:11434 in your .env)
# ============================================================

FROM python:3.11-slim

# Install system-level dependencies needed for OCR (Tesseract) and PDF handling (Poppler)
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    poppler-utils \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency list first (Docker caching trick: speeds up rebuilds)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project
COPY . .

EXPOSE 8501

# Streamlit needs these flags to run properly inside a container
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
