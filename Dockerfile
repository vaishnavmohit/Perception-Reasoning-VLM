FROM python:3.12-slim

# Environment
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install minimal system deps required by some Python packages (Pillow, etc.)
RUN apt-get update \
     && apt-get install -y --no-install-recommends \
         build-essential \
         python3-dev \
         libc6-dev \
         libffi-dev \
         libjpeg-dev \
         zlib1g-dev \
         libgl1 \
         git \
     && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt ./
RUN pip install --upgrade pip setuptools wheel \
    && pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . .

# Default entrypoint runs the main script. Pass `--config` when running the container.
ENTRYPOINT ["python", "main.py"]
