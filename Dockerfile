FROM python:3.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    PORT=3232

# System deps (safe for manylinux wheels; keeps image small)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first for better layer caching
COPY nba-bet-assistant/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

# Copy application code
COPY nba-bet-assistant/ /app/

EXPOSE 3232

# Use sh to avoid interactive shells and ensure $PORT expands correctly
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-3232} --server.address=0.0.0.0"]
