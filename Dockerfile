FROM python:3.11-slim

WORKDIR /app

# Системні бібліотеки для OpenCV (opencv-python-headless)
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Попереднє завантаження ваг ML-моделі при збірці образу
RUN python -c "from transformers import pipeline; pipeline('image-classification', model='Organika/sdxl-detector', device=-1)"

COPY ai/ ./ai/
COPY static/ ./static/
COPY deterministic.py main.py index.html ./

EXPOSE 7860

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]