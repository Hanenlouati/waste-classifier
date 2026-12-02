# Waste Classifier API: FastAPI + ONNX Runtime (no PyTorch needed at serving time)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY web/waste_yolo11s_tuned.onnx web/
COPY web/examples/ web/examples/

RUN useradd -m appuser
USER appuser

# Render (and most hosts) pass the port in $PORT
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
