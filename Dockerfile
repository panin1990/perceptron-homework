FROM python:3.12-slim

ENV MPLBACKEND=Agg \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN python -m pip install --upgrade pip && \
    pip install numpy matplotlib

RUN mkdir -p /app/plots /app/plots_xor

# По умолчанию запускаем первую лабу, но можно переопределить через docker-compose
CMD ["python", "/app/perceptron_lab_2025-09-26.py"]
