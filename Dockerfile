FROM python:3.12-slim

ENV MPLBACKEND=Agg \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN python -m pip install --upgrade pip && \
    pip install numpy matplotlib


RUN mkdir -p /app/plots

CMD ["python", "/app/perceptron_lab1.py"]
