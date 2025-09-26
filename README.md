# Лабораторная №1 — Однослойный персептрон (AND/OR + парная регрессия)

## Запуск (вариант A: Docker Compose)
1. Установите Docker Desktop.
2. В терминале из корня проекта:
```bash
docker compose run --build --rm lab1 python /app/perceptron_lab_2025-09-26.py
```

## Запуск (вариант B: Docker без Compose)
```bash
docker run --rm -it -v "$PWD":/app -w /app python:3.12 \
  bash -lc "pip install -q numpy matplotlib && MPLBACKEND=Agg python perceptron_lab_2025-09-26.py"
```

## Локальный запуск (без Docker)
Вариант 1 — через скрипт:
```bash
bash ./run.sh
```

Вариант 2 — вручную:
```bash
python3 -m pip install --user -U pip numpy matplotlib
MPLBACKEND=Agg python3 perceptron_lab_2025-09-26.py
```
