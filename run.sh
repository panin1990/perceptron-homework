#!/bin/bash

# Определяем какую лабу запускать (lab1 или lab2)
LAB=${1:-lab1}

# Проверяем корректность параметра
if [ "$LAB" != "lab1" ] && [ "$LAB" != "lab2" ]; then
    echo "Использование: $0 [lab1|lab2]"
    echo "  lab1 - первая лабораторная (однослойный персептрон AND/OR)"
    echo "  lab2 - вторая лабораторная (многослойный персептрон XOR)"
    exit 1
fi

# Определяем файл для запуска
if [ "$LAB" == "lab1" ]; then
    PYTHON_FILE="perceptron_lab_2025-09-26.py"
    echo "Запуск первой лабораторной работы..."
else
    PYTHON_FILE="neural_network_lab_2025_11_28.py"
    echo "Запуск второй лабораторной работы..."
fi

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install numpy matplotlib

MPLBACKEND=Agg python "$PYTHON_FILE"
