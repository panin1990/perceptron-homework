#!/bin/bash

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install numpy matplotlib

MPLBACKEND=Agg python perceptron_lab_2025-09-26.py
