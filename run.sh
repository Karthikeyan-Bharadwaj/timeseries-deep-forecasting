#!/bin/bash
# Generate synthetic hourly demand data
python src/generate_data.py

# Train MLP forecaster, compute baseline, and plot
python src/train.py
