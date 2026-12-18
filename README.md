# Student Performance Prediction

A simple, self-contained machine learning project that predicts a student's final math grade (`G3`, 0–20 scale) and Pass/Fail outcome (`G3 >= 10`) from `student_data.csv` (395 student records).

## Features
- **Zero extra ML dependencies**: Pure-Python Ridge Regression with 5-fold cross-validation (`ml_model.py`) + Flask (`app.py`).
- **Two Prediction Modes**:
  - `with_grades`: Predicts `G3` using all features including prior period grades (`G1`, `G2`) — **R² = 0.80, MAE = 1.29**.
  - `early_warning`: Predicts `G3` using only background, study habits, and lifestyle features (no prior grades).
- **Interactive Web App & CLI**: Inspect per-student top drivers, load sample students from `student_data.csv`, or run predictions from the command line.

## Files
- [ml_model.py](file:///c:/Users/DELL/Desktop/student%20performance%20predication/ml_model.py) — Data encoding, z-score scaling, 5-fold CV Ridge Regression training, evaluation, and inference.
- [train.py](file:///c:/Users/DELL/Desktop/student%20performance%20predication/train.py) — Retrains both models from `student_data.csv` and saves `model_artifacts.json`.
- [predict.py](file:///c:/Users/DELL/Desktop/student%20performance%20predication/predict.py) — CLI prediction script.
- [app.py](file:///c:/Users/DELL/Desktop/student%20performance%20predication/app.py) — Flask web server (`http://127.0.0.1:5000`).
- [templates/index.html](file:///c:/Users/DELL/Desktop/student%20performance%20predication/templates/index.html) — Web UI.
- [test_app.py](file:///c:/Users/DELL/Desktop/student%20performance%20predication/test_app.py) — Unit & Flask API tests.

## Quick Start

1. **Train & evaluate models:**
   ```bash
   python train.py
   ```

2. **Run CLI prediction (e.g. on row 3 of `student_data.csv`):**
   ```bash
   python predict.py --row 3
   python predict.py --mode early_warning --row 3
   ```

3. **Launch the web app:**
   ```bash
   python app.py
   ```
   Then open `http://127.0.0.1:5000` in your browser.

4. **Run tests:**
   ```bash
   python -m unittest test_app.py -v
   ```
