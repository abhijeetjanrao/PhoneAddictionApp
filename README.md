# Phone Addiction Predictor

A machine learning project that predicts phone addiction levels in teenagers based on usage patterns and behavioral data.

## Overview
This project trains a model on a teen phone usage dataset to predict addiction risk/severity, and serves predictions through a simple app.

## Tech Stack
- Python
- Pandas / NumPy
- Scikit-learn (or specify your actual library)
- Streamlit / Flask (whichever `app.py` uses)

## Project Structure
- `full_training_script.py` — trains the ML model on the dataset
- `app.py` — serves predictions via a web app
- `models/` — saved trained model artifacts
- `teen_phone_addiction_dataset.csv` — training dataset
- `model_results.csv` — model evaluation metrics

## Getting Started

### 1. Install dependencies
pip install -r requirements.txt
### 2. Train the model
python full_training_script.py
### 3. Run the app
python app.py
## Results
See `model_results.csv` for evaluation metrics.
