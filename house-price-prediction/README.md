# House Price Prediction

End-to-end scikit-learn pipeline that predicts house sale prices
(`SalePrice`) from property features. See the repository root `README.md`
for the full overview.

## Project Structure

```
house-price-prediction/
├── data/                      # Folder for datasets (train.csv, test.csv)
├── src/                       # Source files containing modular logic
│   ├── __init__.py
│   ├── utils.py               # Directory setup, synthetic data fallback
│   ├── eda.py                 # Exploratory data analysis + plots
│   ├── preprocessing.py       # Cleaning + preprocessing pipeline
│   └── model.py               # Train / evaluate / persist / predict
├── models/                    # Serialized models (linear_regression_model.joblib)
├── outputs/                   # Generated plots and predictions
├── README.md                  # Project documentation
├── requirements.txt           # Python dependencies
├── app.py                     # Streamlit web dashboard
└── main.py                    # Main pipeline orchestrator script
```

## Data

Kaggle **House Prices: Advanced Regression Techniques**:
place `train.csv` / `test.csv` in `data/`. No credentials needed — if the
files are missing, a small synthetic Kaggle-like dataset is generated.

## Running the Project

### Setup

Ensure the virtual environment is activated:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- Windows (Command Prompt): `.venv\Scripts\activate.bat`
- macOS/Linux: `source .venv/bin/activate`

Install the dependencies:

```bash
pip install -r requirements.txt
```

### Option 1: Main Pipeline

Runs training, diagnostics, and test inference:

```bash
python main.py
```

### Option 2: Streamlit Web Dashboard

Train the model first (`python main.py`), then launch the interactive
dashboard:

```bash
streamlit run app.py
```
