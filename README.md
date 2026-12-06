# House Price Prediction using Linear Regression

A machine learning project that predicts house sale prices from property features
using scikit-learn **Linear Regression**. It demonstrates a complete ML workflow:
data loading, exploratory data analysis (EDA), preprocessing, model training,
evaluation, prediction, model persistence, and an optional web dashboard.

## Task

Regression: estimate `SalePrice` for a house given its characteristics
(location, size, quality, year built, garage, basement, etc.).

The project contains one subproject, `house-price-prediction/`, which holds all
code, data, and generated artifacts.

## Data

- **Dataset:** [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) (Kaggle)
- Training file: `house-price-prediction/data/train.csv` (includes the target `SalePrice`; `Id` is the row id)
- Inference file: `house-price-prediction/data/test.csv` (same features, no `SalePrice`)
- Typical features: `LotArea`, `OverallQual`, `OverallCond`, `YearBuilt`,
  `TotalBsmtSF`, `BedroomAbvGr`, `FullBath`, `GarageArea`, `GrLivArea`, `Neighborhood`, ...
- Target: `SalePrice`

To use your own copy, download `train.csv` / `test.csv` from Kaggle and place
them in `house-price-prediction/data/`. **No Kaggle account or API key is
needed to run the project**: if `data/train.csv` or `data/test.csv` is missing,
`main.py` automatically generates a small synthetic Kaggle-like dataset
(see `src/utils.py:generate_synthetic_data`).

## Project Structure

```
SCT_ML_01/
├── README.md                     # This file
├── .gitignore
└── house-price-prediction/
    ├── main.py                   # End-to-end pipeline orchestrator
    ├── app.py                    # Streamlit web dashboard
    ├── requirements.txt          # Python dependencies
    ├── data/                     # train.csv / test.csv
    ├── src/
    │   ├── __init__.py
    │   ├── utils.py              # Directory setup, synthetic data fallback
    │   ├── eda.py                # Exploratory data analysis + plots
    │   ├── preprocessing.py      # Cleaning + sklearn preprocessing pipeline
    │   └── model.py              # Train / evaluate / persist / predict
    ├── models/                   # Serialized model (linear_regression_model.joblib)
    └── outputs/                  # Generated plots + predictions_submission.csv
```

## Installation

Requires Python 3.9+.

```bash
cd house-price-prediction

python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# Windows CMD:         .venv\Scripts\activate.bat
# macOS/Linux:         source .venv/bin/activate

pip install -r requirements.txt
```

## Running

### Option 1: Main pipeline

```bash
python main.py
```

This will:

1. Create `data/`, `models/`, `outputs/` if missing; generate synthetic data if the Kaggle CSVs are absent
2. Run EDA and save plots to `outputs/`
3. Clean data, build a scikit-learn `ColumnTransformer` (median imputation + scaling for numeric; `"Missing"` fill + one-hot for categorical)
4. Split 80/20 train/validation, train `LinearRegression`, print metrics
5. Save diagnostic plots and the fitted pipeline to `models/linear_regression_model.joblib`
6. Write Kaggle-style predictions to `outputs/predictions_submission.csv`

### Option 2: Streamlit dashboard

```bash
python main.py            # once, to train + save the model
streamlit run app.py
```

Adjust house features in the sidebar to get a live price estimate.
The dashboard expects the trained model at `models/linear_regression_model.joblib`.

## Model Evaluation

Metrics printed by `main.py` (validation split):

- MAE — Mean Absolute Error
- MSE — Mean Squared Error
- RMSE — Root Mean Squared Error
- R² — coefficient of determination

Diagnostic plots: `actual_vs_predicted.png`, `residual_plot.png`.

## Loading the Trained Model

```python
import joblib

model = joblib.load("house-price-prediction/models/linear_regression_model.joblib")
```

The saved object is a full scikit-learn `Pipeline` (preprocessing + regressor),
so raw (unscaled, unencoded) feature columns can be passed directly to `predict`.

## Technologies

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Joblib, Streamlit.

## Future Improvements

- Feature engineering
- Hyperparameter tuning / cross-validation
- Compare Ridge / Lasso / tree-based regressors
- Deploy as a web app

## Author

**Shaik Mehaboob Sania** — B.Tech CSE | Machine Learning Enthusiast

- GitHub: https://github.com/Mehaboobsania
- LinkedIn: https://linkedin.com/in/mehaboob-sania-shaik-1b51142ba

## License

Developed for educational and internship purposes.
